"""Перенос в симуляторе. На входе RGB запястья, суставы, рамка YOLO и геометрия стенда."""

import math

import numpy as np
from scipy.ndimage import label
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation


def overlap(points, center, size):
    """Площадь положительного пересечения выпуклой проекции с целью, в мм². Только оценка."""
    xy = np.asarray(points, dtype=float)[:, :2] - np.asarray(center)
    poly = xy[ConvexHull(xy).vertices]
    for ax in (0, 1):
        for direction in (1, -1):
            if len(poly) < 3:
                return 0.0
            dist = np.asarray(size)[ax] / 2 - direction * poly[:, ax]
            new = []
            for i, b in enumerate(poly):
                a = poly[i - 1]
                if (dist[i] >= 0) != (dist[i - 1] >= 0):
                    new.append(a + (b - a) * (dist[i - 1] / (dist[i - 1] - dist[i])))
                if dist[i] >= 0:
                    new.append(b)
            poly = np.array(new)
    if len(poly) < 3:
        return 0.0
    x, y = poly.T
    return float(abs(x @ np.roll(y, 1) - y @ np.roll(x, 1)) * 5e5)


def centroid(mask):
    labels, n = label(mask)
    if n == 0:
        raise ValueError("color_missing")
    counts = np.bincount(labels.ravel())
    component = counts[1:].argmax() + 1
    y, x = np.where(labels == component)
    return np.array([x.mean(), y.mean()]), len(x)


def estimate(model, q, rgb, box, camera, table_z):
    # Камера привязана к gripper. Никаких параметров сброса и позы физического тела.
    pose = model.forward(q)["gripper"]
    orient = Rotation.from_quat(np.roll(camera["rotation_opengl_wxyz"], -1)).as_matrix()
    rotation = pose[:3, :3] @ orient @ np.diag([1, -1, -1])
    position = pose[:3, 3] + pose[:3, :3] @ camera["position"]
    focal = 320 / np.tan(np.deg2rad(camera["horizontal_fov_deg"]) / 2)

    def project(pixel, height):
        ray = rotation @ np.r_[(pixel - [320, 240]) / focal, 1.0]
        if ray[2] >= -0.12:
            raise ValueError("invalid_ray")
        return (position + ray * ((table_z + height - position[2]) / ray[2]))[:2]

    lo = np.maximum(np.array(box[:2], int) - 32, 0)
    hi = np.minimum(np.array(box[2:4], int) + 32, [640, 480])
    red, green, blue = rgb[lo[1] : hi[1], lo[0] : hi[0]].astype(np.int16).transpose(2, 0, 1)
    face, nf = centroid((red - blue > 14) & (red > 54) & (green - blue > 10))
    suit, ns = centroid((blue - red > 10) & (blue > 37))
    head = project(face + lo, 0.022)
    body = project(suit + lo, 0.021)
    length = np.linalg.norm(head - body)
    if not (0.014 < length < 0.059 and nf > 350 and ns > 200):
        raise ValueError("unreliable_pose")
    axis = (head - body) / length
    center = 0.5 * ((head - 0.022 * axis) + (body + 0.015 * axis))
    angle = math.atan2(-axis[0], axis[1])
    return dict(
        xy=center.tolist(),
        angle=angle,
        pixels=[nf, ns],
        length_mm=length * 1000,
        head_px=(face + lo).tolist(),
        suit_px=(suit + lo).tolist(),
    )


def waypoints(model, start, estimate, table, goal, params):
    angle = estimate["angle"]
    axis = np.array([math.cos(angle), math.sin(angle)])
    along = np.array([-axis[1], axis[0]])
    xy = (
        np.array(estimate["xy"])
        + axis * params["cross_mm"] * 0.001
        + along * params["along_mm"] * 0.001
    )
    end = np.asarray(goal) + np.array(params["goal_offset_mm"]) * 0.001
    hover = params["hover_mm"] * 0.001
    down = params["grasp_mm"] * 0.001
    lower = params["lower_mm"] * 0.001
    opened, closed = params["open_rad"], params["close_rad"]

    def solve(pos, z, turn, seed):
        # Выбираем направление между неподвижным и подвижным пальцем без переворота на 180°.
        q = seed.copy()
        q[0] = -math.atan2(pos[1], pos[0])
        q[4] = turn + q[0]
        unit = np.array([math.cos(turn), math.sin(turn)])
        tgt = [*pos, table + z]
        q = model.solve(tgt, q, grip=params["plan_rad"], grip_axis=unit)
        f = model.forward(q)
        gap = (f["jaw"] @ model.jaw_tip - f["gripper"] @ model.fixed_tip)[:2]
        if gap @ unit < 0:
            q[4] += math.copysign(math.pi, turn - q[4] + q[0])
            q = model.solve(tgt, q, grip=params["plan_rad"], grip_axis=unit)
            f = model.forward(q)
            gap = (f["jaw"] @ model.jaw_tip - f["gripper"] @ model.fixed_tip)[:2]
            if gap @ unit < 0:
                raise ValueError("wrist_flip")
        return q

    above = solve(xy, hover, angle, start)
    grasp = solve(xy, down, angle, above)
    turn = np.deg2rad(params["goal_roll_deg"])
    deliver = solve(end, hover, turn, above)
    place = solve(end, lower, turn, deliver)
    return [
        (name, np.r_[q[:5], jaw], ticks, hold)
        for name, q, jaw, ticks, hold in [
            ("align", above, opened, 32, 6),
            ("descend", grasp, opened, 39, 8),
            ("close", grasp, closed, 27, 11),
            ("lift", above, closed, 38, 7),
            ("transfer", deliver, closed, 65, 9),
            ("lower", place, closed, 40, 8),
            ("release", place, opened, 28, 12),
            ("retreat", deliver, opened, 36, 30),
        ]
    ]


def trajectory(start, phases, speeds, accelerations):
    last = np.array(start)
    for phase, q, minimum, hold in phases:
        deg = np.rad2deg(abs(last - q))
        ticks = max(
            minimum,
            math.ceil(max(1.5 * deg / speeds)),
            math.ceil(max(np.sqrt(6 * deg / accelerations))),
        )
        for i in range(1, ticks + 1):
            u = i / ticks
            yield phase, last + (u * u * (3 - 2 * u)) * (q - last)
        for _ in range(hold):
            yield phase, q.copy()
        last = q
