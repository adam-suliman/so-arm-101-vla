"""Геометрическая проверка. Нет подключения к камере, портам и приводам."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os

import numpy as np
from scipy.spatial.transform import Rotation

from real_ik_pilot import CELL, IK, PICK_VIEW, PROFILE, TABLE, ROOT, pose_check, edges
from so101_kinematics import SO101Kinematics
from src.rabbit_placement import waypoints
from src.rabbit_sim import stations
from src.real_rabbit_pose import ground

SEARCH = json.loads((ROOT / "configs/rabbit_search.json").read_bytes())
ROI = SEARCH["gate"]["roi_xyxy"]
CAM = PROFILE["wrist"]
OUTPUT = ROOT / "experiments/real-ik-20261213"
ANGLES = [0, 45, 90, 135]


def init():
    global model
    model = SO101Kinematics()


def inside_mat(x, y, angle):
    # Силуэт лежащей фигурки, приближение по двум наблюдениям, с запасом.
    c, s = np.abs([np.cos(angle), np.sin(angle)])
    margin = np.array([23 * c + 37 * s, 37 * c + 23 * s])
    offset = np.abs([x, y] - np.array(CELL["mat_center_xy_m"]) * 1000)
    return bool((offset + margin <= np.array(CELL["mat_size_xy_m"]) * 500 + 1.0e-6).all())


def check(item):
    x, y, a = item
    angle = math.radians(a)
    if not inside_mat(x, y, angle):
        return "edge"
    xy = np.array([x, y]) * 0.001
    bearing = np.arctan2(y, x)
    angle = (angle - bearing + np.pi / 2) % np.pi - np.pi / 2 + bearing
    obs = dict(xy=xy + np.asarray(IK["pickup_offset_mm"]) * 0.001, angle=angle)
    try:
        poses = waypoints(
            model, np.deg2rad(PICK_VIEW), obs, TABLE, np.array(IK["drop_mm"]) * 0.001, IK["assist"]
        )
    except ValueError:
        return "solver"
    # Проба крайних поз в модели с тем же ограничением по правому краю.
    for name, q, _, _ in poses[:4]:
        try:
            pose_check(model, q, 0.018 if name != "align" else 0.045)
        except RuntimeError:
            return "clearance"
        if name == "descend":
            points = edges(model, q)
            direction = points[3, :2] - points[0, :2]
            if direction @ [np.cos(angle), np.sin(angle)] / np.linalg.norm(direction) < np.cos(
                np.deg2rad(10)
            ):
                return "axis"
    return "possible"


def roi_polygon(m, q):
    left, top, right, bottom = ROI
    return np.round(
        ground(
            m, q, CAM, [[left, top], [right, top], [right, bottom], [left, bottom]], TABLE + 0.019
        )
        * 1000,
        1,
    ).tolist()


def coverage(m, q, points):
    f = m.forward(q)["gripper"]
    center = f[:3, 3] + f[:3, :3] @ CAM["position"]
    basis = (
        f[:3, :3]
        @ Rotation.from_quat(np.roll(CAM["rotation_opengl_wxyz"], -1)).as_matrix()
        @ np.diag([1, -1, -1])
    )
    focal = 320 / np.tan(np.deg2rad(CAM["horizontal_fov_deg"]) / 2)
    src = np.array([[x * 0.001, y * 0.001, TABLE + 0.019] for x, y in points])
    p = (src - center) @ basis
    uv = p[:, :2] * focal / p[:, 2:] + [320, 240]
    return {
        i
        for i, ((u, v), depth) in enumerate(zip(uv, p[:, 2]))
        if depth > 0 and ROI[0] <= u <= ROI[2] and ROI[1] <= v <= ROI[3]
    }


def main():
    points = [(x, y) for x in range(110, 311, 25) for y in range(150, -151, -25)]
    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 1), initializer=init) as pool:
        verdicts = list(
            pool.map(check, [(x, y, a) for x, y in points for a in ANGLES], chunksize=3)
        )
    init()
    current = [np.deg2rad(PICK_VIEW)]
    sim = stations(PROFILE)

    def covered(seq):
        return set().union(*(coverage(model, q, points) for q in seq))

    curr = covered(current)
    baseline = covered(sim)
    records = [
        dict(x=x, y=y, ik=verdicts[i * 4 : i * 4 + 4], single=i in curr, sim=i in baseline)
        for i, (x, y) in enumerate(points)
    ]
    feasible = {i for i, p in enumerate(records) if "possible" in p["ik"]}
    # Только оптические кандидаты для следующего испытания, без траекторий между позами.
    candidates = []
    bands = [
        (2, 1.5, 82),
        (-15, 20, 82),
        (-8, 3, 85),
        (-28, 38, 75),
        (-42, 57, 77),
        (-52, 77, 64),
        (-33, 39, 83),
        (-20, 12, 94),
        (6, -13, 86),
        (16, -21, 94),
        (-50, 54, 86),
        (-35, 24, 94),
        (-12, -4, 94),
        (-25, 35, 65),
        (-32, 27, 78),
        (-44, 38, 92),
        (-35, 57, 65),
        (-60, 71, 77),
        (-25, 17, 92),
        (0, -24, 90),
        (-5, 5, 94),
    ]
    from itertools import product

    for shoulder, elbow, wrist in bands:
        for pan, roll in product(range(-70, 51, 4), [0, 30, -30, 60, -60]):
            q = np.deg2rad([pan, shoulder, elbow, wrist, roll, 28])
            try:
                pose_check(model, q, 0.075)
                roi_polygon(model, q)
            except (RuntimeError, ValueError):
                continue
            # Отсекаем ракурсы с сильным наклоном или проекцией камеры за краем стола.
            f = model.forward(q)["gripper"]
            camera = f[:3, 3] + f[:3, :3] @ CAM["position"]
            rot = (
                f[:3, :3] @ Rotation.from_quat(np.roll(CAM["rotation_opengl_wxyz"], -1)).as_matrix()
            )
            if rot[2, 2] > 0.76 and camera[0] > 0.045 and abs(camera[1]) < 0.18:
                candidates.append((q, coverage(model, q, points)))
    # Жадный выбор дополнительных ракурсов, начиная с реальной обзорной позиции.
    found = set(curr)
    extra = []
    while feasible - found:
        q, v = max(candidates, key=lambda p: len((feasible - found) & p[1]))
        if not (feasible - found) & v:
            break
        extra.append(q)
        found.update(v)
    for i, r in enumerate(records):
        r["expanded"] = i in found
    totals = dict(
        combinations=dict(Counter(verdicts)),
        centers=len(records),
        angles=ANGLES,
        static_at_least_one=len(feasible),
        static_all=sum(p["ik"].count("possible") == 4 for p in records),
        single=len(curr),
        sim=len(baseline),
        expanded=len(found),
        sim_count=len(sim),
        expanded_count=1 + len(extra),
        static_and_single=len(feasible & curr),
        static_and_sim=len(feasible & baseline),
        static_and_expanded=len(feasible & found),
    )
    out = dict(
        description="Offline geometry only. No motor commands. Cross-axis angles in degrees, coordinates in mm.",
        config=IK,
        mat_center_mm=(np.array(CELL["mat_center_xy_m"]) * 1000).tolist(),
        mat_size_mm=(np.array(CELL["mat_size_xy_m"]) * 1000).tolist(),
        totals=totals,
        points=records,
        single=[roi_polygon(model, q) for q in current],
        sim=[roi_polygon(model, q) for q in sim],
        expanded=[roi_polygon(model, q) for q in current + extra],
        offline_view_candidates_deg=[np.rad2deg(q).round(2).tolist() for q in current + extra],
    )
    OUTPUT.mkdir(exist_ok=True, parents=True)
    (OUTPUT / "coverage.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    print(totals)


if __name__ == "__main__":
    main()
