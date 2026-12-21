"""Локализация на коврике LeIsaac по калиброванной RGB-камере на запястье SO-101."""

from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

try:
    import cv2
except ImportError:  # Внутри Kit можно использовать только stations(), без OpenCV.
    cv2 = None


def stations():
    """Сканирование справа налево. Абсолютные суставные положения USD в радианах."""
    return np.deg2rad(
        [
            [63.9, -67.2, 36.2, 92.5, 0.9, 30.0],
            [46.5, -67.0, 45.9, 92.6, 22.5, 30.0],
            [36.4, -62.9, 24.8, 90.5, -10.7, 30.0],
            [19.6, -43.8, 37.7, 92.0, 10.7, 30.0],
            [16.3, -54.3, 24.5, 88.6, -3.0, 30.0],
            [-4.4, -53.4, 43.4, 92.8, 4.5, 30.0],
            [-5.7, -60.1, 25.4, 91.8, -1.2, 30.0],
            [-31.1, -65.2, 28.1, 92.8, -4.4, 30.0],
            [-43.8, -45.4, 32.9, 92.5, 21.8, 30.0],
        ]
    )


_SHAPE = Path(__file__).resolve().parents[1] / "experiments/rabbit-sim-v4-wrist/shape.json"
_PRINCIPAL = np.array([319.5, 239.5])
_UP = np.array([0.0, 0.0, 0.72])


@lru_cache(maxsize=1)
def _shape():
    # Шаблон задан и заморожен до измерений. Это геометрия игрушки в локальной
    # системе покоя, никаких координат её положения на коврике здесь нет.
    data = json.loads(_SHAPE.read_bytes())
    corners = np.asarray(data["collision_mm"], dtype=float)
    visual = np.asarray(data["visual_mm"], dtype=float)
    if corners.shape != (46, 3) or visual.shape != (198, 3):
        raise ValueError("Unexpected rabbit geometry")
    direction = np.linalg.eigh(np.cov(corners[:, :2].T))[1][:, 0]
    if direction[0] < 0:
        direction = -direction
    return corners, visual, np.arctan2(direction[1], direction[0])


def _camera(model, q, wrist):
    # Внутри расчёта XY и все расстояния выражены в мм, z=0 на столе.
    grip = model.forward(q)["gripper"]
    rot = Rotation.from_quat(np.roll(wrist["rotation_opengl_wxyz"], -1)).as_matrix()
    rot = grip[:3, :3] @ rot @ np.diag([1.0, -1.0, -1.0])
    xyz = grip[:3, 3] + grip[:3, :3] @ wrist["position"]
    focal = 320.0 / np.tan(np.deg2rad(wrist["horizontal_fov_deg"]) / 2)
    return (xyz - _UP) * 1000.0, rot, focal


def _back(uv, camera, height):
    pos, rot, focal = camera
    d = ((np.asarray(uv) - _PRINCIPAL) / focal) @ rot[:, :2].T + rot[:, 2]
    return pos[:2] + (height - pos[2]) * d[..., :2] / d[..., 2:]


def _project(xyz, camera):
    pos, rot, focal = camera
    uv = (xyz - pos) @ rot
    return _PRINCIPAL + focal * uv[..., :2] / uv[..., 2:]


def _pigment(rgb):
    # cv2.subtract насыщается на 0 для отрицательной разности uint8.
    red, green, blue = cv2.split(rgb)
    yellow = cv2.subtract(red, blue)
    fur = (yellow > 13) & (cv2.subtract(green, blue) > 9) & (red > 40)
    suit = (cv2.subtract(blue, red) > 9) & (blue > 32)
    # Серые подошвы при боковом ракурсе слабо окрашены. Расширение маски
    # используем только для подгонки контура, не для поиска головы.
    feet = (yellow > 5) & (red < 82) & (red > 36)
    return fur.astype(np.uint8), suit.astype(np.uint8), feet.astype(np.uint8)


def _blob(mask):
    x, y, width, height = cv2.boundingRect(mask)
    if width * height < 15:
        return np.zeros(2), 0
    n, _, stats, means = cv2.connectedComponentsWithStats(
        mask[y : y + height, x : x + width], connectivity=8
    )
    if n <= 1:
        return np.zeros(2), 0
    k = 1 + np.argmax(stats[1:, 4])
    return means[k] + [x, y], int(stats[k, 4])


def _coarse(camera, fur, suit):
    a, na = _blob(fur)
    b, nb = _blob(suit)
    if na < 30 or nb < 15:
        return None
    head = _back(a, camera, 22.0)
    body = _back(b, camera, 21.0)
    axis = head - body
    length = np.linalg.norm(axis)
    if not 15 < length < 61:
        return None
    axis /= length
    angle = np.arctan2(-axis[0], axis[1])
    center = (head + body) / 2 - 3.5 * axis
    if np.any(np.abs(center - [210.0, 0.0]) > [175.0, 235.0]):
        return None
    # При прочих равных выбираем ракурс с наибольшей видимой площадью.
    dist = np.linalg.norm(np.r_[center, 20.0] - camera[0])
    area = np.sqrt(na * nb) * (dist / camera[2]) ** 2
    return np.r_[center, angle], area


def _rotate(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, s], [-s, c]])


def _candidate(model, frames, wrist):
    if cv2 is None:
        raise ImportError("Локализация требует OpenCV в окружении политики")
    choices, views = [], []
    for i, (q, rgb) in enumerate(frames):
        if np.shape(q) != (6,) or not np.isfinite(q).all():
            raise ValueError("Expected six finite measured joints in radians")
        if np.shape(rgb) != (480, 640, 3) or rgb.dtype != np.uint8:
            raise ValueError("Expected calibrated RGB uint8[480,640,3]")
        camera = _camera(model, q, wrist)
        fur, suit, feet = _pigment(rgb)
        guess = _coarse(camera, fur, suit)
        if guess is not None:
            choices.append((*guess, i))
        views.append((camera, fur | feet, suit))
    if not choices:
        raise ValueError("rabbit_missing")
    pose, _, frame = max(choices, key=lambda v: v[1])
    return pose, views, frame


def _contour(pose, view):
    camera, fur, suit = view
    center = np.r_[pose[:2], 18.0]
    depth = (center - camera[0]) @ camera[1][:, -1]
    if depth < 100.0:
        return None
    uv = _project(center, camera)
    radius = 70.0 * camera[2] / depth
    x, y = np.maximum(0, np.floor(uv - radius)).astype(int)
    right, bottom = np.minimum([640, 480], np.ceil(uv + radius)).astype(int)
    if right <= x or bottom <= y:
        return None
    mask = fur[y:bottom, x:right] | suit[y:bottom, x:right]
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    points = cv2.findNonZero(opened)
    if points is None or len(points) < 150:
        return None
    points = points[:, 0, :] + [x, y]
    delta = _back(points, camera, 18.0) - pose[:2]
    points = points[np.sum(delta**2, axis=1) < 55**2]
    if len(points) < 100:
        return None
    hull = cv2.convexHull(points.astype(np.int32)).reshape(-1, 2)
    scale = np.linalg.norm(camera[0] - center) / camera[2]
    return hull, camera, scale


def _refine(initial, views):
    """Подгонка трёх параметров позы по силуэту в нескольких ракурсах.

    Для каждого направления в картинке сравниваем крайние проекции наблюдаемой
    и ожидаемой оболочек. Вес Коши уменьшает влияние перекрытий пальцами,
    неполной окраски и оставшихся выбросов сегментации.
    """
    corners, visual, _ = _shape()
    pose = initial.copy()
    pose[:2] -= (corners[:, :2].min(0) + corners[:, :2].max(0)) @ _rotate(pose[2]) / 2
    directions = np.arange(64) * np.pi / 32
    axes = np.stack((np.cos(directions), np.sin(directions)), axis=1)
    observations = []
    for view in views:
        contour = _contour(pose, view)
        if contour is not None:
            hull, camera, scale = contour
            support = np.max((hull - _PRINCIPAL) @ axes.T, axis=0)
            observations.append((camera, scale, support))
    if not observations:
        raise ValueError("rabbit_contour_missing")
    for step in range(10):
        pred = visual.copy()
        pred[:, :2] = pred[:, :2] @ _rotate(pose[2]) + pose[:2]
        # Производная XY вершины по повороту вокруг вертикали.
        dxy = np.stack([pose[1] - pred[:, 1], pred[:, 0] - pose[0]], axis=1)
        jacobians, errors = [], []
        for (pos, rot, focal), scale, support in observations:
            xyz = (pred - pos) @ rot
            pixels = xyz[:, :2] * focal / xyz[:, 2:]
            dots = pixels @ axes.T
            idx = np.argmax(dots, axis=0)
            edge = dots[idx, np.arange(len(axes))]
            diff = (support - edge) * scale + 0.2
            valid = (abs(pixels[idx, 0]) < 317) & (abs(pixels[idx, 1]) < 238)
            grad = axes @ rot[:2, :2].T - rot[:2, 2] * edge[:, None] / focal
            grad *= scale * focal / xyz[idx, 2:]
            jac = np.stack([*grad.T, (grad * dxy[idx]).sum(1)], axis=1)
            jacobians.append(jac[valid])
            errors.append(diff[valid])
        jac = np.concatenate(jacobians)
        err = np.concatenate(errors)
        if len(err) < 12:
            raise ValueError("rabbit_contour_clipped")
        weights = 1.0 / (1.0 + (err / max(1.0, 6.0 * 0.6**step)) ** 2)
        delta = np.linalg.solve(
            jac.T @ (jac * weights[:, None]) + np.diag([0.1, 0.1, 50.0]), jac.T @ (err * weights)
        )
        pose += delta
        if np.linalg.norm(delta * [1.0, 1.0, 30.0]) < 0.002:
            break
    bounds = corners[:, :2] @ _rotate(pose[2])
    pose[:2] += (bounds.min(0) + bounds.max(0)) / 2
    pose[2] = np.arctan2(np.sin(pose[2]), np.cos(pose[2]))
    inliers = int(np.sum(abs(err) < 1.5))
    if inliers < 10 or not np.isfinite(pose).all():
        raise ValueError("rabbit_pose_uncertain")
    return pose, dict(views=len(observations), inliers=inliers, residuals=len(err))


def _white(rgb):
    # При 30° раскрытия первые 370 столбцов свободны от белых пальцев.
    r, g, b = cv2.split(rgb[:, :370])
    lo = cv2.min(cv2.min(r, g), b)
    hi = cv2.max(cv2.max(r, g), b)
    return ((lo >= 119) & (hi - lo < 25)).astype(np.uint8)


def _warp(mask, camera):
    """Плоская мозаика масок по 1 мм на пиксель. Верх цели на 0.6 мм над столом."""
    pos, rot, focal = camera
    intrinsics = np.array([[focal, 0.0, 319.5], [0.0, focal, 239.5], [0.0, 0.0, 1.0]])
    plane = np.array(
        [[1.0, 0.0, 60.0 - pos[0]], [0.0, 1.0, -210.0 - pos[1]], [0.0, 0.0, 0.6 - pos[2]]]
    )
    homography = intrinsics @ rot.T @ plane
    return cv2.warpPerspective(
        mask, homography, (301, 421), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP
    )


def _target(gray_views):
    visible = [_warp(gray, camera) for gray, camera in gray_views]
    mask = np.bitwise_or.reduce(visible)
    mask[:3] = mask[-3:] = mask[:, :3] = mask[:, -3:] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    integral = cv2.boxFilter(
        mask, cv2.CV_32F, (81, 81), normalize=False, borderType=cv2.BORDER_CONSTANT
    )
    _, score, _, corner = cv2.minMaxLoc(integral[40:381, 40:261])
    if score < 1300:
        raise ValueError("target_missing")
    x, y = corner
    middle = np.array(corner, float) + [100.0, -170.0]
    frame = int(np.argmax([cv2.countNonZero(v[y : y + 81, x : x + 81]) for v in visible]))
    # Уточняем обе пары сторон квадрата по краям исходных масок. Отбрасываем
    # углы с небольшим запасом из-за перекрытий и погрешности первичной оценки.
    pool = [[], []]
    for gray, camera in gray_views:
        for dim in range(2):
            edges = (
                cv2.absdiff(gray[:, :-1], gray[:, 1:])
                if dim == 0
                else cv2.absdiff(gray[:-1], gray[1:])
            )
            pix = cv2.findNonZero(edges)
            if pix is None:
                continue
            uv = pix[:, 0, :].astype(float)
            uv[:, dim] += 0.5
            pt = _back(uv, camera, 0.6)
            delta = pt - middle
            for axis in range(2):
                dist = np.abs(np.abs(delta[:, axis]) - 40.0)
                good = (dist < 10.0) & (np.abs(delta[:, 1 - axis]) < 35.0)
                # Отблески столешницы за кромкой коврика не относятся к цели.
                # У самой границы остаётся противоположная сторона квадрата.
                good &= np.abs(pt[:, axis] - [210.0, 0.0][axis]) < [149.9, 209.9][axis]
                samples = pt[good, axis] - np.sign(delta[good, axis]) * 40.0
                pool[axis].extend(samples)
    for j, samples in enumerate(pool):
        values = np.asarray(samples)
        if len(values) > 20:
            best = np.median(values)
            good = abs(values - best) < 1.3
            middle[j] = np.mean(values[good]) if np.any(good) else best
    return middle, frame, float(score)


def estimate_object(model, frames, wrist):
    """Локализация только фигурки, без требования к видимости белой цели."""
    initial, views, frame = _candidate(model, frames, wrist)
    pose, stats = _refine(initial, views)
    axis = pose[2] + _shape()[2]
    return dict(
        xy=(pose[:2] / 1000.0).tolist(),
        yaw=float(pose[2]),
        angle=float(np.arctan2(np.sin(axis), np.cos(axis))),
        frame=frame,
        **stats,
    )


def estimate(model, frames, wrist):
    """Возвращает XY центра оболочки и цели в метрах и угол поперёк тела в радианах.

    На входе только калибровка и пары (измеренные суставы USD в радианах,
    синхронное RGB uint8). Для полного обзора см. stations(). Значения frame
    и goal_frame — индексы наиболее информативных снимков в этом же списке.
    """
    frames = list(frames)
    result = estimate_object(model, frames, wrist)
    goal, index, area = _target([(_white(rgb), _camera(model, q, wrist)) for q, rgb in frames])
    result.update(goal=(goal / 1000.0).tolist(), goal_frame=index, white_mm2=area)
    return result
