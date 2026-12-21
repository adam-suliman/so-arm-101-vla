"""Оценка позы по цвету и локальным признакам масок. На входе только RGB, q и камера.

Файл весов содержит цветовой классификатор, маску перекрытия камеры и регрессор.
Положение объекта, его сетка, облако вершин и метки рендера на инференсе не нужны.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import os
import cv2
import numpy as np

# Эти функции используют только калибровку камеры, высоту стола и размер квадрата.
from src.simv4_wrist import _camera, _back, _target, stations as stations


ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "experiments/rabbit-sim-v4-rgb/weights.npz"
# Пространство YCrCb с точным представлением малых цветовых различий рядом с серым.
_V = np.arange(256)
_LUMA = ((_V // 4) * 1024).astype(np.uint16)
_RED = (np.clip(_V - 112, 0, 31) * 32).astype(np.uint16)
_BLUE = np.clip((_V - 96) // 2, 0, 31).astype(np.uint16)
_TH = np.arange(32) * (2 * np.pi / 32)
_RAYS = np.stack([np.cos(_TH), np.sin(_TH)])
_KERNEL = np.ones((3, 3), np.uint8)


def indices(rgb):
    y, cr, cb = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb))
    return cv2.LUT(y, _LUMA) + cv2.LUT(cr, _RED) + cv2.LUT(cb, _BLUE)


def rotation(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


def wrap(theta):
    return np.arctan2(np.sin(theta), np.cos(theta))


def region(code):
    """Убираем блики и сохраняем несколько цветовых пятен на одном объекте.

    При нейтральном цвете между частями объекта они могут не иметь общих пикселей.
    В эксперименте на коврике лежит одна искомая фигурка.
    """
    raw = cv2.inRange(code, 1, 254)
    clean = cv2.morphologyEx(raw, cv2.MORPH_OPEN, _KERNEL)
    x, y, w, h = cv2.boundingRect(clean)
    if w * h < 220:
        return None
    mask = clean[y : y + h, x : x + w]
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return None
    areas = stats[:, -1]
    keep = (areas >= max(24, 0.015 * areas[1:].max())).astype(np.uint8)
    keep[0] = 0
    xy = cv2.findNonZero(keep[labels])
    if xy is None or len(xy) < 180:
        return None
    xy = xy[:, 0]
    xy[:, 0] += x
    xy[:, 1] += y
    return xy


def describe(camera, code, clearance):
    """Каноническая система выводится из самого RGB-силуэта в координатах стола.

    Вектор от камеры и все точки пересечены с одной плоскостью z=0. Ошибки из-за
    параллакса, одежды и частичной видимости корректирует обучаемая регрессия.
    """
    xy = region(code)
    if xy is None:
        return None
    hull_uv = cv2.convexHull(xy).reshape(-1, 2)
    outline = _back(hull_uv, camera, 0.0)
    m = cv2.moments(outline.astype(np.float32))
    if m["m00"] < 10:
        return None
    center = np.array([m["m10"], m["m01"]]) / m["m00"]
    phi = 0.5 * np.arctan2(2 * m["mu11"], m["mu20"] - m["mu02"]) - np.pi / 2
    basis = rotation(phi)
    # P(головная сторона | цвет, объект) закодирована числами 1..254.
    take = xy[:: max(1, len(xy) // 1300)]
    weights = (code[take[:, 1], take[:, 0]].astype(float) - 127.5) / 126.5
    local = (_back(take, camera, 0.0) - center) @ basis
    if weights @ local[:, 1] < 0:
        phi = float(wrap(phi + np.pi))
        local *= -1.0
        basis *= -1.0
    hull = (outline - center) @ basis
    rays = (hull @ _RAYS).max(axis=0)
    pos, _, focal = camera
    slope = (pos[:2] - center) @ basis / pos[2]
    grad = np.take(clearance, xy[:, 1] * 640 + xy[:, 0])
    free = int(grad.min())
    clipped = np.mean(grad < 3)
    chroma = np.stack([weights.clip(min=0), (-weights).clip(min=0)])
    mass = chroma.mean(axis=1)
    source = chroma / (chroma.sum(axis=1, keepdims=True) + 1.0e-9)
    modes = source @ local
    squares = source @ (local * local) - modes * modes
    stddev = np.sqrt(np.maximum(0.0, squares))
    cross = source @ np.prod(local, axis=1) - np.prod(modes, axis=1)
    # Площадь пикселей с поправкой на дальность и косинус угла обзора.
    distance = np.linalg.norm(np.r_[center, 0.0] - pos)
    area = len(xy) * (distance / focal) ** 2
    priority = np.sqrt(np.prod(mass)) * area
    features = np.r_[
        slope,
        np.linalg.norm(slope),
        pos[2],
        area,
        m["m00"],
        mass,
        min(free, 15),
        clipped,
        modes.ravel(),
        stddev.ravel(),
        cross,
        np.mean(local, axis=0),
        np.std(local, axis=0),
        rays,
        np.sin(4 * phi),
        np.cos(4 * phi),
        np.sin(phi),
        np.cos(phi),
    ]
    return dict(
        origin=center,
        phi=phi,
        priority=float(priority),
        clear=free,
        fraction=float(clipped),
        features=features.astype(np.float32),
    )


def rtx_goal_mask(rgb, clearance):
    """Нейтральная поверхность белой метки при освещении RTX 1850."""
    r, g, b = cv2.split(rgb)
    lo = cv2.min(cv2.min(r, g), b)
    hi = cv2.max(cv2.max(r, g), b)
    return ((lo >= 112) & (hi - lo < 25) & (clearance > 1)).astype(np.uint8)


def measurements(model, frames, wrist, table):
    """Каждая маска определяется из одного изображения без доступа к соседним сценам."""
    objects, goals = [], []
    clear = table["clearance"]
    rtx = os.environ.get("SIMV4_RTX_WHITE", "0") == "1"
    for i, (q, rgb) in enumerate(frames):
        if np.shape(q) != (6,) or not np.isfinite(q).all():
            raise ValueError("Expected six finite measured joints in radians")
        if np.shape(rgb) != (480, 640, 3) or rgb.dtype != np.uint8:
            raise ValueError("Expected calibrated RGB uint8[480,640,3]")
        camera = _camera(model, q, wrist)
        code = table["lookup"][indices(rgb)]
        obs = describe(camera, code, clear)
        if obs is not None:
            objects.append(dict(frame=i, **obs))
        mask = rtx_goal_mask(rgb, clear) if rtx else ((code == 255) & (clear > 1)).astype(np.uint8)
        goals.append((mask, camera))
    return objects, goals


@lru_cache(maxsize=4)
def load(path=DEFAULT):
    with np.load(path, allow_pickle=False) as z:
        table = {k: z[k] for k in z.files}
    if table["lookup"].shape != (65536,) or table["clearance"].shape != (480, 640):
        raise ValueError("Unexpected RGB calibration")
    if not all(np.isfinite(p).all() for p in table.values()):
        raise ValueError("Non-finite RGB model")
    return table


def predict(features, table):
    """Предсказывает поправку и неопределённость каждого вида в локальных осях."""
    standardized = np.clip((features - table["mean"]) / table["std"], -6.0, 6.0)
    hidden = np.tanh(standardized @ table["w1"] + table["b1"])
    hidden = np.tanh(hidden @ table["w2"] + table["b2"])
    y = hidden @ table["w3"] + table["b3"]
    scale = table["scale"]
    offset = y[:, :3] * scale
    offset[:, :2] += features[:, :2] @ table["affine"][:2] + table["affine"][2]
    sigma = np.exp(y[:, 3:].clip(-3.0, 4.0)) * scale
    return offset, sigma


def hypotheses(features, views, table):
    offset, sigma = predict(features, table)
    phi = views[:, 2]
    c, s = np.cos(phi), np.sin(phi)
    x = views[:, 0] + c * offset[:, 0] - s * offset[:, 1]
    y = views[:, 1] + s * offset[:, 0] + c * offset[:, 1]
    theta = wrap(phi + offset[:, 2])
    return np.column_stack([x, y, theta]), sigma


def pack(observations):
    x = np.stack([o["features"] for o in observations])
    views = np.array(
        [[*o["origin"], o["phi"], o["priority"], o["clear"], o["fraction"]] for o in observations],
        dtype=np.float32,
    )
    return x, views


def consensus(poses, sigma, priority, table):
    """Выбираем согласованные виды без сведений о реальной позе объекта."""
    valid = (priority >= table["minimum_priority"]) & np.isfinite(poses).all(axis=1)
    if not np.any(valid):
        raise ValueError("rabbit_missing")
    idx = np.flatnonzero(valid)
    poses = poses[idx].astype(float)
    sigma = sigma[idx].astype(float)
    floor = np.asarray([0.30, 0.30, np.deg2rad(0.7)])
    variance = np.square(sigma) + floor**2
    variance[:, :2] = variance[:, :2].mean(axis=1, keepdims=True)
    scale = np.sqrt(np.maximum(0.001, priority[idx] / max(priority)))
    weights = scale[:, None] / variance
    quality = np.sqrt(weights[:, 0] * weights[:, 2])
    residual = poses[:, None] - poses[None, :]
    residual[:, :, 2] = wrap(residual[:, :, 2])
    pair_var = variance[:, None] + variance[None, :]
    cost = np.sum(residual**2 / pair_var, axis=2)
    anchor = int(np.argmax((1.0 / (1.0 + cost / 9.0)) @ quality))
    estimate = poses[anchor].copy()
    for _ in range(4):
        residual = poses - estimate
        residual[:, 2] = wrap(residual[:, 2])
        penalty = np.sum(residual**2 / variance, axis=1)
        adjusted = weights / (1 + penalty[:, None] / 12.0)
        estimate += np.sum(adjusted * residual, axis=0) / adjusted.sum(axis=0)
    estimate[2] = wrap(estimate[2])
    # Наиболее информативное изображение для визуального энкодера.
    frame = int(idx[np.argmax(priority[idx] * np.minimum(1.0, 24.0 / (1.0 + penalty)))])
    return estimate, frame, int(np.sum(penalty < 24.0))


def solve(observations, table):
    if not observations:
        raise ValueError("rabbit_missing")
    features, views = pack(observations)
    poses, sigma = hypotheses(features, views, table)
    p, frame, inliers = consensus(poses, sigma, views[:, 3], table)
    return dict(
        xy=(p[:2] / 1000.0).tolist(),
        angle=float(p[2]),
        yaw=float(wrap(p[2] + table["yaw_offset"])),
        frame=int(observations[frame]["frame"]),
        views=len(observations),
        inliers=inliers,
        residuals=len(observations),
    )


def estimate_object(model, frames, wrist, *, weights=DEFAULT):
    """Локализует только фигурку. Подходит для одного архивного кадра с видимой фигуркой."""
    table = load(weights)
    observations, _ = measurements(model, frames, wrist, table)
    return solve(observations, table)


def estimate(model, frames, wrist, *, weights=DEFAULT):
    """Совместимо с simv4_wrist.estimate. Входом служит список (q_rad, RGB uint8)."""
    table = load(weights)
    observations, gray = measurements(model, frames, wrist, table)
    result = solve(observations, table)
    target, frame, area = _target(gray)
    result.update(goal=(target / 1000.0).tolist(), goal_frame=frame, white_mm2=area)
    return result
