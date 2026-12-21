"""Геометрия RGB для белой фигурки на тёмном коврике. Углы в радианах, мир в метрах."""

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


def ground(model, q, camera, pixels, z):
    frame = model.forward(q)["gripper"]
    center = frame[:3, 3] + frame[:3, :3] @ camera["position"]
    orientation = Rotation.from_quat(np.roll(camera["rotation_opengl_wxyz"], -1))
    basis = frame[:3, :3] @ orientation.as_matrix() @ np.diag([1, -1, -1])
    focal = 320 / np.tan(np.deg2rad(camera["horizontal_fov_deg"]) / 2)
    uv = np.atleast_2d(pixels)
    rays = np.c_[(uv - [320.0, 240.0]) / focal, np.ones(len(uv))] @ basis.T
    if (rays[:, 2] > -0.5).any() or center[2] <= z:
        raise ValueError("oblique_view")
    return center[:2] + rays[:, :2] * ((z - center[2]) / rays[:, 2, None])


def white_rabbit(model, q, camera, rgb, box, table):
    """Ось силуэта, симметричная относительно переворота на 180°. Закрытые пальцами позы отбрасываются."""
    if rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8 or len(box) < 5 or box[4] < 0.70:
        raise ValueError("bad_observation")
    x0, y0, x1, y1 = np.rint(box[:4]).astype(int)
    if x0 < 8 or y0 < 8 or x1 > 632 or y1 > 472 or x0 >= x1 or y0 >= y1:
        raise ValueError("truncated_box")
    crop = rgb[y0:y1, x0:x1]
    mask = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY) > 102
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if n < 2:
        raise ValueError("no_silhouette")
    area = stats[1:, cv2.CC_STAT_AREA]
    component = labels == (1 + int(area.argmax()))
    y, x = np.where(component)
    if len(x) < 2500 or not 0.28 < len(x) / component.size < 0.89:
        raise ValueError("poor_silhouette")
    pts = np.c_[x + x0, y + y0]
    # Правая область содержит пальцы. Для первого сбора нужна полностью видимая фигура.
    if np.percentile(pts[:, 0], 99.5) > 365:
        raise ValueError("possible_finger_occlusion")
    red, green, blue = crop[component].astype(np.int16).T
    suit = (blue - red > 14) & (blue - green > 4) & (blue > 115)
    if suit.sum() < max(200, len(x) * 0.035):
        raise ValueError("suit_missing")
    cloud = ground(model, q, camera, pts, table + 0.019)
    _, axes = np.linalg.eigh(np.cov(cloud.T))
    lo, hi = np.percentile(cloud @ axes, [1, 99], axis=0)
    width, length = hi - lo
    if not (0.048 < length < 0.100 and 0.021 < width < 0.063 and 1.25 < length / width < 3.7):
        raise ValueError(f"implausible_size {width * 1000:.1f} x {length * 1000:.1f}")
    xy = axes @ ((hi + lo) / 2)
    # Поперечная ось замыкания пальцев выбирается с минимальным разворотом.
    a = np.arctan2(axes[1, 0], axes[0, 0])
    bearing = np.arctan2(xy[1], xy[0])
    a = (a - bearing + np.pi / 2) % np.pi - np.pi / 2 + bearing
    return dict(
        xy=xy.tolist(),
        angle=float(a),
        size_mm=[width * 1000, length * 1000],
        pixels=len(x),
        blue_pixels=int(suit.sum()),
        confidence=float(box[4]),
    )
