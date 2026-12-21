"""Самокалибровка запястной камеры по двум пальцам. Входы наблюдателя — только RGB и q."""

from __future__ import annotations

from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from src.simv4_render import _open_rasterizer

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "outputs/rabbit-sim-v4-selfcal/hand.npz"
DEFAULT = TEMPLATE
DLL = ROOT / ".cache/simv4-render/raster_fast.dll"
_FLIP = np.diag([1.0, -1.0, -1.0])


def _sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@lru_cache(maxsize=1)
def _template():
    meta = json.loads(TEMPLATE.with_suffix(".json").read_bytes())
    if (
        meta["schema"] != "simv4-hand-1"
        or meta["sha256"] != _sha(TEMPLATE)
        or _sha(DLL) != meta["files"][DLL.relative_to(ROOT).as_posix()]
    ):
        raise ValueError("Invalid hand calibration")
    with np.load(TEMPLATE, allow_pickle=False) as z:
        parts = []
        for i, (owner, kind) in enumerate(z["names"].tolist()):
            v, f = np.ascontiguousarray(z[f"v{i}"]), np.ascontiguousarray(z[f"f{i}"])
            if (
                owner not in ("gripper", "jaw")
                or kind not in ("link", "motor")
                or v.ndim != 2
                or v.shape[1] != 8
                or v.dtype != np.float32
                or f.ndim != 2
                or f.shape[1] != 3
                or f.dtype != np.int32
                or f.min() < 0
                or f.max() >= len(v)
            ):
                raise ValueError("Invalid hand geometry")
            parts.append((owner, kind, v, f))
        return parts, z["first"], z["last"], z["axis"], _open_rasterizer(DLL)


def _offset(wrist):
    e = np.eye(4)
    e[:3, :3] = Rotation.from_quat(np.roll(wrist["rotation_opengl_wxyz"], -1)).as_matrix() @ _FLIP
    e[:3, 3] = wrist["position"]
    return e


def _parameters(wrist, e):
    quat = np.roll(Rotation.from_matrix(e[:3, :3] @ _FLIP).as_quat(), 1)
    if np.dot(quat, wrist["rotation_opengl_wxyz"]) < 0:
        quat = -quat
    return {**wrist, "position": e[:3, 3].tolist(), "rotation_opengl_wxyz": quat.tolist()}


class Hand:
    """Шаблон собственной кисти с известным углом раскрытия. Сцена не используется."""

    def __init__(self, wrist, angle):
        parts, first, last, axis, self.draw = _template()
        turn = np.eye(4)
        turn[:3, :3] = Rotation.from_rotvec(angle * axis).as_matrix()
        jaw = first @ turn @ last
        self.parts = [
            (np.eye(4) if owner == "gripper" else jaw, 2 if kind == "link" else 1, v, f)
            for owner, kind, v, f in parts
        ]
        self.focal = 320.0 / math.tan(math.radians(wrist["horizontal_fov_deg"]) * 0.5)
        self.rgb = np.empty((480, 640, 3), np.uint8)
        self.depth = np.empty((480, 640), np.float32)
        self.mask = np.empty((480, 640), np.uint8)
        self.buffers = np.empty((2, max(len(p[2]) for p in self.parts), 6), np.float32)
        self.params = np.zeros(4, np.float32)

    def project(self, e):
        mat = np.linalg.inv(e)[:3]
        self.mask.fill(0)
        self.depth.fill(0.0)
        for transform, k, v, f in self.parts:
            local = (mat @ transform).astype(np.float32)
            self.draw(
                self.rgb.ctypes.data,
                self.depth.ctypes.data,
                self.mask.ctypes.data,
                640,
                480,
                self.focal,
                0.01,
                local.ctypes.data,
                self.params.ctypes.data,
                v.ctypes.data,
                len(v),
                f.ctypes.data,
                len(f),
                0,
                0,
                0,
                k,
                self.params.ctypes.data,
                self.buffers[0].ctypes.data,
                self.buffers[1].ctypes.data,
            )
        return (self.mask == 2).astype(np.uint8), self.depth


def _observed(frames):
    angles = np.asarray([q[5] for q, _ in frames])
    opening = np.median(angles)
    stable = np.flatnonzero(np.abs(angles - opening) < math.radians(0.3))
    if len(stable) < 3:
        return None, 0.0
    vote = np.zeros((480, 640), np.uint16)
    for k in stable:
        image = frames[k][1]
        # Белая пластмасса после нормализации. Надёжный источник не меняется
        # при изменении угла плеча и проекции окружающего стола.
        vote += cv2.inRange(image, (152, 152, 152), (162, 162, 162)) > 0
    mask = (vote > len(stable) // 2).astype(np.uint8)
    mask[:, :250] = 0
    if mask.sum() < 18000:
        return None, 0.0
    return mask, float(opening)


def _distance(mask):
    outside = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 5)
    inside = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    signed = outside - inside
    signed += mask.astype(np.float32) - 0.5
    smooth = cv2.GaussianBlur(signed, (7, 7), 1.6)
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, scale=0.125)
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, scale=0.125)
    return signed, gx, gy


def _boundary(mask, depth):
    v, u = np.nonzero(mask[:, :-1] != mask[:, 1:])
    i, j = np.nonzero(mask[:-1, :] != mask[1:, :])
    x = np.r_[u + 0.5, j]
    y = np.r_[v, i + 0.5]
    iz = np.r_[depth[v, u + mask[v, u + 1]], depth[i + mask[i + 1, j], j]]
    use = (x > 254) & (x < 638) & (y > 1) & (y < 478) & (iz > 0)
    return x[use], y[use], iz[use].astype(float)


def _system(hand, e, field):
    x, y, iz = _boundary(*hand.project(e))
    if len(x) < 300:
        raise ValueError("hand_boundary_missing")
    u, v = x.astype(np.float32), y.astype(np.float32)
    d, gx, gy = [cv2.remap(m, u, v, cv2.INTER_LINEAR).ravel().astype(float) for m in field]
    f = hand.focal
    x = (x - 319.5) / f
    y = (y - 239.5) / f
    g = gx * x + gy * y
    j = np.column_stack((-gx * iz, -gy * iz, g * iz, gy + y * g, -gx - x * g, y * gx - x * gy))
    j[:, :3] *= f * 0.001
    j[:, 3:] *= f * math.pi / 180.0
    return d, j


def _fit(hand, observed, e):
    field = _distance(observed)
    current = e.copy()
    best, score, first = None, float("inf"), None
    for step in range(24):
        d, j = _system(hand, current, field)
        error = float(np.mean(np.minimum(abs(d), 15.0)))
        if first is None:
            first = error
        if error < score:
            best, score = current, error
        if error < 0.012 or (step == 0 and error < 0.08):
            break
        spread = max(0.75, min(25.0, float(np.median(abs(d))) * 2.75))
        w = 1.0 / (1.0 + (d / spread) ** 2)
        a = (j.T * w) / len(j)
        delta = -np.linalg.solve(a @ j + 0.012 * np.eye(6), a @ d)
        delta /= max(1.0, np.linalg.norm(delta[:3]) / 1.5, np.linalg.norm(delta[3:]) / 0.8)
        if np.linalg.norm(delta) < 0.001:
            break
        move = np.eye(4)
        move[:3, :3] = Rotation.from_rotvec(np.deg2rad(delta[3:])).as_matrix()
        move[:3, 3] = delta[:3] * 0.001
        current = current @ move
    return best, dict(iterations=step + 1, before=first, after=score)


def calibrate(frames, wrist):
    """Уточнить только монтаж камеры. frames уже прошли apply. Возвращает (wrist, журнал)."""
    frames = list(frames)
    for q, rgb in frames:
        if (
            np.shape(q) != (6,)
            or not np.isfinite(q).all()
            or rgb.shape != (480, 640, 3)
            or rgb.dtype != np.uint8
        ):
            raise ValueError("Expected q[6] and RGB uint8[480,640,3]")
    if len(frames) < 3:
        return dict(wrist), dict(applied=False, reason="short")
    observed, angle = _observed(frames)
    if observed is None:
        return dict(wrist), dict(applied=False, reason="no_stable_hand")
    hand = Hand(wrist, angle)
    e = _offset(wrist)
    try:
        best, info = _fit(hand, observed, e)
    except ValueError as ex:
        if str(ex) != "hand_boundary_missing":
            raise
        return dict(wrist), dict(applied=False, reason=str(ex))
    change = np.linalg.inv(e) @ best
    mm = np.linalg.norm(change[:3, 3]) * 1000.0
    degrees = np.degrees(Rotation.from_matrix(change[:3, :3]).magnitude())
    apply = bool(
        info["after"] < 1.3 and info["after"] < 0.75 * info["before"] and mm < 6.0 and degrees < 3.0
    )
    info.update(applied=apply, shift_mm=float(mm), rotation_deg=float(degrees))
    return _parameters(wrist, best) if apply else dict(wrist), info
