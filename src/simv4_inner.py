"""Выбор варианта захвата по первой тройке spatial, без модели сцены и решателя IK."""

from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
import numpy as np

PROFILE = Path(__file__).resolve().parents[1] / "experiments/rabbit-sim-v4/inner_train.json"


@lru_cache(maxsize=4)
def _read(path, modified):
    return json.loads(Path(path).read_bytes())


def load_profile(path=PROFILE):
    p = Path(path)
    return _read(str(p), p.stat().st_mtime_ns)


def channels(v):
    r, b, a = np.asarray(v, dtype=float).T
    return np.column_stack(
        [
            1000 * r,
            np.sin(b),
            np.cos(b),
            np.sin(2 * a),
            np.cos(2 * a),
            np.sin(2 * (a + b)),
            np.cos(2 * (a + b)),
        ]
    )


def _tree(x, node):
    if "mode" in node:
        return np.full(len(x), node["mode"], dtype=np.int64)
    left = x[:, node["feature"]] <= node["threshold"]
    out = np.zeros(len(x), dtype=np.int64)
    if left.any():
        out[left] = _tree(x[left], node["left"])
    if (~left).any():
        out[~left] = _tree(x[~left], node["right"])
    return out


def inner_mode(f, profile=None):
    """Возвращает int64 [N]. Вход [N,2,3] либо [N,3] (r, азимут, ориентация), м и рад.

    0 — обычный режим, 1 — отрицательный roll, 2 — положительный roll.
    Принимается также одиночная тройка [3] с результатом длины один.
    Для одиночного примера [2,3] передайте f[None] или f[0].
    """
    v = np.asarray(f, dtype=float)
    if v.ndim == 3 and v.shape[1:] == (2, 3):
        v = v[:, 0]
    if v.shape == (3,):
        v = v[None]
    if v.ndim != 2 or v.shape[1] != 3 or not np.isfinite(v).all() or np.any(v[:, 0] < 0):
        raise ValueError("Expected finite spatial features [N,2,3] or [N,3] in m and rad")
    profile = load_profile() if profile is None else profile
    out = np.zeros(len(v), dtype=np.int64)
    mask = v[:, 0] < profile["radius"]
    if profile["enabled"] and mask.any():
        out[mask] = _tree(channels(v[mask]), profile["tree"])
    return out
