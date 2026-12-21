"""Регрессия смещения игрушки внутри захвата после подъёма и укладки.

Обучается на физически исполненных демонстрациях. Использует только оценку
по RGB, не получает команд, меток успеха или позы объекта из симулятора.
"""

import numpy as np
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
DEFAULT = HERE / "experiments/rabbit-sim-v4/aim.npz"


def basis(dist, centers, widths):
    x = (dist[..., None] - np.asarray(centers)) / np.asarray(widths)
    return np.exp(-0.5 * x * x)


def design(f):
    r, b, a = np.moveaxis(np.asarray(f)[..., 0, :], -1, 0)
    g, c, d = np.moveaxis(np.asarray(f)[..., 1, :], -1, 0)
    rho = basis(
        r * 1000,
        [58, 71, 82, 94, 109, 127, 165, 213, 248, 271, 291, 310, 328, 343, 363],
        [11, 8, 7, 9, 11, 15, 30, 38, 26, 16, 14, 14, 13, 12, 17],
    )
    eta = basis(
        g * 1000, [80, 104, 129, 172, 219, 256, 277, 301, 327], [18, 15, 20, 34, 37, 22, 18, 19, 20]
    )
    one = np.ones_like(r)

    def outer(z, v):
        return (z[..., None] * np.stack(v, -1)[..., None, :]).reshape(r.shape + (-1,))

    fit_pick = outer(
        rho, [one, a, (a * a - 0.75) * 0.65, np.sin(2.3 * a) * 0.6, np.cos(3.1 * a) * 0.32]
    )
    fit_goal = outer(eta, [one, d * 1.5, (d * d - 0.2) * 1.2])
    global_terms = np.stack(
        [
            one,
            (r - 0.2) * 8.0,
            a,
            a * a,
            a * d,
            d,
            d * d,
            (g - 0.2) * 8.0,
            np.sign(b - c) * 0.1,
            np.sin(b - c) * 0.22,
            np.cos(b - c) * 0.22,
        ],
        -1,
    )
    return np.concatenate([global_terms, fit_pick, fit_goal], -1)


def world_axes(f):
    pose = np.asarray(f)[..., 1, :]
    phi = pose[..., 1] + pose[..., 2]
    co, si = np.cos(phi), np.sin(phi)
    return np.stack([np.stack([co, si], -1), np.stack([-si, co], -1)], -2)


def predicted_mm(f, weights):
    offset = design(f) @ weights
    scale = np.maximum(1.0, np.linalg.norm(offset, axis=-1) / 11.0)
    offset = offset / scale[..., None]
    return np.einsum("...i,...ij->...j", offset, world_axes(f))


@lru_cache(maxsize=4)
def load(path=DEFAULT):
    with np.load(path, allow_pickle=False) as file:
        return file["weights"].copy()


def shifted(f, delta):
    """Цель в пространстве признаков. Единственным источником углов приводов остаётся нейросеть."""
    y = np.array(f, dtype=float, copy=True)
    assert y.shape[-2:] == (2, 3)
    g, c, d = np.moveaxis(np.asarray(f)[..., 1, :], -1, 0)
    pos = g[..., None] * np.stack([np.cos(c), np.sin(c)], -1)
    dest = pos - 0.001 * delta
    b = np.arctan2(dest[..., 1], dest[..., 0])
    y[..., 1, 0] = np.linalg.norm(dest, axis=-1)
    y[..., 1, 1] = b
    y[..., 1, 2] = d + c - b
    return y


def aim(f, weights=None):
    return shifted(f, predicted_mm(f, load() if weights is None else weights))
