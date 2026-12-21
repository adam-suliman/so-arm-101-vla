"""Оценка позы по выученным контрольным точкам на RGB. Координаты от центра пикселя."""

from __future__ import annotations
import numpy as np


def design(uv, q, nominal):
    """Признаки локальной проективной регрессии для девяти поз обзора, размер 160×120."""
    uv = np.asarray(uv, float)
    q = np.asarray(q, float)
    assert uv.shape[-3:] == (9, 4, 2) and q.shape[-2:] == (9, 6)
    p = (uv - [79.5, 59.5]) / 80.0
    u = ((q - nominal) * 100.0)[..., :5]
    items = np.triu_indices(5)
    basis = np.concatenate([np.ones_like(u[..., :1]), u, (u[..., items[0]] * u[..., items[1]])], -1)
    pos = np.concatenate([np.ones_like(p[..., :1]), p], -1)
    f = (pos[..., None] * basis[..., None, None, :]).reshape(*p.shape[:-1], -1)
    return f


def decode(uv, q, nominal, weights):
    f = design(uv, q, nominal)
    origin = np.array([210.0, 0.0])
    coef = weights[:, [0, 0, 0, 1], :, :]
    num = np.einsum("...jkx,jkxd->...jkd", f, coef[..., :63, :])
    denom = np.einsum("...jkx,jkxd->...jkd", f[..., 21:], coef[..., 63:, :])
    return 200.0 * num / np.maximum(1.0 + denom, 0.005) + origin


def fit(uv, q, world, nominal, ridge=0.00005):
    f = design(uv, q, nominal)
    weights = np.empty((9, 2, 105, 2))
    truth = (world - [210.0, 0.0]) / 200.0
    for cam in range(9):
        for role, items in enumerate([slice(0, 3), slice(3, 4)]):
            inp = f[:, cam, items].reshape(-1, 63)
            pos = uv[:, cam, items].reshape(-1, 2)
            target = truth[:, items].reshape(-1, 2)
            mask = (np.abs(pos - [79.5, 59.5]) < [108, 94]).all(1)
            x = inp[mask]
            for dim in range(2):
                a = target[mask, dim]
                z = np.concatenate([x, -a[:, None] * x[:, 21:]], axis=1)
                weights[cam, role, :, dim] = np.linalg.solve(z.T @ z + np.eye(105) * ridge, z.T @ a)
    return weights


def combine(xy, score, minimum=(0.4, 0.32)):
    """Каждая оценка состоит из центра, двух концов продольной оси и центра цели."""
    assert xy.shape == (9, 4, 2) and score.shape == (9, 4)
    strength = np.stack([np.mean(score[:, :3], axis=1), score[:, 3]], axis=1)
    coords = np.asarray(xy)
    length = np.linalg.norm(coords[:, 1] - coords[:, 2], axis=1)
    valid = (length > 20.0) & (length < 67.0)
    strength[~valid, 0] = 0.0
    if not np.isfinite(strength).all() or np.max(strength[:, 0]) < minimum[0]:
        raise ValueError("rabbit_missing")
    if np.max(strength[:, 1]) < minimum[1]:
        raise ValueError("target_missing")
    ids = np.argmax(strength, axis=0)

    def consensus(values, weights, frame):
        best = weights[frame]
        prior = (weights >= min(best, max(0.25, best - 0.19))) * (weights / best) ** 8
        center = values[frame]
        for _ in range(4):
            error = np.sqrt(np.mean(np.square(values - center), axis=tuple(range(1, values.ndim))))
            weight = prior / (1.0 + (error / 3.0) ** 2)
            center = np.average(values, axis=0, weights=weight)
        return center, int(np.count_nonzero(prior))

    body, n = consensus(coords[:, :3], strength[:, 0], ids[0])
    target, nt = consensus(coords[:, 3], strength[:, 1], ids[1])
    middle = body[0] * 0.55 + (body[1] + body[2]) * 0.225
    cross = body[1] - body[2]
    angle = float(np.arctan2(-cross[0], cross[1]))
    return dict(
        xy=(middle * 0.001).tolist(),
        angle=angle,
        goal=(target * 0.001).tolist(),
        frame=int(ids[0]),
        goal_frame=int(ids[1]),
        views=n,
        target_views=nt,
        confidence=np.max(strength, axis=0).tolist(),
    )
