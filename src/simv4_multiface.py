"""Согласование нескольких устойчивых ориентаций объекта по RGB+q, без входа из симуляции."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import hashlib
import numpy as np
from src import simv4_rgb as rgb

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "experiments/rabbit-sim-v4-multiface/weights.npz"
stations = rgb.stations


@lru_cache(maxsize=4)
def load(weights=DEFAULT):
    """У обычной ориентации остаётся неизменная ветка simv4_rgb."""
    with np.load(weights, allow_pickle=False) as z:
        layers = {k: z[k] for k in z.files}
    with rgb.DEFAULT.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != str(layers["base_sha256"]):
            raise ValueError("Модели распознавания и коррекции не согласованы")
    gate = {k[5:]: v for k, v in layers.items() if k.startswith("gate_")}
    experts = [rgb.load()]
    for i in range(1, gate["b3"].size):
        prefix = f"side{i}_"
        experts.append({k[len(prefix) :]: v for k, v in layers.items() if k.startswith(prefix)})
    return gate, experts


def logits(features, gate):
    z = np.clip((features - gate["mean"]) / gate["std"], -6.0, 6.0)
    h = np.tanh(z @ gate["w1"] + gate["b1"])
    k = np.tanh(h @ gate["w2"] + gate["b2"])
    return k @ gate["w3"] + gate["b3"]


def combine(logp, views):
    """Агрегируем ответы о положении на опоре, отдавая приоритет полным кадрам."""
    area, free, clipped = views[:, 3], views[:, 4], views[:, 5]
    quality = area**2 * np.where(free >= 2, 1.0, 0.6) / (1.0 + 35.0 * clipped)
    evidence = np.average(logp, axis=0, weights=quality + 1.0e-9)
    p = np.exp(evidence - np.max(evidence))
    p /= p.sum()
    return int(np.argmax(p)), float(p.max())


def solve(obs, weights):
    if not obs:
        raise ValueError("rabbit_missing")
    gate, experts = load(weights)
    x, v = rgb.pack(obs)
    side, support = combine(logits(x, gate), v)
    result = rgb.solve(obs, experts[side])
    result.update(side=side, side_score=support)
    return result


def estimate_object(model, frames, wrist, *, weights=DEFAULT):
    obs, _ = rgb.measurements(model, frames, wrist, rgb.load())
    return solve(obs, weights)


def estimate(model, frames, wrist, *, weights=DEFAULT):
    """Та же форма ответа, что у simv4_rgb. Индекс стороны вычисляется по самим кадрам."""
    obs, white = rgb.measurements(model, frames, wrist, rgb.load())
    result = solve(obs, weights)
    target, index, area = rgb._target(white)
    result.update(goal=(target / 1000.0).tolist(), goal_frame=index, white_mm2=area)
    return result
