"""Контракт альтернативной 50-командной SmolVLA с памятью запястного обзора. Только симуляция."""

from __future__ import annotations
import numpy as np
from src.simv4_cases import SETUP
from src.simv4_wrist import stations
from src.simv4_action import LIMITS
from src.rabbit_sim import MotionPlan, state_for_policy

HORIZON = 50
STRIDE = 10
DURATIONS = np.array([90, 40, 30, 40, 100, 40, 30, 40])
ENDS = DURATIONS.cumsum()
MOVE = int(ENDS[-1])
STEPS = MOVE + 40
XT = np.arange(0, STEPS, STRIDE)
POSE_SCALE = np.deg2rad(np.array([40.0, 35.0, 35.0, 30.0, 55.0, 42.0]))
POSE_OFFSET = np.deg2rad(np.array([0.0, 0.0, 10.0, 70.0, 0.0, 30.0]))


def memory(features, index):
    """26 признаков из результата сканирования и текущего такта контроллера."""
    # Эта функция используется одинаково при построении меток и при инференсе.
    pair = np.asarray(features, np.float64)
    index = np.asarray(index, np.float64)
    assert pair.shape[-2:] == (2, 3)
    if not np.isfinite(pair).all() or not np.isfinite(index).all():
        raise ValueError("Признаки обзора")
    shape = np.broadcast_shapes(pair.shape[:-2], index.shape)
    pair = np.broadcast_to(pair, shape + (2, 3))
    t = np.broadcast_to(index, shape)
    if not np.all((t >= 0) & (t <= STEPS)):
        raise ValueError("Такты вне горизонта")
    r, b, a = np.moveaxis(pair, -1, 0)
    z = (r - 0.206) / 0.1
    near = np.logaddexp(0, (0.135 - r) / 0.012) * 0.2
    far = np.logaddexp(0, (r - 0.262) / 0.012) * 0.15
    summary = np.stack([z, b, a, z * z, z * a, near, far, a * a * 0.5], axis=-1).reshape(*shape, 16)
    phase = np.minimum(np.searchsorted(ENDS, t, side="right"), 7)
    onehot = np.eye(8)[phase]
    u = (t - ENDS[phase] + DURATIONS[phase]) / DURATIONS[phase]
    clock = np.concatenate([onehot, u[..., None], (u * u)[..., None]], axis=-1)
    return np.concatenate([summary, clock], axis=-1).astype(np.float32)


def state(q, feats, index):
    """Первые 6 элементов представляют измеренные суставы. Остальные описывают текущую задачу."""
    m = memory(feats, index)
    qnorm = (np.asarray(q) - POSE_OFFSET) / POSE_SCALE
    assert qnorm.shape[:-1] == m.shape[:-1] and qnorm.shape[-1] == 6
    return np.concatenate((qnorm, m), axis=-1).astype("f")


def move(planner, pred):
    pred = np.asarray(pred)
    if pred.shape != (HORIZON, 6) or not np.isfinite(pred).all():
        raise ValueError("Некорректный прогноз")
    real = np.stack([state_for_policy(q, SETUP) for q in pred])
    return np.stack([cmd for cmd, _, _ in planner.block(real, STRIDE)]).astype(np.float32)


def start():
    return MotionPlan(SETUP, LIMITS, stations()[-1])
