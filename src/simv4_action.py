"""Преобразование выученных суставных ключевых поз в команды 30 Гц без IK."""

import numpy as np
from math import ceil
from src.simv4_cases import HZ

LIMITS = np.deg2rad(
    [
        [-109.9998, 109.9998],
        [-100.0, 100.0],
        [-100.0, 90.0],
        [-94.9998, 94.9998],
        [-160.0, 160.0],
        [-10.0, 100.0],
    ]
)
PHASES = ("align", "descend", "close", "lift", "transfer", "lower", "release", "retreat")


def interpolate(q, goals, times, holds, speed=None):
    q = np.asarray(q)
    goals = np.asarray(goals)
    assert goals.shape == (len(times), 6) and len(times) == len(holds)
    if (
        not np.isfinite(goals).all()
        or (goals < LIMITS[:, 0] - 0.001).any()
        or (goals > LIMITS[:, 1] + 0.001).any()
    ):
        raise ValueError("Target outside USD")
    if speed is None:
        speed = np.deg2rad([100, 85, 100, 90, 120, 120])
    commands = []
    ends = []
    for target, sec, delay in zip(goals, times, holds):
        ticks = max(ceil(sec * HZ), ceil(max(1.5 * abs(target - q) / speed) * HZ), 1)
        t = np.minimum(1, np.arange(1, ticks + round(delay * HZ) + 1) / ticks)[:, None]
        commands.append(q + (target - q) * (t * t * (3 - 2 * t)))
        ends.append(len(t))
        q = target
    return np.vstack(commands).astype(np.float32), np.cumsum(ends)


def motion(q, keys, scale=1.0):
    assert np.asarray(keys).shape == (8, 6)
    return interpolate(
        q,
        keys,
        np.array([1.6, 1.3, 0.90, 1.3, 2.2, 1.35, 1.0, 1.2]) * scale,
        [0.33, 0.40, 0.4, 0.40, 0.38, 0.35, 0.45, 1.55],
    )


def scan_motion(poses):
    return interpolate(poses[0], poses, [0.28] * len(poses), [0.40] * len(poses))
