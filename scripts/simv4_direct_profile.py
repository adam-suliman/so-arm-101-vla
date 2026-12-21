"""Локальные профили обучения SmolVLA в симуляции. Эти функции не входят в исполнение политики."""

from __future__ import annotations
import numpy as np
from src.simv4_action import LIMITS, PHASES, interpolate
from src.simv4_cases import SETUP, HZ, cases
from src.rabbit_sim import MotionPlan, stations, state_for_policy

STRIDE = 10
HORIZON = 50
TICKS = 600
PROFILES = ("original", "tight", "brisk")
# Роли разделены до генерации сцен. Номера в начале официального sector для обучения недоступны.
OFFSETS = {
    "train": 600000,
    "dagger": 610000,
    "recovery": 620000,
    "train2": 630000,
    "val": 650000,
    "dev": 700000,
    "pilot": 800000,
}
TIMES = np.array([1.6, 1.3, 0.90, 1.3, 2.2, 1.35, 1.0, 1.2])
SPEED = np.deg2rad([100, 85, 100, 90, 120, 120])


def generated(split, count, offset=0):
    if split not in OFFSETS or min(count - 1, offset) < 0 or count + offset > 10000:
        raise ValueError((split, count, offset))
    seq = cases("sector", count, OFFSETS[split] + offset)
    if [row["seed"] for row in seq] != [
        53000000 + OFFSETS[split] + offset + i for i in range(count)
    ]:
        raise RuntimeError("Изменились начальные значения генератора")
    return seq


def views(robot):
    from src.simv4_wrist import _camera

    positions = stations(dict(SETUP, scan_extra_deg=[[19, -17, 82, 0, 30], [-26, 32, 82, 0, 30]]))
    cameras = [
        _camera(robot, x + np.deg2rad([0, 1.3, 1.6, 0, 0, 0]), SETUP["wrist"]) for x in positions
    ]
    return positions, cameras


def view_for(case, cameras):
    from src.simv4_wrist import _project

    center = np.r_[np.array(case["start"]) * 1000, 18.0]
    return int(np.argmin([np.linalg.norm(_project(center, c) - [315.0, 235.0]) for c in cameras]))


def expert_keys(measured, goal, profile):
    from src.simv4_cases import labels
    from src.simv4_features import spatial
    from simv4_teacher import anchors

    xy, ang = labels(measured[6:13])
    keys, valid = anchors(spatial(xy[0], ang[0], goal), **profile)
    if not valid.all():
        raise ValueError("Цель вне области экспертного решения")
    return keys[0]


def commands(start, keys, profile, first=0, first_duration=None):
    """Порядок восьми целей общий с исходным экспертом. Для коррекции можно начинать с одной из них."""
    if profile not in PROFILES or not 0 <= first < len(PHASES) or np.shape(keys) != (8, 6):
        raise ValueError((profile, first, np.shape(keys)))
    targets = np.asarray(keys)[first:]
    if not np.isfinite(targets).all() or np.any(
        np.abs(targets - np.clip(targets, *LIMITS.T)) > 1e-6
    ):
        raise ValueError("Экспертные цели вне USD")
    times = TIMES[first:].copy()
    holds = (
        np.array([0.33, 0.40, 0.4, 0.40, 0.38, 0.35, 0.45, 1.55])
        if profile == "original"
        else np.array([0, 0, 2, 0, 0, 0, 3, 0]) / HZ
    )
    if first_duration is not None:
        times[0] = first_duration
    if profile != "brisk":
        return interpolate(start, targets, times, holds[first:])
    # Трапеция с разгонным и тормозным участками длиной по 15% пути во времени.
    # Максимальная безразмерная скорость 1/(1-ramp), пиковая скорость по оси < SPEED.
    ramp = 0.15
    q = np.asarray(start)
    pieces = []
    for goal, sec, hold in zip(targets, times, holds[first:]):
        minimum = np.max(np.abs(goal - q) / SPEED) / (1 - ramp)
        n = max(1, int(np.ceil(HZ * max(minimum, 0.82 * sec))))
        t = np.minimum(1.0, np.arange(1, n + round(hold * HZ) + 1) / n)[:, None]
        blend = np.where(
            t < ramp,
            0.5 * t * t / ramp,
            np.where(t > 1 - ramp, 1 - ramp - 0.5 * (1 - t) ** 2 / ramp, t - 0.5 * ramp),
        ) / (1 - ramp)
        pieces.append(q + (goal - q) * blend)
        q = goal
    return np.vstack(pieces).astype(np.float32), np.cumsum([len(x) for x in pieces])


def play_expert(plan, raw, count):
    """При продолжении траектории сохраняет состояние сглаживания после последней команды ученика."""
    if count % STRIDE or not 0 < len(raw) <= count:
        raise ValueError((len(raw), count))
    flat = np.pad(raw, ((0, count - len(raw)), (0, 0)), mode="edge")
    return flat, play_full(plan, flat)


def play_full(plan, raw):
    extended = np.pad(
        np.stack([state_for_policy(q, SETUP) for q in raw]), ((0, HORIZON), (0, 0)), mode="edge"
    )
    return np.asarray(
        [
            q
            for j in range(0, len(raw), STRIDE)
            for q, _, _ in plan.block(extended[j : j + HORIZON], STRIDE)
        ],
        np.float32,
    )


def start_plan(home):
    return MotionPlan(SETUP, LIMITS, home)


def dwell(raw, commands_, track, initial, ends):
    """Сколько из новых наблюдений попадают в практически неподвижный участок до окончания отхода."""
    frames = np.arange(0, int(ends[-1]), STRIDE)
    if len(raw) < int(ends[-1]) + STRIDE:
        raise ValueError("Короткая трасса")
    measured = np.vstack((initial[:6], track[:, :6]))
    issued = np.vstack((initial[:6], commands_))
    result = {}
    for name, sequence in [
        ("raw", np.vstack((initial[:6], raw))),
        ("issued", issued),
        ("measured", measured),
    ]:
        delta = np.rad2deg(abs(sequence[frames + STRIDE] - sequence[frames])).max(1)
        result[name + "_slow"] = int(np.sum(delta < 0.5))
        result[name + "_min_deg"] = round(float(np.min(delta)), 3)
    result["windows"] = len(frames)
    return result
