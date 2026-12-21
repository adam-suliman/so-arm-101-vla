"""Только офлайн-сбор коррекций. Стандартный предиктор не импортирует этот модуль."""

from __future__ import annotations

import numpy as np
import simv4_direct_profile as dp
from src.simv4_action import LIMITS
from src.simv4_cases import HZ, TABLE, vertices
from src.rabbit_sim import state_for_policy

# Доля поздних вмешательств повышена из-за ошибок отпускания на независимой dev-выборке.
MIX = (
    "early",
    "align",
    "descent",
    "pinch",
    "postgrip",
    "ascent",
    "middle",
    "arrival",
    "lower",
    "release",
    "release",
    "late",
)
APPROACH = ("early", "align", "descent", "pinch")


def perturbation(start, keys, seed):
    """Управляемые отклонения учителя как отдельная CPU-альтернатива. Это не предсказания ученика."""
    rng = np.random.default_rng(seed + 1703)
    ref, _ = dp.commands(start, keys, "brisk")
    n = dp.TICKS + dp.HORIZON
    ref = np.pad(ref, ((0, n - len(ref)), (0, 0)), mode="edge")
    knots = np.arange(0, n + 40, 40)
    std = np.deg2rad([0.9, 0.8, 1.0, 1.0, 1.5])
    delta = np.clip(rng.normal(size=(len(knots), 5)), -2, 2) * std
    delta[0] = 0.0
    # Непрерывная ошибка целевых углов. Такой префикс не используется для обучения.
    for k in range(5):
        ref[:, k] += np.interp(np.arange(n), knots, delta[:, k])
    raw = np.clip(ref, *LIMITS.T)
    return np.stack([state_for_policy(q, dp.SETUP) for q in raw])


def observation(trace, command, goal):
    """Сведения о контакте служат только для определения момента передачи эксперту при сборе."""
    here = trace[-1]
    cloud = vertices(here[6:13])[0]
    offset = 0.5 * (cloud.min(0) + cloud.max(0))[:2] - goal
    grasp = (trace[:, 19:].min(1) > 0.005) & (trace[:, 5] < 0.65)
    holding = bool(grasp[-3:].any() and here[5] < 0.65)
    return dict(
        tick=len(trace),
        holding=holding,
        ever=bool(grasp.any()),
        height=float(cloud[:, 2].min() - TABLE),
        distance=float(np.linalg.norm(offset)),
        jaw=float(here[5]),
        jaw_command=float(command[-1, 5]),
        opened=bool(command[:, 5].max() > 0.94),
        release_started=bool(command[-1, 5] > 0.16),
    )


def trigger(role, status):
    tick = status["tick"]
    if role not in MIX:
        raise ValueError(role)
    h, dist = status["height"], status["distance"]
    if status["holding"]:
        if role == "release" and dist < 0.035 and h < 0.014:
            return "open"
        if role != "late" and dist < 0.034 and h < 0.011:
            return "open"
        if (
            role == "late"
            and dist < 0.044
            and h < 0.015
            and (status["release_started"] or tick >= 240)
        ):
            return "open"
        if role == "lower" and dist < 0.032 and h < 0.025:
            return "lower"
        if role == "arrival" and dist < 0.058:
            return "lower"
        if role == "middle" and dist < 0.130:
            return "carry"
        if role == "ascent" and h > 0.026:
            return "carry"
        if role == "postgrip" or role in APPROACH:
            return "raise"
        # Оставляем место для всего движения учителя и двух полных окон в конце.
        if tick >= 310:
            return "carry" if dist > 0.05 else "lower"
        return None
    if status["ever"]:
        if dist < 0.046 and status["jaw"] > 0.32:
            return "finished"
        if tick < 245 and status["jaw_command"] < 0.18 and h < 0.009:
            return "recover"
        if tick >= 245:
            return "no_suffix"
        return None
    if status["opened"] and status["jaw_command"] < 0.12 and status["jaw"] < 0.13:
        return "recover"
    if role in APPROACH:
        fixed = dict(early=20, align=40, descent=60, pinch=110)
        if tick >= fixed[role] or (status["opened"] and status["jaw_command"] < 0.90):
            return "approach"
    if tick >= 190:
        return "recover"
    return None


def duration(steps):
    return max(5, steps) / (0.82 * HZ)


def takeover(q, home, keys, mode, obs, status):
    """Выдаёт 6D уставки только после последнего полностью исполненного блока ученика.

    Сглаживатель не сбрасывается. План учителя строится из фактически отправленной уставки;
    при раскрытии прессованную команду губок можно приблизить к показанию энкодера.
    """
    targets = np.array(keys, copy=True)
    start = np.asarray(q).copy()
    if mode == "approach":
        baseline, marks = dp.commands(home, targets, "brisk")
        k = int(np.linalg.norm(baseline[: marks[1], :5] - start[:5], axis=1).argmin()) + 1
        first = 0 if k < marks[0] - 3 else 1
        # Если захват уже начал закрываться, сначала поправляем промах между пальцами.
        if first == 1 and status["jaw_command"] < 0.45:
            return takeover(q, home, targets, "recover", obs, status)
        if first == 1:
            targets[1, 5] = max(0.92, min(float(targets[1, 5]), float(start[5])))
        sec = duration(marks[first] - k)
    elif mode == "recover":
        first, sec = 0, 1.05
    elif mode == "raise":
        first, sec = 3, 1.15
    elif mode == "carry":
        first = 4
        sec = 0.43 + min(1.75, 1.8 * status["distance"] / 0.20)
    elif mode == "lower":
        first = 5
        # Вблизи стола открытие должно появиться в первых командах нового прогноза.
        sec = duration(np.clip((status["height"] - 0.003) * 610, 5, 32))
    elif mode == "open":
        first, sec = 6, 0.78
        # Не тащить лежащую фигурку к номинальной точке при уже подходящем положении.
        # Немного сдвигаем команду пальцев к текущему углу под нагрузкой.
        start[5] = max(start[5], min(0.32, float(obs[5])) * 0.85)
        targets[6, :5] = start[:5] + np.clip(targets[6, :5] - start[:5], -0.006, 0.006)
    else:
        raise ValueError(mode)
    raw, ends = dp.commands(start, targets, "brisk", first=first, first_duration=sec)
    return raw, ends, targets, first
