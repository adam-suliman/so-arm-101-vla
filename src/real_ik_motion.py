"""Профиль обычных проходов SO-101. Вход в радианах, ограничения в °/с и °/с²."""

from math import ceil, sqrt

import numpy as np

from src.rabbit_placement import trajectory as cubic_trajectory


HZ = 30
PROFILE_ID = "real-scurve-v1"
# В последних проходах area-zqrwzxhn записано ~24 команды/с.
PREVIOUS_HZ = 24
# Сохраняем время движения у стола при переходе на такты 30 Гц.
CONTACT = {"descend", "close", "lower", "release"}
SMOOTH = CONTACT | {
    "Обзор",
    "view",
    "view_center",
    "view_lift",
    "align",
    "pregrasp",
    "lift",
    "transfer",
    "retreat",
    "elbow_up",
    "away",
    "fold",
    "ready",
}


def half_steps(start, plan, speed, accel, gripper_span_deg):
    """Два такта привода на одну точку IK. Каждый второй такт совпадает с исходным."""
    from scipy.interpolate import CubicSpline

    if not plan:
        raise ValueError("Пустая траектория")
    commands = np.vstack([start, *(u for _, u, _ in plan)])
    if commands.shape != (len(plan) + 1, 6) or not np.isfinite(commands).all():
        raise ValueError("Некорректные точки IK")
    # Остановка на концах и монотонность внутри каждого отрезка, включая выдержки.
    lo, hi = commands[:-1], commands[1:]
    # На пустом отходе кубические участки разделены выдержкой. Сплайн через
    # всю выдержку даёт ненулевую скорость в точке остановки. Зажимаем
    # скорость на обоих концах каждого движущегося участка отдельно.
    if all(name in {"reopen", "withdraw", "reset"} for name, _, _ in plan):
        moving = np.any(np.abs(hi - lo) > 1.0e-10, axis=1)
        cuts = np.flatnonzero(np.diff(np.r_[False, moving, False]))
        spans = cuts.reshape(-1, 2)
    else:
        spans = [(0, len(plan))]
    middle = lo.copy()
    for begin, end in spans:
        grid = np.arange(begin, end + 1)
        curve = CubicSpline(grid, commands[begin : end + 1], axis=0, bc_type="clamped")
        middle[begin:end] = curve(grid[:-1] + 0.5)
    np.clip(middle, np.minimum(lo, hi), np.maximum(lo, hi), out=middle)
    path = np.empty((2 * len(plan) + 2, 6))
    path[:2] = commands[0]
    path[2::2], path[3::2] = middle, hi
    path[:, -1] *= gripper_span_deg / 100.0
    for n, limit in ((1, speed), (2, accel)):
        peak = np.abs(np.diff(path, n=n, axis=0)).max(axis=0) * (HZ * 2) ** n
        if not np.all(peak <= limit + 1.0e-5):
            raise ValueError(f"Нарушение предела производной {n} при интерполяции {peak}")
    out = []
    for (name, end, points), mid in zip(plan, middle, strict=True):
        out.extend(((name, mid, None), (name, end, points)))
    return out


def progress(t, ticks, ramp):
    """Интеграл плавного разгона 3z²−2z³, затем ровный ход и симметричное торможение."""
    i = min(t, ticks - t)
    if i < ramp:
        z = i / ramp
        distance = ramp * z**3 * (1.0 - 0.5 * z)
    else:
        distance = i - 0.5 * ramp
    fraction = distance / (ticks - ramp)
    return fraction if t <= ticks / 2 else 1.0 - fraction


def trajectory(start, phases, speed, accel, *, fixed_timing=False):
    """Одна доля пути для всех осей. Все точки остановки и выдержки сохраняются."""
    last = np.asarray(start)
    for phase in phases:
        name, target, minimum, hold = phase
        if fixed_timing or name not in SMOOTH:
            # В частности, у специального отрыва от коврика фиксировано число тактов.
            yield from cubic_trajectory(last, [phase], speed / HZ, accel / HZ**2)
            last = target
            continue
        delta = target - last
        degrees = np.abs(np.rad2deg(delta))
        v = float(np.max(degrees * HZ / speed))
        a = float(np.max(degrees * HZ**2 / accel))
        ticks = max(1, minimum, ceil(1.5 * v), ceil(sqrt(6 * a)))
        if name in CONTACT:
            ticks = ceil(ticks * HZ / PREVIOUS_HZ)
        elif name in {"lift", "transfer"}:
            # Под нагрузкой оставляем пик не выше прежнего кубического хода при 24 Гц.
            v = max(v, ticks * HZ / (1.5 * PREVIOUS_HZ))
        # Доля времени на разгон r и столько же на торможение. Пик скорости
        # |delta| / (ticks * (1-r)), ускорения — ещё в 1.5 / (ticks * r) раз.
        r = min(1 / 3, max(1 / 4, 20 / ticks))
        ticks = max(ticks, ceil(v / (1 - r)), ceil(sqrt(1.5 * a / (r * (1 - r)))))
        ramp = ticks * r
        for i in range(1, ticks):
            yield name, last + progress(i, ticks, ramp) * delta
        for _ in range(hold + 1):
            yield name, target.copy()
        last = target
