"""Повтор с чистого обзора. На входе решения только измеренные суставы и собственные уставки."""

from __future__ import annotations
import numpy as np
from simv4_sought_core import CYCLE, HZ, scan, approach, ATTEMPTS
from src.simv4_cases import CELL

RULE = dict(
    close_cmd_rad=0.10,
    minimum_jaw_rad=0.14,
    minimum_gap_rad=0.08,
    grip_ticks=6,
    open_rad=0.80,
    open_ticks=HZ,
    near_goal_m=0.035,
    max_extra_view_error_px=95.0,
    attempts=1,
)
NOISE = 96000000
PILOT = (6, 10, 17)


def judge(measured, commands):
    """Сопротивление закрытию по энкодеру служит косвенным признаком. Силовых измерений нет."""
    q, u = np.asarray(measured), np.asarray(commands)
    if (
        q.ndim != 2
        or q.shape[1:] != (6,)
        or q.shape != u.shape
        or not np.isfinite(q).all()
        or not np.isfinite(u).all()
    ):
        raise ValueError("Ожидаются шесть измеренных положений и шесть собственных уставок")
    if len(q) == 0:
        return dict(retry=True, reason="no_transfer", steps=0)
    if len(q) != CYCLE:
        raise ValueError("Оборванный опыт не равен результату политики")
    actual, goal = q[:, 5], u[:, 5]
    hold = (
        (goal < RULE["close_cmd_rad"])
        & (actual > RULE["minimum_jaw_rad"])
        & (actual - goal > RULE["minimum_gap_rad"])
    )
    t = np.arange(len(hold))
    streak = t - np.maximum.accumulate(np.where(hold, -1, t))
    engaged = np.flatnonzero(streak >= RULE["grip_ticks"])
    open_last = (goal > RULE["open_rad"]) & (actual > RULE["open_rad"])
    opened = bool(open_last[-RULE["open_ticks"] :].all())
    if not len(engaged):
        reason = "no_sustained_grip"
    elif not opened:
        reason = "no_stable_release"
    else:
        reason = "release_observed"
    return dict(
        retry=reason != "release_observed",
        reason=reason,
        steps=len(q),
        consecutive_grip_ticks=int(streak.max()),
        last_second_open=opened,
        first_grip_end_tick=int(engaged[0] + 1) if len(engaged) else None,
        min_end_aperture_rad=float(actual[-RULE["open_ticks"] :].min()),
    )


def proposals(raw, previous):
    """Повторная локализация имеет приоритет. Из первой попытки известен лишь номер собственной позы."""
    result = dict(raw)
    options = list(raw["ranked"])
    reason = "fresh"
    if raw["ok"]:
        xy = np.asarray(raw["proposal"]["xy"], float)
        if xy.shape != (2,) or not np.isfinite(xy).all():
            raise ValueError("Ошибка визуальной оценки")
        # Если после раскрытия центр уже над фиксированной целью, не забирать его оттуда.
        if np.linalg.norm(xy - CELL["goal_center_xy_m"]) < RULE["near_goal_m"]:
            return dict(raw, ok=False, ranked=[], reason="near_goal"), "near_goal"
        if (
            len(options) > 1
            and options[0]["index"] == previous
            and options[1]["score_px"] <= RULE["max_extra_view_error_px"]
        ):
            options[0], options[1] = options[1], options[0]
            reason = "neighbor_first"
    result["ranked"] = options
    return result, reason


def search_again(step, sensor, client, previous):
    """Только новые физические кадры. Камерные позы выбираются после повторного сканирования."""
    ticks, frames = [], []

    def packet(stamps):
        recent = [sensor(i) for i in stamps]
        ticks.extend(stamps)
        frames.extend(recent)
        return client.predict(recent)

    commands, marks = scan()
    step(commands)
    fresh = packet(marks)
    decision, why = proposals(fresh, previous)
    time = len(commands)
    checks = []
    selected = None
    for view in decision["ranked"][:ATTEMPTS]:
        index = view["index"]
        commands, marks = approach(commands[-1], index)
        step(commands)
        reply = packet(time + marks)
        checks.append(dict(index=index, result=reply))
        time += len(commands)
        if reply["ok"]:
            selected = index
            break
    state = "confirmed" if selected is not None else ("rejected" if checks else decision["reason"])
    return (
        dict(
            previous=previous,
            original=fresh,
            decision=decision,
            ordering=why,
            selected=selected,
            reason=state,
            steps=time,
            checks=checks,
        ),
        dict(
            ticks=np.asarray(ticks),
            q=np.stack([q for q, _ in frames]),
            rgb=np.stack([img for _, img in frames]),
        ),
    )
