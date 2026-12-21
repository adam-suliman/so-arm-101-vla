"""Уточнение последних 10 мм наклонного захвата по неподвижной позе pregrasp."""

import numpy as np
from real_ik_pilot import (
    PROFILE,
    action_for_sim,
    state_for_policy,
    edges,
    pose_check,
    build,
    insist,
    miss_phases,
)


def _geom(u):
    return action_for_sim(u, PROFILE)


def _act(q):
    return state_for_policy(q, PROFILE)


def _gap(model, low, bias, closed_pct):
    # Смещение пяти суставов измерено под нагрузкой в pregrasp. Процент раскрытия
    # при смыкании заранее неизвестен, проверяем также промежуточные положения.
    q = _act(low) + bias
    apertures = np.r_[np.linspace(closed_pct, q[5], 17), 12.0]
    return min(float(edges(model, _geom(np.r_[q[:5], w]))[:, 2].min()) for w in apertures)


def adjust_descent(model, phases, previous, states, cal, obs):
    """Вернуть отчёт и опционально новые участки до конца переноса и пустого отхода."""
    names = [p[0] for p in phases]
    insist(
        names
        == [
            "align",
            "pregrasp",
            "descend",
            "close",
            "lift",
            "transfer",
            "lower",
            "release",
            "retreat",
        ],
        "Неизвестная последовательность наклонного подхода",
    )
    pre, low, closed = [p[1] for p in phases[1:4]]
    previous = np.asarray(previous, dtype=float)
    states = np.asarray(states, dtype=float)
    insist(
        states.shape == (5, 6)
        and np.isfinite(states).all()
        and np.ptp(states, axis=0).max() < 0.35,
        "Поза перед снижением не стабилизировалась",
    )
    insist(
        np.max(abs(_act(pre) - previous)) < 0.001
        and abs(low[5] - pre[5]) < 1.0e-6
        and np.max(abs(closed[:5] - low[:5])) < 1.0e-6,
        "Не совпала команда перед снижением",
    )
    for x in states:
        pose_check(model, _geom(x), 0.010, measured=True)
    err = states - previous
    insist(
        abs(err[:, :5]).max() < 4.5 and abs(err[:, 5]).max() < 2.0,
        "Проверьте отставание и свободный захват перед снижением",
    )
    bias = np.median(err, axis=0)
    closed_pct = _act(closed)[5]
    before = _gap(model, low, bias, closed_pct)
    report = dict(
        schema=1,
        pre_action=previous.tolist(),
        samples=states.tolist(),
        bias_deg_pct=bias.tolist(),
        predicted_min_mm=before * 1000,
        corrected_min_mm=before * 1000,
        shortened_mm=0.0,
    )
    if before >= 0.0085:
        return report, None, None

    a = obs["angle"]
    axis = np.array([np.cos(a), np.sin(a)])
    # Только сократить проверенный отрезок pregrasp -> descend, никогда не углублять.
    for mm in np.arange(0.5, 4.01, 0.5):
        candidate = low + (pre - low) * (mm / 10.0)
        clearance = _gap(model, candidate, bias, closed_pct)
        if clearance < 0.0085:
            continue
        opening = _act(candidate)
        for u in (opening, opening + bias):
            p = edges(model, _geom(u))[[0, 3]]
            lo, hi = (p[:, :2] - obs["xy"]) @ axis
            insist(
                min(-lo, hi) * 1000 - obs["size_mm"][0] / 2 >= 3.0,
                "Малый запас по ширине при поправке",
            )
            contact = edges(model, _geom(np.r_[u[:5], 12.0]))[[0, 3]]
            insist(
                p[:, 2].max() < 0.040 and contact[:, 2].max() <= 0.020,
                "При поправке палец выше фигурки",
            )
        change = edges(model, candidate) - edges(model, low)
        insist(
            np.max(abs(change[:, :2])) < 0.003 and change[:, 2].min() > 0,
            "При поправке палец сместился в сторону или вниз",
        )
        adjusted = list(phases)
        adjusted[2] = ("descend", candidate, *phases[2][2:])
        squeeze = np.r_[candidate[:5], closed[5]]
        adjusted[3] = ("close", squeeze, *phases[3][2:])
        path = build(model, previous, adjusted[2:], cal)
        retreat = build(model, _act(squeeze), miss_phases(adjusted), cal)
        for name, act, _ in path:
            if name not in ("descend", "close"):
                break
            # Проверить также смещённую позу вдоль спуска и смыкания.
            projected = act + bias
            pose_check(model, _geom(projected), 0.010, measured=True)
            insist(
                edges(model, _geom(projected))[:, 2].min() > 0.008,
                "Не хватает прогнозируемого зазора после поправки",
            )
        report.update(
            corrected_min_mm=clearance * 1000,
            shortened_mm=float(mm),
            endpoints=[(n, _act(q).tolist()) for n, q, _, _ in adjusted],
            remaining=len(path),
            empty_return=len(retreat),
        )
        return report, path, retreat
    raise RuntimeError(
        f"Недостаточно зазора ещё до снижения ({1000 * before:.2f} мм). Поправки 4 мм недостаточно"
    )


def guard_step(model, actual, previous, command):
    # Дополнительный запас при наклонном спуске. Общий порог 6 мм остаётся в pose_check.
    for sample in (actual, actual + (command - previous)):
        z = edges(model, _geom(sample))[:, 2].min()
        insist(z > 0.0075, f"Малый зазор при наклонном захвате ({z * 1000:.2f} мм)")
