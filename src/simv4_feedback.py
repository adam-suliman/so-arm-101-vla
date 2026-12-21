"""Обратная связь по фактическому углу захвата. Все величины в радианах, только симуляция."""

import numpy as np
from src.simv4_action import interpolate, motion, PHASES
from src.simv4_wrist import stations


def occupied(measured, command):
    """Пять измерений после выдержки. У открытой или пустой кисти нет зазора удержания."""
    data = np.asarray(measured)
    ref = np.asarray(command)
    assert data.shape == ref.shape and data.ndim == 2 and data.shape[1] == 6 and len(data) >= 5
    # Отклонение от команды закрытия, вызванное предметом между пальцами.
    deg = np.rad2deg(np.median(data[-5:, 5] - ref[-5:, 5]))
    return bool(7.0 < deg < 34.0), round(float(deg), 3)


def clear_path(previous, open_angle):
    """Снять кисть с объекта в верхней позе и вернуться на первую станцию поиска."""
    q = np.asarray(previous).copy()
    target = stations()[0].copy()
    target[5] = open_angle
    release = q.copy()
    release[5] = open_angle
    return interpolate(q, [release, target], [0.75, 1.6], [0.22, 0.44])


def home(previous):
    """Возврат после открытия и отхода. До самого конца кисть остаётся раскрытой."""
    q = stations()[0].copy()
    q[5] = previous[5]
    return interpolate(previous, [q], [1.75], [1.12])[0]


def test_slip(command):
    """Только инъекция возмущения в привод. Фигурка не получает внешних команд."""
    seq = command.copy()
    n = len(seq)
    assert n >= 45
    phase = np.arange(n, dtype=float) / (n - 1)
    window = np.clip(np.minimum((phase - 0.02) / 0.28, (0.88 - phase) / 0.28), 0.0, 1.0)
    seq[:, 5] += np.float32(0.76) * (window**2 * (3 - 2 * window))
    return seq


def path_for_retry(previous):
    # После требования «открыть» камера возвращается на обычную станцию с прежним углом челюсти.
    move, e = clear_path(previous, 1.15)
    rest, _ = interpolate(move[-1], [stations()[0]], [0.67], [0.15])
    return np.vstack([move, rest]), [int(e[0]), int(e[1]), int(len(move) + len(rest))]


def control(sense, drive, query, attempts=2, *, return_on_miss=False):
    """Диспетчер видит только сканы RGB+q, ответы модели и измерения приводов.

    drive получает команды и ровно один идентификатор фазы, возвращает измеренные суставы.
    Признак вмешательства стресс-теста сюда не передаётся.
    """
    assert 1 <= attempts <= 2
    decisions = []

    def abort_scan():
        # Знакомая траектория обзора в обратном порядке. Захват не запускается.
        if return_on_miss:
            from src.simv4_action import scan_motion

            reverse = scan_motion(stations()[::-1])[0]
            drive(reverse, "scan_ready")

    for trial in range(attempts):
        views = sense()
        pred = query(views)
        rec = dict(prediction=pred, trial=trial)
        decisions.append(rec)
        if "error" in pred:
            rec.update(reason="no_search", detail=pred["error"])
            abort_scan()
            break
        try:
            commands, ends = motion(stations()[-1], np.asarray(pred["actions"]))
        except ValueError as ex:
            rec.update(reason="unreachable", detail=str(ex))
            abort_scan()
            break
        ok = False
        previous = 0
        for phase, end in zip(PHASES, ends, strict=True):
            target = commands[previous:end]
            actual = drive(target, phase)
            previous = int(end)
            if phase in ("lift", "transfer"):
                ok, aperture = occupied(actual, target)
                rec[phase] = dict(held=ok, residual_deg=aperture)
                if not ok:
                    rec["reason"] = "failed_lift" if phase == "lift" else "lost_in_transfer"
                    break
        if ok:
            rec["reason"] = "placed_command"
            drive(home(commands[-1]), "home")
            return decisions
        back, stops = path_for_retry(commands[previous - 1])
        for name, start, end in zip(
            ("reopen", "to_scan", "scan_ready"), [0, *stops[:-1]], stops, strict=True
        ):
            drive(back[start:end], name)
    return decisions
