"""Потоковый обзор и контроль удержания до самого открытия. Только симуляция."""

from __future__ import annotations
import numpy as np
from src.simv4_action import PHASES, scan_motion, motion, interpolate
from src.simv4_wrist import stations
from src.simv4_feedback import occupied, path_for_retry, home


def can_finish(observation):
    """Достаточно ли фрагмента обзора для ответа о положении обеих целей."""
    if "error" in observation:
        return False
    estimate = observation["estimate"]
    return (
        estimate["inliers"] >= 2
        and estimate["white_mm2"] >= 5600.0
        and estimate["yolo_conf"] >= 0.25
        and estimate["side_score"] >= 0.85
    )


def revisit(estimate, old_goal):
    # При поздней потере проверяем расположение центров независимо от опорной стороны.
    # От увеличения допуска рядом с краем отказываемся, до 25 мм в обеих осях.
    center = np.asarray(estimate["xy"])
    target = np.asarray(old_goal)
    seen = np.asarray(estimate["goal"])
    return bool(np.max(np.abs(center - target)) <= 0.025 and np.max(np.abs(seen - target)) <= 0.010)


def execute(drive, observe, query, *, scale=1.0, early=True, attempts=2):
    """Доступны команды, измеренные углы, запястные снимки и ответы изолированной модели."""
    if not 1 <= attempts <= 2 or not 0.55 <= scale <= 1.3:
        raise ValueError("Неверные параметры исполнения")
    poses = stations()
    scan, stops = scan_motion(poses)
    history = []
    review = None

    def return_from_scan(i):
        cmd, _ = scan_motion(poses[:i][::-1])
        drive(cmd, "back_from_scan")
        # Последняя секунда оценивается только с измеренно открытой кистью.
        # На конце обзора челюсти приоткрыты на 30°, как во входах обучения.
        target = cmd[-1].copy()
        target[5] = 1.15
        opening, _ = interpolate(cmd[-1], [target], [0.65], [1.2])
        drive(opening, "home")

    for trial in range(attempts):
        record = dict(trial=trial, observations=[])
        history.append(record)
        # После потери проходим весь обзор повторно для независимой локализации.
        checkpoints = (3, 6, 9) if trial == 0 and early else (9,)
        before = 0
        frames = []
        for count in checkpoints:
            begin = 0 if before == 0 else stops[before - 1]
            frames.extend(observe(scan[begin : stops[count - 1]], stops[before:count] - begin))
            assert len(frames) == count
            pred = query(frames)
            record["observations"].append(dict(count=count, response=pred))
            before = count
            if count == 9 or can_finish(pred):
                break
        record.update(stations=count, prediction=pred)
        if "error" in pred:
            record.update(reason="no_search", detail=pred["error"])
            return_from_scan(count)
            break
        if review is not None and revisit(pred["estimate"], review):
            record.update(reason="reobserved_on_target", previous_goal=review)
            return_from_scan(count)
            break
        try:
            commands, ends = motion(
                scan[stops[count - 1] - 1], np.asarray(pred["actions"]), scale=scale
            )
        except ValueError as ex:
            record.update(reason="unreachable", detail=str(ex))
            return_from_scan(count)
            break
        begin = 0
        retry = False
        for phase, end in zip(PHASES, ends, strict=True):
            target = commands[begin:end]
            actual = drive(target, phase)
            begin = int(end)
            if phase not in ("lift", "transfer", "lower"):
                continue
            # Сильное изменение раскрытия в последние 400 мс может выглядеть
            # как удержание в середине перехода. Дожидаемся установления кисти.
            tail = np.degrees(actual[-12:, 5] - target[-12:, 5])
            check_again = bool(np.ptp(tail) > 6.0 or np.max(tail) > 34.0)
            if check_again:
                target = np.repeat(target[-1:], 10, axis=0)
                actual = drive(target, "confirm_" + phase)
            held, aperture = occupied(actual, target)
            record[phase] = dict(held=held, residual_deg=aperture)
            if check_again:
                record[phase]["confirmed"] = True
            if held:
                continue
            retry = True
            if phase == "lower":
                # Под объектом уже поверхность. Открываем и отходим по намеченному пути.
                # Сомкнутый захват по столу в сторону обзорной позиции не проводим.
                record["reason"] = "lost_before_release"
                review = pred["estimate"]["goal"]
                continue
            record["reason"] = "failed_lift" if phase == "lift" else "lost_in_transfer"
            back, last = path_for_retry(commands[begin - 1])
            for part, first, stop in zip(
                ("reopen", "to_scan", "scan_ready"), [0, *last[:-1]], last, strict=True
            ):
                drive(back[first:stop], part)
            break
        else:
            drive(home(commands[-1]), "home")
            if not retry:
                record["reason"] = "placed_command"
                break
    return history
