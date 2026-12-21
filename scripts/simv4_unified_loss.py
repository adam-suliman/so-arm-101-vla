"""Независимая проверка виртуального привода, потери и повторного переноса. Только журналы."""

from __future__ import annotations

import numpy as np

from simv4_unified_core import live, h, MONITOR
from simv4_contact_loss import consecutive
from simv4_carry import gap_length
from src.simv4_cases import vertices, TABLE, HZ

# Повторяем математику импульса независимо от кода инъекции. Номера уставок начинаются с 1.
INTERVALS = dict(none=None, transfer=(221, 255), late=(301, 335))


def same_bits(a, b):
    assert a.dtype == b.dtype and a.shape == b.shape
    assert a.tobytes(order="C") == b.tobytes(order="C")


def verify_drive(row, issued, applied, phase):
    assert issued.shape == applied.shape == (row["total_steps"], 6)
    assert issued.dtype == applied.dtype == np.float32
    assert np.isfinite(issued).all() and np.isfinite(applied).all()
    same_bits(issued[:, :5], applied[:, :5])
    plan = INTERVALS[phase]
    first = None
    prediction_ticks = 0
    expected = issued[:, 5].copy()
    for ev in row["events"]:
        if ev["name"] == "retry":
            break
        if ev["name"] == "predict":
            if first is None:
                first = ev["begin"]
            assert ev["begin"] == first + prediction_ticks and ev["end"] - ev["begin"] == 10
            prediction_ticks += 10
    if plan is not None and first is not None:
        start, stop = plan
        for t in range(start, min(stop, prediction_ticks) + 1):
            index = first + t - 1
            v = min(t - start + 1, stop - t + 1, 12) / 12.0
            fraction = v * v * (3.0 - 2.0 * v)
            q = float(issued[index, 5])
            expected[index] = q + max(0.0, 1.15 - q) * fraction
    same_bits(expected, applied[:, 5])
    changed = np.flatnonzero(issued[:, 5].view("u4") != expected.view("u4")).tolist()
    recorded = dict(
        phase=phase,
        first=first,
        scheduled=list(plan) if plan else None,
        changed=changed,
        total=len(changed),
        issued_sha256=live.sha(issued),
        applied_sha256=live.sha(applied),
    )
    assert row["challenge"] == recorded
    return recorded


def verify_monitor(row, trace, issued):
    """Проверяем каждый сигнал, момент прекращения прогноза и физический отход."""
    attempts, n = row["decisions"], 0
    step = 0
    start = None
    monitors = [[] for _ in attempts]
    for ev in row["events"]:
        begin, end = ev["begin"], ev["end"]
        if ev["name"] == "retry":
            assert n == 0 and step in MONITOR and not monitors[n][-1]["held"]
            assert attempts[n]["outcome"] == "retry"
            move = attempts[n]["retreat"]
            opening = move["open_ticks"]
            upside = move["reverse_ticks"]
            assert 0 < opening <= end - begin and 0 < move["return_ticks"]
            assert move["return_ticks"] + opening + upside == end - begin
            assert upside == max(step - 300, 0) and start + step == begin
            np.testing.assert_allclose(
                issued[begin : begin + opening, :5],
                np.tile(issued[begin - 1, :5], (opening, 1)),
                atol=1e-6,
                rtol=0.0,
            )
            if upside:
                reverse = issued[begin + opening : begin + opening + upside]
                same_bits(reverse[:, :5], issued[start + 299 : begin - 1, :5][::-1])
                assert np.all(reverse[:, 5] == np.float32(1.15))
            np.testing.assert_allclose(issued[end - 1], h.stations()[0], atol=1e-6, rtol=0.0)
            n += 1
            start = None
            step = 0
        if ev["name"] != "predict":
            continue
        if n == 0 and monitors[n]:
            assert monitors[n][-1]["held"], "Не начат повтор после срабатывания датчика"
        if start is None:
            start = begin
        step += 10
        assert step == end - start and step <= 450
        if 200 <= step <= 340:
            error = trace[end - 5 : end, 5] - issued[end - 5 : end, 5]
            average = float(np.rad2deg(np.sort(error)[2]))
            last = float(np.rad2deg(error[-1]))
            held = 7.0 < average < 34.0 and (step < 340 or 7.0 < last < 34.0)
            monitors[n].append(
                dict(at=step, held=held, gap=round(average, 3), final_gap=round(last, 3))
            )
    assert len(attempts) == n + 1
    for i, d in enumerate(attempts):
        assert d["monitor"] == monitors[i]
        if d["outcome"] != "retry":
            assert "retreat" not in d


def contact_loss(track, challenge):
    """Индексы с нуля после начального сброса. Открытие само по себе не доказывает падение."""
    changed = challenge["changed"]
    observed = dict(
        injected=bool(changed),
        held_before=False,
        lifted_before=False,
        separated=False,
        above20=False,
        fallen=False,
        first_lift=None,
        last_touch=None,
        gap_before=None,
        first_change=None,
        contact_loss=None,
        surface=None,
        height_mm=None,
        descent_mm=None,
        fall_s=None,
    )
    if not changed:
        return observed
    start, first, last = challenge["first"], changed[0], changed[-1]
    bottom = (vertices(track[:, 6:13])[:, :, 2].min(axis=1) - TABLE) * 1000.0
    force = track[:, 19:21]
    pair = (force.min(axis=1) > 0.005) & (track[:, 5] < 0.65)
    free = (force < 0.005).all(axis=1)
    high = pair & (bottom > 20.0)
    lifted = consecutive(high[start:first], 6)
    observed["first_change"] = first
    if not len(lifted):
        return observed
    raised = start + int(lifted[0])
    recent = raised + int(np.flatnonzero(pair[raised:first])[-1])
    gap = gap_length(free[raised:first])
    before = bool(recent >= first - 5 and gap < 3)
    observed.update(
        first_lift=raised, last_touch=recent, gap_before=gap, held_before=before, lifted_before=True
    )
    if not before:
        return observed
    lost = consecutive(free, 3)
    lost = lost[(lost >= first) & (lost <= last)]
    if not len(lost) or free[lost[0] - 1]:
        return observed
    release = int(lost[0])
    section = bottom[release : release + 16]
    low = np.flatnonzero(section <= 12.0)
    height = float(section[0])
    descent = height - float(section.min())
    return dict(
        observed,
        contact_loss=release,
        separated=True,
        above20=height > 20.0,
        height_mm=height,
        descent_mm=descent,
        surface=release + int(low[0]) if len(low) else None,
        fall_s=float(low[0] / HZ) if len(low) else None,
        fallen=bool(height > 20.0 and len(low) and descent >= 8.0),
    )


def early_separation(row, track):
    """Отдельный исход для первой попытки, даже если испытательный импульс отсутствовал."""
    result = dict(early_release=False, early_tick=None, bilateral_first=False)
    start = row["challenge"].get("first")
    if start is None or not len(track):
        return result
    end = min(start + 340, start + len(row["decisions"][0]["blocks"]) * 10)
    segment = track[start:end]
    if len(segment) < 6:
        return result
    high = vertices(segment[:, 6:13])[:, :, 2].min(axis=1) > TABLE + 0.020
    forces = segment[:, 19:21]
    grasp = (forces.min(axis=1) > 0.005) & (segment[:, 5] < 0.65)
    streak = consecutive(grasp & high, 6)
    if not len(streak):
        return result
    result["bilateral_first"] = True
    # Зачёт по первому кадру потери. Для последних двух тактов нужны ещё два замера после них.
    free = (track[start : end + 2, 19:21] < 0.005).all(axis=1)
    absent = consecutive(free, 3)
    absent = absent[(absent >= int(streak[0]) + 6) & (absent < end - start)]
    if len(absent):
        result.update(early_release=True, early_tick=int(absent[0]) + 1)
    return result


def details(row, loss, physical, *, second_overlap=None):
    attempts = row["decisions"]
    retry = len(attempts) == 2
    retry_at = attempts[0]["monitor"][-1]["at"] if retry else None
    triggered = next((e["begin"] for e in row["events"] if e["name"] == "retry"), None)
    rescanned = bool(retry and loss["fallen"] and loss["contact_loss"] < triggered)
    found = rescanned and "error" not in attempts[1]["scan"]
    raised = bool(found and attempts[1]["blocks"] and row.get("lift"))
    carried = bool(raised and physical["carried"])
    until_open = bool(raised and physical["held_at_open"])
    verified = carried and until_open and row["completed"]
    assert not verified or type(second_overlap) is bool
    return dict(
        loss,
        phase=row["challenge"]["phase"],
        retry_at=retry_at,
        retry_tick=triggered,
        changed_ticks=row["challenge"]["total"],
        rescanned=rescanned,
        located_again=found,
        lifted_again=raised,
        carried_again=carried,
        held_again=until_open,
        recovered=bool(verified),
        second_overlap=second_overlap,
        second_start_mm=physical.get("start_distance_mm") if retry else None,
        second_displacement_mm=physical.get("carried_mm") if retry else None,
        recovered_on_square=bool(verified and second_overlap is True),
        recovered_from_outside=bool(verified and second_overlap is False),
        recovered_full=bool(verified and row["strict"]),
    )
