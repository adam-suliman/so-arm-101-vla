"""Дополнительная проверка контактов по журналу. В контроллер эти данные не передаются."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

from simv4_budget import ROOT, OUT

sys.path.insert(0, str(ROOT))
sys.path.append(str(ROOT / ".cache/simv4-extra"))

from simv4_slots_slip_core import FIRST, LAST, need, recorded, verify_commands
from simv4_contact_loss import consecutive
from simv4_carry import analyze, event, gap_length
from simv4_audit import interval
from src.simv4_cases import vertices, TABLE, HZ
from src.simv4_horizon import ENDS, STEPS
from src.simv4_score import score
from src.simv4_manifest import digest


def read(path):
    return json.loads(path.read_bytes())


def write_once(path, data):
    if path.exists():
        need(path.read_bytes() == data, f"Изменились результаты {path}")
        return
    with path.open("xb") as f:
        f.write(data)


def contact_loss(track, actuator):
    """Критерий simv4_contact_loss с новым импульсом и контролем удержания до него.

    Номера строк в возвращаемой записи отсчитываются от нуля по всему эпизоду.
    Для потери важен первый такт отсутствия сил, а не момент полного раскрытия.
    """
    changed = actuator["changed"]
    status = dict(
        injected=bool(changed),
        command_tick=None,
        held_before=False,
        lifted_before=False,
        first_lift_tick=None,
        last_touch_before=None,
        contact_gap_ticks=None,
        contact_tick=None,
        separated=False,
        above20=False,
        at_contact_loss_mm=None,
        approached_surface_mm=None,
        descent_mm=None,
        surface_tick=None,
        fall_time_s=None,
        fallen=False,
    )
    if not changed:
        return status
    start = int(actuator["first"])
    opened = int(changed[0])
    stop = start + LAST
    need(start + FIRST - 1 <= opened <= changed[-1] < stop <= len(track), "Время открытия")
    status["command_tick"] = opened
    z = (vertices(track[:, 6:13])[:, :, 2].min(axis=1) - TABLE) * 1000.0
    force = track[:, 19:21]
    pair = (force.min(axis=1) > 0.005) & (track[:, 5] < 0.65)
    free = (force < 0.005).all(axis=1)
    raised = pair & (z > 20.0)
    lifts = consecutive(raised[start:opened], 6)
    if not len(lifts):
        return status
    lift = start + int(lifts[0])
    recent = lift + int(np.flatnonzero(pair[lift:opened])[-1])
    gap = gap_length(free[lift:opened])
    supported = bool(recent >= opened - 5 and gap < 3)
    status.update(
        first_lift_tick=lift,
        lifted_before=True,
        held_before=supported,
        last_touch_before=recent,
        contact_gap_ticks=gap,
    )
    if not supported:
        return status
    candidates = consecutive(free, 3)
    candidates = candidates[(candidates >= opened) & (candidates < stop)]
    if not len(candidates):
        return status
    loss = int(candidates[0])
    # Если серия свободных измерений началась раньше команды, её нельзя приписывать импульсу.
    if free[loss - 1]:
        return status
    last = min(len(z), loss + 16)
    section = z[loss:last]
    close = np.flatnonzero(section <= 12.0)
    lowest = float(section.min())
    height = float(z[loss])
    fell = bool(height > 20.0 and len(close) and lowest <= height - 8.0)
    return dict(
        status,
        contact_tick=loss,
        separated=True,
        above20=bool(height > 20.0),
        at_contact_loss_mm=height,
        approached_surface_mm=lowest,
        descent_mm=height - lowest,
        surface_tick=loss + int(close[0]) if len(close) else None,
        fall_time_s=float(close[0] / HZ) if len(close) else None,
        fallen=fell,
    )


def classify(row, loss, rescan, found, lifted, carried):
    if not loss["injected"]:
        return "not_injected"
    if not loss["held_before"]:
        return "unsupported_at_open"
    if not loss["separated"]:
        return "no_separation"
    if not loss["above20"]:
        return "low_release"
    if not loss["fallen"]:
        return "no_fall"
    if not rescan:
        return "no_rescan"
    if not found:
        return "second_no_search"
    if not lifted:
        return "second_no_lift"
    if not carried:
        return "second_not_carried"
    if not row["success"]:
        return "second_" + row["outcome"]
    if not row["returned"]:
        return "no_return"
    return "full" if row["strict"] else "partial"


def assess(index, case, row, track, actuator):
    goal = np.asarray(case["goal"])
    scans = [e for e in row["events"] if e["name"] == "scan"]
    retries = [e for e in row["events"] if e["name"] == "retry"]
    first = actuator["first"]
    need(
        1 <= len(scans) <= 2 and len(scans) == row["scans"] == len(row["decisions"]),
        "Число обзоров",
    )
    need(first == scans[0]["end"] and scans[-1]["end"] == row["eval_from"], "Привязка обзоров")
    need(len(retries) == len(scans) - 1, "Число повторных подходов")
    loss = contact_loss(track, actuator)
    second = len(scans) == 2
    if second:
        need(
            row["decisions"][0]["outcome"] == "retry"
            and retries[0]["begin"] == first + actuator["steps"]
            and retries[0]["end"] == scans[1]["begin"],
            "Повтор без отхода",
        )
    if loss["injected"]:
        need(actuator["steps"] >= int(ENDS[4]), "Недостаточно тактов после воздействия")
        monitors = row["decisions"][0]["monitor"]
        need(
            [m["at"] for m in monitors] == [int(ENDS[3]), int(ENDS[4])]
            and monitors[0]["held"]
            and bool(monitors[1]["held"]) == (not second),
            "Другая логика удержания",
        )
    rescan = bool(loss["fallen"] and second and loss["surface_tick"] < scans[1]["begin"])
    found = bool(rescan and "estimate" in row["decisions"][-1]["scan"])
    at, opening = event(row, len(track))
    final = None
    if at is None:
        need(row["outcome"] == "no_search" and not row["completed"], "Успех без последних команд")
    else:
        need(
            at == row["eval_from"] and opening == (int(ENDS[5]), int(ENDS[6])), "Интервал раскрытия"
        )
        need(len(row["decisions"][-1]["blocks"]) * 10 == STEPS, "Последняя попытка неполная")
        scored = score(track[at:], goal)
        for key in ("contact", "lift", "release", "settled", "success", "full", "outcome"):
            need(scored[key] == row[key], key)
        final = analyze(track[at:], goal, opening)
        need(bool(final["lift_tick"] is not None) == bool(row["lift"]), "Проверка подъёма")
    elevated = bool(found and final and final["lift_tick"] is not None)
    carried = bool(elevated and final["carried"])
    repeated = bool(elevated and row["completed"])
    recovered = bool(carried and row["completed"])
    strict = bool(carried and row["strict"])
    status = classify(row, loss, rescan, found, elevated, carried)
    need(recovered == (status in {"partial", "full"}) and strict == (status == "full"), status)
    return dict(
        index=index,
        id=row["id"],
        original_status=row["outcome"],
        success=row["success"],
        full=row["full"],
        completed=row["completed"],
        full_cycle=row["strict"],
        returned=row["returned"],
        scans=len(scans),
        actuator=actuator,
        loss=loss,
        rescanned_after_loss=rescan,
        rescan_tick=scans[1]["begin"] if second else None,
        observed_again=found,
        raised_again=elevated,
        carried_again=carried,
        final_carry=final,
        final_start=at,
        completed_after_second_lift=repeated,
        recovered=recovered,
        recovered_full=strict,
        status=status,
        track_sha=row["track_sha"],
    )


def rate(k, n):
    return dict(k=k, n=n, pct=round(100 * k / n, 4) if n else None, ci95=interval(k, n))


def summarize(rows):
    n = len(rows)
    need(
        n and [r["index"] for r in rows] == list(range(n)) and len({r["id"] for r in rows}) == n,
        "Неполный журнал или дубли",
    )

    def total(k):
        return sum(int(r[k]) for r in rows)

    original = {k: total(k) for k in ("success", "full", "returned", "completed", "full_cycle")}
    original["retry"] = sum(r["scans"] == 2 for r in rows)
    counts = {
        k: sum(int(r["loss"][k]) for r in rows)
        for k in ("injected", "lifted_before", "held_before", "separated", "above20", "fallen")
    }
    counts.update(
        {
            k: total(k)
            for k in (
                "rescanned_after_loss",
                "observed_again",
                "raised_again",
                "carried_again",
                "recovered",
                "recovered_full",
            )
        }
    )
    sequence = [n, *counts.values()]
    need(all(b <= a for a, b in zip(sequence, sequence[1:])), "Нарушена последовательность событий")
    counts["completed_after_second_lift"] = total("completed_after_second_lift")
    need(
        counts["recovered"] <= counts["completed_after_second_lift"] <= original["completed"],
        "Проверка числа укладок",
    )
    return dict(
        n=n,
        original=original,
        evidence=counts,
        standard_rate=rate(original["completed"], n),
        complete_rate=rate(counts["recovered"], n),
        complete_full_rate=rate(counts["recovered_full"], n),
        conditioned_on_fall=rate(counts["recovered"], counts["fallen"]),
        conditioned_full=rate(counts["recovered_full"], counts["fallen"]),
        statuses=dict(Counter(r["status"] for r in rows)),
        recovered_indices=[r["index"] for r in rows if r["recovered"]],
        failed_indices=[r["index"] for r in rows if not r["recovered"]],
    )


def review(name):
    # Вызывается только после проверки нашего манифеста. Этот вызов также пишет checked.json,
    # которое читает исходный сценарий подготовки двухракурсного видео.
    import simv4_slots_audit as standard

    folder = OUT / name
    meta = read(folder / "slip.json")
    standard.audit(name)
    checked = read(folder / "slots-checked.json")
    spec = read(folder / "run.json")
    details = []
    with (folder / "episodes.jsonl").open(encoding="utf8") as f:
        for index, (case, line) in enumerate(zip(spec["cases"], f, strict=True)):
            row = json.loads(line)
            need(case["id"] == row["id"], "Порядок эпизодов")
            _, track, issued, applied, ends = recorded(folder, index, row)
            proof = verify_commands(row["events"], issued, applied, ends)
            details.append(assess(index, case, row, track, proof))
    totals = summarize(details)
    need(
        totals["n"] == checked["n"] == spec["args"]["count"] == len(meta["actuators"]),
        "Серия неполная",
    )
    need(all(checked[k] == v for k, v in totals["original"].items()), "Штатная метрика")
    path = folder / "slip-episodes.jsonl"
    lines = "".join(json.dumps(r, allow_nan=False) + "\n" for r in details)
    write_once(path, lines.encode("utf8"))
    info = dict(
        schema="slots-slip-audit-v1",
        run=name,
        slip_sha=digest(folder / "slip.json"),
        slots_checked_sha=digest(folder / "slots-checked.json"),
        rows_sha=digest(path),
        source=digest(Path(__file__)),
        **totals,
    )
    write_once(
        folder / "slip-audit.json",
        (json.dumps(info, indent=2, allow_nan=False) + "\n").encode("utf8"),
    )
    print(
        "SLIP_AUDIT", name, totals["original"], totals["evidence"], totals["statuses"], flush=True
    )
    print("SLIP_MOVIE_INDICES", totals["recovered_indices"][:3], flush=True)
    return info
