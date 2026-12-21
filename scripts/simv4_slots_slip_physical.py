"""Повтор замеров PhysX по сцене и фактическим суставным командам без Stream, VLA и рендера."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from simv4_budget import ROOT

sys.path.insert(0, str(ROOT))
if "--kit" not in sys.argv:
    sys.path.append(str(ROOT / ".cache/simv4-extra"))

from simv4_slots_slip_core import need, recorded, step_digest, verify_commands
from src.simv4_cases import reset_pose
from src.simv4_manifest import digest
from src.simv4_wrist import stations


def replay(sim, case, commands, ends=None):
    """Воспроизвести эпизод simv4_horizon_run в переданном Sim. Возвращает initial, track.

    Пределы ends исключительные, в единицах команд с частотой 30 Гц.
    Для всей серии оставлять тот же Sim между эпизодами и соблюдать исходный порядок.
    Эта функция не меняет файлы и не инициирует Kit самостоятельно.
    """
    cmd = np.asarray(commands)
    need(
        cmd.ndim == 2 and cmd.shape[1] == 6 and len(cmd) > 0 and np.isfinite(cmd).all(),
        "Нужны конечные команды [N, 6]",
    )
    boundaries = np.asarray([len(cmd)] if ends is None else ends)
    need(
        boundaries.ndim == 1
        and boundaries.size
        and np.issubdtype(boundaries.dtype, np.integer)
        and boundaries[-1] == len(cmd)
        and np.all(np.diff(np.r_[0, boundaries.astype(np.int64)]) > 0),
        "Неверные границы вызовов step",
    )
    initial = np.asarray(sim.reset(reset_pose(case), stations()[0], case["goal"])).copy()
    parts = []
    start = 0
    for boundary in boundaries:
        stop = int(boundary)
        block = np.asarray(sim.step(cmd[start:stop])).copy()
        need(block.shape == (stop - start, 21) and np.isfinite(block).all(), "Неполный ответ PhysX")
        parts.append(block)
        start = stop
    need(initial.shape == (21,) and np.isfinite(initial).all(), "Некорректный reset")
    return initial, np.vstack(parts)


def exact_measurement(actual, expected, label):
    x, y = np.asarray(actual), np.asarray(expected)
    need(x.dtype.str == y.dtype.str and x.shape == y.shape, f"{label} — разные типы или формы")
    if x.tobytes() == y.tobytes():
        return
    diff = np.flatnonzero(
        np.frombuffer(x.tobytes(), np.uint8) != np.frombuffer(y.tobytes(), np.uint8)
    )
    i = np.unravel_index(int(diff[0]) // x.itemsize, x.shape)
    raise ValueError(
        f"{label} — первое побитовое расхождение {i}, "
        f"получено {x[i]!r}, записано {y[i]!r}, максимум {np.abs(x - y).max()!r}"
    )


def verify_replay(sim, case, commands, ends, expected_initial, expected_track):
    """В качестве эталона подходят именно массивы initial и track из npz с исходным dtype."""
    initial, track = replay(sim, case, commands, ends)
    exact_measurement(initial, expected_initial, case["id"] + " reset")
    exact_measurement(track, expected_track, case["id"] + " track")
    return initial, track


def physical_review(sim, folder):
    """Только для серий с раскрытием. Общие replay и verify_replay пригодны и для обычных серий."""
    spec = json.loads((folder / "run.json").read_bytes())
    extra = json.loads((folder / "slip.json").read_bytes())
    audit = json.loads((folder / "slip-audit.json").read_bytes())
    need(
        audit["slip_sha"] == digest(folder / "slip.json")
        and audit["slots_checked_sha"] == digest(folder / "slots-checked.json")
        and audit["rows_sha"] == digest(folder / "slip-episodes.jsonl"),
        "Проверка до повтора",
    )
    checks = []
    total = 0
    with (
        (folder / "episodes.jsonl").open(encoding="utf8") as original,
        (folder / "slip-episodes.jsonl").open(encoding="utf8") as supplement,
    ):
        for i, (case, line, other) in enumerate(
            zip(spec["cases"], original, supplement, strict=True)
        ):
            row, detail = json.loads(line), json.loads(other)
            uid = case["id"]
            need(
                row["id"] == detail["id"] == uid
                and extra["actuators"][i] == digest(folder / "actuator" / f"{i:04d}.npz"),
                uid,
            )
            initial, track, issued, applied, ends = recorded(folder, i, row)
            verification = verify_commands(row["events"], issued, applied, ends)
            need(verification == detail["actuator"], uid + " журнал изменён")
            actual, replayed = verify_replay(sim, case, applied, ends, initial, track)
            total += len(track)
            checks.append(
                dict(
                    id=uid,
                    frames=len(track),
                    initial_sha=step_digest(actual),
                    track_sha=step_digest(replayed),
                    applied_sha=verification["applied_sha"],
                )
            )
            if i == 0 or (i + 1) % 16 == 0 or i + 1 == len(spec["cases"]):
                print("SLIP_REPLAY", i + 1, len(spec["cases"]), total, flush=True)
    need(len(checks) == audit["n"] == len(extra["actuators"]), "Число физических повторов")
    result = dict(
        schema="slots-slip-physical-v1",
        n=len(checks),
        frames=total,
        signals=21,
        scalar_checks=21 * (total + len(checks)),
        bitwise=True,
        script_sha=digest(Path(__file__)),
        run_sha=digest(folder / "run.json"),
        slip_sha=digest(folder / "slip.json"),
        audit_sha=digest(folder / "slip-audit.json"),
        episodes=checks,
    )
    out = folder / "slip-physical.json"
    if out.exists():
        need(json.loads(out.read_bytes()) == result, "Повтор изменился")
    else:
        with out.open("x", encoding="utf8") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
    print("SLIP_PHYSICAL_OK", result["n"], result["frames"], flush=True)
