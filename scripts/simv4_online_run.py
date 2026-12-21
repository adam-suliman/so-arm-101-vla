"""Отдельный вариант управления с ранней остановкой обзора и поздним контролем."""

from __future__ import annotations
import sys
import argparse
import re
import json
import os
import time
from pathlib import Path
from simv4_budget import ROOT, OUT, check, kit
from simv4_physx import Sim, boot

if "--kit" not in sys.argv:
    sys.path.append(str(ROOT / ".cache/simv4-extra"))

import numpy as np
from src.simv4_cases import (
    save,
    requested_cases,
    reset_pose,
    SETUP,
    HZ,
    CELL,
    TABLE,
    vertices,
    fingerprint,
    EXP,
)
from src.simv4_score import score, summary
from src.simv4_online import execute
from src.simv4_feedback import test_slip
from src.simv4_wrist import stations
from src.simv4_manifest import digest, files

PULSES = {
    "lift": ("lift", 0.38, 0.95),
    "transfer": ("transfer", 0.02, 0.88),
    "late": ("transfer", 0.62, 0.995),
    "lower": ("lower", 0.02, 0.72),
    "release": ("lower", 0.42, 0.995),
}


def pulse(x, kind):
    if kind == "transfer":
        return test_slip(x)
    a, b = PULSES[kind][1:]
    t = (np.linspace(0.0, 1.0, len(x)) - a) / (b - a)
    u = np.clip(np.minimum(t, 1.0 - t) / 0.22, 0.0, 1.0)
    out = x.copy()
    out[:, 5] += np.float32(0.84) * (u * u * (3.0 - 2.0 * u))
    return out


def challenge(track, events, kind, active):
    if not active:
        return dict(injected=False, physical_loss=False, held_before=False, free_fall=False)
    e = events[active[0]]
    a, b = e["begin"], e["end"]
    z = vertices(track[:, 6:13])[:, :, 2].min(1) - TABLE
    held = (track[:, 19:21].min(1) > 0.005) & (track[:, 5] < 0.65) & (z > 0.020)
    streak = np.arange(len(track)) - np.maximum.accumulate(
        np.where(~held, np.arange(len(track)), -1)
    )
    last = b + int(HZ * 0.5)
    contact_lost = ((track[a:b, 19:21] < 0.005).all(axis=1)) & (track[a:b, 5] > 0.65)
    gone = np.flatnonzero(contact_lost)
    lost = bool(gone.size)
    before = bool(lost and np.max(streak[: a + gone[0] + 1]) >= 6)
    fall = bool(before and np.min(z[a + gone[0] : last]) < 0.012)
    return dict(
        injected=True,
        physical_loss=bool(lost and before and fall),
        held_before=before,
        free_fall=fall,
        intervened_phase=e["phase"],
        separated=lost,
        height_on_separation_mm=float(1000 * z[a + gone[0]]) if lost else None,
    )


def settings(a):
    return dict(scale=a.scale, early=not a.full_scan, attempts=a.attempts)


def episode(sim, render, client, case, d, a, keep):
    initial = reset_pose(case)
    state = sim.reset(initial, stations()[0], case["goal"])

    def stable():
        return np.linalg.norm(state[13:16]) <= 0.025 and np.linalg.norm(state[16:19]) <= 0.5

    settle = 0
    while not stable() and settle < 90:
        state = sim.step(np.tile(stations()[0], (15, 1)))[-1]
        settle += 15
    row = dict(
        id=case["id"],
        initial=state.tolist(),
        extra_settle_steps=settle,
        reset_xy_drift_mm=float(np.linalg.norm(state[6:8] - initial[:2]) * 1000),
    )
    if not stable():
        np.savez(d / (case["id"] + ".npz"), reset=state)
        row.update(outcome="reset_unstable", success=False, full=False)
        return row
    commands, issued, state_log, observations, events, active = [], [], [], [], [], []
    steps = 0

    def drive(target, phase):
        nonlocal steps
        submitted = target
        if not active and a.pulse != "none" and phase == PULSES[a.pulse][0]:
            submitted = pulse(target, a.pulse)
            active.append(len(events))
        measured = sim.step(submitted)
        commands.append(submitted)
        issued.append(target)
        events.append(dict(phase=phase, begin=steps, end=steps + len(target)))
        state_log.append(measured)
        steps += len(measured)
        assert steps <= HZ * 75
        return measured[:, :6].copy()

    def observe(move, stops):
        observations.extend((steps + stops).tolist())
        measured = drive(move, "scan")
        frames = []
        for step in stops - 1:
            q = measured[step]
            pose = state_log[-1][step, 6:13]
            frames.append((q.copy(), render.wrist(q, pose, case["goal"])))
        if keep:
            np.savez(
                d / f"{case['id']}-block{len(events)}.npz",
                rgb=[im for _, im in frames],
                q_rad=[q for q, _ in frames],
                stops=stops,
            )
        return frames

    decisions = execute(drive, observe, client.predict, **settings(a))
    track = np.vstack(state_log)
    starts = [event["begin"] for event in events if event["phase"] == "align"]
    err = np.degrees(np.abs(track[-1, :5] - stations()[0, :5]))
    returned = bool(
        events[-1]["phase"] in ("home", "scan_ready", "back_from_scan") and err.max() <= 3.0
    )
    stats = challenge(track, events, a.pulse, active)
    path = d / (case["id"] + ".npz")
    np.savez(
        path,
        commands=np.vstack(commands),
        issued=np.vstack(issued),
        track=track,
        observations=observations,
        ends=[e["end"] for e in events],
    )
    row.update(
        events=events,
        decisions=decisions,
        intervention=active,
        stress=stats,
        total_steps=steps,
        seconds_total=steps / HZ,
        scans=len(decisions),
        scan_views=decisions[0]["stations"],
        queries=sum(len(r["observations"]) for r in decisions),
        returned=returned,
        actual_home_error_deg=err.tolist(),
        eval_from=starts[-1] if starts else None,
        track_sha256=digest(path),
    )
    if starts:
        row.update(score(track[starts[-1] :], case["goal"]))
    else:
        row.update(outcome=decisions[-1]["reason"], success=False, full=False)
    row.update(
        reobserved=bool(len(decisions) == 2),
        regrasp=bool(len(starts) > 1 and row["success"]),
        completed=bool(row["success"] and returned),
        completed_full=bool(row["full"] and returned),
        late_check=decisions[0]["reason"] == "lost_before_release",
    )
    return row


def totals(rows):
    data = summary(rows)
    for name in ("reobserved", "regrasp", "returned", "completed", "completed_full", "late_check"):
        data[name] = sum(bool(r.get(name)) for r in rows)
    for name in ("injected", "physical_loss", "held_before", "separated"):
        data[name] = sum(bool(r.get("stress", {}).get(name)) for r in rows)
    data["duration_p50_s"] = (
        float(np.median([r["seconds_total"] for r in rows if "seconds_total" in r]))
        if any("seconds_total" in r for r in rows)
        else None
    )
    data["scan_counts"] = {str(k): sum(r.get("scan_views") == k for r in rows) for k in (3, 6, 9)}
    return data


def evaluate(sim, a):
    from src.simv4_render import Renderer
    from so101_kinematics import SO101Kinematics

    if a.graph:
        from simv4_graph_service import GraphClient as Client, SOURCE, VERIFIED
    else:
        from simv4_client import Client
    d = OUT / a.run
    d.mkdir(exist_ok=False)
    seq = requested_cases(a)
    manifest = files(a)
    for p in ("src/simv4_online.py", "scripts/simv4_online_run.py"):
        manifest[p] = digest(ROOT / p)
    if a.graph:
        for p in (
            ROOT / "scripts/simv4_graph_service.py",
            ROOT / "scripts/simv4_fast.py",
            SOURCE,
            VERIFIED,
        ):
            manifest[p.relative_to(ROOT).as_posix()] = digest(p)
    save(
        d / "run.json",
        dict(
            schema="online-1",
            args=vars(a),
            cases=seq,
            hash=fingerprint(seq),
            hz=HZ,
            files=manifest,
            setup=SETUP,
            cell=CELL,
        ),
    )
    renderer = Renderer(SO101Kinematics(), SETUP, fast=True)
    client = Client(a.checkpoint, d)
    rows = []
    toc = time.perf_counter()
    try:
        if a.checkpoint == "key4":
            assert (
                client.sha
                == json.loads((EXP / "selection-primary.json").read_bytes())["policy_sha256"]
            )
        save(
            d / "policy.json",
            dict(sha256=client.sha, checkpoint=a.checkpoint, views=stations().tolist()),
        )
        with (d / "episodes.jsonl").open("x", encoding="utf-8", buffering=1) as handle:
            for i, case in enumerate(seq):
                t = time.perf_counter()
                row = episode(sim, renderer, client, case, d, a, i < a.snapshots)
                row["wall"] = time.perf_counter() - t
                handle.write(json.dumps(row, allow_nan=False) + "\n")
                rows.append(row)
                print(
                    "ONLINE",
                    row["id"],
                    row.get("scan_views"),
                    row.get("scans"),
                    row["outcome"],
                    row.get("stress", {}).get("physical_loss"),
                    round(row["wall"], 2),
                    flush=True,
                )
                if i % 10 == 0:
                    save(d / "progress.json", totals(rows))
    finally:
        client.close()
    report = totals(rows)
    save(
        d / "result.json",
        dict(**report, wall=time.perf_counter() - toc, rows_sha256=digest(d / "episodes.jsonl")),
    )
    print("ONLINE_END", report, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    p.add_argument("--kit", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--count", type=int, default=8)
    p.add_argument("--begin", type=int, default=0)
    p.add_argument("--snapshots", type=int, default=2)
    p.add_argument("--split", default="dev_anywhere")
    p.add_argument("--scene", type=float, nargs=5)
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--attempts", type=int, default=2, choices=[1, 2])
    p.add_argument("--full-scan", action="store_true")
    p.add_argument(
        "--graph", action="store_true", help="Использовать проверенный CUDA Graph для key4"
    )
    p.add_argument("--pulse", default="none", choices=["none", *PULSES])
    p.add_argument("--checkpoint", default="key4")
    a = p.parse_args()
    a.mode = "feedback"
    a.vision = "yolo-gpu-retry-aim"
    os.environ.update(SIMV4_RTX_WHITE="0", SIMV4_VISION=a.vision)
    if not __debug__ or any(not re.fullmatch("[A-Za-z0-9_-]+", s) for s in (a.run, a.checkpoint)):
        p.error("Нужны безопасные имена и включённые проверки")
    if (OUT / a.run).exists() or not 0.55 <= a.scale <= 1.3 or a.snapshots < 0:
        p.error("Занято имя или неверный режим")
    if not a.kit:
        if a.graph:
            from simv4_graph_service import validate

            validate(a.checkpoint)
        if a.count <= 0 or a.begin < 0 or (a.scene and a.count != 1):
            p.error("Неверное число или диапазон сцен")
        check(
            5550,
            3840 if a.graph else 3650,
            1024 + 34 * a.snapshots,
            commit=5850 if a.graph else 5470,
        )
        code = kit(Path(__file__).resolve(), sys.argv[1:])
        if not (OUT / a.run / "result.json").exists():
            raise RuntimeError("Нет результата симуляции")
        raise SystemExit(code)
    app = boot()
    try:
        sim = Sim()
        try:
            evaluate(sim, a)
        finally:
            sim.close()
    finally:
        app.shutdown()


if __name__ == "__main__":
    main()
