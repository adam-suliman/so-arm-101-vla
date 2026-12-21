"""Offline analysis of 50-action closed-loop trajectories. Never imported by a policy or a simulator."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

from simv4_budget import check, ROOT, OUT

sys.path.insert(0, str(ROOT))

import numpy as np

from simv4_horizon_collect import profile
from simv4_inner_train import candidate_keys
from src.simv4_horizon import ENDS, HORIZON, STRIDE, STEPS, XT, start, move
from src.simv4_cases import save
from src.simv4_manifest import digest
from src.simv4_inner import load_profile
from src.simv4_wrist import stations
from so101_kinematics import SO101Kinematics

POINTS = ["above", "down", "close", "lift", "carry", "lower", "open", "retract"]


def read(p):
    return json.loads(p.read_bytes())


def reference(scan):
    # Use only the policy's own measured position, approach variant and drift estimate.
    mode = int(scan["estimate"]["approach_mode"])
    m = load_profile()["modes"][mode - 1] if mode else None
    keys, _ = candidate_keys(np.asarray(scan["features"])[None], m)
    raw = profile(stations()[-1], keys[0])
    raw = np.pad(raw, ((0, STEPS + HORIZON - len(raw)), (0, 0)), mode="edge")
    windows = raw[XT[:, None] + np.arange(HORIZON)[None]]
    plan = start()
    return raw, np.vstack([move(plan, chunk) for chunk in windows]), windows


def tip(robot, q):
    # Compare identical finger apertures so contact-dependent jaw displacement isn't a wrist error.
    return robot.tcp(np.r_[q[:5], 0.43]) * 1000


def sample(robot, d, row):
    pose = row["decisions"][0]
    if "error" in pose["scan"]:
        return
    n = len(pose["blocks"])
    if not n:
        return
    begin = next(e["end"] for e in row["events"] if e["name"] == "scan")
    p = d / (row["id"] + ".npz")
    assert digest(p) == row["track_sha"]
    with np.load(p, allow_pickle=False) as f:
        cmd = f["commands"][begin : begin + n * STRIDE]
        y = f["outputs"][:n]
        measured = f["track"][begin : begin + n * STRIDE]
    raw, nominal, expected = reference(pose["scan"])
    consumed = y[:, :STRIDE].reshape(-1, 6)

    def perpoint(k):
        i = int(ENDS[k]) - 1
        if i >= len(cmd):
            return None
        tiperr = tip(robot, cmd[i]) - tip(robot, nominal[i])
        lag = tip(robot, measured[i]) - tip(robot, cmd[i])
        return dict(
            raw=np.degrees(consumed[i] - raw[i]).tolist(),
            cmd=np.degrees(cmd[i] - nominal[i]).tolist(),
            tip=tiperr.tolist(),
            mm=float(np.linalg.norm(tiperr)),
            lag=lag.tolist(),
        )

    points = {name: perpoint(k) for k, name in enumerate(POINTS)}
    # Compare deviations in the portion that actually enters the first 10 execution steps.
    err = np.abs(np.degrees(y - expected[:n]))
    return dict(
        id=row["id"],
        outcome=row["outcome"],
        success=row["completed"],
        scans=row["scans"],
        mode=pose["scan"]["estimate"]["approach_mode"],
        monitor=pose["monitor"],
        points=points,
        abs_consumed=err[:, :STRIDE].mean((1, 2)).tolist(),
        abs_chunk=err.mean((1, 2)).tolist(),
    )


def quant(v):
    return np.percentile(v, [50, 90, 95, 100]).round(3).tolist()


def diagnose(name):
    if not re.fullmatch(r"[a-z0-9_-]+", name):
        raise ValueError(name)
    d = OUT / name
    run = read(d / "run.json")
    assert run["args"]["split"].startswith("dev")
    result = read(d / "result.json")
    rows = [json.loads(r) for r in (d / "episodes.jsonl").read_bytes().splitlines()]
    assert result["rows"] == digest(d / "episodes.jsonl") and result["spec"] == digest(
        d / "run.json"
    )
    robot = SO101Kinematics()
    stats = [q for r in rows if (q := sample(robot, d, r)) is not None]
    report = {}
    for point in POINTS:
        states = [v["points"][point] for v in stats if v["points"][point] is not None]
        if not states:
            continue
        arr = {k: np.asarray([a[k] for a in states]) for k in states[0]}
        rep = dict(
            n=len(states),
            distance_mm=quant(arr["mm"]),
            abs_xyz_mm=np.abs(arr["tip"]).mean(0).round(3).tolist(),
            bias_xyz_mm=arr["tip"].mean(0).round(3).tolist(),
            mae_deg=np.abs(arr["cmd"]).mean(0).round(3).tolist(),
            raw_deg=np.abs(arr["raw"]).mean(0).round(3).tolist(),
            measured_lag_mm=quant(np.linalg.norm(arr["lag"], axis=1)),
        )
        report[point] = rep
        print(
            point,
            "p50/90/95/max TCP",
            rep["distance_mm"],
            "xyz",
            rep["abs_xyz_mm"],
            "cmd",
            rep["mae_deg"],
        )
    out = dict(
        info="First attempt only. Matched reference using proposal as seen by the model. "
        "No true rabbit coordinates. Neutral jaw 0.43 rad. xyz millimetres, actions degrees.",
        digest=digest(d / "result.json"),
        script=digest(Path(__file__).resolve()),
        n=len(rows),
        available=len(stats),
        points=report,
        rows=stats,
    )
    save(d / "diagnostic.json", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", nargs="+")
    args = p.parse_args()
    if not __debug__:
        raise ValueError("Необходимы assert")
    check(1870, 0, 160, commit=2020)
    for name in args.run:
        diagnose(name)
