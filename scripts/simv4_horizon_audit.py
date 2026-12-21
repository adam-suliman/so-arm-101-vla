"""Проверка выполнения прогнозов 50×6 с поиском, полными кадрами и независимой метрикой."""

from pathlib import Path
from types import SimpleNamespace
import argparse
import hashlib
import json
import re

import numpy as np
from simv4_horizon_run import (
    OUT,
    read,
    controller,
    dependencies,
    requested_cases,
    digest,
    fingerprint,
    stats,
    save,
    SETUP,
    CELL,
    HZ,
    stations,
    STRIDE,
    STEPS,
    HORIZON,
)
from simv4_audit import independent, interval
from simv4_budget import check
from src.benchmark_sources import matches_files
from src.simv4_render import Renderer
from src.simv4_features import observed_features
from so101_kinematics import SO101Kinematics


def replay(d, case, row, cam, args):
    p = d / (case["id"] + ".npz")
    assert digest(p) == row["track_sha"] and case["id"] == row["id"]
    with np.load(p, allow_pickle=False) as f:
        trace = f["track"]
        outputs = f["outputs"]
        commands = f["commands"]
        np.testing.assert_array_equal(f["initial"], row["initial"])
    assert outputs.shape == (row["n_actions"], HORIZON, 6) and np.isfinite(outputs).all()
    assert commands.shape == (len(trace), 6) and np.isfinite(trace).all()
    assert row["seconds"] == len(trace) / HZ
    calls = iter(
        [
            (d["scan"], len(d["blocks"])) if j == 0 else (d["blocks"][j - 1], None)
            for d in row["decisions"]
            for j in range(len(d["blocks"]) + 1)
        ]
    )
    cursor = iter(row["events"])
    t = actions = images = 0
    section = None

    def drive(cmd, name):
        nonlocal section, t
        event = next(cursor)
        assert event == dict(name=name, begin=t, end=t + len(cmd))
        np.testing.assert_allclose(commands[t : t + len(cmd)], cmd, atol=1.0e-6, rtol=0.0)
        section = trace[t : t + len(cmd)]
        t += len(cmd)
        return section[:, :6].copy()

    def observe(indices):
        return [(v[:6].copy(), cam.wrist(v[:6], v[6:13], case["goal"])) for v in section[indices]]

    def ask(frames):
        nonlocal actions, images
        result, n = next(calls)
        result = dict(result)
        assert len(frames) == (9 if n is not None else 1)
        rgb = np.stack([pair[1] for pair in frames])
        assert hashlib.sha256(rgb).hexdigest() == result["rgb_sha256"]
        images += len(rgb)
        if n is not None:
            if "estimate" in result:
                np.testing.assert_array_equal(
                    observed_features(result["estimate"]), result["features"]
                )
        else:
            result["actions"] = outputs[actions].tolist()
            actions += 1
        return result

    decisions = controller(drive, observe, ask, args.attempts)
    assert row["decisions"] == decisions and len(decisions) == row["scans"]
    assert t == len(trace) and next(calls, None) is None and next(cursor, None) is None
    assert actions == len(outputs) and row["eval_from"] == max(
        e["end"] for e in row["events"] if e["name"] == "scan"
    )
    assert row["returned"] == bool(
        np.abs(np.rad2deg(trace[-1, :5] - stations()[0, :5])).max() <= 3.0
    )
    assert row["events"][-1]["name"] == "home"
    if decisions[-1]["outcome"] == "no_search":
        assert row["outcome"] == "no_search" and not row["success"]
    else:
        assert len(decisions[-1]["blocks"]) * STRIDE == STEPS
        result, _ = independent(trace[row["eval_from"] :], case["goal"])
        assert result["success"] == row["success"] and result["full"] == row["full"]
    assert row["completed"] == (row["success"] and row["returned"])
    assert row["strict"] == (row["full"] and row["returned"])
    return images


def audit(name):
    if not re.fullmatch("[a-z0-9_-]+", name):
        raise ValueError(name)
    d = OUT / name
    spec = read(d / "run.json")
    result = read(d / "result.json")
    args = SimpleNamespace(**spec["args"])
    assert (
        args.run == name
        and args.kit
        and spec["setup"] == SETUP
        and spec["cell"] == CELL
        and spec["hz"] == HZ
    )
    assert matches_files(dependencies(args), spec["files"]) and result["spec"] == digest(
        d / "run.json"
    )
    assert result["rows"] == digest(d / "episodes.jsonl")
    cases = requested_cases(args)
    rows = [json.loads(x) for x in (d / "episodes.jsonl").read_bytes().splitlines()]
    assert cases == spec["cases"] and spec["hash"] == fingerprint(cases)
    assert (
        len(rows) == len(cases) == args.count and len(set(c["seed"] for c in cases)) == args.count
    )
    assert all(result[k] == v for k, v in stats(rows).items())
    cam = Renderer(SO101Kinematics(), SETUP, cache_views=0, fast=True)
    images = 0
    for i, (case, row) in enumerate(zip(cases, rows, strict=True)):
        images += replay(d, case, row, cam, args)
        if not i % 32:
            print("REPLAY", i + 1, images, flush=True)
    report = dict(
        **result,
        images=images,
        run=name,
        script=digest(Path(__file__).resolve()),
        completion_ci95=interval(result["completed"], len(rows)),
        full_ci95=interval(result["full_cycle"], len(rows)),
    )
    save(d / "checked.json", report)
    print(
        "VERIFIED",
        name,
        report["completed"],
        report["full_cycle"],
        report["outcomes"],
        images,
        flush=True,
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Включите assert")
    check(1950, 0, 256, commit=1630)
    for key in args.names:
        audit(key)
