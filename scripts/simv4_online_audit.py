"""Перепроверка ранней остановки поиска, возврата, мониторинга пальцев и укладки."""

import hashlib
import argparse
from pathlib import Path
import json
import numpy as np
from types import SimpleNamespace
from simv4_audit import independent, read, interval, stats
from simv4_online_run import totals, settings, pulse, PULSES, challenge
from simv4_budget import ROOT, OUT, check
from src.simv4_manifest import digest
from src.simv4_online import execute
from src.simv4_cases import SETUP, HZ, CELL, save, requested_cases, fingerprint
from src.simv4_action import LIMITS
from src.simv4_wrist import stations


def replay(folder, row, case, opts, renderer):
    f = folder / (row["id"] + ".npz")
    if row["outcome"] == "reset_unstable":
        with np.load(f) as pack:
            reset = pack["reset"]
            assert np.linalg.norm(reset[13:16]) > 0.025 or np.linalg.norm(reset[16:19]) > 0.5
        return
    assert digest(f) == row["track_sha256"]
    with np.load(f) as pack:
        track, cmd, issued, idx, ends = [
            pack[k] for k in ("track", "commands", "issued", "observations", "ends")
        ]
    events = row["events"]
    n = len(track)
    assert track.shape == (n, 21) and cmd.shape == issued.shape == (n, 6)
    assert np.isfinite(track).all() and np.isfinite(issued).all() and np.isfinite(cmd).all()
    assert ((cmd >= LIMITS[:, 0] - 0.001) & (cmd <= LIMITS[:, 1] + 0.001)).all()
    assert [e["end"] for e in events] == ends.tolist()
    assert n == row["total_steps"] <= 75 * HZ and row["seconds_total"] == n / HZ
    input_log = iter(item for record in row["decisions"] for item in record["observations"])
    start, phase = 0, 0
    observed = []
    pulses = []

    def drive(u, name):
        nonlocal start, phase
        end = start + len(u)
        assert events[phase] == dict(phase=name, begin=start, end=end)
        np.testing.assert_allclose(issued[start:end], u, atol=1.0e-7, rtol=0.0)
        if not pulses and opts.pulse != "none" and name == PULSES[opts.pulse][0]:
            u = pulse(u, opts.pulse)
            pulses.append(phase)
        np.testing.assert_allclose(cmd[start:end], u, atol=1.0e-7, rtol=0.0)
        measured = track[start:end, :6]
        start = end
        phase += 1
        return measured

    def observe(u, stops):
        times = start + stops
        observed.extend(times.tolist())
        drive(u, "scan")
        if renderer is None:
            return [None] * len(times)
        return [
            renderer.wrist(track[t - 1, :6].copy(), track[t - 1, 6:13], case["goal"]) for t in times
        ]

    def query(frames):
        record = next(input_log)
        assert record["count"] == len(frames)
        reply = record["response"]
        if getattr(opts, "graph", False):
            assert reply.get("engine") == "graph4b"
        if renderer is not None:
            assert hashlib.sha256(np.stack(frames).tobytes()).hexdigest() == reply["rgb_sha256"]
        if "error" not in reply:
            est = reply["estimate"]
            assert all(0 <= est[k] < len(frames) for k in ("frame", "goal_frame", "yolo_frame"))
            assert 0.25 <= est["yolo_conf"] <= 1.0
            assert np.asarray(reply["actions"]).shape == (8, 6)
        return reply

    decisions = execute(drive, observe, query, **settings(opts))
    assert decisions == row["decisions"] and next(input_log, None) is None
    assert start == n and phase == len(events) and observed == idx.tolist()
    assert row["queries"] == sum(len(t["observations"]) for t in decisions)
    assert row["scan_views"] == decisions[0]["stations"] and row["scans"] == len(decisions)
    assert row["intervention"] == pulses
    assert row["stress"] == challenge(track, events, opts.pulse, pulses)
    returned = bool(np.max(np.abs(np.degrees(track[-1, :5] - stations()[0, :5]))) <= 3.0)
    assert returned == row["returned"]
    moves = [e["begin"] for e in events if e["phase"] == "align"]
    if moves:
        assert row["eval_from"] == moves[-1]
        verified, _ = independent(track[moves[-1] :], case["goal"])
        for k, v in verified.items():
            assert v == row[k], (case["id"], k, v, row[k])
        assert bool(len(moves) > 1 and verified["success"]) == row["regrasp"]
    else:
        assert not row["success"] and not row["full"] and not row["regrasp"]
    assert row["completed"] == bool(row["success"] and returned)
    assert row["completed_full"] == bool(row["full"] and returned)


def audit(directory, rgb):
    d = OUT / directory
    result = read(d / "result.json")
    manifest = read(d / "run.json")
    opts = SimpleNamespace(**manifest["args"])
    assert digest(d / "episodes.jsonl") == result["rows_sha256"]
    assert manifest["setup"] == SETUP and manifest["cell"] == CELL and manifest["hz"] == HZ
    for name, sha in manifest["files"].items():
        snapshot = d / "sources" / name
        assert digest(snapshot if snapshot.is_file() else ROOT / name) == sha, name
    assert read(d / "policy.json")["sha256"] == digest(OUT / opts.checkpoint / "best.safetensors")
    seq = requested_cases(opts)
    assert fingerprint(seq) == manifest["hash"] and seq == manifest["cases"]
    renderer = None
    if rgb:
        from src.simv4_render import Renderer
        from so101_kinematics import SO101Kinematics

        renderer = Renderer(SO101Kinematics(), SETUP, fast=True)
    rows = [json.loads(line) for line in (d / "episodes.jsonl").read_bytes().splitlines()]
    for case, row in zip(seq, rows, strict=True):
        assert case["id"] == row["id"]
        replay(d, row, case, opts, renderer)
    counts = totals(rows)
    for k, v in counts.items():
        assert result[k] == v
    probes = [
        f["response"] for r in rows for c in r.get("decisions", []) for f in c["observations"]
    ]
    if getattr(opts, "graph", False):
        assert sum(1 for p in probes if p["captured"]) == int(any("actions" in p for p in probes))
    delays = [p["vision_ms"] + p["policy_ms"] for p in probes if "actions" in p]
    review = sum(r.get("decisions", [{}])[-1].get("reason") == "reobserved_on_target" for r in rows)
    after = sum(r.get("stress", {}).get("physical_loss", False) and r["completed"] for r in rows)
    report = dict(
        **counts,
        rgb=rgb,
        run=directory,
        files=digest(d / "run.json"),
        logs=result["rows_sha256"],
        indicator=interval(counts["completed"], len(rows)),
        reobserved_on_target=review,
        success_after_physical_loss=after,
        successful_predictions_ms=stats(delays) if delays else None,
        script_sha=digest(Path(__file__)),
    )
    f = d / ("online-rgb.json" if rgb else "online-audit.json")
    if f.exists():
        old = read(f)
        if (d / "sources/scripts" / Path(__file__).name).exists():
            assert old["script_sha"] == digest(d / "sources/scripts" / Path(__file__).name)
            assert old == dict(report, script_sha=old["script_sha"])
        else:
            assert old == report
    else:
        save(f, report)
    print(
        "VERIFIED",
        directory,
        report["indicator"],
        report["scan_counts"],
        report["outcomes"],
        after,
        review,
        flush=True,
    )


def main():
    if not __debug__:
        raise RuntimeError("Проверки отключены")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", nargs="+")
    p.add_argument("--rgb", action="store_true")
    a = p.parse_args()
    check(1200, 0, 120, commit=1250)
    for name in a.run:
        assert name.replace("_", "").replace("-", "").isalnum()
        audit(name, a.rgb)


if __name__ == "__main__":
    main()
