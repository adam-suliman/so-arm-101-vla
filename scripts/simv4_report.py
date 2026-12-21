"""Проверка неизменности отложенной выборки и получение сводных результатов из физических треков."""

from pathlib import Path
import argparse
import json
import sys
import numpy as np
from simv4_budget import OUT, ROOT

sys.path.insert(0, str(ROOT))
from src.simv4_cases import EXP, fingerprint, HZ, CELL, SETUP
from src.simv4_score import summary
from src.simv4_manifest import digest, files
from simv4_audit import interval, stats, read, audit
from simv4_protocol import GROUPS, protocol, seal
from types import SimpleNamespace

KEYS = ("contact", "lift", "release", "settled", "success", "full")


def rate(k, n):
    return dict(
        success=int(k), n=int(n), percent=round(100 * k / n, 3) if n else None, ci95=interval(k, n)
    )


def combine(rows):
    n = len(rows)
    s = summary(rows)
    rates = {k: rate(s[k], n) for k in KEYS}
    detected = 0
    confirmed = 0
    latency = []
    seconds = []
    retries = 0
    searched = 0
    all_poses = 0
    first_yolo = 0
    for r in rows:
        pred = r.get("prediction")
        if pred is None and r.get("decisions"):
            pred = r["decisions"][0]["prediction"]
        if pred is not None:
            searched += 1
            if "estimate" in pred:
                detected += 1
                est = pred["estimate"]
                confirmed += int("yolo_bbox" in est)
                first_yolo += int("yolo_bbox" in est and est["yolo_attempted"] == 1)
                retries += int(bool(est.get("yolo_retry", False)))
                all_poses += int(est["frame"] > 0)
                latency.append(pred["vision_ms"] + pred["policy_ms"])
        length = r.get("total_steps", r.get("search_steps", 0) + r.get("steps", 0))
        if length:
            seconds.append(length / HZ)
    s.update(
        rates=rates,
        detected=rate(detected, n),
        scanned=searched,
        yolo_confirmed=confirmed,
        yolo_retry=retries,
        nonfirst_object_view=all_poses,
        latency_ms=stats(latency),
        sim_seconds=stats(seconds),
    )
    s["yolo_first_station"] = first_yolo
    s["yolo_after_first"] = confirmed - first_yolo
    if confirmed:
        starts = []
        for r in rows:
            prediction = (
                r["prediction"]
                if "prediction" in r
                else (r["decisions"][0]["prediction"] if r.get("decisions") else {})
            )
            if prediction.get("estimate", {}).get("yolo_attempted", 0) > 1:
                starts.append(r)
        assert len(starts) == confirmed - first_yolo
        s["success_late_detection"] = rate(sum(x["success"] for x in starts), len(starts))
        s["full_late_detection"] = rate(sum(x["full"] for x in starts), len(starts))
    if any("decisions" in r for r in rows):
        again = [r for r in rows if r.get("scans", 0) > 1]
        losses = [r for r in rows if r.get("provoked_loss")]
        home = [r for r in rows if r.get("returned")]
        before_retry = sum(bool(r["success"] and r.get("scans") == 1) for r in rows)
        s["feedback"] = dict(
            returned=rate(len(home), n),
            success_and_return=rate(sum(r["success"] for r in home), n),
            full_and_return=rate(sum(r["full"] for r in home), n),
            first_success=rate(before_retry, n),
            home_max_error_deg=stats([max(r["actual_home_error_deg"]) for r in home]),
            retried=len(again),
            recovered=rate(sum(r["success"] for r in again), len(again)),
            forced_attempts=sum(bool(r.get("intervention")) for r in rows),
            actual_losses=len(losses),
            recovered_after_loss=rate(
                sum(r["success"] and r["scans"] > 1 for r in losses), len(losses)
            ),
            full_after_loss=rate(sum(r["full"] and r["scans"] > 1 for r in losses), len(losses)),
        )
    return s


def inspect(folder, spec, selected, reaudit=False):
    run = read(folder / "run.json")
    args = run["args"]
    assert args["run"] == folder.name
    assert run["hz"] == HZ and run["cell"] == CELL and run["setup"] == SETUP
    assert (args["split"], args["begin"], args["count"]) == (
        spec["split"],
        spec["begin"],
        spec["n"],
    )
    assert args["mode"] == spec["mode"] and args["slip"] == spec["slip"] and args["save_tracks"]
    assert args["vision"] == selected["vision"] and args["checkpoint"] == selected["checkpoint"]
    assert run["files"] == files(SimpleNamespace(**args))
    for path, sha in run["files"].items():
        assert selected["files"][path] == sha, path
    assert spec["sha256"] == run["hash"] == fingerprint(run["cases"])
    policy = read(folder / "policy.json")
    assert (
        policy["sha256"] == selected["policy_sha256"] and policy["checkpoint"] == args["checkpoint"]
    )
    report = audit(folder, True) if reaudit else read(folder / "audit.json")
    assert report["logs_sha256"] == digest(folder / "episodes.jsonl")
    rows = [json.loads(line) for line in (folder / "episodes.jsonl").read_bytes().splitlines()]
    assert [r["id"] for r in rows] == [c["id"] for c in run["cases"]]
    assert report["cases"] == run["hash"] and report["run"] == folder.name
    tracks = read(folder / "tracks.json")
    assert report["tracks_sha256"] == fingerprint(tracks)
    assert set(tracks) == {r["id"] + ".npz" for r in rows}
    for name, sha in tracks.items():
        assert digest(folder / name) == sha, name
    block = combine(rows)
    for k in ["n", "outcomes", *KEYS]:
        assert block[k] == report[k]
    block.update(
        run=folder.name,
        seconds_wall=report["wall"],
        hashes={
            k: digest(folder / k)
            for k in (
                "audit.json",
                "run.json",
                "episodes.jsonl",
                "result.json",
                "policy.json",
                "tracks.json",
            )
        },
        metrics=report["metrics"],
        independent_of_open_angle=report["independent_of_open_angle"],
    )
    return rows, run["cases"], block


def generate(name, prefix, reaudit=False):
    selection = EXP / ("selection-" + name + ".json")
    model = read(selection)
    assert model["candidate"] == name
    assert model["protocol_sha256"] == digest(EXP / "protocol.json")
    plan = protocol()
    assert read(EXP / "protocol.json") == plan
    for path, sha in model["files"].items():
        assert digest(ROOT / path) == sha, path
    for path, ev in model["evidence"].items():
        assert digest(OUT / path / "audit.json") == ev["audit_sha256"], path
    assert digest(OUT / model["checkpoint"] / "best.safetensors") == model["policy_sha256"]
    subsets = {}
    records = {}
    samples = {}
    seen = set()
    for key, meta in plan["sets"].items():
        directory = OUT / (prefix + key)
        rows, cases, block = inspect(directory, meta, model, reaudit)
        seeds = {c["seed"] for c in cases}
        assert not seen & seeds and len(seeds) == meta["n"]
        seen.update(seeds)
        subsets[key] = block
        records[key] = rows
        samples[key] = cases
    assert len(seen) == plan["all"]
    groups = {}
    for label, items in GROUPS.items():
        rows = [r for k in items for r in records[k]]
        cases = [z for k in items for z in samples[k]]
        groups[label] = block = combine(rows)
        block["subsets"] = items
        for k in ["start", "goal"]:
            xy = np.array([c[k] for c in cases]) * 1000.0
            block[k + "_mm"] = np.round([xy.min(0), xy.max(0)], 2).tolist()
        block["yaw_deg"] = stats(np.degrees([c["yaw"] for c in cases]))
        r = block["rates"]["success"]
        print(label, r["success"], r["n"], r["percent"], "full", block["full"], "CI95", r["ci95"])
    primary = groups[plan["primary"]]["rates"]["success"]
    return dict(
        selection_sha256=digest(selection),
        checkpoint=model["checkpoint"],
        policy_sha256=model["policy_sha256"],
        protocol_sha256=model["protocol_sha256"],
        vision=model["vision"],
        protocol=name,
        prefix=prefix,
        primary_success_percent=primary["percent"],
        threshold=plan["threshold_percent"],
        passed=primary["percent"] >= plan["threshold_percent"],
        all=len(seen),
        groups=groups,
        sets=subsets,
        scoring_sha256=digest(ROOT / "scripts/simv4_audit.py"),
        report_sha256=digest(Path(__file__)),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", default="primary")
    p.add_argument("--prefix", default="final-")
    p.add_argument("--reaudit", action="store_true")
    a = p.parse_args()
    if not __debug__:
        raise RuntimeError("Для проверки нужны включённые assert")
    result = generate(a.name, a.prefix, a.reaudit)
    seal(EXP / ("results-" + a.name + ".json"), result)


if __name__ == "__main__":
    main()
