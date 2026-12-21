"""Пересчёт команд, баланса, самокалибровки, физических исходов и входов для полного режима."""

import argparse
import json
import re
from types import SimpleNamespace

import numpy as np
from simv4_adaptive import (
    OUT,
    HZ,
    SETUP,
    CELL,
    deps,
    scenes,
    render_for,
    stations,
    totals,
    CONFIG,
    SETTLE_ID,
)
from simv4_online_audit import replay
from simv4_audit import read, interval, stats
from simv4_budget import check
from simv4_tumble_audit import audit_drop
from src.simv4_cases import fingerprint, save, reset_pose
from src.simv4_manifest import digest


class Tape:
    def __init__(self, renderer):
        self.sensor = renderer
        self.views = []

    def wrist(self, q, pose, goal):
        rgb = self.sensor.wrist(q, pose, goal)
        self.views.append((q.astype(np.float64), rgb))
        return rgb


def verify_trial(folder, args, base, case, row):
    file = folder / (case["id"] + ".npz")
    assert row["id"] == case["id"] and row["track_sha256"] == digest(file)
    source, parameters = render_for(base, case, args)
    assert json.loads(json.dumps(parameters)) == row["conditions"]
    if args.split in SETTLE_ID:
        path = folder / "drops" / file.name
        assert row["drop_sha256"] == digest(path)
        with np.load(path, allow_pickle=False) as raw:
            if not audit_drop(case, row, raw["pose"], raw["track"]):
                with np.load(file, allow_pickle=False) as r:
                    np.testing.assert_array_equal(r["reset"], raw["track"][-1])
                return 0
    else:
        expected = float(
            np.linalg.norm(np.array(row["initial"])[6:8] - reset_pose(case)[:2]) * 1000
        )
        np.testing.assert_allclose(expected, row["reset_xy_drift_mm"])
    tape = Tape(source)
    replay(folder, row, case, args, tape)
    if row["outcome"] == "reset_unstable":
        return 0
    offset = 0
    for scan in row["decisions"]:
        for act in scan["observations"]:
            request = tape.views[offset : offset + act["count"]]
            assert len(request) == act["count"]
            result = act["response"]
            if args.engine in ("balance", "cal"):
                from simv4_bench_service import hash_rgb
                from src.simv4_balance import apply

                transformed = apply(request)
                assert hash_rgb(transformed) == result["processed_sha256"]
                if args.engine == "cal" and "selfcal" in result:
                    from src.simv4_selfcal import calibrate

                    _, diag = calibrate(transformed, SETUP["wrist"])
                    assert diag.keys() == result["selfcal"].keys()
                    for k, v in diag.items():
                        stored = result["selfcal"][k]
                        if isinstance(v, float):
                            np.testing.assert_allclose(v, stored, rtol=0.0, atol=1.0e-6)
                        else:
                            assert v == stored
            if args.engine != "base" and "estimate" in result:
                assert result["estimate"]["pose_model"] == "rgb6-1"
        offset += scan["stations"]
    assert offset == len(tape.views)
    return offset


def audit(name):
    import cv2
    from src.simv4_render import Renderer
    from so101_kinematics import SO101Kinematics

    cv2.setNumThreads(1)
    if not re.fullmatch("[A-Za-z0-9_-]+", name):
        raise ValueError("Ожидается короткое имя серии")
    folder = OUT / name
    spec = read(folder / "run.json")
    source = read(folder / "transport.json")
    output = read(folder / "result.json")
    assert source["files"] == digest(folder / "run.json")
    assert source["logs"] == digest(folder / "episodes.jsonl") == output["rows_sha256"]
    args = SimpleNamespace(**spec["args"])
    assert args.run == name and all(getattr(args, k) == v for k, v in CONFIG.items())
    assert (
        spec["schema"] == "adaptive-1"
        and spec["setup"] == SETUP
        and spec["hz"] == HZ
        and spec["cell"] == CELL
    )
    assert deps(args) == spec["files"]
    info = read(folder / "policy.json")
    np.testing.assert_array_equal(stations(), info["views"])
    assert info["sha256"] == spec["files"]["outputs/rabbit-sim-v4/key4/best.safetensors"]
    assert info["engine"] == args.engine and info["checkpoint"] == args.checkpoint
    cases = scenes(args)
    assert cases == spec["cases"] and spec["hash"] == fingerprint(cases)
    records = [json.loads(line) for line in (folder / "episodes.jsonl").read_bytes().splitlines()]
    assert args.count == len(cases) == len(records) == len({c["id"] for c in cases})
    assert all(output[k] == v for k, v in totals(records).items())
    base = Renderer(SO101Kinematics(), SETUP, fast=True, cache_views=0)
    frames = 0
    for j, (case, row) in enumerate(zip(cases, records, strict=True)):
        frames += verify_trial(folder, args, base, case, row)
        if j % 32 == 0:
            print("REPLAY", name, j + 1, frames, flush=True)
    calls = [
        o["response"]
        for r in records
        for dec in r.get("decisions", [])
        for o in dec["observations"]
    ]
    assert len(calls) == source["n"]
    first = [row for row in records if row.get("completed") and len(row["decisions"]) == 1]
    fallen = [row for row in records if row.get("stress", {}).get("physical_loss")]
    rescue = [r for r in fallen if r["completed"] and r["regrasp"]]
    report = dict(
        totals(records),
        run=name,
        rgb_verified=frames,
        queries=len(calls),
        first_completed=len(first),
        corrected_queries=sum(bool(r.get("selfcal", {}).get("applied")) for r in calls),
        regrasp_after_fall=len(rescue),
        success_after_fall=sum(row["completed"] for row in fallen),
        time_stats=stats([r["seconds_total"] for r in records if "seconds_total" in r]),
        vision_ms=stats([p["vision_ms"] for p in calls if "vision_ms" in p]),
        policy_ms=stats([p["policy_ms"] for p in calls if "policy_ms" in p]),
        complete_ci95=interval(output["completed"], len(cases)),
        full_ci95=interval(output["completed_full"], len(cases)),
        cases=spec["hash"],
        spec=source["files"],
        logs=source["logs"],
        manifest=digest(folder / "transport.json"),
    )
    save(folder / "adaptive-rgb.json", report)
    print(
        "VERIFIED",
        name,
        report["completed"],
        report["completed_full"],
        report["outcomes"],
        "views",
        report["scan_counts"],
        "verified",
        frames,
        flush=True,
    )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+")
    a = p.parse_args()
    if not __debug__:
        raise RuntimeError("Нужны assert")
    check(1850, 0, 220, commit=1680)
    for name in a.runs:
        audit(name)
