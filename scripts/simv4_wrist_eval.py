"""Воспроизведение проверки wrist и построение входов SmolVLA без меток в NPZ."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.append(str(ROOT / ".cache/simv4-extra"))
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(key, "1")
os.environ.setdefault("PXR_WORK_THREAD_LIMIT", "2")

import cv2
import numpy as np
from so101_kinematics import SO101Kinematics
from src.simv4_cases import SETUP, cases, fingerprint, labels, reset_pose, save
from src.simv4_render import Renderer
from src.simv4_wrist import estimate, estimate_object, stations

OUT = ROOT / "outputs/rabbit-sim-v4-wrist"
DEFAULT_SCAN = ROOT / "outputs/rabbit-sim-v4/scan01/vision-000000.npz"


def digest(path):
    with Path(path).open("rb") as f:
        return __import__("hashlib").file_digest(f, "sha256").hexdigest()


def percentiles(rows, field):
    x = np.asarray([r[field] for r in rows if field in r], dtype=float)
    if x.size == 0:
        return None
    return dict(
        zip(
            ("mean", "median", "p90", "p99", "max"),
            map(float, [x.mean(), *np.percentile(x, [50, 90, 99, 100])]),
        )
    )


def wrapped(delta):
    return np.arctan2(np.sin(delta), np.cos(delta))


def replay_legacy(model):
    directory = ROOT / "outputs/sim/vla-ir9vav0j"
    rows = []
    for folder in sorted(directory.glob("episode-*")):
        result = json.loads((folder / "result.json").read_bytes())
        frame = result["handoff"]
        obs = json.loads((folder / "trajectory.jsonl").read_bytes().splitlines()[frame])
        size = 480 * 640 * 3
        with (folder / "wrist.rgb").open("rb") as f:
            f.seek(frame * size)
            rgb = np.frombuffer(f.read(size), np.uint8).reshape(480, 640, 3)
        row = dict(id=folder.name, frame=frame, rgb_sha256=sha256(rgb).hexdigest())
        try:
            est = estimate_object(model, [(np.array(obs["q_rad"]), rgb)], SETUP["wrist"])
            row.update(
                estimated=est,
                xy_mm=float(1000 * np.linalg.norm(np.subtract(est["xy"], obs["center_m"][:2]))),
                reset_yaw_deg=float(abs(np.rad2deg(wrapped(est["yaw"] - result["reset"][2])))),
            )
        except ValueError as exc:
            row.update(failure=str(exc))
        rows.append(row)
    return dict(
        n=len(rows),
        ok=sum("estimated" in r for r in rows),
        xy_mm=percentiles(rows, "xy_mm"),
        reset_yaw_deg=percentiles(rows, "reset_yaw_deg"),
        rows=rows,
    )


def collect(model, args):
    renderer = Renderer(model, SETUP)
    scan = np.load(args.scan)["q"]
    if scan.shape != stations().shape or np.max(np.abs(scan - stations())) > np.deg2rad(5):
        raise ValueError("The reference trace does not match this scan")
    sequence = cases("vision", args.count, args.begin)
    records = []
    if args.export:
        if len(sequence) > 160:
            raise ValueError("Use at most 160 RGB pairs per export")
        inputs = dict(
            RGB=np.empty((args.count, 2, 480, 640, 3), np.uint8),
            q=np.empty((args.count, 2, 6)),
            xy=np.empty((args.count, 2)),
            goal=np.empty((args.count, 2)),
            angle=np.empty(args.count),
            seed=np.empty(args.count, dtype=np.int64),
        )
    for i, case in enumerate(sequence):
        pose = reset_pose(case)
        pose[2] -= 0.001  # на столе, без миллиметрового зазора сброса
        center, axis = labels(pose)
        theta = float(axis[0])
        if np.cos(theta - case["yaw"]) < 0:
            theta = float(wrapped(theta + np.pi))
        row = dict(
            index=i,
            id=case["id"],
            seed=case["seed"],
            source="sim",
            task=case["task"],
            xy=center[0].tolist(),
            angle=theta,
            yaw=case["yaw"],
            goal=case["goal"],
            pose_wxyz=pose.tolist(),
        )
        started = perf_counter()
        frames = [(q, renderer.wrist(q, pose, case["goal"])) for q in scan]
        row["render_ms"] = 1000 * (perf_counter() - started)
        started = perf_counter()
        try:
            est = estimate(model, frames, SETUP["wrist"])
        except ValueError as exc:
            row.update(failure=str(exc))
        else:
            action_frame = est["frame"]
            goal_frame = est["goal_frame"]
            row.update(
                estimate=est,
                perception_ms=1000 * (perf_counter() - started),
                xy_mm=1000 * float(np.linalg.norm(np.subtract(est["xy"], row["xy"]))),
                yaw_deg=float(abs(np.rad2deg(wrapped(est["yaw"] - row["yaw"])))),
                axis_deg=float(abs(np.rad2deg(wrapped(2 * (est["angle"] - row["angle"])))) / 2),
                goal_mm=1000 * float(np.linalg.norm(np.subtract(est["goal"], row["goal"]))),
            )
            if args.export:
                for name in ("xy", "goal", "angle"):
                    inputs[name][i] = est[name]
                inputs["seed"][i] = case["seed"]
                for k, idx in enumerate((action_frame, goal_frame)):
                    inputs["q"][i, k], inputs["RGB"][i, k] = frames[idx]
                row["rgb_sha256"] = [sha256(frame).hexdigest() for frame in inputs["RGB"][i]]
        records.append(row)
        if (i + 1) % 32 == 0:
            print("WRIST", i + 1, len(sequence), flush=True)
    ok = sum("estimate" in r for r in records)
    stats = dict(n=len(records), ok=ok)
    stats.update(
        {
            name: percentiles(records, name)
            for name in ("xy_mm", "axis_deg", "yaw_deg", "goal_mm", "render_ms", "perception_ms")
        }
    )
    report = dict(
        stats=stats,
        cases_sha256=fingerprint(sequence),
        scan_rad=scan.tolist(),
        source="CPU rasterized settled pose at measured scan01 joint stations",
        rgb_order=["rabbit", "goal"],
        sha256={
            str(path.relative_to(ROOT).as_posix()): digest(path)
            for path in (
                ROOT / "src/simv4_wrist.py",
                ROOT / "src/simv4_render.py",
                ROOT / "src/simv4_cases.py",
                ROOT / "experiments/rabbit-sim-v4-wrist/shape.json",
                Path(__file__).resolve(),
            )
        },
        rows=records,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.export and ok == len(records):
        target = args.output.with_suffix(".npz")
        temp = target.with_suffix(".tmp.npz")
        np.savez(temp, **inputs)
        with np.load(temp, allow_pickle=False) as saved:
            assert set(saved.files) == set(inputs)
            for key, expected in inputs.items():
                loaded = saved[key]
                assert expected.dtype == loaded.dtype and expected.shape == loaded.shape
                assert sha256(loaded).digest() == sha256(expected).digest()
                del loaded
        temp.replace(target)
        report["inputs_sha256"] = digest(target)
    save(args.output.with_suffix(".json"), report)
    print(json.dumps(stats, ensure_ascii=False), flush=True)
    if args.export and ok != len(records):
        raise ValueError("Full input set cannot be exported with failed detections")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--begin", type=int, default=0)
    parser.add_argument("--count", type=int, default=128)
    parser.add_argument("--scan", type=Path, default=DEFAULT_SCAN)
    parser.add_argument("--output", type=Path, required=True, help="Stem or report JSON path")
    parser.add_argument("--export", action="store_true")
    parser.add_argument("--legacy", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    model = SO101Kinematics()
    if args.legacy:
        result = replay_legacy(model)
        save(args.output.with_suffix(".json"), result)
        print({k: v for k, v in result.items() if k != "rows"})
    else:
        collect(model, args)


if __name__ == "__main__":
    main()
