"""Парная отладка коррекции RGB6 на фиксированных наблюдениях SO-101 без политики и YOLO."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from time import perf_counter
from simv4_appearance_test import ROOT, PROC, CAL, budget, psutil

if __name__ == "__main__":
    print("BUDGET", budget(True), flush=True)
    if hasattr(PROC, "cpu_affinity"):
        loads = psutil.cpu_percent(0.1, percpu=True)
        PROC.cpu_affinity([min(PROC.cpu_affinity(), key=loads.__getitem__)])

import cv2
import numpy as np
from simv4_rgb_data import Calibration, sha
from src import simv4_rgb6 as model, simv4_multiface as multi, simv4_rgb as rgb
from src.simv4_balance import apply
from src.simv4_appearance import PerturbedRenderer, sample, MODES, RANGES
from src.simv4_cases import SETUP, cases, labels, reset_pose, save
from src.simv4_render import Renderer

cv2.setNumThreads(1)
OUT = ROOT / "outputs/rabbit-sim-v4-balance"


def checksum(frames):
    digest = hashlib.sha256()
    for q, im in frames:
        digest.update(q)
        digest.update(im)
    return digest.hexdigest()


def estimate(calibration, frames):
    obs, white = rgb.measurements(calibration, frames, SETUP["wrist"], rgb.load())
    try:
        result = multi.solve(obs, model.DEFAULT)
    except ValueError as ex:
        if str(ex) != "rabbit_missing":
            raise
        result = dict(error=str(ex))
    try:
        target, frame, area = rgb._target(white)
    except ValueError as ex:
        if str(ex) != "target_missing":
            raise
        result["goal_error"] = str(ex)
    else:
        result.update(goal=(target / 1000.0).tolist(), goal_frame=frame, area=area)
    return result


def errors(estimate, pose, goal):
    center, axis = labels(pose)
    if "xy" in estimate:
        estimate.update(
            xy_mm=float(1000 * np.linalg.norm(np.subtract(estimate["xy"], center[0]))),
            axis_deg=float(abs(np.rad2deg(rgb.wrap(2 * (estimate["angle"] - axis[0])))) / 2),
        )
    if "goal" in estimate:
        estimate.update(goal_mm=float(1000 * np.linalg.norm(np.subtract(estimate["goal"], goal))))
    return estimate


def evaluate(base, example, level, mode, stations):
    budget()
    pose = reset_pose(example)
    pose[2] -= 0.001
    p = sample(example["seed"], level, mode)
    camera = PerturbedRenderer(base, p)
    frames = [(q, camera.wrist(q, pose, example["goal"])) for q in stations]
    del camera
    budget()
    raw = estimate(base.model, frames)
    source = checksum(frames)
    t = perf_counter()
    normalized = apply(frames)
    ms = 1000 * (perf_counter() - t)
    assert checksum(frames) == source
    for (q, im), (q2, im2) in zip(frames, normalized, strict=True):
        np.testing.assert_array_equal(q, q2)
        assert im2.shape == im.shape and im2.dtype == np.uint8 and not np.shares_memory(im, im2)
    dest = checksum(normalized)
    del frames
    budget()
    balanced = estimate(base.model, normalized)
    del normalized
    if mode in ("clean", "camera", "translate", "rotate") and dest != source:
        print("CHANGED", example["id"], mode, flush=True)
    return dict(
        id=example["id"],
        seed=example["seed"],
        level=level,
        mode=mode,
        raw_sha256=source,
        rendered_sha256=dest,
        ms=ms,
        raw=errors(raw, pose, example["goal"]),
        balanced=errors(balanced, pose, example["goal"]),
    )


def stats(rows):
    summary = dict(
        n=len(rows),
        unchanged=sum(r["raw_sha256"] == r["rendered_sha256"] for r in rows),
        median_ms=float(np.median([r["ms"] for r in rows])),
    )
    for key in ("raw", "balanced"):
        series = [r[key] for r in rows]

        def xy(s):
            return s.get("xy_mm", np.inf) < 3 and s.get("axis_deg", np.inf) < 4

        def goal(s):
            return s.get("goal_mm", np.inf) < 3

        scored = dict(
            local=sum(xy(s) for s in series),
            target=sum(goal(s) for s in series),
            together=sum(xy(s) and goal(s) for s in series),
            available=sum("xy" in s and "goal" in s for s in series),
            missed_object=sum("xy" not in s for s in series),
            missed_goal=sum("goal" not in s for s in series),
        )
        for field in ("xy_mm", "axis_deg", "goal_mm"):
            present = [s[field] for s in series if field in s]
            if present:
                scored[field] = np.percentile(present, [50, 95, 100]).tolist()
        summary[key] = scored
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--begin", type=int, default=138000)
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--frames", type=int, choices=[3, 6, 9], default=9)
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=MODES,
        default=["clean", "light", "noise", "camera", "combined"],
    )
    parser.add_argument("--levels", nargs="+", choices=list(RANGES), default=list(RANGES))
    a = parser.parse_args()
    if not a.name.replace("-", "").isalnum() or not (
        138000 <= a.begin < a.begin + a.count <= 138028
    ):
        parser.error("Ограниченный диапазон отладки dev_anywhere[138000:138028]")
    path = OUT / (a.name + ".json")
    if path.exists():
        raise FileExistsError(path)
    model.validate()
    if not CAL.is_file():
        raise FileNotFoundError(CAL)
    base = Renderer(Calibration(CAL), SETUP, fast=True, cache_views=0)
    batch = cases("dev_anywhere", a.count, a.begin)
    poses = rgb.stations()[: a.frames]
    files = [
        Path(__file__),
        ROOT / "src/simv4_balance.py",
        ROOT / "src/simv4_appearance.py",
        ROOT / "src/simv4_render.py",
        ROOT / "src/simv4_rgb.py",
        ROOT / "src/simv4_multiface.py",
        ROOT / "src/simv4_cases.py",
        ROOT / "src/simv4_wrist.py",
        ROOT / "configs/sim_rabbit_vla_smooth.json",
        ROOT / ".cache/simv4-render/scene.npz",
        ROOT / ".cache/simv4-render/raster_fast.dll",
        CAL,
        model.DEFAULT,
        rgb.DEFAULT,
    ]
    files = {p.relative_to(ROOT).as_posix(): sha(p) for p in files}
    rows = []
    summary = {}
    for level in a.levels:
        for mode in a.modes:
            if mode == "clean" and level != a.levels[0]:
                continue
            items = [evaluate(base, example, level, mode, poses) for example in batch]
            rows.extend(items)
            key = level + "-" + mode
            result = summary[key] = stats(items)
            print(key, len(items), budget(), flush=True)
            for version in ("raw", "balanced"):
                s = result[version]
                print(
                    " ",
                    version,
                    [s[t] for t in ("available", "local", "target", "together")],
                    *[np.round(s.get(t, []), 2).tolist() for t in ("xy_mm", "axis_deg", "goal_mm")],
                    flush=True,
                )
    if sha(ROOT / "src/simv4_balance.py") != files["src/simv4_balance.py"]:
        raise ValueError("Исходник изменился")
    save(
        path,
        dict(
            schema="simv4-balance-dev-1",
            args=vars(a),
            split="dev_anywhere",
            files=files,
            versions=dict(numpy=np.__version__, cv2=cv2.__version__),
            poses=poses.tolist(),
            budget=budget(),
            quantiles=[50, 95, 100],
            summary=summary,
            rows=rows,
        ),
    )
    print("DONE", path.name, sha(path), budget(), flush=True)


if __name__ == "__main__":
    main()
