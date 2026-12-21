"""Парная отладка внешней калибровки. Сравнение при неизменном RGB после баланса."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

from simv4_balance_eval import (
    ROOT,
    CAL,
    budget,
    PROC,
    psutil,
    Renderer,
    Calibration,
    SETUP,
    rgb,
    multi,
    model,
    apply,
    cases,
    reset_pose,
    PerturbedRenderer,
    sample,
    MODES,
    RANGES,
    estimate,
    errors,
    stats,
    checksum,
    save,
    sha,
)
import numpy as np
from src.simv4_appearance import _camera_delta
from src.simv4_selfcal import calibrate, _offset, DEFAULT, DLL
from scipy.spatial.transform import Rotation

OUT = ROOT / "outputs/rabbit-sim-v4-selfcal"


def run(base, item, level, mode, poses):
    budget()
    pose = reset_pose(item)
    pose[2] -= 0.001
    p = sample(item["seed"], level, mode)
    camera = PerturbedRenderer(base, p)
    obs = [(q, camera.wrist(q, pose, item["goal"])) for q in poses]
    del camera
    frames = apply(obs)
    del obs
    budget()
    h = checksum(frames)
    old = estimate(base.model, frames)
    t = perf_counter()
    wrist, diag = calibrate(frames, SETUP["wrist"])
    elapsed = (perf_counter() - t) * 1000.0
    assert checksum(frames) == h
    budget()
    try:
        result = multi.estimate(base.model, frames, wrist, weights=model.DEFAULT)
    except ValueError as exc:
        if str(exc) not in ("rabbit_missing", "target_missing"):
            raise
        result = dict(error=str(exc))
    # Метки доступны только здесь, после двух предсказаний.
    actual = _offset(SETUP["wrist"]) @ _camera_delta(p)
    delta = np.linalg.inv(actual) @ _offset(wrist)
    t_mm = float(np.linalg.norm(delta[:3, 3]) * 1000.0)
    r_deg = float(np.degrees(Rotation.from_matrix(delta[:3, :3]).magnitude()))
    row = dict(
        id=item["id"],
        seed=item["seed"],
        level=level,
        mode=mode,
        raw_sha256=h,
        rendered_sha256=h,
        raw=errors(old, pose, item["goal"]),
        balanced=errors(result, pose, item["goal"]),
        mm=t_mm,
        deg=r_deg,
        ms=elapsed,
        fit=diag,
        wrist=wrist,
    )
    print(
        item["id"],
        mode,
        level,
        "mm/deg",
        round(t_mm, 3),
        round(r_deg, 3),
        "fit",
        diag["applied"],
        round(diag.get("before", -1), 2),
        round(diag.get("after", -1), 3),
        "xy/goal",
        *[round(row["balanced"].get(k, -1.0), 2) for k in ("xy_mm", "goal_mm")],
        "ms",
        round(elapsed),
        flush=True,
    )
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--begin", type=int, default=138000)
    p.add_argument("--count", type=int, default=4)
    p.add_argument("--frames", type=int, choices=(3, 6, 9), default=9)
    p.add_argument("--levels", nargs="+", choices=list(RANGES), default=["strong"])
    p.add_argument("--modes", nargs="+", choices=MODES, default=["camera", "combined"])
    a = p.parse_args()
    if not (a.name.replace("-", "").isalnum() and 138000 <= a.begin < a.begin + a.count <= 138044):
        p.error("Разрешены только dev_anywhere[138000:138044]")
    dst = OUT / (a.name + ".json")
    if dst.exists():
        raise FileExistsError(dst)
    print("START", budget(True), flush=True)
    util = psutil.cpu_percent(0.1, percpu=True)
    PROC.cpu_affinity([min(PROC.cpu_affinity(), key=util.__getitem__)])
    model.validate()
    files = [
        Path(__file__),
        ROOT / "scripts/simv4_balance_eval.py",
        ROOT / "src/simv4_selfcal.py",
        ROOT / "src/simv4_balance.py",
        ROOT / "src/simv4_appearance.py",
        DEFAULT,
        DLL,
        DEFAULT.with_suffix(".json"),
        CAL,
        ROOT / "src/simv4_render.py",
        ROOT / "src/simv4_rgb.py",
        rgb.DEFAULT,
        model.DEFAULT,
        ROOT / "configs/sim_rabbit_vla_smooth.json",
    ]
    sources = {f.relative_to(ROOT).as_posix(): sha(f) for f in files}
    batch = cases("dev_anywhere", a.count, a.begin)
    base = Renderer(Calibration(CAL), SETUP, cache_views=0, fast=True)
    poses = rgb.stations()[: a.frames]
    rows = []
    summary = {}
    for level in a.levels:
        for mode in a.modes:
            if mode == "clean" and level != a.levels[0]:
                continue
            items = [run(base, item, level, mode, poses) for item in batch]
            title = level + "-" + mode
            s = summary[title] = stats(items)
            s["fit_count"] = sum(r["fit"]["applied"] for r in items)
            for key in ("mm", "deg"):
                s[key] = np.percentile([r[key] for r in items], [50, 95, 100]).tolist()
            print(
                "GROUP",
                title,
                len(items),
                s["fit_count"],
                s["raw"]["together"],
                s["balanced"]["together"],
                np.round(s["mm"], 3),
                np.round(s["deg"], 3),
                budget(),
                flush=True,
            )
            rows.extend(items)
    if sha(ROOT / "src/simv4_selfcal.py") != sources["src/simv4_selfcal.py"]:
        raise ValueError("Edited during run")
    save(
        dst,
        dict(
            schema="selfcal-1",
            args=vars(a),
            files=sources,
            summary=summary,
            rows=rows,
            budget=budget(),
            order=["balanced_only", "balanced_and_selfcal"],
            quantiles=[50, 95, 100],
        ),
    )
    print("SAVED", dst.name, sha(dst), budget(), flush=True)


if __name__ == "__main__":
    main()
