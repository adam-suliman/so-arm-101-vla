"""Goal localization on previous dev scans after balance and self-calibration. CPU only."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["SIMV4_RTX_WHITE"] = "0"

from simv4_budget import ROOT, OUT

sys.path.append(str(ROOT / ".cache/simv4-extra"))
from simv4_clearance_plan import seal, read, digest
from simv4_clearance_rgb_check import camera, robot
from simv4_slots_live_core import SEARCH, calibrated
from simv4_clearance_goal import refine
from src.simv4_action import scan_motion
from src.simv4_wrist import stations, _target
from src import simv4_rgb as rgb
import cv2
import numpy as np

DOC = ROOT / "experiments/rabbit-sim-v4-precision"
FOLDER = OUT / "tempo-slots-4-extended-dev"


def images(rig, case, row):
    assert case["id"] == row["id"]
    track = FOLDER / (row["id"] + ".npz")
    assert row["track_sha"] == digest(track)
    with np.load(track, allow_pickle=False) as z:
        route, ends = scan_motion(stations())
        np.testing.assert_array_equal(z["commands"][: len(route)], route)
        states = z["track"][ends - 1]
    render = camera(rig)("original")
    frames = [(r[:6].astype("<f8"), render.wrist(r[:6], r[6:13], case["goal"])) for r in states]
    sha = hashlib.sha256()
    for _, image in frames:
        sha.update(image)
    assert sha.hexdigest() == row["decisions"][0]["scan"]["rgb_sha256"]
    return frames


def evaluate(rig, raw, count):
    clean, wrist, meta = calibrated(raw[:count])
    objects, gray = rgb.measurements(rig, clean, wrist, rgb.load())
    record = dict(n=count, objects=len(objects), sha256=meta["processed_sha256"])
    try:
        before, _, area = _target(gray)
    except ValueError as err:
        if str(err) != "target_missing":
            raise
        return dict(record, error=str(err))
    adjusted, info = refine(rig, clean, wrist, dict(goal=(before / 1000.0).tolist()))
    return dict(
        record,
        before=before.tolist(),
        after=(np.array(adjusted["goal"]) * 1000.0).tolist(),
        white_mm2=area,
        edge=info["edge"]["changed"],
        projected=bool(info["projection_mm"]),
    )


def summary(rows):
    found = [r for r in rows if "error" not in r]
    delta = np.array([r["after_mm"] - r["before_mm"] for r in found])
    result = dict(
        scans=len(rows),
        found=len(found),
        edges=sum(r["edge"] for r in found),
        projected=sum(r["projected"] for r in found),
        improved=int((delta < -1.0e-8).sum()),
        worse=int((delta > 1.0e-8).sum()),
    )
    for key in ("before_mm", "after_mm"):
        values = np.array([r[key] for r in found])
        if values.size:
            result[key] = dict(
                median=float(np.median(values)),
                p95=float(np.percentile(values, 95.0)),
                maximum=float(values.max()),
                above_1mm=int((values > 1.0).sum()),
            )
    return result


def single(rig, case, row):
    frames = images(rig, case, row)
    result = []
    for n in SEARCH:
        stats = evaluate(rig, frames, n)
        if "error" not in stats:
            for name in ("before", "after"):
                stats[name + "_mm"] = float(
                    np.linalg.norm(stats[name] - np.asarray(case["goal"]) * 1000.0)
                )
        result.append(dict(id=case["id"], track_sha=row["track_sha"], **stats))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--full", action="store_true", help="Use all 96 dev scans instead of one in four"
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("Checks required")
    cv2.setNumThreads(1)
    cases = read(FOLDER / "run.json")["cases"]
    rig = robot()
    assert len(cases) == 96
    rows = []
    with (FOLDER / "episodes.jsonl").open("rb") as stream:
        for index, (case, data) in enumerate(zip(cases, stream, strict=True)):
            # Distribute subsampling over all groups and include the previous occlusion diagnostic.
            if not args.full and index % 4 != (index // 4) % 4:
                continue
            rows.extend(single(rig, case, json.loads(data)))
    by_count = {str(n): summary([r for r in rows if r["n"] == n]) for n in SEARCH}
    files = [
        Path(__file__).resolve(),
        ROOT / "scripts/simv4_clearance_goal.py",
        ROOT / "scripts/simv4_clearance_target.py",
        ROOT / "scripts/simv4_slots_live_core.py",
        ROOT / "src/simv4_balance.py",
        ROOT / "src/simv4_selfcal.py",
        ROOT / "src/simv4_rgb.py",
        ROOT / "src/simv4_wrist.py",
        FOLDER / "episodes.jsonl",
        FOLDER / "run.json",
    ]
    seal(
        DOC / ("prefix-dev-all.json" if args.full else "prefix-dev-quarter.json"),
        dict(
            schema="precision-geometry-prefix-1",
            files={p.relative_to(ROOT).as_posix(): digest(p) for p in files},
            summary=by_count,
            observations=rows,
        ),
    )
    print(json.dumps(by_count, ensure_ascii=False))


if __name__ == "__main__":
    main()
