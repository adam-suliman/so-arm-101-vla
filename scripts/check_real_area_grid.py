"""Проверка полного плана переноса для сетки на реальном коврике. Без шины и камеры."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
from types import SimpleNamespace

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np

from real_ik_area import (
    MAT,
    MAT_CENTER,
    MAT_AXES,
    SO101Kinematics,
    read,
    dump,
    aim,
    act,
    rad,
    capture,
    at_goal,
    short_return,
    build,
    SIDE,
    survey,
)


def init():
    global model, cal
    model = SO101Kinematics()
    hw = read("configs/hardware.local.json")["follower"]
    cal = {
        k: SimpleNamespace(**v)
        for k, v in read("outputs/calibration/follower/" + hw["id"] + ".json").items()
    }


def evaluate(item):
    dx, dy, angle = item
    xy = MAT_CENTER + MAT_AXES.T @ np.array([dx, dy]) * 0.001
    row = dict(offset_mm=[dx, dy], xy_mm=(xy * 1000).round(1).tolist(), axis=angle)
    if at_goal(xy):
        return dict(row, status="on_target")
    bearing = np.arctan2(xy[1], xy[0])
    a = (rad(angle) - bearing + np.pi / 2) % np.pi - np.pi / 2 + bearing
    obs = dict(xy=xy.tolist(), angle=a, size_mm=[52.0, 82.0])
    try:
        q = aim(model, xy)
        survey(model, act(rad(SIDE)), q, cal)
    except (ValueError, RuntimeError) as ex:
        return dict(row, status="view_blocked", reason=str(ex).splitlines()[0][:90])
    try:
        ph, plan, recovery, params = capture(model, act(q), obs, cal)
        end = act(ph[-1][1])
        ret = short_return(end)
        build(model, end, ret, cal)
        survey(model, act(ret[-1][1]), rad(SIDE), cal)
        return dict(
            row,
            status=params.get("approach", "vertical"),
            steps=len(plan),
            min_edge_mm=round(float(min(p[2:, 2].min() for _, _, p in plan) * 1000), 2),
        )
    except (ValueError, RuntimeError) as ex:
        return dict(row, status="no_path", reason=str(ex).splitlines()[0][:130])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    jobs = [
        (x, y, a)
        for x in range(-100, 101, 25)
        for y in range(-150, 151, 25)
        for a in (0, 45, 90, 135)
    ]
    results = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init) as pool:
        for row in pool.map(evaluate, jobs, chunksize=2):
            results.append(row)
            if len(results) % 36 == 0:
                print(len(results), dict(Counter(x["status"] for x in results)), flush=True)
    counts = dict(Counter(r["status"] for r in results))
    poses = [
        sum(r["status"] in ("vertical", "tilted") for r in results[i : i + 4])
        for i in range(0, len(results), 4)
    ]
    out = dict(
        schema=1,
        mode="offline_geometry_only",
        mat=MAT,
        assumption="52 x 82 mm, known object pose after YOLO, approach from modelled view; no contact simulation",
        count=counts,
        centers=len(poses),
        one_or_more=sum(n > 0 for n in poses),
        all_angles=poses.count(4),
        rows=results,
    )
    dump(args.output, out)
    print("DONE", counts, out["one_or_more"], out["all_angles"])
