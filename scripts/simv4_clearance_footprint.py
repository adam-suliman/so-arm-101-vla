"""Post hoc FOV diagnostic using measured joints after successful bitwise physics replay."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

from simv4_clearance_plan import DOC, OUT, ROOT, read, seal, digest
from simv4_clearance_wide_plan import routine, PROFILES, LAYOUTS
from simv4_clearance_rgb_check import robot, routes
from src.simv4_cases import TABLE, vertices, SETUP
import simv4_clearance_visibility as vis
import numpy as np
import cv2

HERE = Path(__file__).resolve()
HEIGHTS = (0.0, 0.6, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 33.6, 36.0, 38.0, 40.0)


def safe_grid(poses, clear, rig, layout, heights):
    """For every station, intersect the visible sets for all measured q. Then take the union of stations."""
    shift = np.array(LAYOUTS[layout]) * 1000.0
    ground = np.arange(60.0, 361.0)[None, :] + shift[0]
    across = np.arange(-210.0, 211.0)[:, None] + shift[1]
    overall = np.zeros((len(heights), 421, 301), np.uint8)
    count = []
    for j in range(poses.shape[1]):
        station = np.ones_like(overall)
        unique = np.unique(poses[:, j, :], axis=0)
        count.append(len(unique))
        for joints in unique:
            pos, rot, focal = vis._camera(rig, joints, SETUP["wrist"])
            intrinsic = np.array(
                [[focal, 0.0, vis._PRINCIPAL[0]], [0.0, focal, vis._PRINCIPAL[1]], [0.0, 0.0, 1.0]]
            )
            ray = (ground - pos[0]) * rot[0, 2] + (across - pos[1]) * rot[1, 2]
            for i, z in enumerate(heights):
                plane = np.array(
                    [
                        [1.0, 0.0, ground[0, 0] - pos[0]],
                        [0.0, 1.0, across[0, 0] - pos[1]],
                        [0.0, 0.0, z - pos[2]],
                    ]
                )
                mask = cv2.warpPerspective(
                    clear,
                    intrinsic @ rot.T @ plane,
                    (301, 421),
                    flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
                )
                mask[ray + (z - pos[2]) * rot[2, 2] <= 0.0] = 0
                station[i] &= mask
        overall += station
    return dict(
        unique_by_station=count,
        guaranteed_samples=int(overall.size),
        unresolved_by_z_mm={
            str(z): int((cover == 0).sum()) for z, cover in zip(heights, overall, strict=True)
        },
        levels=[float(z) for z in heights],
    )


def projected(sample, rig, clear):
    points = vertices(sample[:, 6:13]) * 1000.0
    points[:, :, 2] -= TABLE * 1000.0
    views = [vis._camera(rig, r[:6], SETUP["wrist"]) for r in sample]
    return np.asarray(
        [vis.silhouette(p, [v], clear)[:2] for p, v in zip(points, views, strict=True)]
    )


def quantile(values):
    p = np.percentile(values, [0, 5, 50, 95, 100])
    return dict(
        minimum=float(p[0]),
        p05=float(p[1]),
        median=float(p[2]),
        p95=float(p[3]),
        maximum=float(p[4]),
    )


def inspect(name, expected, rig, clear):
    root = OUT / name
    meta = read(root / "run.json")
    audit = read(root / "checked.json")
    exact = read(root / "exact-replay.json")
    assert exact["checked"] == digest(root / "checked.json") and exact["exact"]
    assert audit["result"] == digest(root / "result.json") and audit["spec"] == digest(
        root / "run.json"
    )
    assert audit["rows"] == digest(root / "episodes.jsonl")
    layout = meta["args"]["layout"]
    key = meta["args"].get("profile", layout)
    assert PROFILES[key] == layout and SETUP == meta["setup"]
    commanded, path, stops = routine(key)
    trials, joints = [], []
    with (root / "episodes.jsonl").open("rb") as log:
        for line, case in zip(log, meta["cases"], strict=True):
            row = json.loads(line)
            assert row["id"] == case["id"] and row["events"][0] == dict(
                name="scan", begin=0, end=len(path)
            )
            file = root / (row["id"] + ".npz")
            assert digest(file) == row["track_sha"]
            with np.load(file, allow_pickle=False) as data:
                samples = data["track"][stops - 1]
                np.testing.assert_array_equal(data["commands"][: len(path)], path)
            q = samples[:, :6].copy()
            joints.append(q)
            frac, area = projected(samples, rig, clear).T
            pick = int(frac.argmax())
            record = dict(
                id=case["id"],
                group=case["group"],
                edge=case["edge"],
                best=float(frac[pick]),
                best_station=pick + 1,
                maximum_pixels=int(area.max()),
                drift_mm=row["clearance"]["phases"][0]["drift"]["peak_mm"],
                prior_error_deg=float(np.rad2deg(abs(q - expected[key])).max()),
            )
            if row.get("decisions"):
                decision = row["decisions"][0]["scan"]
                if "estimate" in decision:
                    obs = decision["estimate"]
                    record.update(
                        yolo_station=obs["yolo_frame"] + 1,
                        yolo_fraction=float(frac[obs["yolo_frame"]]),
                        rgb6_station=obs["frame"] + 1,
                        rgb6_fraction=float(frac[obs["frame"]]),
                        perception=row["clearance"]["phases"][0]["perception"],
                    )
                else:
                    record["error"] = decision["error"]
            trials.append(record)
    q = np.stack(joints)
    assert len(q) == audit["n"] == exact["n"]
    residual = np.rad2deg(q - expected[key])
    stats = dict(
        n=len(q),
        unique_sequences=len(np.unique(q, axis=0)),
        prior_max_deg_by_station=abs(residual).max(axis=(0, 2)).tolist(),
        prior_max_deg=float(abs(residual).max()),
        command_max_deg=float(abs(np.rad2deg(q - commanded)).max()),
        max_abs_jaw_error_deg=float(abs(residual[:, :, 5]).max()),
        best_fraction=quantile([r["best"] for r in trials]),
        complete_in_one_view=sum(r["best"] == 1.0 for r in trials),
        below_half=sum(r["best"] < 0.5 for r in trials),
    )
    groups = ("corner", "field", "shoulder", "far", "near_edge", "goal_edge")
    stats["groups"] = {
        g: quantile([r["best"] for r in trials if r["group"] == g])
        for g in groups
        if any(r["group"] == g for r in trials)
    }
    stats["grid"] = safe_grid(q, clear, rig, layout, HEIGHTS if key == "angles" else vis.HEIGHTS)
    print(
        name,
        stats["n"],
        stats["prior_max_deg"],
        stats["complete_in_one_view"],
        stats["best_fraction"],
        stats["grid"]["unresolved_by_z_mm"],
        flush=True,
    )
    return dict(
        physical=digest(root / "exact-replay.json"), rows=audit["rows"], stats=stats, cases=trials
    )


def run(phase):
    cv2.setNumThreads(1)
    rig = robot()
    expected, _ = routes(rig)
    clear = np.uint8(vis.load()["clearance"] > 1)
    report = {}
    for profile in PROFILES if phase.startswith("wide-") else ("original", "shifted"):
        name = f"tempo-clearance-{phase}-{profile}"
        report[profile] = inspect(name, expected, rig, clear)
    source = [
        HERE,
        Path(vis.__file__),
        HERE.with_name("simv4_clearance_rgb_check.py"),
        HERE.with_name("simv4_clearance_wide_plan.py"),
        vis.DEFAULT,
        vis.FREE,
    ]
    packet = dict(
        schema="clearance-measured-rays-1",
        phase=phase,
        interpretation="First scan only. Measured joints and a fixed finger exclusion mask. "
        "Projected hull pixels approximate visibility, not YOLO recall. "
        "Unresolved samples are conservative across all measured station variations.",
        files={p.relative_to(ROOT).as_posix(): digest(p) for p in source},
        profiles=report,
    )
    seal(DOC / ("footprint-" + phase + ".json"), packet)
    return packet


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("scan", "pilot", "test", "wide-pilot", "wide-test"))
    args = parser.parse_args()
    if not __debug__:
        parser.error("Проверки обязательны")
    run(args.phase)
