"""Повторный рендер каждого предъявленного кадра, физический счёт и проверка возврата."""

import argparse
import json
import re
import hashlib
from types import SimpleNamespace
import numpy as np
from simv4_bench import OUT, SETUP, CELL, HZ, hashes, render_for, digest, totals, check
from simv4_audit import audit, interval, stats, read
from src.simv4_cases import reset_pose, save, labels
from src.simv4_wrist import stations


def verify(name, base):
    d = OUT / name
    run = read(d / "run.json")
    args = SimpleNamespace(**run["args"])
    assert run["setup"] == SETUP and run["cell"] == CELL and run["hz"] == HZ and args.run == name
    assert hashes(args) == run["files"]
    assert args.mode == "feedback" and not args.slip and args.save_tracks
    result = read(d / "result.json")
    assert result["logs_sha256"] == digest(d / "episodes.jsonl")
    basic = audit(d, True)
    logs = [json.loads(b) for b in (d / "episodes.jsonl").read_bytes().splitlines()]
    summary = totals(logs)
    assert all(result[k] == v for k, v in summary.items())
    pixels, errs, controls = 0, [], []
    for row, case in zip(logs, run["cases"], strict=True):
        folder = d / (case["id"] + ".npz")
        initial = np.array(row["initial"])
        np.testing.assert_allclose(
            row["reset_xy_drift_mm"], np.linalg.norm(initial[6:8] - reset_pose(case)[:2]) * 1000
        )
        assert row["track_sha256"] == digest(folder)
        scene, conditions = render_for(base, case, args)
        assert row["conditions"] == json.loads(json.dumps(conditions, allow_nan=False))
        if row["outcome"] == "reset_unstable":
            continue
        with np.load(folder, allow_pickle=False) as z:
            tr, obs = z["track"], z["observations"]
            delta = np.abs(np.degrees(tr[-1, :5] - stations()[0, :5]))
            returned = row["events"][-1]["phase"] in ("home", "scan_ready") and delta.max() <= 3.0
            assert row["returned"] == returned and row["scans"] * 9 == len(obs)
            np.testing.assert_allclose(row["actual_home_error_deg"], delta, atol=1e-5)
            for i, decision in enumerate(row["decisions"]):
                pred = decision["prediction"]
                states = tr[obs[i * 9 : i * 9 + 9] - 1]
                assert states.shape == (9, 21)
                h = hashlib.sha256()
                views = []
                for state in states:
                    rgb = scene.wrist(state[:6], state[6:13], case["goal"])
                    h.update(rgb)
                    if args.engine in ("balance", "cal"):
                        views.append((state[:6].astype(np.float64), rgb))
                    pixels += 1
                assert h.hexdigest() == pred["rgb_sha256"], (
                    row["id"],
                    i,
                    "Изображения различаются",
                )
                if views:
                    from src.simv4_balance import apply
                    from simv4_bench_service import hash_rgb

                    changed = apply(views)
                    assert hash_rgb(changed) == pred["processed_sha256"]
                    if args.engine == "cal" and "selfcal" in pred:
                        from src.simv4_selfcal import calibrate

                        _, diag = calibrate(changed, SETUP["wrist"])
                        assert json.loads(json.dumps(diag, allow_nan=False)) == pred["selfcal"]
                if i == 0 and "estimate" in pred:
                    loc = pred["estimate"]
                    xy, angle = labels(states[-1, 6:13])
                    if args.engine in ("six", "balance", "cal"):
                        assert loc["pose_model"] == "rgb6-1"
                    errs.append(
                        [
                            1000 * np.linalg.norm(xy[0] - loc["xy"]),
                            abs(
                                np.rad2deg(
                                    (loc["angle"] - angle[0] + np.pi / 2) % np.pi - np.pi / 2
                                )
                            ),
                            1000 * np.linalg.norm(np.array(case["goal"]) - loc["goal"]),
                        ]
                    )
                if "policy_ms" in pred:
                    controls.append(pred["policy_ms"])
    out = dict(
        **summary,
        hashes=digest(d / "run.json"),
        logs=basic["logs_sha256"],
        tracks=basic["tracks_sha256"],
        verified_frames=pixels,
        errors={k: stats(v) for k, v in zip(["object_mm", "axis_deg", "target_mm"], zip(*errs))},
        policy_ms=stats(controls),
        interval95=interval(summary["completed"], summary["n"]),
    )
    save(d / "bench.json", out)
    print(
        "VERIFIED",
        name,
        out["completed"],
        out["completed_full"],
        out["verified_frames"],
        out["outcomes"],
        flush=True,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Включите проверки")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+")
    args = parser.parse_args()
    check(1800, 0, 500, commit=1610)
    from so101_kinematics import SO101Kinematics
    from src.simv4_render import Renderer

    engine = Renderer(SO101Kinematics(), SETUP, fast=True, cache_views=0)
    for name in args.runs:
        if not re.fullmatch("[A-Za-z0-9_-]+", name):
            parser.error("Нужно имя локальной серии")
        verify(name, engine)
