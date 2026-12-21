"""Пересчёт показателей падения и переноса по трекам, без Kit, GPU или загрузки политики."""

import argparse
import hashlib
import json
import os
from types import SimpleNamespace

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "PXR_WORK_THREAD_LIMIT"):
    os.environ[name] = "1"

from simv4_tumble import OUT, MODEL, SPLITS, frozen, release_pose, dependencies, describe, totals
import numpy as np
from simv4_audit import check_decisions, independent, interval, read, stats
from src.simv4_cases import CELL, TABLE, SETUP, HZ, vertices, fingerprint, save
from src.simv4_manifest import digest
from src.simv4_wrist import stations
from src.simv4_score import score


def audit_drop(case, row, pose, tr):
    """Проверять первый момент покоя за всё падение независимо от остановки симулятора."""
    assert tr.shape == (row["drop_steps"], 21) and 30 <= len(tr) <= 180 and len(tr) % 15 == 0
    assert np.isfinite(tr).all() and np.isfinite(pose).all()
    np.testing.assert_allclose(pose, release_pose(case), rtol=0, atol=1.0e-12)
    xyz = vertices(pose)[0]
    np.testing.assert_allclose((xyz.min(0) + xyz.max(0))[:2] / 2, case["start"], atol=1.0e-12)
    assert abs(xyz[:, 2].min() - TABLE - case["clearance_m"]) < 1.0e-12
    z = vertices(tr[:, 6:13])[:, :, 2].min(1) - TABLE
    still = (np.linalg.norm(tr[:, 13:16], axis=1) < 0.025) & (
        np.linalg.norm(tr[:, 16:19], axis=1) < 0.5
    )
    ready = (
        np.convolve((still & (np.abs(z) < 0.008)).astype(int), np.ones(HZ, int), "valid")[::15]
        == HZ
    )
    assert not ready[:-1].any() and (ready[-1] or len(tr) == 180)
    assert row["reset_unstable"] == (not ready[-1])
    np.testing.assert_array_equal(tr[-1], row["initial"])
    for key, value in describe(case, tr).items():
        if isinstance(value, (float, list)):
            np.testing.assert_allclose(row[key], value, rtol=0, atol=1.0e-8)
        else:
            assert row[key] == value, (row["id"], key)
    return bool(ready[-1] and not row["reset_outside"])


def audit_episode(case, row, log, folder, renderer=None):
    tr, obs = log["track"], log["observations"]
    assert tr.shape == (row["total_steps"], 21) and len(tr) <= HZ * 75
    assert all(np.isfinite(x).all() for x in log.values())
    assert len(obs) == 9 * row["scans"] == 9 * len(row["decisions"])
    assert row["return_on_miss"] and not row["intervention"] and row["home_tolerance_deg"] == 3.0
    np.testing.assert_array_equal(log["ends"], [e["end"] for e in row["events"]])
    check_decisions(tr, log["issued"], log["commands"], row, obs, False)
    err = np.abs(np.degrees(tr[-1, :5] - stations()[0, :5]))
    np.testing.assert_allclose(err, row["actual_home_error_deg"], atol=1.0e-5)
    np.testing.assert_allclose(np.degrees(tr[-1, :6]), row["final_q_deg"], atol=2.0e-5)
    assert row["returned"] == bool(
        row["events"][-1]["phase"] in ("home", "scan_ready") and err.max() <= 3.0
    )
    assert row["recovered"] == (row["success"] and row["scans"] == 2)
    for i, attempt in enumerate(row["decisions"]):
        pred = attempt["prediction"]
        if "actions" in pred:
            assert "yolo_bbox" in pred["estimate"]
        states = tr[obs[9 * i : 9 * i + 9] - 1]
        snap = folder / (case["id"] + f"-scan{i + 1}.npz")
        if snap.exists():
            with np.load(snap, allow_pickle=False) as data:
                np.testing.assert_array_equal(data["q_rad"], states[:, :6])
                assert hashlib.sha256(data["rgb"].tobytes()).hexdigest() == pred["rgb_sha256"]
        if renderer is not None:
            h = hashlib.sha256()
            for state in states:
                h.update(renderer.wrist(state[:6], state[6:13], case["goal"]))
            assert h.hexdigest() == pred["rgb_sha256"], (case["id"], i, "RGB")
    reason = row["decisions"][-1]["reason"]
    if reason in ("no_search", "unreachable"):
        assert row["outcome"] == reason and not row["success"] and not row["full"]
    else:
        segment = tr[row["eval_from"] :]
        measured, _ = independent(segment, case["goal"])
        rebuilt = score(segment, case["goal"])
        for key, value in {**rebuilt, **measured}.items():
            if key in measured:
                assert measured[key] == rebuilt[key]
            if isinstance(value, (float, list)):
                np.testing.assert_allclose(row[key], value, rtol=0, atol=0.001)
            else:
                assert row[key] == value, (case["id"], key)


def report(rows):
    ans = totals(rows)
    n = len(rows)
    keys = ("success", "full", "returned", "completed", "completed_full")
    ans["rates"] = {
        key: dict(
            n=ans[key], total=n, percent=round(100 * ans[key] / n, 3), ci95=interval(ans[key], n)
        )
        for key in keys
    }
    ans["drift_mm"] = stats([r["reset_xy_drift_mm"] for r in rows])
    ans["failures"] = [
        dict(id=r["id"], outcome=r["outcome"], returned=r["returned"])
        for r in rows
        if not (r["success"] and r["returned"])
    ]
    return ans


def audit(folder, renderer=None):
    spec = read(folder / "run.json")
    args = SimpleNamespace(**spec["args"])
    assert all(getattr(args, k) == v for k, v in MODEL.items())
    assert (
        args.run == folder.name
        and spec["hz"] == HZ
        and spec["cell"] == CELL
        and spec["setup"] == SETUP
    )
    cases = frozen(args.split, args.begin, args.count)
    assert spec["cases"] == cases and spec["hash"] == fingerprint(cases)
    assert dependencies(args) == spec["files"]
    receipt = read(folder / "policy.json")
    assert receipt["sha256"] == spec["files"]["outputs/rabbit-sim-v4/key4/best.safetensors"]
    assert receipt["checkpoint"] == args.checkpoint
    np.testing.assert_allclose(receipt["views"], stations(), atol=1.0e-8)
    result = read(folder / "result.json")
    assert digest(folder / "episodes.jsonl") == result["logs_sha256"]
    rows = [json.loads(line) for line in (folder / "episodes.jsonl").read_bytes().splitlines()]
    assert [r["id"] for r in rows] == [c["id"] for c in cases]
    tracks = {}
    for case, row in zip(cases, rows, strict=True):
        key = row["id"] + ".npz"
        for kind, path in (("track", key), ("drop", "drops/" + key)):
            tracks[path] = digest(folder / path)
            assert tracks[path] == row[kind + "_sha256"]
        with (
            np.load(folder / "drops" / key, allow_pickle=False) as drop,
            np.load(folder / key, allow_pickle=False) as z,
        ):
            if audit_drop(case, row, drop["pose"], drop["track"]):
                audit_episode(case, row, z, folder, renderer)
            else:
                assert z.files == ["reset"]
                np.testing.assert_array_equal(z["reset"], row["initial"])
    assert all(result[k] == v for k, v in totals(rows).items())
    output = dict(
        report(rows),
        split=args.split,
        run=args.run,
        cases=spec["hash"],
        rgb_replayed=renderer is not None,
        tracks_sha256=fingerprint(tracks),
        logs_sha256=result["logs_sha256"],
        files=fingerprint(spec["files"]),
    )
    save(folder / "tracks.json", tracks)
    save(folder / "audit.json", output)
    print("AUDIT", args.run, output["rates"]["completed"], output["outcomes"], flush=True)
    return args, rows, output["files"]


def main():
    if not __debug__:
        raise RuntimeError("Не используйте -O для аудита")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", nargs="+")
    p.add_argument(
        "--rgb",
        action="store_true",
        help="Сверить SHA-256 всех входных изображений с повторным рендером",
    )
    args = p.parse_args()
    renderer = None
    if args.rgb:
        from so101_kinematics import SO101Kinematics
        from src.simv4_render import Renderer

        renderer = Renderer(SO101Kinematics(), SETUP, fast=True, cache_views=0)
    parts = []
    for run in args.run:
        folder = (OUT / run).resolve()
        if folder.parent != OUT.resolve():
            p.error("Ожидается короткое имя прогона")
        parts.append(audit(folder, renderer))
    if len(parts) > 1:
        split = parts[0][0].split
        assert len({(a.split, sha) for a, _, sha in parts}) == 1
        rows = [row for _, subset, _ in sorted(parts, key=lambda x: x[0].begin) for row in subset]
        assert [r["id"] for r in rows] == [c["id"] for c in frozen(split, 0, SPLITS[split][1])]
        combined = dict(report(rows), split=split, parts=args.run, rgb_replayed=args.rgb)
        save(OUT / args.run[0] / "combined-audit.json", combined)
        print("COMBINED", split, combined["rates"]["completed"], combined["outcomes"])


if __name__ == "__main__":
    main()
