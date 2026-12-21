"""Пересчёт метрик симуляции по физическим трекам без модели и доступа к оборудованию."""

import sys
from pathlib import Path
import json
import hashlib
import argparse
from math import sqrt
from collections import defaultdict
import numpy as np
from scipy.spatial import ConvexHull

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.simv4_cases import labels, fingerprint, save, vertices, OUT, EXP, CELL, HZ, TABLE, ROOT
from src.simv4_action import scan_motion, motion, LIMITS
from src.simv4_wrist import stations
from src.simv4_score import summary, score


def read(p):
    return json.loads(p.read_bytes())


def hash_file(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def interval(k, n, z=1.959963984540054):
    if not n:
        return None
    v = k / n
    h = z * sqrt(v * (1 - v) / n + z * z / (4 * n * n))
    a = 1 + z * z / n
    return [round(max(0, min(1, (v + z * z / (2 * n) + d * h) / a)) * 100, 3) for d in (-1, 1)]


def stats(x):
    if not len(x):
        return None
    x = np.array(x, dtype=float)
    assert np.isfinite(x).all()
    return {
        key: round(float(z), 5)
        for key, z in zip(
            ("min", "p50", "p90", "p95", "p99", "max"), np.percentile(x, [0, 50, 90, 95, 99, 100])
        )
    }


def rectangle(points, goal):
    # Критерий разделяющей оси проверяет положительное пересечение без функции отсечения.
    xy = points[:, :2] - np.array(goal)
    half = np.asarray(CELL["goal_size_xy_m"]) / 2
    poly = xy[ConvexHull(xy).vertices]
    edge = np.roll(poly, 1, axis=0) - poly
    normals = np.vstack((np.eye(2), np.column_stack((-edge[:, 1], edge[:, 0]))))
    limit = np.abs(normals) @ half
    d = poly @ normals.T
    return bool(((d.min(0) < limit) & (d.max(0) > -limit)).all())


def independent(tr, goal):
    p = vertices(tr[:, 6:13])
    times = np.arange(len(p))
    z = p[:, :, 2].min(1) - TABLE
    a = (z > 0.020) & (tr[:, 19] > 0.005) & (tr[:, 20] > 0.005) & (tr[:, 5] < 0.65)
    streak = times - np.maximum.accumulate(np.where(~a, times, -1))
    lift = bool((streak >= 6).any())
    rest = bool(
        (np.abs(z[-30:]) < 0.008).all()
        and (np.linalg.norm(tr[-30:, 13:16], axis=1) < 0.025).all()
        and (np.linalg.norm(tr[-30:, 16:19], axis=1) < 0.5).all()
        and (tr[-30:, 5] > 0.8).all()
        and (tr[-30:, 19:] < 0.005).all()
    )
    full = bool(
        lift
        and rest
        and (np.abs(p[-30:, :, :2] - goal) <= np.array(CELL["goal_size_xy_m"]) / 2).all()
    )
    ok = bool(lift and rest and (full or all(rectangle(v, goal) for v in p[-30:])))
    return dict(lift=lift, settled=rest, full=full, success=ok), int(streak.max())


def check_decisions(tr, issued, cmd, row, obs, flag):
    """Проиграть контроллер на журнале суставов и сверить все команды и переключения."""
    from src.simv4_feedback import control, test_slip

    scan, idx = scan_motion(stations())
    times = []
    entries = iter(row["events"])
    answers = iter(row["decisions"])
    played = []
    point = 0

    def drive(u, name):
        nonlocal point
        ev = next(entries)
        end = point + len(u)
        assert ev == dict(phase=name, begin=point, end=end)
        np.testing.assert_allclose(u, issued[point:end], atol=1e-6)
        if flag and name == "transfer" and not played:
            u = test_slip(u)
            played.append([point, end])
        np.testing.assert_allclose(u, cmd[point:end], atol=1e-6)
        joints = tr[point:end, :6]
        point = end
        return joints

    def sense():
        times.extend(point + idx)
        drive(scan, "scan")

    replay = control(
        sense,
        drive,
        lambda view: next(answers)["prediction"],
        return_on_miss=row.get("return_on_miss", False),
    )
    assert replay == row["decisions"] and row["intervention"] == played
    assert next(entries, None) is next(answers, None) is None
    assert point == len(cmd) == len(tr)
    np.testing.assert_array_equal(times, obs)
    assert times[-1] == row["eval_from"]


def audit(directory, check_files=False):
    root = Path(directory)
    spec = read(root / "run.json")
    args = spec["args"]
    rows = [json.loads(s) for s in (root / "episodes.jsonl").read_text("utf8").splitlines()]
    n = len(rows)
    series = spec["cases"]
    assert n == args["count"] == len(series)
    from src.simv4_cases import requested_cases
    from types import SimpleNamespace

    assert series == requested_cases(SimpleNamespace(**args))
    assert fingerprint(series) == spec["hash"]
    expected = read(EXP / "benchmark.json")["splits"].get(args["split"])
    if expected and n == expected["count"] and args["begin"] == 0:
        assert spec["hash"] == expected["sha256"]
    if args["split"] in ("test_anywhere", "test_flush"):
        wide = read(EXP / "wide.json")[args["split"]]
        if n == wide["n"] and args["begin"] == 0:
            assert spec["hash"] == wide["sha256"]
    assert [r["id"] for r in rows] == [c["id"] for c in series]
    assert len(set(r["id"] for r in rows)) == n
    assert len(set(c["seed"] for c in series)) == n
    if args["mode"] == "external":
        receipt = read(root / "external.json")
        assert receipt["input"] == args["predictions"]
        source = ROOT / receipt["input"]
        assert hash_file(source) == receipt["sha256"]
        path = (
            OUT.parent / "rabbit-sim-v4-pi/initial_5.npz"
            if args["split"] == "pi_val"
            else OUT / "sector24/initial.npz"
        )
        with np.load(source) as f, np.load(path) as poses:
            assert (
                list(f["uid"]) == list(poses["uid"]) == [c.get("original", c["id"]) for c in series]
            )
            ext_keys, ext_home = f["key_rad"], poses["home"]
            assert ext_keys.shape == (n, 8, 6) and ext_home.shape == (n, 6)
    if check_files:
        for src, digest in spec["files"].items():
            assert hash_file(ROOT / src) == digest, src
    if (root / "policy.json").is_file() and args.get("checkpoint"):
        policy = read(root / "policy.json")
        base = OUT / args["checkpoint"]
        assert hash_file(base / "best.safetensors") == policy["sha256"]
        if (base / "info.json").exists():
            ds = OUT / read(base / "info.json")["config"]["dataset"]
            seeds = {
                x["seed"]
                for split in ("train", "val")
                for x in read(ds / (split + "-scenes.json"))["cases"]
            }
            assert not {c["seed"] for c in series} & seeds
    values = defaultdict(list)
    failures = []
    starts = np.stack([r["initial"] for r in rows])
    xy, a = labels(starts[:, 6:13])
    area = []
    tracks = {}
    physical = dict(free_stable=0, touch=0, full=0, lift_and_touch=0, lift_and_full=0)
    for index, (c, r) in enumerate(zip(series, rows, strict=True)):
        goal = np.array(c["goal"])
        p = root / (c["id"] + ".npz")
        if not r["full"]:
            failures.append(
                dict(
                    id=c["id"],
                    outcome=r["outcome"],
                    reason=r.get("detail"),
                    start=c["start"],
                    yaw=c["yaw"],
                    goal=c["goal"],
                    offset_mm=r.get("offset_mm"),
                    height_mm=r.get("height_mm"),
                )
            )
        if args["mode"] == "external" and r["outcome"] != "reset_unstable":
            # При отклонённой команде движения и трека физики не было.
            try:
                ext_commands, ext_ends = motion(ext_home[index], ext_keys[index])
                if len(ext_commands) > 75 * HZ:
                    raise ValueError("timeout")
            except ValueError as err:
                assert r["outcome"] == "unreachable" and not r["success"] and not r["full"]
                assert not p.exists() and str(err) == r["detail"]
                continue
            assert r["outcome"] != "unreachable"
            np.testing.assert_array_equal(r["keys"], ext_keys[index])
        tracks[p.name] = hash_file(p)
        if r.get("prediction") and "estimate" in r["prediction"]:
            prediction = r["prediction"]
            est = prediction["estimate"]
            values["vision_ms"].append(prediction["vision_ms"])
            values["policy_ms"].append(prediction["policy_ms"])
            values["target_mm"].append(np.linalg.norm(goal - est["goal"]) * 1000)
            values["rabbit_from_initial_mm"].append(np.linalg.norm(xy[index] - est["xy"]) * 1000)
            snap = root / (c["id"] + "-frames.npz")
            if snap.exists():
                with np.load(snap) as f:
                    assert (
                        hashlib.sha256(f["rgb"].tobytes()).hexdigest() == prediction["rgb_sha256"]
                    )
                    assert f["q_rad"].shape == (9, 6)
        with np.load(p) as disk:
            assert all(np.isfinite(x).all() for x in disk.values())
            if "reset_xy_drift_mm" in r:
                values["reset_xy_drift_mm"].append(r["reset_xy_drift_mm"])
            if r["outcome"] == "reset_unstable":
                assert not r["success"] and "reset" in disk
                continue
            steps = 0
            if args["mode"] == "external":
                np.testing.assert_allclose(disk["commands"], ext_commands, atol=1.0e-6)
                np.testing.assert_array_equal(disk["ends"], ext_ends)
            if "scan_track" in disk:
                t = disk["scan_track"]
                cmds, at = scan_motion(stations())
                np.testing.assert_allclose(disk["scan_commands"], cmds, atol=1e-6)
                np.testing.assert_array_equal(disk["observations"], at)
                assert len(t) == len(cmds)
                steps = len(t)
                values["search_grasp_force_n"].append(t[:, 19:].max())
                values["search_3d_motion_mm"].append(
                    np.linalg.norm(t[:, 6:9] - starts[index, 6:9], axis=1).max() * 1000
                )
                if "estimate" in r["prediction"]:
                    # Сопоставляем оценку с позой при передаче управления, включая скольжение
                    # вблизи кромки в течение 6,7 с обзора.
                    est = r["prediction"]["estimate"]
                    center, angle = labels(t[-1, 6:13])
                    values["rabbit_mm"].append(np.linalg.norm(center[0] - est["xy"]) * 1000)
                    values["grasp_angle_deg"].append(
                        abs(np.rad2deg((angle[0] - est["angle"] + np.pi / 2) % np.pi - np.pi / 2))
                    )
                if "track" not in disk:
                    assert r["outcome"] in ("no_search", "unreachable") and not r["success"]
                    continue
                pred = np.asarray(r["prediction"]["actions"])
                np.testing.assert_array_equal(pred, np.array(r["keys"]))
                commands, ends = motion(cmds[-1], pred)
                np.testing.assert_allclose(disk["commands"], commands, atol=1e-6)
                np.testing.assert_array_equal(ends, disk["ends"])
            tr = disk["track"]
            assert 30 < len(tr) == len(disk["commands"])
            assert steps + len(tr) <= HZ * 75
            cmd = disk["commands"]
            assert (cmd >= LIMITS[:, 0] - 0.001).all() and (cmd <= LIMITS[:, 1] + 0.001).all()
            assert np.max(np.abs(np.linalg.norm(tr[:, 9:13], axis=1) - 1)) < 0.001
            if args["mode"] == "feedback":
                check_decisions(tr, disk["issued"], cmd, r, disk["observations"], args["slip"])
                scans = [e for e in r["events"] if e["phase"] == "scan"]
                assert len(scans) == r["scans"] == len(r["decisions"])
                for number, (scan, decision) in enumerate(zip(scans, r["decisions"], strict=True)):
                    pred = decision["prediction"]
                    part = tr[scan["begin"] : scan["end"]]
                    snap = root / (c["id"] + f"-scan{number + 1}.npz")
                    if snap.exists():
                        with np.load(snap) as f:
                            assert (
                                hashlib.sha256(f["rgb"].tobytes()).hexdigest() == pred["rgb_sha256"]
                            )
                            at = scan_motion(stations())[1]
                            np.testing.assert_array_equal(f["q_rad"], part[at - 1, :6])
                    if "estimate" in pred:
                        est = pred["estimate"]
                        center, angle = labels(part[-1, 6:13])
                        prefix = "retry_" if number else ""
                        values[prefix + "vision_ms"].append(pred["vision_ms"])
                        values[prefix + "policy_ms"].append(pred["policy_ms"])
                        values[prefix + "target_mm"].append(
                            np.linalg.norm(goal - est["goal"]) * 1000
                        )
                        values[prefix + "rabbit_mm"].append(
                            np.linalg.norm(center[0] - est["xy"]) * 1000
                        )
                        values[prefix + "grasp_angle_deg"].append(
                            abs(
                                np.rad2deg(
                                    (angle[0] - est["angle"] + np.pi / 2) % np.pi - np.pi / 2
                                )
                            )
                        )
                        values[prefix + "search_grasp_force_n"].append(part[:, 19:].max())
                        origin = tr[scan["begin"] - 1] if scan["begin"] else starts[index]
                        values[prefix + "search_3d_motion_mm"].append(
                            np.linalg.norm(part[:, 6:9] - origin[6:9], axis=1).max() * 1000
                        )
                if r["intervention"]:
                    left, right = r["intervention"][0]
                    ready = tr[left - 6 : left]
                    held = bool(
                        np.all(vertices(ready[:, 6:13])[:, :, 2] > TABLE + 0.020)
                        and np.all(ready[:, 19:] > 0.005)
                        and np.all(ready[:, 5] < 0.65)
                    )
                    free = np.any(np.all(tr[left:right, 19:] < 0.005, axis=1))
                    landed = abs(np.min(vertices(tr[right - 1, 6:13])[:, :, 2]) - TABLE) < 0.015
                    assert bool(held and free and landed) == r["provoked_loss"]
                if "home_tolerance_deg" in r:
                    assert r["home_tolerance_deg"] == 3.0
                    err = np.abs(np.rad2deg(tr[-1, :5] - stations()[0, :5]))
                    np.testing.assert_allclose(err, r["actual_home_error_deg"], atol=1e-5)
                    assert r["returned"] == bool(
                        err.max() <= 3.0 and r["events"][-1]["phase"] in ("home", "scan_ready")
                    )
                    values["home_measured_delta_deg"].append(
                        np.abs(np.rad2deg(tr[-1, :5] - starts[index, :5])).max()
                    )
                if r["returned"]:
                    err = abs(np.degrees(tr[-1, :5] - stations()[0, :5]))
                    np.testing.assert_allclose(err, r["actual_home_error_deg"], atol=1e-5)
                    values["home_max_error_deg"].append(float(err.max()))
                if r["outcome"] in ("no_search", "unreachable"):
                    assert not r["success"]
                    continue
                steps = r["eval_from"]
                tr = tr[steps:]
            measured, streak = independent(tr, goal)
            rebuilt = score(tr, goal)
            # Второй критерий позволяет сравнить модели, обученные открывать захват
            # до разных углов. На последней секунде требуется отсутствие контакта.
            tail = tr[-HZ:]
            points = vertices(tail[:, 6:13])
            stable = bool(
                np.all(np.abs(points[:, :, 2].min(1) - TABLE) < 0.008)
                and np.all(np.linalg.norm(tail[:, 13:16], axis=1) < 0.025)
                and np.all(np.linalg.norm(tail[:, 16:19], axis=1) < 0.5)
                and np.all(tail[:, 19:21] < 0.005)
            )
            all_in = bool(
                stable
                and np.all(np.abs(points[:, :, :2] - goal) <= np.array(CELL["goal_size_xy_m"]) / 2)
            )
            contact = bool(stable and (all_in or all(rectangle(pts, goal) for pts in points)))
            physical["free_stable"] += int(stable)
            physical["touch"] += int(contact)
            physical["full"] += int(all_in)
            physical["lift_and_touch"] += int(contact and measured["lift"])
            physical["lift_and_full"] += int(all_in and measured["lift"])
            for k, v in measured.items():
                assert v == r[k] == rebuilt[k], (c["id"], k, v, r[k])
            assert rebuilt["outcome"] == r["outcome"]
            for key, val in (
                ("continuous_lift_s", streak / HZ),
                ("sim_seconds", (steps + len(tr)) / HZ),
                ("achieved_height_mm", rebuilt["height_mm"]),
                ("distance_mm", rebuilt["distance_mm"]),
                ("margin_mm", rebuilt["margin_mm"]),
                ("wall_sec", r.get("wall", 0)),
            ):
                values[key].append(val)
            if r["success"]:
                values["success_distance_mm"].append(rebuilt["distance_mm"])
        # Пространственное покрытие по положению фигурки и цели.
        area.append([*c["start"], *c["goal"], c["yaw"]])
    report = summary(rows)
    result = read(root / "result.json")
    for key, val in report.items():
        assert result[key] == val
    if args["mode"] == "feedback":
        recovery = {
            k: sum(bool(pred(r)) for r in rows)
            for k, pred in {
                "retried": lambda r: r.get("scans", 0) > 1,
                "recovered": lambda r: r.get("scans", 0) > 1 and r["success"],
                "first_success": lambda r: r.get("scans") == 1 and r["success"],
                "actual_losses": lambda r: r.get("provoked_loss"),
                "returned": lambda r: r.get("returned"),
                "recovered_after_forced": lambda r: (
                    r.get("provoked_loss") and r.get("scans", 0) > 1 and r["success"]
                ),
            }.items()
        }
        assert all(result[k] == v for k, v in recovery.items())
        report.update(recovery=recovery)
    report.update(
        split=args["split"],
        run=root.name,
        mode=args["mode"],
        wall=result["wall"],
        cases=spec["hash"],
        metrics={k: stats(v) for k, v in values.items()},
        failures=failures,
        rates={
            k: dict(n=report[k], percent=round(report[k] * 100 / n, 3), ci95=interval(report[k], n))
            for k in ["contact", "lift", "success", "full"]
        },
        independent_of_open_angle=physical,
        tracks_sha256=fingerprint(tracks),
        logs_sha256=hash_file(root / "episodes.jsonl"),
    )
    save(root / "tracks.json", tracks)
    save(root / "audit.json", report)
    print(root.name, report["rates"], {k: v for k, v in report["outcomes"].items()})
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", nargs="+")
    p.add_argument("--check-files", action="store_true")
    args = p.parse_args()
    for run in args.run:
        audit(OUT / run, args.check_files)


if __name__ == "__main__":
    main()
