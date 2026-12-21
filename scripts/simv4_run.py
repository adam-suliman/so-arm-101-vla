"""Запуски только в симуляторе. Оценщик отделён от клиентской политики."""

import time
import json
import hashlib
import sys
import numpy as np
from src.simv4_cases import CELL, reset_pose, labels, save, OUT, EXP, ROOT, SETUP, HZ, fingerprint
from src.simv4_action import motion
from src.simv4_score import score, summary
from src.simv4_wrist import stations


def teacher(pose, goal, home, params):
    sys.path.insert(0, str(EXP))
    from teacher_reference import plan_motion

    xy, a = labels(pose)
    params = params.copy()
    correction = params.pop("gravity", 0.0)
    steps = plan_motion(None, CELL, xy[0], [np.cos(a[0]), np.sin(a[0])], goal, start=home, **params)
    keys = np.stack([t["command_rad"] for t in steps])
    if correction:
        from simv4_teacher import compensate

        keys = compensate(keys, correction)
    return keys


def evaluate(sim, args):
    from src.simv4_cases import requested_cases

    all_cases = requested_cases(args)
    directory = OUT / args.run
    directory.mkdir(parents=True, exist_ok=False)
    params = (
        json.loads((EXP / args.params).read_bytes())
        if args.params.endswith(".json")
        else json.loads(args.params)
    )
    from src.simv4_manifest import files

    fingerprints = files(args)
    save(
        directory / "run.json",
        dict(
            args=vars(args),
            cases=all_cases,
            hash=fingerprint(all_cases),
            hz=HZ,
            setup=SETUP,
            cell=CELL,
            files=fingerprints,
        ),
    )
    records = []
    if args.mode == "sector":
        from src.simv4_render import Renderer
        from src.simv4_wrist import _camera, _project
        from src.rabbit_sim import stations as old_stations
        from so101_kinematics import SO101Kinematics

        kinematic = SO101Kinematics()
        renderer = Renderer(kinematic, SETUP, fast=True)
        scanning = old_stations(
            dict(SETUP, scan_extra_deg=[[19, -17, 82, 0, 30], [-26, 32, 82, 0, 30]])
        )
        camera = [
            _camera(kinematic, a + np.deg2rad([0, 1.3, 1.6, 0, 0, 0]), SETUP["wrist"])
            for a in scanning
        ]
        rgbs = []
        inputs = []
        ids = []
        positions = []
        targets = []
    if args.mode == "external":
        assert args.split in ("sector", "pi_val")
        poses = np.load(
            OUT.parent / "rabbit-sim-v4-pi/initial_5.npz"
            if args.split == "pi_val"
            else OUT / "sector24/initial.npz"
        )
        predicted = np.load(ROOT / args.predictions)
        assert (
            list(poses["uid"])
            == list(predicted["uid"])
            == [c.get("original", c["id"]) for c in all_cases]
        )
        assert predicted["key_rad"].shape == (len(all_cases), 8, 6)
        save(
            directory / "external.json",
            dict(
                input=args.predictions,
                sha256=hashlib.sha256((ROOT / args.predictions).read_bytes()).hexdigest(),
            ),
        )
    if args.mode == "learned":
        from src.simv4_render import Renderer
        from src.simv4_action import scan_motion
        from simv4_client import connect
        from so101_kinematics import SO101Kinematics

        renderer = Renderer(SO101Kinematics(), SETUP, fast=True)
        client = connect(args.checkpoint, directory)
        scan_cmd, observations = scan_motion(stations())
        save(
            directory / "policy.json",
            dict(sha256=client.sha, checkpoint=args.checkpoint, views=stations().tolist()),
        )
    home = stations()[0] if args.mode in ("scan", "learned") else stations()[-1]
    started = time.perf_counter()
    with (directory / "episodes.jsonl").open("x", encoding="utf8", buffering=1) as f:
        for index, case in enumerate(all_cases):
            t = time.perf_counter()
            if args.mode == "sector":
                center = np.r_[np.array(case["start"]) * 1000, 18.0]
                aim = [np.linalg.norm(_project(center, c) - [315.0, 235.0]) for c in camera]
                home = scanning[np.argmin(aim)]
            if args.mode == "external":
                home = poses["home"][index]
            original = reset_pose(case)
            initial = sim.reset(original, home, case["goal"])
            delay = 0
            while (
                np.linalg.norm(initial[13:16]) > 0.025 or np.linalg.norm(initial[16:19]) > 0.5
            ) and delay < 90:
                initial = sim.step(np.tile(home, (15, 1)))[-1]
                delay += 15
            row = dict(
                id=case["id"],
                initial=initial.tolist(),
                extra_settle_steps=delay,
                reset_xy_drift_mm=round(
                    float(np.linalg.norm(initial[6:8] - original[:2]) * 1000), 5
                ),
            )
            if np.linalg.norm(initial[13:16]) > 0.025 or np.linalg.norm(initial[16:19]) > 0.5:
                row.update(
                    outcome="reset_unstable",
                    success=False,
                    full=False,
                    wall=round(time.perf_counter() - t, 4),
                )
                f.write(json.dumps(row, allow_nan=False) + "\n")
                records.append(row)
                if args.save_tracks:
                    np.savez(directory / (case["id"] + ".npz"), reset=initial)
                continue
            if args.mode == "sector":
                rgbs.append(renderer.wrist(initial[:6], initial[6:13], case["goal"]))
                inputs.append(initial[:6])
                positions.append(initial[6:13])
                targets.append(home)
                ids.append(case["id"])
                records.append(dict(outcome="observed"))
                print("OBSERVED", case["id"], min(aim), flush=True)
                continue
            if args.mode == "scan":
                from src.simv4_action import scan_motion

                commands, ends = scan_motion(stations())
                track = sim.step(commands)
                scan = track[ends - 1]
                np.savez(
                    directory / (case["id"] + ".npz"),
                    q=scan[:, :6],
                    pose=scan[:, 6:13],
                    goal=case["goal"],
                    commands=commands,
                    track=track,
                    ends=ends,
                )
                print(
                    "SCAN",
                    case["id"],
                    len(track),
                    np.rad2deg(scan[:, :6] - stations()).round(2),
                    flush=True,
                )
                records.append(dict(outcome="scanned"))
                continue
            if args.mode == "learned":
                search = sim.step(scan_cmd)
                views = search[observations - 1]
                frames = [
                    (p[:6].copy(), renderer.wrist(p[:6], p[6:13], case["goal"])) for p in views
                ]
                if index < args.snapshots:
                    np.savez(
                        directory / (case["id"] + "-frames.npz"),
                        q_rad=views[:, :6],
                        rgb=np.stack([v[1] for v in frames]),
                    )
                pred = client.predict(frames)
                row.update(
                    search_steps=len(scan_cmd),
                    prediction=pred,
                    search_max_force_n=float(search[:, 19:].max()),
                    search_drift_mm=float(
                        np.linalg.norm(search[:, 6:9] - initial[6:9], axis=1).max() * 1000
                    ),
                )
            try:
                if args.mode == "teacher":
                    keys = teacher(initial[6:13], case["goal"], home, params)
                elif args.mode == "smooth":
                    from src.simv4_features import spatial
                    from simv4_teacher import anchors

                    xy, a = labels(initial[6:13])
                    keys = anchors(spatial(xy[0], a[0], case["goal"]), **params)[0][0]
                elif args.mode == "external":
                    keys = predicted["key_rad"][index]
                elif args.mode == "learned":
                    if "error" in pred:
                        raise ValueError(pred["error"])
                    keys = np.asarray(pred["actions"], float)
                else:
                    raise NotImplementedError(args.mode)
                start = scan_cmd[-1] if args.mode == "learned" else home
                commands, ends = motion(start, keys)
                if len(commands) + row.get("search_steps", 0) > 75 * HZ:
                    raise ValueError("timeout")
            except ValueError as ex:
                reason = (
                    "no_search" if args.mode == "learned" and "error" in pred else "unreachable"
                )
                row.update(outcome=reason, detail=str(ex), success=False, full=False)
                if args.save_tracks and args.mode == "learned":
                    np.savez(
                        directory / (case["id"] + ".npz"),
                        scan_track=search,
                        scan_commands=scan_cmd,
                        observations=observations,
                    )
            else:
                track = sim.step(commands)
                row.update(score(track, case["goal"]))
                row.update(
                    ends=ends.tolist(),
                    keys=keys.tolist(),
                    forces=track[:, 19:].max(0).tolist(),
                    close=track[ends[2] - 1, :6].tolist(),
                    after=track[-1].tolist(),
                )
                if args.save_tracks:
                    extra = (
                        dict(scan_track=search, scan_commands=scan_cmd, observations=observations)
                        if args.mode == "learned"
                        else {}
                    )
                    np.savez(
                        directory / (case["id"] + ".npz"),
                        commands=commands,
                        track=track,
                        ends=ends,
                        **extra,
                    )
            row["wall"] = round(time.perf_counter() - t, 4)
            print(
                "EP",
                index,
                case["id"],
                row["outcome"],
                row.get("height_mm"),
                row.get("offset_mm"),
                row.get("pair_steps"),
                row["wall"],
                flush=True,
            )
            f.write(json.dumps(row, allow_nan=False) + "\n")
            records.append(row)
            if index % 10 == 0:
                save(directory / "progress.json", summary(records))
    if args.mode == "learned":
        client.close()
    if args.mode == "sector":
        np.savez(directory / "input.npz", rgb=rgbs, q_rad=inputs, uid=ids)
        np.savez(directory / "initial.npz", pose_wxyz=positions, home=targets, uid=ids)
    result = dict(summary(records), wall=time.perf_counter() - started)
    save(directory / "result.json", result)
    print("SIMV4_RESULT", result, flush=True)
