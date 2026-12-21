"""Отделённый инференс 50×6 с памятью обзора. Единственный источник данных контроллера — RGB и q."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
from types import SimpleNamespace

from simv4_budget import ROOT, OUT, check, kit
from simv4_pool import Broker
from simv4_client import SharedClient

sys.path.insert(0, str(ROOT))
import numpy as np
from src.benchmark_sources import matches_source
from src.simv4_cases import SETUP, CELL, HZ, reset_pose, requested_cases, save, fingerprint
from src.simv4_manifest import digest, files
from src.simv4_horizon import ENDS, STEPS, STRIDE, HORIZON as HORIZON, start, move, XT
from src.simv4_action import scan_motion
from src.simv4_features import observed_features
from src.simv4_feedback import home, occupied, path_for_retry
from src.simv4_score import score, summary
from src.simv4_wrist import stations


def read(p):
    return json.loads(p.read_bytes())


def dependencies(a):
    paths = files(SimpleNamespace(mode="wrist", split=a.split, vision="multi-aim"))
    extras = [
        Path(__file__).resolve(),
        ROOT / "src/simv4_feedback.py",
        ROOT / "src/simv4_horizon.py",
        ROOT / "src/simv4_intent.py",
        ROOT / "src/simv4_inner.py",
        ROOT / "experiments/rabbit-sim-v4/inner_train.json",
        ROOT / "experiments/rabbit-sim-v4/inner_aim.json",
        ROOT / "scripts/simv4_pool.py",
        ROOT / "scripts/simv4_native.py",
        ROOT / "scripts/simv4_chunk_model.py",
        ROOT / "scripts/simv4_horizon_model.py",
        ROOT / "scripts/simv4_flow.py",
        OUT / a.checkpoint / "best.safetensors",
        OUT / a.checkpoint / "info.json",
        OUT / a.checkpoint / "result.json",
    ]
    if a.vision == "six":
        extra = files(SimpleNamespace(mode="wrist", vision="yolo-gpu-retry-aim", split=a.split))
        paths.update(extra)
        extras.extend(
            [
                ROOT / "src/simv4_rgb6.py",
                *(ROOT / "outputs/rabbit-sim-v4-rgb6/first").glob("weights.*"),
            ]
        )
    paths.update({p.relative_to(ROOT).as_posix(): digest(p) for p in extras})
    meta = read(OUT / a.checkpoint / "info.json")
    for src, sha in meta["sources"].items():
        if src in paths:
            assert matches_source(src, paths[src], sha), src
    return paths


class Client(SharedClient):
    def step(self, frames):
        q = np.asarray([x[0] for x in frames], dtype="<f8")
        pixels = np.stack([x[1] for x in frames])
        assert len(frames) in (1, 9) and q.shape == (len(frames), 6) and np.isfinite(q).all()
        assert pixels.shape == (len(frames), 480, 640, 3) and pixels.dtype == np.uint8
        self.pipe.send_bytes(q.tobytes())
        self.pipe.send_bytes(pixels.tobytes())
        reply = json.loads(self.pipe.recv_bytes(128 * 1024))
        assert reply["rgb_sha256"] == hashlib.sha256(pixels).hexdigest()
        return reply


class Stream(Broker):
    def _respond(self, pipe):
        from src.simv4_intent import prepare_observation
        from src.simv4_multiface import estimate
        from so101_kinematics import SO101Kinematics
        import cv2

        cv2.setNumThreads(1)
        m = SO101Kinematics()

        def localize(views):
            if self.model.use_six:
                from src.simv4_rgb6 import localizer

                return localizer(m, views, SETUP["wrist"])
            return prepare_observation(estimate(m, views, SETUP["wrist"]), True, True)

        try:
            pipe.send_bytes(json.dumps(dict(sha=self.model.sha, checkpoint=self.name)).encode())
            feats = None
            while True:
                try:
                    states = pipe.recv_bytes(9 * 6 * 8)
                except EOFError:
                    break
                q = np.frombuffer(states, dtype="<f8").reshape(-1, 6)
                size = len(q)
                assert size in (1, 9) and np.isfinite(q).all()
                rgb = np.frombuffer(pipe.recv_bytes(9 * 640 * 480 * 3), np.uint8).reshape(
                    size, 480, 640, 3
                )
                with self.lock:
                    if size == 9:
                        feats = None
                        tick = 0
                        try:
                            loc = localize(list(zip(q, rgb, strict=True)))
                            feats = observed_features(loc)
                            reply = dict(estimate=loc, features=feats.tolist())
                        except (ValueError, RuntimeError) as e:
                            reply = dict(error=str(e))
                    else:
                        assert feats is not None and tick < STEPS
                        reply = self.model.act(q[0], rgb[0].copy(), feats, tick)
                        reply["tick"] = tick
                        tick += STRIDE
                    self.calls += 1
                reply["rgb_sha256"] = hashlib.sha256(rgb).hexdigest()
                pipe.send_bytes(json.dumps(reply, allow_nan=False).encode())
        except Exception as err:
            import traceback

            traceback.print_exc()
            self.errors.append(repr(err))
        finally:
            pipe.close()


def controller(drive, observe, ask, attempts):
    decisions = []
    for number in range(attempts):
        scan, at = scan_motion(stations())
        q = drive(scan, "scan")
        scan_frames = observe(at - 1)
        assert np.array_equal([r[0] for r in scan_frames], q[at - 1])
        proposal = ask(scan_frames)
        decision = dict(scan=proposal, blocks=[], monitor=[])
        decisions.append(decision)
        if "error" in proposal:
            decision["outcome"] = "no_search"
            drive(scan_motion(stations()[::-1])[0], "home")
            break
        plan = start()
        repeat = False
        decision["outcome"] = "end"
        for i in XT:
            pred = ask(observe([-1]))
            assert pred["tick"] == int(i)
            cmd = move(plan, pred.pop("actions"))
            decision["blocks"].append(pred)
            actual = drive(cmd, "predict")
            if i + STRIDE in (ENDS[3], ENDS[4]):
                valid, gap = occupied(actual, cmd)
                decision["monitor"].append(dict(held=valid, gap=gap, at=int(i + STRIDE)))
                if not valid and number + 1 < attempts:
                    decision["outcome"] = "retry"
                    drive(path_for_retry(cmd[-1])[0], "retry")
                    repeat = True
                    break
        if repeat:
            continue
        drive(home(cmd[-1]), "home")
        break
    return decisions


def rollout(sim, case, a, camera, client, folder):
    initial = sim.reset(reset_pose(case), stations()[0], case["goal"])
    events = []
    commands = []
    parts = []
    predictions = []
    ticks = 0

    def drive(cmd, name):
        nonlocal ticks
        measured = sim.step(cmd)
        commands.append(cmd)
        parts.append(measured)
        events.append(dict(name=name, begin=ticks, end=ticks + len(cmd)))
        ticks += len(cmd)
        return measured[:, :6].copy()

    def observe(idx):
        return [(r[:6].copy(), camera.wrist(r[:6], r[6:13], case["goal"])) for r in parts[-1][idx]]

    def ask(frames):
        reply = client.step(frames)
        if "actions" in reply:
            predictions.append(reply["actions"])
        return reply

    decisions = controller(drive, observe, ask, a.attempts)
    track = np.vstack(parts)
    err = np.abs(np.rad2deg(track[-1, :5] - stations()[0, :5]))
    returned = bool(err.max() <= 3.0)
    starts = [e["end"] for e in events if e["name"] == "scan"]
    if decisions[-1]["outcome"] == "no_search":
        metrics = dict(outcome="no_search", success=False, full=False)
    else:
        metrics = score(track[starts[-1] :], case["goal"])
    path = folder / (case["id"] + ".npz")
    np.savez(
        path,
        track=track,
        commands=np.vstack(commands),
        outputs=np.asarray(predictions).reshape(-1, 50, 6),
        initial=initial,
    )
    return dict(
        metrics,
        id=case["id"],
        initial=initial.tolist(),
        track_sha=digest(path),
        scored_seconds=metrics.get("seconds"),
        total_steps=ticks,
        decisions=decisions,
        events=events,
        seconds=ticks / HZ,
        returned=returned,
        home_error_deg=err.tolist(),
        scans=len(starts),
        n_actions=len(predictions),
        eval_from=starts[-1],
        completed=metrics["success"] and returned,
        strict=metrics["full"] and returned,
    )


def stats(rows):
    return dict(
        **summary(rows),
        completed=sum(r["completed"] for r in rows),
        full_cycle=sum(r["strict"] for r in rows),
        returned=sum(r["returned"] for r in rows),
        retry=sum(r["scans"] > 1 for r in rows),
        query_count=sum(r["scans"] + r["n_actions"] for r in rows),
    )


def run(sim, a):
    from so101_kinematics import SO101Kinematics
    from src.simv4_render import Renderer

    d = OUT / a.run
    d.mkdir(exist_ok=False)
    seq = requested_cases(a)
    files = dependencies(a)
    save(
        d / "run.json",
        dict(
            args=vars(a),
            command=sys.argv[1:],
            files=files,
            cases=seq,
            hash=fingerprint(seq),
            setup=SETUP,
            cell=CELL,
            hz=HZ,
        ),
    )
    camera = Renderer(SO101Kinematics(), SETUP, cache_views=0, fast=True)
    client = Client(a.checkpoint)
    rows = []
    try:
        assert client.sha == files["outputs/rabbit-sim-v4/" + a.checkpoint + "/best.safetensors"]
        with (d / "episodes.jsonl").open("x", encoding="utf8", buffering=1) as f:
            for i, case in enumerate(seq):
                t = time.perf_counter()
                record = rollout(sim, case, a, camera, client, d)
                record["wall"] = time.perf_counter() - t
                rows.append(record)
                f.write(json.dumps(record, allow_nan=False) + "\n")
                print(
                    "HORIZON",
                    record["id"],
                    record["outcome"],
                    record["scans"],
                    record["returned"],
                    round(record["wall"], 2),
                    flush=True,
                )
                if not i % 4:
                    save(d / "progress.json", stats(rows))
    finally:
        client.close()
    result = dict(**stats(rows), rows=digest(d / "episodes.jsonl"), spec=digest(d / "run.json"))
    save(d / "result.json", result)
    print("RESULT", result, flush=True)


def parent(a):
    check(6510, 4280, 1500, commit=6260)
    deps = dependencies(a)
    from simv4_horizon_model import Wrist

    model = Wrist(a.checkpoint)
    model.use_six = a.vision == "six"
    server = Stream(model, a.checkpoint)
    try:
        check(3370, 1200, 1050, commit=2020)
        os.environ.update(SIMV4_PIPE=server.path, SIMV4_NONCE=server.auth.hex())
        code = kit(Path(__file__).resolve(), sys.argv[1:])
        d = OUT / a.run
        if code or server.errors or not (d / "result.json").exists():
            raise RuntimeError((code, server.errors, a.run, server.calls))
        assert read(d / "result.json")["query_count"] == server.calls
        assert read(d / "run.json")["files"] == deps
    finally:
        server.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kit", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--run", required=True)
    p.add_argument("--checkpoint", default="horizon-1")
    p.add_argument("--attempts", type=int, default=1, choices=(1, 2))
    p.add_argument("--split", default="dev_anywhere")
    p.add_argument("--begin", type=int, default=450000)
    p.add_argument("--scene", type=float, nargs=5)
    p.add_argument("--vision", choices=("multi", "six"), default="multi")
    p.add_argument("--count", type=int, default=16)
    args = p.parse_args()
    if (
        not __debug__
        or not all(re.fullmatch(r"[a-z0-9_-]+", s) for s in (args.run, args.checkpoint))
        or (OUT / args.run).exists()
        or not 0 <= args.begin <= 1000000 - args.count
        or not 1 <= args.count <= 4096
    ):
        p.error("Проверьте диапазоны и имена")
    os.environ.update(SIMV4_RTX_WHITE="0", NVIDIA_TF32_OVERRIDE="0")
    if not args.kit:
        parent(args)
    else:
        from simv4_physx import Sim, boot

        app = boot()
        try:
            sim = Sim()
            try:
                run(sim, args)
            finally:
                sim.close()
        except BaseException:
            import traceback

            print("HORIZON_KIT_ERROR", traceback.format_exc(), flush=True)
            raise
        finally:
            app.shutdown()
