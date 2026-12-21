"""Изолированная оценка сменного зрения или политики в исходной сцене Isaac PhysX."""

from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import re
import sys
import time

from simv4_budget import ROOT, OUT, check, kit
from simv4_physx import Sim, boot

sys.path.insert(0, str(ROOT))
if "--kit" not in sys.argv:
    sys.path.append(str(ROOT / ".cache/simv4-extra"))
from src.simv4_cases import SETUP, CELL, HZ, fingerprint, save, requested_cases, reset_pose
from src.simv4_manifest import digest, files

EFFECTS = ("clean", "light", "camera", "combined", "noise", "translate", "rotate")
LEVELS = ("mild", "strong")


def render_for(base, case, args):
    if args.effect == "clean":
        return base, {}
    from src.simv4_appearance import PerturbedRenderer, sample

    params = sample(case["seed"], level=args.level, mode=args.effect)
    return PerturbedRenderer(base, params), params.as_dict()


def hashes(args):
    paths = files(args)
    extra = [
        Path(__file__).resolve(),
        ROOT / "scripts/simv4_audit.py",
        ROOT / "scripts/simv4_bench_audit.py",
        OUT / args.checkpoint / "best.safetensors",
    ]
    if args.effect != "clean":
        extra.append(ROOT / "src/simv4_appearance.py")
    if args.engine in ("base", "six", "balance", "cal"):
        extra.extend(
            [
                ROOT / "scripts/simv4_six.py",
                ROOT / "scripts/simv4_graph_service.py",
                ROOT / "scripts/simv4_graph.py",
                OUT / "graph4b/verification.json",
            ]
        )
        if args.engine != "base":
            weights = ROOT / "outputs/rabbit-sim-v4-rgb6/first/weights.npz"
            extra.extend([ROOT / "src/simv4_rgb6.py", weights, weights.with_suffix(".json")])
        if args.engine in ("balance", "cal"):
            extra.extend([ROOT / "src/simv4_balance.py", ROOT / "scripts/simv4_bench_service.py"])
        if args.engine == "cal":
            from simv4_bench_service import calibration_files

            extra.extend(calibration_files())
    if args.engine == "custom":
        extra.append(ROOT / "scripts" / (args.plugin + ".py"))
    for p in extra:
        paths[p.relative_to(ROOT).as_posix()] = digest(p)
    return paths


def totals(rows):
    from src.simv4_score import summary

    out = summary(rows)
    out.update(
        retried=sum(r.get("scans", 0) > 1 for r in rows),
        recovered=sum(r.get("recovered", False) for r in rows),
        actual_losses=0,
        returned=sum(r.get("returned", False) for r in rows),
        first_success=sum(r.get("scans") == 1 and r["success"] for r in rows),
        recovered_after_forced=0,
        completed=sum(r["success"] and r.get("returned", False) for r in rows),
        completed_full=sum(r["full"] and r.get("returned", False) for r in rows),
    )
    return out


def physical(sim, args):
    import numpy as np
    from so101_kinematics import SO101Kinematics
    from simv4_feedback_run import Episode
    from simv4_client import connect
    from src.simv4_render import Renderer
    from src.simv4_wrist import stations

    d = OUT / args.run
    d.mkdir(exist_ok=False)
    seq = requested_cases(args)
    spec = hashes(args)
    save(
        d / "run.json",
        dict(
            args=vars(args),
            cases=seq,
            hash=fingerprint(seq),
            hz=HZ,
            setup=SETUP,
            cell=CELL,
            files=spec,
            command=sys.argv[1:],
        ),
    )
    base = Renderer(SO101Kinematics(), SETUP, fast=True)
    client = connect(args.checkpoint, d)
    assert client.sha == spec["outputs/rabbit-sim-v4/" + args.checkpoint + "/best.safetensors"]
    save(
        d / "policy.json",
        dict(
            checkpoint=args.checkpoint,
            sha256=client.sha,
            views=stations().tolist(),
            engine=args.engine,
        ),
    )
    started = time.perf_counter()
    rows = []
    try:
        with (d / "episodes.jsonl").open("x", encoding="utf8", buffering=1) as f:
            for index, case in enumerate(seq):
                t = time.perf_counter()
                original = reset_pose(case)
                state = sim.reset(original, stations()[0], case["goal"])
                wait = 0

                def ready(x):
                    return np.linalg.norm(x[13:16]) <= 0.025 and np.linalg.norm(x[16:19]) <= 0.5

                while not ready(state) and wait < 90:
                    state = sim.step(np.tile(stations()[0], (15, 1)))[-1]
                    wait += 15
                renderer, params = render_for(base, case, args)
                row = dict(
                    id=case["id"],
                    initial=state.tolist(),
                    extra_settle_steps=wait,
                    conditions=params,
                    reset_xy_drift_mm=float(np.linalg.norm(state[6:8] - original[:2]) * 1000),
                )
                if not ready(state):
                    row.update(outcome="reset_unstable", success=False, full=False)
                    np.savez(d / (case["id"] + ".npz"), reset=state)
                else:
                    ep = Episode(sim, renderer, case, d, index < args.snapshots, False)
                    row.update(ep.evaluate(client, True))
                row["wall"] = time.perf_counter() - t
                row["track_sha256"] = digest(d / (case["id"] + ".npz"))
                f.write(json.dumps(row, allow_nan=False) + "\n")
                rows.append(row)
                if index % 10 == 0:
                    result = totals(rows)
                    save(d / "progress.json", result)
                    print(
                        "BENCH",
                        args.run,
                        index + 1,
                        result["completed"],
                        result["completed_full"],
                        flush=True,
                    )
    finally:
        client.close()
    result = dict(
        totals(rows), wall=time.perf_counter() - started, logs_sha256=digest(d / "episodes.jsonl")
    )
    save(d / "result.json", result)
    print("BENCH_DONE", args.run, result, flush=True)


def parent(args):
    from simv4_pool import Broker

    check(6600, 4450, 1500, commit=6150)
    spec = hashes(args)
    d = OUT / args.run
    server = None
    try:
        if args.engine in ("base", "six"):
            from simv4_six import Service

            model = Service(args.engine)
        elif args.engine in ("balance", "cal"):
            from simv4_bench_service import Service

            model = Service(args.engine)
        elif args.engine == "custom":
            from importlib import import_module

            model = import_module(args.plugin).Service(args.checkpoint)
        else:
            model = None
        if model is not None:
            server = Broker(model, args.checkpoint)
            os.environ.update(SIMV4_PIPE=server.path, SIMV4_NONCE=server.auth.hex())
            check(3450, 1450, 1150, commit=1790)
        code = kit(Path(__file__).resolve(), sys.argv[1:])
        if code or (server and server.errors) or not (d / "result.json").exists():
            raise RuntimeError((args.run, code, server.errors if server else "see Kit log"))
        run = json.loads((d / "run.json").read_bytes())
        assert run["files"] == spec == hashes(args)
        if server:
            rows = [json.loads(b) for b in (d / "episodes.jsonl").read_bytes().splitlines()]
            assert server.calls == sum(row.get("scans", 0) for row in rows)
    finally:
        if server:
            server.close()


def main():
    if not __debug__:
        raise RuntimeError("Не используйте флаг -O")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kit", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--run", required=True)
    p.add_argument("--effect", choices=EFFECTS, default="clean")
    p.add_argument("--level", choices=LEVELS, default="mild")
    p.add_argument("--split", default="dev_anywhere")
    p.add_argument("--begin", type=int, default=142000)
    p.add_argument("--count", type=int, default=48)
    p.add_argument("--snapshots", type=int, default=2)
    p.add_argument(
        "--engine", choices=("base", "six", "marks", "balance", "cal", "custom"), default="base"
    )
    p.add_argument("--plugin", default="")
    p.add_argument("--checkpoint", default="key4")
    p.set_defaults(mode="feedback", slip=False, save_tracks=True, scene=None)
    args = p.parse_args()
    if not re.fullmatch("[A-Za-z0-9_-]+", args.run) or (OUT / args.run).exists():
        p.error("Выберите новое имя")
    if not re.fullmatch("[A-Za-z0-9_-]+", args.checkpoint):
        p.error("Нужен локальный адаптер")
    if not 1 <= args.count <= 4096 or args.begin < 0 or args.snapshots < 0:
        p.error("Проверьте диапазон")
    if args.engine == "custom":
        if not re.fullmatch("simv4_[a-z0-9_]+", args.plugin):
            p.error("Нужен модуль симулятора")
    elif args.plugin or args.checkpoint != "key4":
        p.error("Требуется --engine custom")
    args.vision = {"marks": "landmarks-aim", "custom": "wrist"}.get(
        args.engine, "yolo-gpu-retry-aim"
    )
    os.environ.update(SIMV4_RTX_WHITE="0", SIMV4_VISION=args.vision, NVIDIA_TF32_OVERRIDE="0")
    if not args.kit:
        if "SIMV4_PIPE" in os.environ:
            raise RuntimeError("Нужен собственный канал")
        return parent(args)
    if (args.engine != "marks") != ("SIMV4_PIPE" in os.environ):
        raise ValueError("Канал не совпадает")
    app = boot()
    try:
        sim = Sim()
        try:
            physical(sim, args)
        finally:
            sim.close()
    finally:
        app.shutdown()


if __name__ == "__main__":
    main()
