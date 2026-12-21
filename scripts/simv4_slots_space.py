"""Испытание SmolVLA 50×6 в сложных расстановках. Только виртуальный SO-101."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import sys
import time
from types import SimpleNamespace

from simv4_budget import check, kit, ROOT, OUT

sys.path.insert(0, str(ROOT))
import numpy as np
import simv4_adaptive as kinds
import simv4_horizon_run as control
from simv4_slots_run import dependency_set, Ensemble
from simv4_horizon_run import digest, read, save, fingerprint
from simv4_protocol import seal
from src.benchmark_sources import matches_files, matches_fingerprint
from src.simv4_cases import EXP, HZ, CELL, SETUP
from src.simv4_square import sequence as square_sequence
from src.simv4_wrist import stations

PREVIOUS = EXP / "slots-space-plan.json"
P = EXP / "slots-space-v2-plan.json"
B = EXP / "slots-choice.json"
L = EXP / "slots-space-lock.json"
HERE = Path(__file__).resolve()
PREFIX = "tempo-slots-space-"
# The three middle groups match the independent adaptive runs by seed.
# The two groups at the end use the *same* square definitions for a paired test.
SETS = {
    "sides": ("sides_test", 641000, 256, None),
    "field": ("test_anywhere", 178000, 512, "ad-final-field"),
    "flush": ("test_flush", 178000, 384, "ad-final-flush"),
    "drop": ("test_drop", 178000, 512, "ad-final-drop"),
    "edge": ("square_edge", 0, 256, "square-edge"),
    "near": ("square_near", 0, 128, "square-near"),
}
DEV = {"pilot": ("square_pilot", 0, 8, None), "fall": ("dev_drop", 433000, 4, None)}


def source_files():
    keys = [
        HERE,
        HERE.with_name("simv4_slots_space_audit.py"),
        HERE.with_name("simv4_horizon_run.py"),
        HERE.with_name("simv4_horizon_audit.py"),
        HERE.with_name("simv4_audit.py"),
        HERE.with_name("simv4_adaptive.py"),
        HERE.with_name("simv4_tumble.py"),
        ROOT / "src/simv4_support.py",
        EXP / "supports.json",
        ROOT / "src/simv4_square.py",
        EXP.parent / "rabbit-sim-v4-square/protocol.json",
        EXP / "slots-protocol.json",
    ]
    return {**dependency_set(), **{p.relative_to(ROOT).as_posix(): digest(p) for p in keys}}


def scenes(a):
    if a.split.startswith("square_"):
        name = a.split.removeprefix("square_")
        rows = square_sequence(name)
        preset = read(EXP.parent / "rabbit-sim-v4-square/protocol.json")["sets"][name]
        assert fingerprint(rows) == preset["sha256"]
    else:
        rows = kinds.scenes(a)
    assert len(rows) == a.count and len({row["id"] for row in rows}) == len(rows)
    return rows


def distribution(group):
    split, begin, count, ref = (SETS | DEV)[group]
    return SimpleNamespace(
        group=group,
        run=PREFIX + group + ("-v2" if group in DEV else ""),
        split=split,
        begin=begin,
        count=count,
        scene=None,
        paired=ref,
    )


def plan():
    info = {}
    seen = set()
    for group in (*DEV, *SETS):
        a = distribution(group)
        rows = scenes(a)
        ids = {r["seed"] for r in rows}
        assert len(ids) == len(rows) and not seen & ids
        seen.update(ids)
        info[group] = dict(**vars(a), fingerprint=fingerprint(rows), first=min(ids), last=max(ids))
        if not P.exists():
            assert not (OUT / a.run).exists()
    for dataset in ("horizon-1024", "horizon-jitter"):
        folder = OUT / dataset
        for key in ("train", "edges", "val"):
            path = folder / (key + ".jsonl")
            if path.is_file():
                for line in path.read_bytes().splitlines():
                    assert json.loads(line)["case"]["seed"] not in seen
    assert sum(info[k]["count"] for k in SETS) == 2048
    previous = read(PREVIOUS)
    assert (
        digest(EXP / "archive/slots-space-pilot-v1.py")
        == previous["sources"]["scripts/simv4_slots_space.py"]
    )
    assert all(v["fingerprint"] == previous["groups"][k]["fingerprint"] for k, v in info.items())
    assert all(info[k] == previous["groups"][k] for k in SETS)
    return dict(
        schema="slots-space-2",
        groups=info,
        sources=source_files(),
        previous=digest(PREVIOUS),
        revision="The pilot did not expose Sim.drop. Use the original DropSim for falling starts. "
        "Scene IDs, sampler, controller, model selection rule, physics and metrics unchanged.",
        policy="Use the checkpoint, mixing window and growth fixed by slots-choice. Use YOLO and six possible "
        "resting faces on all nine views, up to two attempts with unchanged occupancy checks. "
        "Only RGB, measured joints, task, elapsed steps and the memory of this search reach SmolVLA.",
        count="2048 episodes, every seed counted including any reset or search failure. "
        "Field/flush/drop/edge/near are paired by starting scene with the corresponding key4 test. "
        "No shift, manual intervention, adapter refitting or filtering of trajectories.",
        endpoint="At least six consecutive two-jaw ticks above 20 mm, release, settled overlap in final second "
        "and return. Also report full containment. No retry across episode boundaries.",
    )


def model_options():
    entry = read(B)
    assert entry["lock"] == digest(EXP / "slots-protocol.json")
    opt = entry["chosen"]["options"]
    path = OUT / opt["checkpoint"]
    assert (
        opt["model"]
        == digest(path / "best.safetensors")
        == read(path / "result.json")["weights_sha256"]
    )
    return dict(checkpoint=opt["checkpoint"], windows=opt["windows"], growth=opt["growth"])


def options(group, *, demo=None):
    a = distribution(group) if demo is None else demo
    chosen = (
        model_options() if group not in DEV else dict(checkpoint="slots-1", windows=1, growth=0.0)
    )
    return SimpleNamespace(**vars(a), **chosen, vision="six", attempts=2, kit=True)


def freeze():
    assert read(P) == plan()
    paths = {}
    for g in SETS:
        a = options(g)
        if not L.exists():
            assert not (OUT / a.run).exists()
        paths[g] = fingerprint(control.dependencies(a))
    return dict(
        schema="slots-space-selection-1",
        plan=digest(P),
        selection=digest(B),
        options=model_options(),
        runtime=paths,
    )


def verify(a):
    meta = read(P)
    assert matches_files(source_files(), meta["sources"])
    assert a.vision == "six" and a.attempts == 2 and a.kit
    rows = scenes(a)
    if a.group != "demo":
        assert vars(a) == vars(options(a.group))
        assert fingerprint(rows) == meta["groups"][a.group]["fingerprint"]
    else:
        assert a.split in ("demo_drop", "sides_demo")
        assert 1 <= a.count <= 4096 and 0 <= a.begin <= 1000000 - a.count
        assert re.fullmatch(PREFIX + "demo-[0-9a-f-]+", a.run)
        exp = dict(
            group="demo",
            run=a.run,
            split=a.split,
            count=a.count,
            begin=a.begin,
            scene=None,
            paired=None,
        )
        assert vars(a) == vars(options("demo", demo=SimpleNamespace(**exp)))
    inputs = control.dependencies(a)
    if a.group not in DEV:
        frozen = read(L)
        key = a.group if a.group != "demo" else "sides" if a.split == "sides_demo" else "drop"
        assert frozen["plan"] == digest(P) and frozen["selection"] == digest(B)
        assert frozen["options"] == model_options() and matches_fingerprint(
            inputs, frozen["runtime"][key]
        )
    return rows, inputs


def trial(sim, case, a, camera, client, folder):
    if a.split not in kinds.SETTLE_ID:
        return control.rollout(sim, case, a, camera, client, folder)
    origin = kinds.drop.release_pose(case)
    measured = sim.drop(origin, stations()[0], case["goal"])
    path = folder / "drops" / (case["id"] + ".npz")
    np.savez(path, pose=origin, track=measured)
    landing = kinds.drop.describe(case, measured)
    if "outcome" in landing:
        dst = folder / path.name
        np.savez(dst, initial=measured[-1])
        row = dict(
            landing,
            track_sha=digest(dst),
            completed=False,
            strict=False,
            n_actions=0,
            seconds=0.0,
            events=[],
            decisions=[],
            total_steps=0,
        )
    else:
        # No second placement. The first measurement is exactly the end of the drop.
        physical = kinds.ContinueScene(sim, measured[-1])
        row = control.rollout(physical, dict(case, yaw=0.0), a, camera, client, folder)
        assert physical.state is None and landing["initial"] == row["initial"]
        row.update(landing)
    row["drop_sha256"] = digest(path)
    return row


def run(sim, a):
    from so101_kinematics import SO101Kinematics
    from src.simv4_render import Renderer

    rows, files = verify(a)
    d = OUT / a.run
    d.mkdir(exist_ok=False)
    if a.split in kinds.SETTLE_ID:
        (d / "drops").mkdir()
    save(
        d / "run.json",
        dict(
            args=vars(a),
            files=files,
            hash=fingerprint(rows),
            cases=rows,
            setup=SETUP,
            cell=CELL,
            hz=HZ,
            command=sys.argv[1:],
            plan=digest(P),
            lock=None if a.group in DEV else digest(L),
        ),
    )
    cam = Renderer(SO101Kinematics(), SETUP, cache_views=0, fast=True)
    client = control.Client(a.checkpoint)
    results = []
    try:
        assert client.sha == digest(OUT / a.checkpoint / "best.safetensors")
        with (d / "episodes.jsonl").open("x", encoding="utf8", buffering=1) as stream:
            for i, case in enumerate(rows):
                stamp = time.perf_counter()
                row = trial(sim, case, a, cam, client, d)
                row["wall"] = time.perf_counter() - stamp
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                results.append(row)
                print(
                    "HORIZON",
                    i + 1,
                    row["id"],
                    row["outcome"],
                    row["scans"],
                    row["returned"],
                    round(row["wall"], 2),
                    flush=True,
                )
                if not i % 8:
                    save(d / "progress.json", control.stats(results))
    finally:
        client.close()
    summary = dict(
        **control.stats(results), spec=digest(d / "run.json"), rows=digest(d / "episodes.jsonl")
    )
    save(d / "result.json", summary)
    print("RESULT", summary, flush=True)


def parent(a):
    check(7080, 4590, 1600 + a.count * 4, commit=6680)
    path = OUT / a.run
    if path.exists():
        raise FileExistsError(path)
    seq, inputs = verify(a)
    from simv4_slots_model import Wrist

    predictor = Ensemble(Wrist(a.checkpoint), a)
    server = control.Stream(predictor, a.checkpoint)
    try:
        check(3400, 1100, 1030, commit=2160)
        os.environ.update(SIMV4_PIPE=server.path, SIMV4_NONCE=server.auth.hex())
        code = kit(HERE, sys.argv[1:])
        if code or server.errors or not (path / "result.json").is_file():
            raise RuntimeError((code, server.errors, server.calls))
        result = read(path / "result.json")
        spec = read(path / "run.json")
        assert spec["files"] == inputs and spec["cases"] == seq and spec["args"] == vars(a)
        assert result["query_count"] == server.calls and inputs == control.dependencies(a)
        save(
            path / "execution.json",
            dict(
                calls=server.calls,
                files=source_files(),
                result=digest(path / "result.json"),
                model=predictor.sha,
                params=vars(a),
                command=sys.argv[1:],
            ),
        )
    finally:
        server.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kit", action="store_true", help=argparse.SUPPRESS)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--plan", action="store_true")
    g.add_argument("--freeze", action="store_true")
    g.add_argument("--run", choices=[*DEV, *SETS])
    g.add_argument("--demo", choices=["demo_drop", "sides_demo"])
    p.add_argument("--name")
    p.add_argument("--count", type=int)
    p.add_argument("--begin", type=int)
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Нужны проверки")
    os.environ.update(SIMV4_RTX_WHITE="0", NVIDIA_TF32_OVERRIDE="0")
    if args.plan or args.freeze:
        check(3250, 0, 210, commit=2540)
        if args.plan:
            return seal(P, plan())
        return seal(L, freeze())
    if args.demo:
        raw = SimpleNamespace(
            group="demo",
            run=args.name,
            count=args.count,
            begin=args.begin,
            split=args.demo,
            scene=None,
            paired=None,
        )
        a = options("demo", demo=raw)
        if any(v is None for v in [args.name, args.begin, args.count]):
            p.error("Нужны --name, --count и --begin")
    else:
        a = options(args.run)
        if any(v is not None for v in [args.name, args.begin, args.count]):
            p.error("Выборка зафиксирована")
    if not args.kit:
        return parent(a)
    from simv4_physx import Sim, boot

    app = boot()
    try:
        sim = kinds.drop.DropSim() if a.split in kinds.SETTLE_ID else Sim()
        try:
            run(sim, a)
        except BaseException:
            import traceback

            print("SIMULATION ERROR", traceback.format_exc(), flush=True)
            raise
        finally:
            sim.close()
    finally:
        app.shutdown()


if __name__ == "__main__":
    main()
