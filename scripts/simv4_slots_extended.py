"""Новые сцены для сравнения исходного контроллера 50×6 с дообученным. SO-101, только PhysX."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import re
import sys
import time
from types import SimpleNamespace

from simv4_budget import ROOT, OUT, check, kit

sys.path.insert(0, str(ROOT))
import numpy as np

from simv4_slots_space import control, Ensemble, source_files, fingerprint, digest, read, save, seal
from simv4_slots_space_audit import check_predictions
from simv4_horizon_audit import replay, interval
from src.benchmark_sources import matches_files, matches_fingerprint
from src.simv4_cases import cases, reset_pose, HZ, CELL, SETUP, EXP
from src import simv4_square as square

HERE = Path(__file__).resolve()
P = EXP / "slots-extended-plan.json"
LOCK = EXP / "slots-extended-choice.json"
TASKS = ("field", "flush", "near", "edge", "right", "sides")
N = {"dev": 16, "test": 128, "pilot": 4}
BASE = "slots-1"


def far_right(seed):
    """A separate new stratum in the corner which accounted for both original misses."""
    rng = random.Random(seed)
    yaw = round(rng.uniform(-np.pi, np.pi), 12)
    from src.simv4_cases import vertices

    relative = vertices(reset_pose(dict(start=[0.0, 0.0], yaw=yaw)))[0, :, :2]
    outer = np.ptp(relative, axis=0) / 2
    margin = np.array([rng.uniform(0.00025, 0.012) for _ in range(2)])
    xy = square.CENTER + (square.HALF - outer - margin) * np.array([1.0, -1.0])
    for _ in range(500):
        goal = square.CENTER + np.array([rng.uniform(-1.0, 1.0) for _ in range(2)]) * (
            square.HALF - square.MARK
        )
        if np.linalg.norm(goal - xy) > 0.085:
            break
    else:
        raise ValueError("Нет позиции цели")
    return dict(
        seed=seed,
        id=f"extended-right-{seed}",
        source="sim",
        task=CELL["task_instruction"],
        start=xy.round(12).tolist(),
        yaw=yaw,
        goal=goal.round(12).tolist(),
    )


def assigned(phase):
    if phase == "known":
        # Never eligible for training or model selection. Explicit repeat of *both* historical misses.
        base = [cases("test_flush", 1, i)[0] for i in (535033, 535069)]
        base += [square.sequence("pilot")[6]]
        return [dict(c, stratum="known") for c in base]
    n = N[phase]
    begin = {"dev": 861000, "test": 861000, "pilot": 862000}[phase]
    seed = {"dev": 184000000, "test": 185000000, "pilot": 186000000}[phase]
    tag = "test" if phase == "test" else "dev"
    sets = {
        "field": cases(tag + "_anywhere", n, begin),
        "flush": cases(tag + "_flush", n, begin),
        "sides": cases("sides_" + tag, n, begin),
        "right": [far_right(seed + i) for i in range(n)],
    }
    for ii, k in enumerate(("near", "edge"), 1):
        sets[k] = [
            square.generate(
                seed + 1000 * ii + i, f"extended-{k}-{phase}-{i:06d}", *square.design(k, i)
            )
            for i in range(n)
        ]
    items = [dict(sets[k][i], stratum=k) for i in range(n) for k in TASKS]
    assert len({p["id"] for p in items}) == len(items) == n * 6
    return items


def sources():
    extras = [
        HERE,
        HERE.with_name("simv4_slots_space_audit.py"),
        HERE.with_name("simv4_horizon_join.py"),
        HERE.with_name("simv4_slots_train.py"),
        HERE.with_name("simv4_slots_teacher.py"),
        EXP.parent / "rabbit-sim-v4-slots-teacher/protocol.json",
        EXP / "slots-choice.json",
        EXP / "slots-space-v2-plan.json",
        EXP / "slots-space-lock.json",
    ]
    return {**source_files(), **{k.relative_to(ROOT).as_posix(): digest(k) for k in extras}}


def plan():
    splits = {phase: assigned(phase) for phase in (*N, "known")}
    seeds = set()
    for phase, items in splits.items():
        for case in items:
            assert case["seed"] not in seeds
            seeds.add(case["seed"])
            measurement = square.measure(reset_pose(case), case["goal"])
            assert min(measurement["figure_min_mm"], measurement["square_min_mm"]) >= -1.0e-4
            if case["stratum"] == "right":
                m = measurement["figure_mat_mm"]
                assert 0.249 <= m["x+"] <= 12.001 and 0.249 <= m["y-"] <= 12.001
    if not P.exists():
        held = {item["seed"] for item in splits["test"]}
        for pattern in ("*/run.json", "*/train-scenes.json", "*/val-scenes.json"):
            for file in OUT.glob(pattern):
                assert held.isdisjoint(
                    map(int, re.findall(rb'"seed"\s*:\s*([0-9]+)', file.read_bytes()))
                ), file
    return dict(
        schema="slots-extended-1",
        sources=sources(),
        scenes=splits,
        checkpoint=BASE,
        control="Common vision=six, windows=1, growth=0, attempts=2. Same controller for both arms of the comparison. "
        "The scene definition, group and physical state outside the 6 angles are unavailable to the policy.",
        primary="Completed and returned, then full, then first-pass completions, then median successful distance. "
        "The best new adapter on development is compared to the original slots-1 on all paired held-out scenes. "
        "No threshold or color changes, no ground truth guidance, no per-scene expert routing.",
        note="Fixed stress mix. Right means yaw unrestricted and both margins from 0.25 to 12 mm at x+,y-. "
        "Two historical misses and a pilot miss repeated only after selection, kept separate.",
    )


def setup(phase, model):
    if not re.fullmatch("slots-[1-9][0-9]*", model):
        raise ValueError("Нужно имя обученного адаптера")
    cfg = read(P)
    current = sources()
    assert matches_files(current, cfg["sources"]) and cfg["checkpoint"] == BASE
    rows = cfg["scenes"][phase]
    if phase in ("test", "known"):
        selected = read(LOCK)
        assert selected["plan"] == digest(P)
        chosen = selected["models"][model]
        assert chosen["model_sha"] == digest(OUT / model / "best.safetensors")
    if phase == "pilot":
        assert model == BASE
    name = f"tempo-{model}-extended-{phase}"
    a = SimpleNamespace(
        split="extended_" + phase,
        run=name,
        checkpoint=model,
        vision="six",
        windows=1,
        growth=0.0,
        attempts=2,
        kit=True,
        scene=None,
        begin=0,
        count=len(rows),
        phase=phase,
    )
    files = control.dependencies(a)
    for k, v in current.items():
        if k in files:
            assert files[k] == v
        files[k] = v
    m = OUT / model
    metadata = read(m / "info.json")
    assert metadata["schema"] == "simv4-slots-1"
    if phase in ("test", "known"):
        assert matches_fingerprint(files, chosen["sources"])
    assert read(m / "result.json")["weights_sha256"] == digest(m / "best.safetensors")
    return a, rows, files


def simulation(sim, a, rows, files):
    from so101_kinematics import SO101Kinematics
    from src.simv4_render import Renderer

    d = OUT / a.run
    d.mkdir(exist_ok=False)
    save(
        d / "run.json",
        dict(
            args=vars(a),
            files=files,
            cases=rows,
            hash=fingerprint(rows),
            cell=CELL,
            setup=SETUP,
            hz=HZ,
            plan=digest(P),
            lock=digest(LOCK) if a.phase in ("test", "known") else None,
        ),
    )
    camera = Renderer(SO101Kinematics(), SETUP, cache_views=0, fast=True)
    client = control.Client(a.checkpoint)
    stats = []
    try:
        assert client.sha == digest(OUT / a.checkpoint / "best.safetensors")
        with (d / "episodes.jsonl").open("x", encoding="utf8", buffering=1) as f:
            for i, item in enumerate(rows):
                start = time.perf_counter()
                r = control.rollout(sim, item, a, camera, client, d)
                r["wall"] = time.perf_counter() - start
                f.write(json.dumps(r, allow_nan=False) + "\n")
                stats.append({k: v for k, v in r.items() if k not in ("events", "decisions")})
                if not i % 8 or i + 1 == len(rows):
                    status = control.stats(stats)
                    save(d / "progress.json", status)
                    print("EXTENDED", i + 1, status["outcomes"], round(r["wall"], 2), flush=True)
    finally:
        client.close()
    save(
        d / "result.json",
        dict(
            **control.stats(stats), rows=digest(d / "episodes.jsonl"), spec=digest(d / "run.json")
        ),
    )


def parent(a, rows, files):
    check(7020, 4630, 1690 + 3 * len(rows), commit=6710)
    d = OUT / a.run
    if d.exists():
        raise FileExistsError(d)
    from simv4_slots_model import Wrist

    server = control.Stream(Ensemble(Wrist(a.checkpoint), a), a.checkpoint)
    try:
        check(3400, 1200, 990, commit=2150)
        os.environ.update(SIMV4_PIPE=server.path, SIMV4_NONCE=server.auth.hex())
        rc = kit(HERE, sys.argv[1:])
        if rc or server.errors or not (d / "result.json").is_file():
            raise RuntimeError((rc, server.errors, a.run))
        spec = read(d / "run.json")
        assert spec["files"] == files and spec["cases"] == rows and spec["args"] == vars(a)
        result = read(d / "result.json")
        assert result["query_count"] == server.calls
        save(
            d / "transport.json",
            dict(n=server.calls, model=server.model.sha, result=digest(d / "result.json")),
        )
        print("RESULT", result, flush=True)
    finally:
        server.close()


def verify(a, rows, files):
    from so101_kinematics import SO101Kinematics
    from src.simv4_render import Renderer

    d = OUT / a.run
    spec = read(d / "run.json")
    assert spec["setup"] == SETUP and spec["cell"] == CELL and spec["hz"] == HZ
    assert spec["plan"] == digest(P) and spec["lock"] == (
        digest(LOCK) if a.phase in ("test", "known") else None
    )
    assert matches_files(files, spec["files"]) and spec["args"] == vars(a) and spec["cases"] == rows
    assert spec["hash"] == fingerprint(rows)
    transport = read(d / "transport.json")
    assert transport["result"] == digest(d / "result.json") and transport["model"] == digest(
        OUT / a.checkpoint / "best.safetensors"
    )
    result = read(d / "result.json")
    assert result["spec"] == digest(d / "run.json") and result["rows"] == digest(
        d / "episodes.jsonl"
    )
    sensor = Renderer(SO101Kinematics(), SETUP, cache_views=0, fast=True)
    params = read(OUT / a.checkpoint / "info.json")["args"]
    pool = []
    images = predictions = 0
    with (d / "episodes.jsonl").open(encoding="utf8") as f:
        for i, (case, line) in enumerate(zip(rows, f, strict=True)):
            row = json.loads(line)
            images += replay(d, case, row, sensor, a)
            predictions += check_predictions(d / (case["id"] + ".npz"), row, a, params)
            pool.append({k: v for k, v in row.items() if k not in ("events", "decisions")})
            if not i % 32:
                print("AUDIT", i + 1, predictions, flush=True)
    assert all(result[k] == v for k, v in control.stats(pool).items())
    assert images == 9 * sum(r["scans"] for r in pool) + predictions
    assert transport["n"] == predictions + sum(r["scans"] for r in pool)
    out = dict(
        **result,
        images=images,
        forecasts=predictions,
        run=a.run,
        script=digest(HERE),
        completion_ci95=interval(result["completed"], len(pool)),
        full_ci95=interval(result["full_cycle"], len(pool)),
    )
    if (d / "checked.json").exists():
        assert read(d / "checked.json") == out
    else:
        save(d / "checked.json", out)
    print("VERIFIED", a.run, out["outcomes"], images, predictions)


def scores(model):
    a, rows, files = setup("dev", model)
    d = OUT / a.run
    rec = read(d / "checked.json")
    assert rec["rows"] == digest(d / "episodes.jsonl") and rec["spec"] == digest(d / "run.json")
    assert rec["script"] == digest(HERE)
    assert read(d / "run.json")["files"] == files
    distances = []
    first = 0
    for c, line in zip(rows, (d / "episodes.jsonl").read_bytes().splitlines(), strict=True):
        item = json.loads(line)
        assert item["id"] == c["id"]
        if item["completed"]:
            distances.append(item["distance_mm"])
            first += int(item["scans"] == 1)
    return dict(
        model=model,
        sources=fingerprint(files),
        model_sha=digest(OUT / model / "best.safetensors"),
        audit=digest(d / "checked.json"),
        completed=rec["completed"],
        full=rec["full_cycle"],
        rank=[
            rec["completed"],
            rec["full_cycle"],
            first,
            -float(np.median(distances)) if distances else -1.0e6,
        ],
    )


def choose(models):
    assert not LOCK.exists() and BASE not in models and len(set(models)) == len(models)
    roster = {m: scores(m) for m in [BASE, *models]}
    assert not list(OUT.glob("tempo-slots-*-extended-test"))
    candidate = max(models, key=lambda m: roster[m]["rank"])
    seal(
        LOCK,
        dict(
            plan=digest(P),
            base=BASE,
            challenger=candidate,
            all=roster,
            models={m: roster[m] for m in (BASE, candidate)},
        ),
    )
    print("CHALLENGER", candidate, roster[candidate]["rank"], "vs", roster[BASE]["rank"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kit", action="store_true", help=argparse.SUPPRESS)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--plan", action="store_true")
    g.add_argument("--choose", nargs="+")
    g.add_argument("--run", choices=[*N, "known"])
    g.add_argument("--audit", choices=[*N, "known"])
    p.add_argument("--checkpoint", default=BASE)
    arg = p.parse_args()
    if not __debug__:
        p.error("Проверки обязательны")
    if arg.plan or arg.choose or arg.audit:
        check(3230, 0, 260, commit=2560)
        if arg.plan:
            return seal(P, plan())
        if arg.choose:
            return choose(arg.choose)
        return verify(*setup(arg.audit, arg.checkpoint))
    os.environ.update(SIMV4_RTX_WHITE="0", NVIDIA_TF32_OVERRIDE="0")
    info = setup(arg.run, arg.checkpoint)
    if not arg.kit:
        return parent(*info)
    from simv4_physx import Sim, boot

    app = boot()
    try:
        sim = Sim()
        try:
            simulation(sim, *info)
        finally:
            sim.close()
    except BaseException:
        import traceback

        print("FAILED", traceback.format_exc(), flush=True)
        raise
    finally:
        app.shutdown()


if __name__ == "__main__":
    main()
