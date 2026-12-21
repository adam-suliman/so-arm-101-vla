"""Isolated wrist-only one-shot SmolVLA rollout in SO-101 PhysX. Nine measured frames in, 546 motor samples out."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
from types import SimpleNamespace

from simv4_budget import ROOT, OUT, check, kit

sys.path.insert(0, str(ROOT))
import numpy as np
from src.benchmark_sources import matches_files, matches_source
from src.simv4_manifest import digest, files
from src.simv4_cases import (
    SETUP,
    CELL,
    HZ,
    EXP,
    requested_cases,
    reset_pose,
    cases,
    save,
    fingerprint,
)
from src.simv4_score import score, summary
from src.simv4_action import scan_motion
from src.simv4_wrist import stations
from simv4_horizon_run import Broker, Client, read
from simv4_protocol import seal
from simv4_audit import independent, interval

HERE = Path(__file__).resolve()
DOC = EXP.parent / "rabbit-sim-v4-latent"
PLAN = DOC / "protocol-v3.json"
LOCK = DOC / "choice.json"
SHAPE = (546, 6)
NAME = "tempo-latent-"
SIZES = {"probe": (4, 2, 1, 1), "dev": (48, 16, 16, 16), "test": (512, 128, 64, 64)}


def scenes(stage):
    from src.simv4_square import generate, design

    m = {"probe": 0, "dev": 1, "test": 2}[stage]
    suite = "test" if stage == "test" else "dev"
    count = SIZES[stage]
    data = []
    for j, k in enumerate(("anywhere", "flush", "edge", "near")):
        if j < 2:
            part = cases(suite + "_" + k, count[j], 928000 + 1000 * m)
        else:
            base = (226 + m) * 10**6 + 5000 * j
            part = [
                generate(base + i, f"latent_{stage}_{k}-{i:06d}", *design(k, i))
                for i in range(count[j])
            ]
        data.extend(dict(z, stratum=k) for z in part)
    return data


def internals():
    base = files(SimpleNamespace(split="demo", vision="wrist", mode="wrist"))
    p = OUT / "marksselect/choice.json"
    weights = OUT / read(p)["selected"]["network"]
    for f in (
        HERE,
        p,
        weights / "mapping.npz",
        weights / "best.safetensors",
        OUT / "latent-basis/readout.npz",
        OUT / "latent-basis/fit.json",
        ROOT / "src/simv4_square.py",
        *[
            HERE.with_name("simv4_" + v + ".py")
            for v in (
                "eye",
                "marks_net",
                "latent_basis",
                "latent_model",
                "pool",
                "horizon_run",
                "audit",
                "rephysics",
            )
        ],
    ):
        base[f.relative_to(ROOT).as_posix()] = digest(f)
    return base


def plan():
    groups = {k: scenes(k) for k in SIZES}
    seeds = [r["seed"] for data in groups.values() for r in data]
    assert len(seeds) == len(set(seeds))
    if (DOC / "protocol.json").exists():
        v1 = read(DOC / "protocol.json")
        assert (
            groups == v1["cases"]
            and digest(DOC / "first-boot.py") == v1["files"]["scripts/simv4_latent.py"]
        )
    elif not PLAN.exists():
        for mask in ("*/run.json", "*/train-scenes.json", "*/val-scenes.json"):
            for p in OUT.glob(mask):
                other = {int(k) for k in re.findall(rb'"seed"\s*:\s*([0-9]+)', p.read_bytes())}
                assert other.isdisjoint(seeds), p
    info = dict(
        schema="latent-3",
        sizes={k: list(v) for k, v in SIZES.items()},
        files=internals(),
        cases=groups,
        rank=["completed", "full_cycle", "lift", "negative median distance"],
        input="9 RGB frames 480x640, 9 joint vectors, constant task. One inference per scene.",
        execution="Deterministic 201-tick camera scan. Then 546 neural predictions including the return. "
        "No replanning, interpolation, phase code, retry or correction after the scan.",
        endpoint="All assigned starts. 6 consecutive 30 Hz ticks above 20 mm with bilateral grasp, "
        "release, stable intersection over the last second and a return within 3 degrees. "
        "Secondary endpoint is complete containment over that second.",
    )
    seal(PLAN, info)
    print("PLAN", digest(PLAN), flush=True)


def deps(net):
    where = OUT / net
    from_files = internals()
    for n in ("info.json", "result.json", "best.safetensors"):
        f = where / n
        from_files[f.relative_to(ROOT).as_posix()] = digest(f)
    assert read(where / "result.json")["weights_sha256"] == digest(where / "best.safetensors")
    for k, v in read(where / "info.json")["sources"].items():
        if k in from_files:
            assert matches_source(k, from_files[k], v), k
    return from_files


def specification(a):
    if a.stage == "demo":
        seq = requested_cases(a)
    else:
        protocol = read(PLAN)
        assert matches_files(internals(), protocol["files"])
        seq = protocol["cases"][a.stage]
        assert len(seq) == sum(SIZES[a.stage])
    if a.stage in ("test", "demo"):
        pick = read(LOCK)
        assert pick["model"] == a.checkpoint and matches_files(deps(a.checkpoint), pick["files"])
        assert pick["plan"] == digest(PLAN)
    return dict(
        args=vars(a),
        setup=SETUP,
        cell=CELL,
        hz=HZ,
        files=deps(a.checkpoint),
        plan=digest(PLAN),
        lock=digest(LOCK) if a.stage in ("test", "demo") else None,
        hash=fingerprint(seq),
        cases=seq,
    )


def ranked(model):
    d = OUT / (NAME + "dev-" + model)
    proof = read(d / "checked.json")
    assert proof["rows"] == digest(d / "episodes.jsonl") and proof["spec"] == digest(d / "run.json")
    spec = read(d / "run.json")
    assert spec["files"] == deps(model) and spec["cases"] == read(PLAN)["cases"]["dev"]
    assert not spec["args"].get("ablation") and spec["args"]["checkpoint"] == model
    return dict(
        rank=[proof["completed"], proof["full_cycle"], proof["lift"], -proof["median_mm"]],
        log=digest(d / "checked.json"),
    )


def select(names):
    assert names and not LOCK.exists() and not (OUT / (NAME + "test")).exists()
    r = {model: ranked(model) for model in names}
    model = max(names, key=lambda n: r[n]["rank"])
    seal(LOCK, dict(plan=digest(PLAN), model=model, files=deps(model), scores=r))
    print("CHOICE", model, r)


def stats(rows):
    return dict(
        **summary(rows),
        completed=sum(x["completed"] for x in rows),
        full_cycle=sum(x["strict"] for x in rows),
        returned=sum(x["returned"] for x in rows),
        median_mm=float(np.median([x["distance_mm"] for x in rows])),
    )


def sensors(camera, state, c):
    return [(v[:6].astype(float), camera.wrist(v[:6], v[6:13], c["goal"])) for v in state]


def render():
    from src.simv4_render import Renderer
    from so101_kinematics import SO101Kinematics

    return Renderer(SO101Kinematics(), SETUP, fast=True, cache_views=0)


def evaluate(tr, c):
    sc = score(tr, c["goal"])
    err = np.abs(np.rad2deg(tr[-1, :5] - stations()[0, :5]))
    returned = bool(err.max() <= 3.0)
    return dict(
        **sc,
        returned=returned,
        home_error_deg=err.tolist(),
        completed=sc["success"] and returned,
        strict=sc["full"] and returned,
    )


def child(a):
    from simv4_physx import Sim, boot

    spec = specification(a)
    d = OUT / a.run
    d.mkdir(exist_ok=False)
    save(d / "run.json", spec)
    client = Client(a.checkpoint)
    assert client.sha == digest(OUT / a.checkpoint / "best.safetensors")
    scan, stops = scan_motion(stations())
    app = boot()
    rows = []
    try:
        cam = render()
        sim = Sim()
        try:
            with (d / "episodes.jsonl").open("x", encoding="utf8", buffering=1) as output:
                for i, c in enumerate(spec["cases"]):
                    t = time.perf_counter()
                    x = sim.reset(reset_pose(c), stations()[0], c["goal"])
                    obs = sim.step(scan)
                    frames = sensors(cam, obs[stops - 1], c)
                    predicted = client.step(frames)
                    command = np.asarray(predicted.pop("actions"), dtype=np.float32)
                    assert command.shape == SHAPE and np.isfinite(command).all()
                    tr = sim.step(command)
                    path = d / (c["id"] + ".npz")
                    np.savez(
                        path,
                        initial=x,
                        commands=np.vstack((scan, command)),
                        track=np.vstack((obs, tr)),
                    )
                    ticks = len(obs) + len(tr)
                    detail = evaluate(tr, c)
                    r = dict(
                        **detail,
                        id=c["id"],
                        seed=c["seed"],
                        prediction=predicted,
                        scans=1,
                        eval_from=len(obs),
                        initial=x.tolist(),
                        total_steps=ticks,
                        track_sha=digest(path),
                        sim_s=ticks / HZ,
                        events=[
                            dict(name="scan", begin=0, end=len(obs)),
                            dict(name="trajectory", begin=len(obs), end=ticks),
                        ],
                        wall=time.perf_counter() - t,
                    )
                    r["seconds"] = ticks / HZ
                    rows.append(r)
                    output.write(json.dumps(r, allow_nan=False) + "\n")
                    if not i % 8:
                        print(
                            "LATENT",
                            i + 1,
                            stats(rows)["outcomes"],
                            round(r["wall"], 3),
                            flush=True,
                        )
                        save(d / "progress.json", stats(rows))
        finally:
            sim.close()
        result = dict(**stats(rows), spec=digest(d / "run.json"), rows=digest(d / "episodes.jsonl"))
        save(d / "result.json", result)
        print("RESULT", result, flush=True)
    except BaseException:
        import traceback

        traceback.print_exc()
        raise
    finally:
        client.close()
        app.shutdown()


def parent(a):
    spec = specification(a)
    if (OUT / a.run).exists():
        raise FileExistsError(a.run)
    check(6680, 4390, 1340 + len(spec["cases"]), commit=6430)
    from simv4_latent_model import Service

    service = Service(a.checkpoint)
    assert service.task == CELL["task_instruction"]
    server = Broker(service, a.checkpoint)
    try:
        check(3500, 1100, 720 + len(spec["cases"]), commit=2110)
        os.environ.update(SIMV4_PIPE=server.path, SIMV4_NONCE=server.auth.hex())
        rc = kit(HERE, sys.argv[1:])
        assert not rc and not server.errors, (rc, server.errors)
        d = OUT / a.run
        if not (d / "result.json").is_file():
            raise RuntimeError("Kit stopped before saving results. See Kit traceback.")
        assert read(d / "run.json") == spec and len(spec["cases"]) == server.calls
        result = read(d / "result.json")
        assert result["n"] == server.calls
        seal(
            d / "transport.json",
            dict(
                model=service.sha,
                n=server.calls,
                text=service.task,
                result=digest(d / "result.json"),
                joint=[9, 6],
                image=[9, 480, 640, 3],
                actions=list(SHAPE),
            ),
        )
    finally:
        server.close()


def audit(name, requery=False):
    check(6370 if requery else 3310, 4280 if requery else 0, 230, commit=5870 if requery else 2750)
    d = OUT / name
    s = read(d / "run.json")
    a = SimpleNamespace(**s["args"])
    assert s == specification(a)
    log = read(d / "transport.json")
    metrics = read(d / "result.json")
    assert log["result"] == digest(d / "result.json") and log["model"] == digest(
        OUT / a.checkpoint / "best.safetensors"
    )
    assert metrics["spec"] == digest(d / "run.json") and metrics["rows"] == digest(
        d / "episodes.jsonl"
    )
    cam = render()
    scan, stops = scan_motion(stations())
    with np.load(OUT / "latent-basis/readout.npz", allow_pickle=False) as data:
        W = data["weight"]
    if requery:
        from simv4_latent_model import Service

        actor = Service(a.checkpoint)
    delta = 0.0
    rows = []
    counts = Counter()
    strata = {}
    with (d / "episodes.jsonl").open(encoding="utf8") as f:
        for c, line in zip(s["cases"], f, strict=True):
            r = json.loads(line)
            p = d / (c["id"] + ".npz")
            assert r["track_sha"] == digest(p) and r["id"] == c["id"] and r["seed"] == c["seed"]
            with np.load(p, allow_pickle=False) as data:
                tr = data["track"]
                commands = data["commands"]
                np.testing.assert_array_equal(data["initial"], r["initial"])
            np.testing.assert_array_equal(scan, commands[: len(scan)])
            assert len(tr) == len(commands) == r["total_steps"] == len(scan) + SHAPE[0]
            rec = r["prediction"]
            frames = sensors(cam, tr[stops - 1], c)
            rgb = np.stack([x[1] for x in frames])
            q = np.asarray([x[0] for x in frames], dtype="<f8")
            assert hashlib.sha256(rgb).hexdigest() == rec["rgb_sha256"]
            assert hashlib.sha256(q).hexdigest() == rec["q_sha256"]
            if requery:
                again = actor.predict(frames)
                np.testing.assert_array_equal(again["actions"], commands[len(scan) :])
            key = np.asarray(rec["latent"], "f")
            assert key.shape == (8, 6)
            rebuilt = np.einsum("pa,atp->ta", key, W[:, :, :8]) + W[:, :, -1].T
            error = float(np.max(np.abs(rebuilt - commands[len(scan) :])))
            assert error < 2e-6, error
            delta = max(delta, error)
            z = evaluate(tr[len(scan) :], c)
            for k, v in z.items():
                if k != "seconds":
                    assert v == r[k], (k, v, r[k])
            alt, held = independent(tr[len(scan) :], c["goal"])
            assert all(r[k] == v for k, v in alt.items()), (alt, r["id"])
            counts["held"] += int(held >= 6)
            rows.append(r)
            strata.setdefault(c.get("stratum", "demo"), []).append(r)
    assert (
        all(metrics[k] == v for k, v in stats(rows).items()) and counts["held"] == metrics["lift"]
    )
    assert len(rows) == log["n"]
    details = dict(
        **metrics,
        images=9 * len(rows),
        actuator_ticks=len(rows) * SHAPE[0],
        max_decoder_difference_rad=delta,
        transport=digest(d / "transport.json"),
        groups={k: stats(v) for k, v in strata.items()},
        completed_ci95=interval(metrics["completed"], len(rows)),
        full_ci95=interval(metrics["full_cycle"], len(rows)),
    )
    seal(d / "checked.json", details)
    if requery:
        seal(d / "requery.json", dict(checked=digest(d / "checked.json"), matches=log["n"]))
    print("VERIFIED", name, metrics, details["completed_ci95"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kit", action="store_true", help=argparse.SUPPRESS)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--plan", action="store_true")
    g.add_argument("--choose", nargs="+")
    g.add_argument("--audit")
    g.add_argument("--repeat")
    g.add_argument("--run", choices=[*SIZES, "demo"])
    p.add_argument("--checkpoint", default="eye1")
    p.add_argument("--count", type=int, default=1)
    p.add_argument("--begin", type=int, default=0)
    p.add_argument("--scene", type=float, nargs=5)
    p.add_argument("--name")
    a = p.parse_args()
    if not __debug__:
        p.error("Keep Python assertions enabled")
    os.environ.update(SIMV4_RTX_WHITE="0", NVIDIA_TF32_OVERRIDE="0")
    if a.plan:
        check(3380, 0, 300, commit=2580)
        return plan()
    if a.choose:
        if not all(re.fullmatch(r"[a-z0-9-]+", n) for n in a.choose):
            p.error("Bad model name")
        return select(a.choose)
    if a.audit or a.repeat:
        n = a.audit or a.repeat
        if not re.fullmatch(NAME + r"[a-z0-9-]+", n):
            p.error("Bad run name")
        return audit(n, bool(a.repeat))
    if not re.fullmatch(r"[a-z0-9-]+", a.checkpoint):
        p.error("Bad model name")
    if not 1 <= a.count <= 4096 or not 0 <= a.begin <= 1000000 - a.count:
        p.error("Range")
    if a.run != "demo" and (a.name or a.scene or a.begin or a.count != 1):
        p.error("Fixed assignments")
    if a.run in ("test", "demo"):
        a.checkpoint = read(LOCK)["model"]
    if a.run == "demo" and (not a.name or not re.fullmatch(NAME + "demo-[a-z0-9-]+", a.name)):
        p.error("Need a unique name")
    config = SimpleNamespace(
        kit=True,
        stage=a.run,
        checkpoint=a.checkpoint,
        count=a.count,
        begin=a.begin,
        scene=a.scene,
        split="demo" if a.scene else "demo_anywhere",
        run=a.name
        or NAME
        + ("probe3" if a.run == "probe" else a.run)
        + ("-" + a.checkpoint if a.run != "test" else ""),
    )
    if a.kit:
        child(config)
    else:
        parent(config)


if __name__ == "__main__":
    main()
