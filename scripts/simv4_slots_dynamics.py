"""Смещение параметров контакта и приводов для SO-101, 50 команд. Только PhysX."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

from simv4_budget import ROOT, OUT, check, kit

sys.path.insert(0, str(ROOT))
import numpy as np

from simv4_slots_space import control, Ensemble, digest, fingerprint, seal, read, save, source_files
from simv4_slots_space_audit import check_predictions
from simv4_horizon_audit import replay, interval
from src.simv4_cases import EXP, SETUP, CELL, HZ, reset_pose, cases
from src.simv4_wrist import stations
import simv4_material_scene as mat
import simv4_drive_plant as drv

HERE = Path(__file__).resolve()
PLAN = EXP / "dynamics-plan.json"
LOCK = EXP / "dynamics-choice.json"
PILOT = {"drive": ["baseline", "k85", "lag2"], "material": ["baseline", "mixed"]}
COMPARISONS = {"drive": "drive64", "material": "mat64"}


def suite(kind):
    return {"material": mat, "drive": drv}[kind].plan()


def sources():
    deps = source_files()
    for p in [
        HERE,
        mat.PLAN,
        drv.PLAN,
        EXP / "slots-choice.json",
        *(
            HERE.with_name("simv4_" + key + ".py")
            for key in (
                "drive_plant",
                "drive_audit",
                "drive_run",
                "material_scene",
                "material_run",
                "material_audit",
                "slots_extended",
                "slots_space",
                "slots_space_audit",
            )
        ),
    ]:
        deps[p.relative_to(ROOT).as_posix()] = digest(p)
    return {**deps, **mat.asset_hashes()}


def assigned(kind, stage):
    spec = suite(kind)[stage]
    seq = cases(spec["split"], spec["count"], spec["begin"])
    assert fingerprint(seq) == spec["cases_sha256"]
    return seq


def proposal():
    return dict(
        schema="slots-dynamics-1",
        files=sources(),
        pilot=PILOT,
        panels={k: {s: fingerprint(assigned(k, s)) for s in ("pilot", "test")} for k in PILOT},
        models="Pilot uses slots-1. Test uses highest development rank among slots-1 and the selected "
        "challenger in slots-extended-choice. On a tie keep slots-1.",
        profiles={k: suite(k)["profiles"] for k in PILOT},
        paired=COMPARISONS,
        policy="9 joint stations, YOLO + six-support fit, 50 predicted actions, receding horizon 10, "
        "up to two attempts, return. After selection do not switch model between conditions.",
        endpoint="Completed cycles by profile, paired with nominal profile on the same 64 positions. "
        "Strict completion, initial contacts, angle tracking and forecast counts are descriptive.",
    )


def label(kind, stage, key):
    return f"tempo-slots-dynamics-{kind}-{stage}-{key}"


def freeze():
    from simv4_slots_extended import LOCK as CHOICE, BASE, scores

    choice = read(CHOICE)
    assert read(PLAN) == proposal()
    assert choice["all"] == {n: scores(n) for n in choice["all"]}
    assert choice["base"] == BASE == "slots-1"
    best = max((BASE, choice["challenger"]), key=lambda n: choice["all"][n]["rank"])
    pilots = {}
    for k, profiles in PILOT.items():
        for v in profiles:
            d = OUT / label(k, "pilot", v)
            proof = read(d / "checked.json")
            assert proof["spec"] == digest(d / "run.json") and proof["exact"] == digest(
                d / "exact.json"
            )
            assert (
                proof["rows"] == digest(d / "episodes.jsonl")
                and read(d / "run.json")["args"]["checkpoint"] == BASE
            )
            pilots[d.name] = digest(d / "checked.json")
        if not LOCK.exists():
            for v in suite(k)["profiles"]:
                assert not (OUT / label(k, "test", v)).exists()
    seal(
        LOCK,
        dict(
            model=best,
            source=digest(CHOICE),
            pilots=pilots,
            plan=digest(PLAN),
            sha=digest(OUT / best / "best.safetensors"),
        ),
    )
    print("SELECTED", best)


def options(kind, stage, key):
    assert read(PLAN) == proposal()
    assert key in (PILOT[kind] if stage == "pilot" else suite(kind)["profiles"])
    if stage == "pilot":
        model = "slots-1"
    else:
        from simv4_slots_extended import LOCK as CHOICE, setup

        locked = read(LOCK)
        assert locked["plan"] == digest(PLAN) and locked["source"] == digest(CHOICE)
        model = locked["model"]
        assert locked["sha"] == digest(OUT / model / "best.safetensors")
        setup("known", model)
    ref = suite(kind)[stage]
    return SimpleNamespace(
        kind=kind,
        stage=stage,
        profile=key,
        run=label(kind, stage, key),
        kit=True,
        split=ref["split"],
        count=ref["count"],
        begin=ref["begin"],
        scene=None,
        checkpoint=model,
        vision="six",
        windows=1,
        growth=0.0,
        attempts=2,
    )


def provenance(a):
    return dict(files={**sources(), **control.dependencies(a)}, protocol=suite(a.kind), probe=False)


@contextmanager
def plant(a, folder):
    """Material edits live in USD's anonymous session layer. No file is saved to USD."""
    from simv4_physx import Sim

    files = provenance(a)["files"]
    if a.kind == "drive":
        sim = drv.DriveSim()
        try:
            seq = assigned(a.kind, a.stage)
            sim.prepare(folder, [c["id"] for c in seq], a.profile)
            yield sim
            log = sim.finish()
            save(folder / "drive.json", dict(**log, probe_only=False, files=files))
        finally:
            sim.close()
    else:
        with mat.in_memory(a.profile) as (scene, usd):
            sim = Sim()
            try:
                assert sim.scene == scene
                before = mat.snapshot(sim)
                mat.check_snapshot(before, a.profile)
                yield sim
                end = mat.snapshot(sim)
                mat.check_snapshot(end, a.profile)
                assert before == end
                data = mat.witness(sim)
                np.savez(folder / "physics-probe.npz", **data)
                save(
                    folder / "material.json",
                    dict(
                        schema="material-profile-1",
                        profile=a.profile,
                        probe_only=False,
                        usd=usd,
                        tensors_before=before,
                        tensors_after=end,
                        witness=mat.witness_summary(data, a.profile),
                        witness_sha256=digest(folder / "physics-probe.npz"),
                        files=files,
                    ),
                )
            finally:
                sim.close()
    assert provenance(a)["files"] == files


def replay_physics(sim, a, d):
    seq = assigned(a.kind, a.stage)
    total = 0
    with (d / "episodes.jsonl").open(encoding="utf8") as f:
        for c, line in zip(seq, f, strict=True):
            r = json.loads(line)
            path = d / (c["id"] + ".npz")
            assert r["id"] == c["id"] and digest(path) == r["track_sha"]
            with np.load(path, allow_pickle=False) as z:
                init = sim.reset(reset_pose(c), stations()[0], c["goal"])
                np.testing.assert_array_equal(init, z["initial"])
                trace = sim.step(z["commands"])
                np.testing.assert_array_equal(trace, z["track"])
                total += len(trace)
    return total


def child(a, physical):
    from simv4_physx import boot

    d = OUT / a.run
    dest = d / "replica" if physical else d
    if physical:
        assert read(d / "execution.json")["result"] == digest(d / "result.json")
        dest.mkdir(exist_ok=False)
    app = boot()
    try:
        with plant(a, dest) as sim:
            if physical:
                total = replay_physics(sim, a, d)
            else:
                control.run(sim, a)
        if physical:
            manifest = a.kind + ".json"
            # Includes hashes of all raw actuator readbacks or the post-run test impulse.
            assert read(dest / manifest) == read(d / manifest)
            save(
                d / "exact.json",
                dict(
                    movement_ticks=total,
                    reset_ticks=30 * a.count,
                    n=a.count,
                    profile=digest(d / manifest),
                    manifest=digest(dest / manifest),
                    spec=digest(d / "run.json"),
                ),
            )
            print("EXACT", a.run, total, flush=True)
    finally:
        app.shutdown()


def command(a, physical):
    args = [
        "--kit",
        "--physical" if physical else "--run",
        a.kind,
        a.stage,
        "--profiles",
        a.profile,
    ]
    rc = kit(HERE, args)
    if rc:
        raise RuntimeError((rc, a.run))


def evaluate(args, physical=False):
    if any((OUT / a.run / ("replica" if physical else ".")).exists() for a in args):
        raise FileExistsError("Укажите ещё не записанные профили через --profiles")
    if physical:
        for a in args:
            check(3910, 0, 540 + 2 * a.count, commit=3160)
            command(a, True)
        return
    check(7050, 4620, 1340 + sum(3 * a.count for a in args), commit=6790)
    os.environ.update(SIMV4_RTX_WHITE="0", NVIDIA_TF32_OVERRIDE="0")
    from simv4_slots_model import Wrist

    model = Wrist(args[0].checkpoint)
    for a in args:
        assert a.checkpoint == args[0].checkpoint
        d = OUT / a.run
        channel = control.Stream(Ensemble(model, a), a.checkpoint)
        try:
            check(3580, 1160, 510 + 3 * a.count, commit=2270)
            os.environ.update(SIMV4_PIPE=channel.path, SIMV4_NONCE=channel.auth.hex())
            command(a, False)
            result = read(d / "result.json")
            assert not channel.errors and channel.calls == result["query_count"]
            assert read(d / "run.json")["files"] == control.dependencies(a)
            save(
                d / "execution.json",
                dict(
                    calls=channel.calls,
                    model=model.sha,
                    result=digest(d / "result.json"),
                    profile=digest(d / (a.kind + ".json")),
                    plan=digest(PLAN),
                    lock=digest(LOCK) if a.stage == "test" else None,
                ),
            )
            print("FINISHED", a.run, result["outcomes"], flush=True)
        finally:
            channel.close()


def verify(a):
    import simv4_drive_audit as da
    import simv4_material_audit as ma
    from so101_kinematics import SO101Kinematics
    from src.simv4_render import Renderer

    check(3520, 0, 390, commit=2920)
    seq = assigned(a.kind, a.stage)
    d = OUT / a.run
    s = read(d / "run.json")
    result = read(d / "result.json")
    x = read(d / "execution.json")
    assert s["args"] == vars(a) and s["files"] == control.dependencies(a)
    assert s["cases"] == seq and s["hash"] == fingerprint(seq)
    assert s["setup"] == SETUP and s["cell"] == CELL and s["hz"] == HZ
    assert result["spec"] == digest(d / "run.json") and result["rows"] == digest(
        d / "episodes.jsonl"
    )
    assert x["model"] == digest(OUT / a.checkpoint / "best.safetensors") and x["result"] == digest(
        d / "result.json"
    )
    assert x["profile"] == digest(d / (a.kind + ".json")) and x["plan"] == digest(PLAN)
    assert x["lock"] == (digest(LOCK) if a.stage == "test" else None)
    tracker = provenance(a)
    if a.kind == "drive":
        drive, _, _ = da.readback(d, a.profile, tracker)
    else:
        ma.readback(d, a.profile, tracker)
    camera = Renderer(SO101Kinematics(), SETUP, fast=True, cache_views=0)
    config = read(OUT / a.checkpoint / "info.json")["args"]
    ticks = im = pred = 0
    active = []
    values = []
    with (d / "episodes.jsonl").open(encoding="utf8") as f:
        for c, line in zip(seq, f, strict=True):
            r = json.loads(line)
            im += replay(d, c, r, camera, a)
            p = d / (c["id"] + ".npz")
            pred += check_predictions(p, r, a, config)
            ticks += r["total_steps"]
            with np.load(p, allow_pickle=False) as bundle:
                trace, cmd = bundle["track"], bundle["commands"].astype("f")
            if a.kind == "drive":
                act = da.read_trace(
                    d / "drives" / p.name, drive["traces"][c["id"]], drive["lag_substeps"]
                )
                np.testing.assert_array_equal(act["q"][30:, -1], trace[:, :6])
                np.testing.assert_array_equal(act["request"][30:], cmd)
            for e in r["events"]:
                if e["name"] != "predict":
                    continue
                j = slice(e["begin"], e["end"])
                active.append(np.abs(np.rad2deg(cmd[j, 1:3] - trace[j, 1:3])))
            values.append({k: v for k, v in r.items() if k not in ("events", "decisions")})
    assert result["query_count"] == x["calls"] == pred + sum(r["scans"] for r in values)
    assert all(result[k] == v for k, v in control.stats(values).items())
    exact = read(d / "exact.json")
    assert exact["movement_ticks"] == ticks and exact["profile"] == x["profile"]
    assert exact["spec"] == result["spec"] and exact["manifest"] == digest(
        d / "replica" / (a.kind + ".json")
    )
    metrics = dict(
        **result,
        forecasts=pred,
        images=im,
        ticks=ticks,
        profile=a.profile,
        execution=digest(d / "execution.json"),
        exact=digest(d / "exact.json"),
        angles_p95_deg=np.percentile(np.vstack(active), 95, axis=0).tolist() if active else None,
        ci95=interval(result["completed"], len(seq)),
        full_ci95=interval(result["full_cycle"], len(seq)),
    )
    seal(d / "checked.json", metrics)
    print(
        "VERIFIED", a.run, metrics["outcomes"], ticks, pred, metrics["angles_p95_deg"], flush=True
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--plan", action="store_true")
    g.add_argument("--freeze", action="store_true")
    for flag in ("--run", "--physical", "--audit"):
        g.add_argument(flag, nargs=2, metavar=("KIND", "STAGE"))
    p.add_argument("--kit", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--profiles", nargs="+")
    arg = p.parse_args()
    if not __debug__:
        p.error("Требуются проверки")
    if arg.plan:
        check(3100, 0, 190, commit=2390)
        return seal(PLAN, proposal())
    if arg.freeze:
        check(3350, 0, 320, commit=2740)
        return freeze()
    kind, stage = arg.run or arg.physical or arg.audit
    if kind not in PILOT or stage not in ("pilot", "test"):
        p.error("material или drive и pilot или test")
    profiles = arg.profiles or (PILOT[kind] if stage == "pilot" else list(suite(kind)["profiles"]))
    if len(set(profiles)) != len(profiles):
        p.error("Повторяющийся профиль")
    args = [options(kind, stage, key) for key in profiles]
    if arg.kit:
        assert len(args) == 1 and not arg.audit
        return child(args[0], bool(arg.physical))
    if arg.audit:
        for a in args:
            verify(a)
    else:
        evaluate(args, bool(arg.physical))


if __name__ == "__main__":
    main()
