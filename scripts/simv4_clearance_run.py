"""Two independent, ordered PhysX worlds with the same rabbit/target coordinates relative to the mat."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

from simv4_budget import ROOT, OUT, check, kit
import simv4_clearance_plan as protocol
from src.benchmark_sources import matches_fingerprint, matches_source
from simv4_clearance_plan import (
    PLAN,
    LOCK,
    DOC,
    COUNTS,
    registered,
    seal,
    read,
    digest,
    fingerprint,
)
from simv4_clearance_physics import (
    LAYOUTS,
    COLUMNS,
    LINKS,
    EPS,
    HZ,
    SETUP,
    apply_layout,
    mat_points,
    cell_for,
    renderer,
    Contacts,
)
from simv4_clearance_metrics import concise, diagnostics, summarize, paired
import numpy as np
from src.simv4_action import scan_motion
from src.simv4_cases import reset_pose
from src.simv4_wrist import stations

HERE = Path(__file__).resolve()
PREFIX = "tempo-clearance-"
LOG = "episodes.jsonl"
REGISTERED = "f2cb7b913b92188b07cf2ece091987bdd5587960b10e318d399b1b26d267413a"


def name(phase, layout):
    return PREFIX + phase + "-" + layout


def inputs(phase, layout):
    assert digest(PLAN) == REGISTERED
    manifest = read(PLAN)
    # Never regenerate randomized positions in Kit's separate NumPy/SciPy environment.
    rows = [protocol.placed(item, layout) for item in manifest["sets"][phase]]
    assert len(rows) == COUNTS[phase] and manifest["offsets"][layout] == list(LAYOUTS[layout])
    assert (
        manifest["mesh"][layout] == mat_points(layout).tolist()
        and manifest["contact_epsilon_Ns"] == EPS
    )
    if "--kit" not in sys.argv:
        assert rows == registered(phase, layout)
    policy = phase != "scan"
    checkpoint = None
    if policy:
        choice = read(LOCK)
        assert choice["plan"] == digest(PLAN)
        path = protocol.EXP / "slots-extended-choice.json"
        assert choice["choice"] == digest(path)
        prior = read(path)
        assert choice["models"] == prior["models"]
        checkpoint = choice["checkpoint"]
        assert checkpoint == max(
            (prior["base"], prior["challenger"]), key=lambda key: choice["models"][key]["rank"]
        )
    a = SimpleNamespace(
        phase=phase,
        layout=layout,
        split="clearance_" + phase,
        run=name(phase, layout),
        checkpoint=checkpoint,
        vision="six" if policy else "none",
        windows=1,
        growth=0.0,
        attempts=2 if policy else 0,
        kit=True,
        scene=None,
        begin=0,
        count=len(rows),
    )
    files = {}
    if policy:
        import simv4_slots_extended as ex

        files = ex.control.dependencies(a)
        for path, sha in ex.sources().items():
            assert path not in files or files[path] == sha
            files[path] = sha
        assert matches_fingerprint(files, choice["models"][checkpoint]["sources"])
    common = [
        "scripts/simv4_clearance_" + part + ".py"
        for part in ("run", "plan", "physics", "metrics", "vision", "audit")
    ]
    common += [
        "scripts/simv4_slots_slip_physical.py",
        "scripts/simv4_slots_slip_core.py",
        "scripts/simv4_physx.py",
        "scripts/simv4_budget.py",
        "src/simv4_action.py",
        "src/simv4_horizon.py",
        "src/simv4_wrist.py",
        "src/simv4_manifest.py",
        "configs/sim_rabbit_vla_smooth.json",
    ]
    for path, sha in manifest["files"].items():
        actual = digest(ROOT / path)
        assert matches_source(path, actual, sha), path
        assert path not in files or files[path] == actual
        files[path] = actual
    for path in common:
        files[path] = digest(ROOT / path)
    cell = cell_for(layout)
    if layout == "shifted":
        cell["mat_alignment_status"] = "simulation_offset_x20_y20.7909_mm"
    spec = dict(
        schema="paired-mat-run-1",
        args=vars(a),
        files=files,
        hash=fingerprint(rows),
        cases=rows,
        cell=cell,
        setup=SETUP,
        hz=HZ,
        debug_reports=True,
        mat=mat_points(layout).tolist(),
        shift=list(LAYOUTS[layout]),
        plan=digest(PLAN),
        selection=digest(LOCK) if policy else None,
        columns=list(COLUMNS),
        links=list(LINKS),
        contact_epsilon_Ns=EPS,
    )
    return a, spec


def progress(rows):
    if "completed" in rows[0]:
        import simv4_horizon_run as control

        return control.stats(rows)
    return dict(n=len(rows), query_count=0)


def scan_only(sim, case, folder):
    q = stations()
    command, _ = scan_motion(q)
    initial = sim.reset(reset_pose(case), q[0], case["goal"])
    track = sim.step(command)
    path = folder / (case["id"] + ".npz")
    with path.open("xb") as f:
        np.savez(f, initial=initial, commands=command, track=track)
    return dict(
        id=case["id"],
        initial=initial.tolist(),
        track_sha=digest(path),
        total_steps=len(track),
        events=[dict(name="scan", begin=0, end=len(track))],
        scans=1,
    )


def collect(sim, a, spec):
    folder = OUT / a.run
    folder.mkdir()
    (folder / "contacts").mkdir()
    seal(folder / "run.json", spec)
    if a.checkpoint:
        import simv4_horizon_run as control

        camera = renderer(a.layout)
        client = control.Client(a.checkpoint)
        assert client.sha == spec["files"][f"outputs/rabbit-sim-v4/{a.checkpoint}/best.safetensors"]
    else:
        client = None
    logger = Contacts(sim)
    small, measures = [], []
    try:
        with (folder / LOG).open("x", encoding="utf8", buffering=1) as out:
            for case in spec["cases"]:
                start = time.perf_counter()
                logger.begin()
                if a.checkpoint:
                    row = control.rollout(sim, case, a, camera, client, folder)
                else:
                    row = scan_only(sim, case, folder)
                hits = logger.end(row["total_steps"])
                marker = sim.scene.GetPrimAtPath("/World/Workcell/TargetZone")
                np.testing.assert_array_equal(
                    np.asarray(marker.GetAttribute("xformOp:translate").Get())[:2], case["goal"]
                )
                path = folder / "contacts" / (case["id"] + ".npy")
                with path.open("xb") as f:
                    np.save(f, hits, allow_pickle=False)
                with np.load(folder / (case["id"] + ".npz"), allow_pickle=False) as data:
                    clear = diagnostics(case, row, data["initial"], data["track"], hits)
                row.update(
                    seed=case["seed"],
                    group=case["group"],
                    contact_sha=digest(path),
                    clearance=clear,
                    wall=time.perf_counter() - start,
                )
                out.write(json.dumps(row, allow_nan=False) + "\n")
                measures.append(concise(row))
                small.append(
                    {k: v for k, v in row.items() if k not in ("events", "decisions", "clearance")}
                )
                if len(small) in (1, a.count) or not len(small) % 16:
                    print(
                        "CLEARANCE",
                        a.run,
                        len(small),
                        progress(small),
                        "shoulder",
                        sum(m["first_shoulder"] for m in measures),
                        "moved",
                        sum(m["first_end_gt1"] for m in measures),
                        flush=True,
                    )
    finally:
        logger.close()
        if client is not None:
            client.close()
    seal(folder / "measurements.json", measures)
    seal(
        folder / "result.json",
        dict(
            **progress(small),
            rows=digest(folder / LOG),
            spec=digest(folder / "run.json"),
            records=digest(folder / "measurements.json"),
            summary=summarize(measures),
        ),
    )


def kit_process(a, spec, replay):
    from simv4_physx import Sim, boot

    assert os.environ["CUDA_VISIBLE_DEVICES"] == "-1"
    app = boot()
    try:
        sim = Sim(debug=True)
        try:
            np.testing.assert_array_equal(
                apply_layout(sim, a.layout), np.asarray(spec["mat"], np.float32)
            )
            if replay:
                from simv4_clearance_audit import physical

                physical(sim, a, spec)
            else:
                collect(sim, a, spec)
        finally:
            sim.close()
    finally:
        app.shutdown()


def run(a, spec):
    folder = OUT / a.run
    if folder.exists():
        raise FileExistsError(folder)
    server = None
    if a.checkpoint:
        before = check(7020, 4630, 1690 + 3 * a.count, commit=6710)
        from simv4_slots_model import Wrist
        from simv4_slots_extended import Ensemble
        from simv4_clearance_vision import Stream

        server = Stream(Ensemble(Wrist(a.checkpoint), a), a.checkpoint, a.layout)
    else:
        before = check(3350, 0, 470, commit=2780)
    try:
        if server is not None:
            check(3400, 1200, 990, commit=2150)
            os.environ.update(SIMV4_PIPE=server.path, SIMV4_NONCE=server.auth.hex())
        started = time.perf_counter()
        rc = kit(HERE, ["--run", a.phase, "--layout", a.layout])
        if rc or (server and server.errors) or not (folder / "result.json").is_file():
            raise RuntimeError((rc, server.errors if server else [], a.run))
        result = read(folder / "result.json")
        calls = server.calls if server else 0
        assert result["query_count"] == calls and result["n"] == a.count
        assert read(folder / "run.json") == spec and digest(folder / "run.json") == result["spec"]
        seal(
            folder / "transport.json",
            dict(
                n=calls,
                model=server.model.sha if server else None,
                result=digest(folder / "result.json"),
                seconds_kit=time.perf_counter() - started,
                free=before,
            ),
        )
    finally:
        if server is not None:
            server.close()


def pair_record(phase):
    results, hashes, rows = {}, {}, {}
    for layout in LAYOUTS:
        a, spec = inputs(phase, layout)
        folder = OUT / a.run
        assert read(folder / "run.json") == spec
        saved = read(folder / "result.json")
        checked = read(folder / "checked.json")
        physical = read(folder / "exact-replay.json")
        assert saved["n"] == a.count == physical["n"] and physical["exact"]
        assert physical["checked"] == digest(folder / "checked.json")
        assert checked["result"] == digest(folder / "result.json")
        assert checked["transport"] == digest(folder / "transport.json")
        assert saved["spec"] == digest(folder / "run.json") and saved["rows"] == digest(
            folder / LOG
        )
        assert saved["records"] == digest(folder / "measurements.json")
        with (folder / LOG).open(encoding="utf8") as stream:
            for scene, raw in zip(spec["cases"], stream, strict=True):
                row = json.loads(raw)
                assert row["id"] == scene["id"] and row["seed"] == scene["seed"]
                assert row["track_sha"] == digest(folder / (scene["id"] + ".npz"))
                assert row["contact_sha"] == digest(folder / "contacts" / (scene["id"] + ".npy"))
        rows[layout] = read(folder / "measurements.json")
        assert summarize(rows[layout]) == saved["summary"]
        results[layout] = saved["summary"]
        hashes[layout] = digest(folder / "exact-replay.json")
    assert read(OUT / name(phase, "original") / "run.json")["files"] == spec["files"]
    return dict(
        schema="paired-mat-comparison-1",
        phase=phase,
        pairs=COUNTS[phase],
        plan=digest(PLAN),
        selection=spec["selection"],
        files=fingerprint(spec["files"]),
        checkpoint=a.checkpoint,
        physical=hashes,
        results=results,
        paired=paired(rows["original"], rows["shifted"]),
    )


def compare(phase):
    report = pair_record(phase)
    seal(DOC / (phase + ".json"), report)
    for key, val in report["results"].items():
        print(key, val["overall"], flush=True)
    print("PAIRED", phase, report["pairs"], DOC / (phase + ".json"), flush=True)


def both(phase):
    """Fresh processes for the two layouts. Never split or reorder either sequence."""
    for layout in LAYOUTS:
        folder = OUT / name(phase, layout)
        for flag, result in (
            ("--run", "transport.json"),
            ("--audit", "checked.json"),
            ("--rephysics", "exact-replay.json"),
        ):
            if (folder / result).is_file():
                continue
            print("START", flag, phase, layout, flush=True)
            command = [sys.executable, "-B", "-u", str(HERE), flag, phase, "--layout", layout]
            subprocess.run(
                command,
                check=True,
                cwd=ROOT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
    compare(phase)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for flag in ("pair", "run", "audit", "rephysics", "compare"):
        mode.add_argument("--" + flag, choices=COUNTS)
    parser.add_argument("--layout", choices=LAYOUTS)
    parser.add_argument("--kit", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Проверки обязательны")
    if bool(args.layout) != bool(args.run or args.audit or args.rephysics):
        parser.error("--layout используется только с --run, --audit или --rephysics")
    if args.kit and not (args.run or args.rephysics):
        parser.error("Неизвестное действие Kit")
    phase = args.pair or args.compare or args.run or args.audit or args.rephysics
    if phase != "scan" and not LOCK.is_file():
        parser.error(
            "Сначала зафиксируйте результат development-сравнения через simv4_clearance_plan.py --choose"
        )
    if phase == "test" and not (DOC / "pilot.json").is_file():
        parser.error("Сначала завершите парный пилот с физической сверкой")
    os.environ.update(SIMV4_RTX_WHITE="0", NVIDIA_TF32_OVERRIDE="0")
    if args.pair:
        return both(args.pair)
    if args.compare:
        return compare(args.compare)
    a, spec = inputs(args.run or args.audit or args.rephysics, args.layout)
    if args.run == "test":
        accepted = read(DOC / "pilot.json")
        assert accepted == pair_record("pilot")
        assert accepted["selection"] == spec["selection"] and accepted["files"] == fingerprint(
            spec["files"]
        )
    if args.kit:
        return kit_process(a, spec, bool(args.rephysics))
    if args.run:
        return run(a, spec)
    folder = OUT / a.run
    if args.audit:
        check(3230, 0, 260, commit=2560)
        from simv4_clearance_audit import audit

        return audit(a, spec)
    if (folder / "exact-replay.json").exists() or not (folder / "checked.json").is_file():
        parser.error("Нужна проверенная серия без готового повтора")
    check(3400, 0, 310, commit=2790)
    rc = kit(HERE, ["--rephysics", a.phase, "--layout", a.layout])
    if rc or not read(folder / "exact-replay.json")["exact"]:
        raise RuntimeError("Не удалось воспроизвести команды")


if __name__ == "__main__":
    main()
