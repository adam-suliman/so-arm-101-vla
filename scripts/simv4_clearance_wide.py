"""Paired physical trials for original, shifted and shifted + aligned nine-view search."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

from simv4_budget import ROOT, OUT, check, kit
import simv4_clearance_run as base
import simv4_clearance_wide_plan as design
from src.benchmark_sources import matches_source
from simv4_clearance_wide_plan import (
    DOC,
    PLAN,
    PROFILES,
    COUNTS,
    PREFIX,
    digest,
    fingerprint,
    read,
    seal,
    route_info,
)
import simv4_clearance_wide_track as track
import numpy as np

HERE = Path(__file__).resolve()
PLAN_SHA = "cb6532268ce08823f8554e53e33b7a0e79b8e0a13beb058518984141b72048d8"
LOG = base.LOG
REPORTS = {stage: DOC / ("wide-" + stage + ".json") for stage in COUNTS}
MISSES = {
    "rabbit_missing",
    "rabbit_contour_missing",
    "rabbit_contour_clipped",
    "rabbit_pose_uncertain",
    "target_missing",
    "yolo_missing",
    "yolo_unmatched",
}


def name(stage, profile):
    if stage not in COUNTS or profile not in PROFILES:
        raise ValueError("Неизвестное имя серии")
    return f"{PREFIX}{stage}-{profile}"


def request_path(uid):
    if not uid or not design.DEMO_PATTERN.fullmatch(uid):
        raise ValueError("Для демонстрации требуется безопасное уникальное имя")
    return OUT / (uid + "-request.json")


def inputs(stage, profile, request=None):
    """Load immutable paired cases. As in the first pair, Kit never resamples the cases."""
    assert digest(PLAN) == PLAN_SHA
    manifest = read(PLAN)
    assert manifest["profiles"][profile] == route_info(profile)
    layout = PROFILES[profile]
    measured = {}
    for key, sha in manifest["files"].items():
        measured[key] = digest(ROOT / key)
        assert matches_source(key, measured[key], sha), key
    assert list(design.LAYOUTS[layout]) == manifest["offsets"][layout]
    # The same development-only checkpoint choice, provenance checks and calibrations as the paired run.
    _, parent = base.inputs("pilot", layout)
    if stage == "demo":
        assert profile == request["profile"] == "angles" and request["attempts"] in (1, 2)
        uid = request["name"]
        request_path(uid)
        if "--kit" not in sys.argv:
            assert request == design.custom(
                uid,
                request["begin"],
                request["count"],
                request["scene"],
                once=request["attempts"] == 1,
            )
        cases = request["cases"]
        assert len(cases) == request["count"] and fingerprint(cases) == request["hash"]
        begin, scene, attempts = request["begin"], request["scene"], request["attempts"]
    else:
        assert request is None
        uid = name(stage, profile)
        rows = manifest["scenarios"][stage]
        assert len(rows) == COUNTS[stage]
        if "--kit" not in sys.argv:
            assert rows == design.series(stage)
            design.validate_set(stage, rows)
        cases = [design.placed(r, layout) for r in rows]
        begin, scene, attempts = 0, None, 2
    a = SimpleNamespace(
        **dict(
            parent["args"],
            phase=stage,
            profile=profile,
            run=uid,
            begin=begin,
            scene=scene,
            count=len(cases),
            split="wide_" + stage,
            attempts=attempts,
        )
    )
    files = dict(parent["files"])
    for path in (
        HERE,
        Path(track.__file__),
        Path(design.__file__),
        PLAN,
        HERE.with_name("simv4_horizon_audit.py"),
        HERE.with_name("simv4_audit.py"),
    ):
        files[path.relative_to(ROOT).as_posix()] = digest(path)
    for key, sha in measured.items():
        assert files.get(key, sha) == sha
        files[key] = sha
    return a, dict(
        parent,
        schema="wide-mat-run-1",
        args=vars(a),
        files=files,
        cases=cases,
        hash=fingerprint(cases),
        previous_plan=parent["plan"],
        plan=PLAN_SHA,
        route=manifest["profiles"][profile],
        request=fingerprint(request) if request else None,
    )


def collect(sim, a, spec):
    if a.profile != "angles":
        return base.collect(sim, a, spec)
    folder = OUT / a.run
    folder.mkdir()
    (folder / "contacts").mkdir()
    seal(folder / "run.json", spec)
    camera = base.renderer(a.layout)
    client = track.native.Client(a.checkpoint)
    assert client.sha == spec["files"][f"outputs/rabbit-sim-v4/{a.checkpoint}/best.safetensors"]
    logger = base.Contacts(sim)
    small, metrics = [], []
    try:
        with (folder / LOG).open("x", encoding="utf8", buffering=1) as log:
            for case in spec["cases"]:
                start = time.perf_counter()
                logger.begin()
                row = track.rollout(sim, case, a, camera, client, folder)
                hits = logger.end(row["total_steps"])
                marker = sim.scene.GetPrimAtPath("/World/Workcell/TargetZone")
                np.testing.assert_array_equal(
                    np.asarray(marker.GetAttribute("xformOp:translate").Get())[:2], case["goal"]
                )
                path = folder / "contacts" / (case["id"] + ".npy")
                with path.open("xb") as stream:
                    np.save(stream, hits, allow_pickle=False)
                with np.load(folder / (case["id"] + ".npz"), allow_pickle=False) as saved:
                    detail = base.diagnostics(case, row, saved["initial"], saved["track"], hits)
                row.update(
                    seed=case["seed"],
                    group=case["group"],
                    contact_sha=digest(path),
                    clearance=detail,
                    wall=time.perf_counter() - start,
                )
                log.write(json.dumps(row, allow_nan=False) + "\n")
                metrics.append(base.concise(row))
                small.append(
                    {k: v for k, v in row.items() if k not in ("events", "decisions", "clearance")}
                )
                if a.phase == "demo" or len(small) in (1, a.count) or not len(small) % 16:
                    print(
                        "WIDE",
                        a.run,
                        len(small),
                        case["id"],
                        row["outcome"],
                        "scans",
                        row["scans"],
                        "completed",
                        sum(x["completed"] for x in small),
                        "of",
                        len(small),
                        flush=True,
                    )
    finally:
        logger.close()
        client.close()
    seal(folder / "measurements.json", metrics)
    seal(
        folder / "result.json",
        dict(
            **base.progress(small),
            rows=digest(folder / LOG),
            spec=digest(folder / "run.json"),
            records=digest(folder / "measurements.json"),
            summary=base.summarize(metrics),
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
                base.apply_layout(sim, a.layout), np.asarray(spec["mat"], np.float32)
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


def options(a, action):
    command = ["--" + action, a.phase, "--profile", a.profile]
    if a.phase == "demo":
        command += ["--name", a.run]
    return command


def placement_budget(count):
    return dict(ram=7040, vram=4650, disk=1690 + 3 * count, commit=6740)


def run(a, spec):
    folder = OUT / a.run
    if folder.exists():
        raise FileExistsError(folder)
    if "SIMV4_PIPE" in os.environ or "SIMV4_NONCE" in os.environ:
        raise RuntimeError("Нужен собственный процесс политики")
    before = check(**placement_budget(a.count))
    from simv4_slots_model import Wrist
    from simv4_slots_extended import Ensemble
    from simv4_clearance_vision import Stream

    server = Stream(Ensemble(Wrist(a.checkpoint), a), a.checkpoint, a.layout)
    try:
        check(3400, 1200, 990, commit=2160)
        os.environ.update(SIMV4_PIPE=server.path, SIMV4_NONCE=server.auth.hex())
        start = time.perf_counter()
        rc = kit(HERE, options(a, "run"))
        if rc or server.errors or not (folder / "result.json").is_file():
            raise RuntimeError((rc, server.errors, a.run, server.calls))
        saved = read(folder / "result.json")
        assert server.calls == saved["query_count"] and saved["n"] == a.count
        assert read(folder / "run.json") == spec and digest(folder / "run.json") == saved["spec"]
        seal(
            folder / "transport.json",
            dict(
                n=server.calls,
                model=server.model.sha,
                result=digest(folder / "result.json"),
                seconds_kit=time.perf_counter() - start,
                free=before,
            ),
        )
        print("TRANSPORT", a.run, server.calls, flush=True)
    finally:
        os.environ.pop("SIMV4_PIPE", None)
        os.environ.pop("SIMV4_NONCE", None)
        server.close()


def checked_messages(folder, spec):
    """Allow genuine misses only. With one window, all 50 forecast rows must match their archive."""
    assert spec["args"]["windows"] == 1
    route = spec["route"]
    expected = design.scan_motion(np.deg2rad(route["poses_deg"]))
    np.testing.assert_array_equal(expected[1], route["ends"])
    assert hashlib.sha256(expected[0]).hexdigest() == route["scan_sha256"]
    with (folder / LOG).open(encoding="utf8") as lines:
        for case, line in zip(spec["cases"], lines, strict=True):
            r = json.loads(line)
            assert case["id"] == r["id"]
            forecasts = []
            for attempt in r["decisions"]:
                msg = attempt["scan"]
                if "error" in msg and msg["error"] not in MISSES:
                    raise RuntimeError((r["id"], msg["error"]))
                assert ("error" in msg) != ("estimate" in msg)
                forecasts.extend(block["forecast"] for block in attempt["blocks"])
            scans = [event for event in r["events"] if event["name"] == "scan"]
            assert len(scans) == len(r["decisions"]) == r["scans"]
            assert len(forecasts) == r["n_actions"]
            with np.load(folder / (case["id"] + ".npz"), allow_pickle=False) as saved:
                np.testing.assert_array_equal(
                    saved["outputs"], np.asarray(forecasts).reshape(-1, 50, 6)
                )
                commands = saved["commands"]
                for event in scans:
                    applied = commands[event["begin"] : event["end"]]
                    assert hashlib.sha256(applied).hexdigest() == route["scan_sha256"]


def verify_complete(a, spec):
    folder, saved = track.header(a, spec)
    audit = read(folder / "checked.json")
    exact = read(folder / "exact-replay.json")
    assert exact["exact"] and exact["n"] == a.count and exact["ticks"] == audit["ticks"]
    assert exact["checked"] == digest(folder / "checked.json") and audit["result"] == digest(
        folder / "result.json"
    )
    assert (
        audit["transport"] == digest(folder / "transport.json") and audit["rows"] == saved["rows"]
    )
    assert audit["spec"] == saved["spec"]
    checked_messages(folder, spec)
    rows = read(folder / "measurements.json")
    with (folder / LOG).open(encoding="utf8") as stream:
        for case, compact, raw in zip(spec["cases"], rows, stream, strict=True):
            r = json.loads(raw)
            assert case["id"] == compact["id"] == r["id"]
            assert r["track_sha"] == digest(folder / (case["id"] + ".npz"))
            assert r["contact_sha"] == digest(folder / "contacts" / (case["id"] + ".npy"))
            assert compact == base.concise(r)
    assert base.summarize(rows) == saved["summary"]
    return rows, digest(folder / "exact-replay.json")


def corners_as_groups(rows, cases):
    return [
        dict(m, group=c["edge"] if c["group"] == "corner" else m["group"])
        for m, c in zip(rows, cases, strict=True)
    ]


def stats(stage):
    results, records, hashes = {}, {}, {}
    control = None
    for profile in PROFILES:
        a, spec = inputs(stage, profile)
        current = dict(
            checkpoint=a.checkpoint, selection=spec["selection"], files=fingerprint(spec["files"])
        )
        if control is None:
            control = current
        assert current == control
        rows, hashes[profile] = verify_complete(a, spec)
        records[profile] = corners_as_groups(rows, spec["cases"])
        results[profile] = dict(
            base.summarize(rows), strata=base.summarize(records[profile])["groups"]
        )
    contrasts = {}
    for left, right in read(PLAN)["contrasts"]:
        difference = base.paired(records[left], records[right])
        for table in [difference["overall"], *difference["groups"].values()]:
            for row in table.values():
                row["left_only"] = row.pop("original_only")
                row["right_only"] = row.pop("shifted_only")
        contrasts[f"{left}_to_{right}"] = dict(left=left, right=right, **difference)
    return dict(
        schema="wide-mat-report-1",
        stage=stage,
        plan=PLAN_SHA,
        n=COUNTS[stage],
        profiles=results,
        contrasts=contrasts,
        exact_replays=hashes,
        **control,
    )


def suite(stage):
    """Independent processes with no overlap. Preserve order and every miss or early return."""
    for profile in PROFILES:
        folder = OUT / name(stage, profile)
        for action, item in (
            ("run", "transport.json"),
            ("audit", "checked.json"),
            ("rephysics", "exact-replay.json"),
        ):
            if (folder / item).is_file():
                continue
            argv = [
                sys.executable,
                "-B",
                "-u",
                str(HERE),
                "--" + action,
                stage,
                "--profile",
                profile,
            ]
            print("START", stage, profile, action, flush=True)
            subprocess.run(
                argv, cwd=ROOT, check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
            )
    compare(stage)


def compare(stage):
    result = stats(stage)
    seal(REPORTS[stage], result)
    for key, entry in result["profiles"].items():
        print("WIDE_RESULT", key, entry["overall"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_mutually_exclusive_group(required=True)
    for action in ("suite", "compare", "run", "audit", "rephysics"):
        choices = list(COUNTS) + ([] if action in ("suite", "compare") else ["demo"])
        commands.add_argument("--" + action, choices=choices)
    parser.add_argument("--profile", choices=PROFILES)
    parser.add_argument("--name")
    parser.add_argument("--kit", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Проверки обязательны")
    if bool(args.profile) != bool(args.run or args.audit or args.rephysics):
        parser.error("Для --run, --audit, --rephysics укажите --profile")
    stage = args.suite or args.compare or args.run or args.audit or args.rephysics
    if args.kit and not (args.run or args.rephysics):
        parser.error("Неизвестное действие Kit")
    if (stage == "demo") != bool(args.name) or (stage == "demo" and args.profile != "angles"):
        parser.error("Только демонстрация использует --profile angles --name")
    os.environ.update(SIMV4_RTX_WHITE="0", NVIDIA_TF32_OVERRIDE="0")
    if args.suite:
        return suite(stage)
    if args.compare:
        return compare(stage)
    request = read(request_path(args.name)) if stage == "demo" else None
    a, spec = inputs(stage, args.profile, request)
    if args.run == "test":
        pilot = read(REPORTS["pilot"])
        assert stats("pilot") == pilot and pilot["selection"] == spec["selection"]
        assert pilot["files"] == fingerprint(spec["files"])
    if args.kit:
        return kit_process(a, spec, bool(args.rephysics))
    if args.run:
        return run(a, spec)
    if args.audit:
        check(3230, 0, 260, commit=2560)
        checked_messages(OUT / a.run, spec)
        return track.audit(a, spec)
    folder = OUT / a.run
    if (folder / "exact-replay.json").exists() or not (folder / "checked.json").is_file():
        parser.error("Нужна проверенная серия без предыдущего физического повтора")
    check(3400, 0, 310, commit=2790)
    code = kit(HERE, options(a, "rephysics"))
    if code or not read(folder / "exact-replay.json")["exact"]:
        raise RuntimeError("Не удалось воспроизвести команды")


if __name__ == "__main__":
    main()
