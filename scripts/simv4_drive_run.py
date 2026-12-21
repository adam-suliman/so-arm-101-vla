"""Парная серия SO-101 с вариациями двух приводов. Управление доступно только в PhysX."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

from simv4_budget import ROOT, OUT, check, kit
from simv4_material_run import safe_name, cpu_guard, read, compare_reference
from simv4_material_scene import asset_hashes, digest
from simv4_drive_plant import PLAN, DriveSim, plan


def prefix(name):
    if not safe_name(name).startswith("drive"):
        raise ValueError("Для отдельной серии укажите префикс drive")
    return name


def dependencies():
    paths = [
        PLAN,
        ROOT / "configs/sim_rabbit_vla_smooth.json",
        ROOT / "configs/sim_workcell.json",
        ROOT / "experiments/rabbit-motion-v1/fit.json",
        ROOT / "experiments/rabbit-motion-v1/metrics.json",
        ROOT / "experiments/rabbit-sim-v4/hull.json",
        ROOT / "experiments/rabbit-sim-v4-material/protocol.json",
        ROOT / "scripts/so101_kinematics.py",
    ]
    for stem in (
        "drive_plant",
        "drive_run",
        "drive_audit",
        "material_scene",
        "material_run",
        "material_audit",
        "budget",
        "physx",
        "adaptive",
        "adaptive_audit",
        "online_run",
        "online_audit",
        "audit",
        "pool",
        "tumble",
        "bench_service",
        "bench",
        "client",
    ):
        paths.append(ROOT / "scripts" / ("simv4_" + stem + ".py"))
    for stem in ("cases", "score", "action", "wrist", "online", "feedback"):
        paths.append(ROOT / "src" / ("simv4_" + stem + ".py"))
    return {**asset_hashes(), **{p.relative_to(ROOT).as_posix(): digest(p) for p in paths}}


def options(a, group):
    import simv4_adaptive as online

    assert group == "reference" or group in plan()["profiles"]
    data = dict(
        kit=True,
        run=prefix(a.prefix) + "-" + group,
        split=a.split,
        begin=a.begin,
        count=a.count,
        snapshots=0,
        scene=None,
        level="mild",
        **online.CONFIG,
    )
    data.update(plan()["controller"])
    assert data["scale"] == online.default_scale()
    if group != "reference":
        data["drive_profile"] = group
    return SimpleNamespace(**data)


def setup(a):
    import simv4_adaptive as online
    from src.simv4_cases import fingerprint

    cases = online.scenes(options(a, "baseline"))
    proposal = plan()
    key = "test" if a.split == "test_anywhere" else "pilot"
    block = proposal[key]
    if a.split != block["split"] or (a.begin, a.count) != (block["begin"], block["count"]):
        raise ValueError("Серия не совпадает с замороженными параметрами protocol.json")
    assert fingerprint(cases) == block["cases_sha256"] and len(cases) == a.count
    seeds = [s["seed"] for s in cases]
    assert seeds == list(range(block["seeds"][0], block["seeds"][1] + 1))
    return dict(
        schema="drive-suite-1",
        prefix=a.prefix,
        split=a.split,
        begin=a.begin,
        count=a.count,
        groups=a.groups,
        probe=a.probe,
        protocol=proposal,
        files=dependencies(),
        cases=fingerprint(cases),
        seeds=seeds,
    )


def child(a):
    import simv4_adaptive as online
    from src.simv4_cases import save

    if bool("SIMV4_PIPE" in os.environ) == a.probe:
        raise RuntimeError("Неверный режим подключения")
    opts = options(a, a.profile)
    dest = OUT / opts.run
    keys = [] if a.probe else [case["id"] for case in online.scenes(opts)]
    files = dependencies()
    app = online.drop.boot()
    try:
        sim = DriveSim()
        try:
            sim.prepare(dest, keys, a.profile)
            print(
                "DRIVES",
                a.profile,
                sim.active["properties"],
                sim.active["types"],
                "delay",
                sim.lag,
                flush=True,
            )
            if a.probe:
                dest.mkdir(exist_ok=False)
            else:
                # Старые наблюдения, интерфейс модели, обработка и цикл. Диагностика в отдельных файлах.
                online.evaluate(sim, opts)
            drive = sim.finish()
        finally:
            sim.close()
        assert files == dependencies()
        save(dest / "drive.json", dict(drive, files=files, probe_only=a.probe))
    finally:
        app.shutdown()


def launch(a, group):
    import simv4_adaptive as online

    common = ["--split", a.split, "--begin", str(a.begin), "--count", str(a.count)]
    if group == "reference":
        opt = options(a, group)
        return kit(
            Path(online.__file__).resolve(),
            [
                *common,
                "--run",
                opt.run,
                "--snapshots",
                "0",
                "--scale",
                str(opt.scale),
                "--effect",
                opt.effect,
                "--engine",
                opt.engine,
            ],
        )
    cmd = [*common, "--prefix", a.prefix, "--profile", group]
    if a.probe:
        cmd.append("--probe")
    return kit(Path(__file__).resolve(), cmd)


def parent(a):
    import simv4_adaptive as online
    from src.simv4_cases import save

    if "SIMV4_PIPE" in os.environ:
        raise RuntimeError("Необходим отдельный контроллер")
    if a.probe:
        cpu_guard()
    else:
        check(6950, 4420, 1750, commit=6210)
    root = OUT / prefix(a.prefix)
    if root.exists() or any((OUT / options(a, g).run).exists() for g in a.groups):
        raise FileExistsError("Выберите ещё не использованный префикс drive")
    spec = setup(a)
    root.mkdir(exist_ok=False)
    save(root / "suite.json", spec)
    receipt = dict(schema="drive-receipt-1", suite=digest(root / "suite.json"), runs={})
    server = None
    try:
        if not a.probe:
            from simv4_bench_service import Service

            expected = online.deps(options(a, "baseline"))
            server = online.Stream(Service("cal"), "key4")
            os.environ.update(SIMV4_PIPE=server.path, SIMV4_NONCE=server.auth.hex())
        for group in a.groups:
            assert dependencies() == spec["files"]
            opts = options(a, group)
            folder = OUT / opts.run
            if a.probe:
                cpu_guard()
            else:
                check(3000, 1350, 1060, commit=1760)
                start = server.calls
            print("BEGIN", group, opts.run, flush=True)
            code = launch(a, group)
            if code or (server and server.errors):
                raise RuntimeError((group, code, server and server.errors))
            files = []
            if not a.probe:
                log = read(folder / "run.json")
                assert log["hash"] == spec["cases"] and log["files"] == expected
                assert log["args"] == vars(opts)
                with (folder / "episodes.jsonl").open("rb") as source:
                    n = sum(json.loads(line).get("queries", 0) for line in source)
                assert server.calls - start == n
                save(
                    folder / "transport.json",
                    dict(
                        n=n,
                        logs=digest(folder / "episodes.jsonl"),
                        files=digest(folder / "run.json"),
                    ),
                )
                files += [
                    "run.json",
                    "transport.json",
                    "policy.json",
                    "result.json",
                    "episodes.jsonl",
                ]
            if group != "reference":
                probe = read(folder / "drive.json")
                assert probe["profile"] == group and probe["files"] == spec["files"]
                assert len(probe["traces"]) == (0 if a.probe else a.count)
                files += ["drive.json", "drive-probe.npz"]
            receipt["runs"][group] = {f: digest(folder / f) for f in files}
            if {"reference", "baseline"} <= receipt["runs"].keys() and "legacy" not in receipt:
                receipt["legacy"] = compare_reference(
                    OUT / (a.prefix + "-reference"), OUT / (a.prefix + "-baseline")
                )
                print("LEGACY", receipt["legacy"], flush=True)
            save(root / "progress.json", receipt)
        assert dependencies() == spec["files"]
        if server:
            assert expected == online.deps(options(a, "baseline"))
        save(root / "receipt.json", receipt)
        print("DRIVE_RUN_COMPLETE", a.prefix, flush=True)
    finally:
        if server:
            server.close()
            os.environ.pop("SIMV4_PIPE", None)
            os.environ.pop("SIMV4_NONCE", None)


def parse(argv=None):
    scheme = plan()
    groups = list(scheme["profiles"])
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prefix", type=prefix, required=True)
    p.add_argument("--split", choices=["dev_anywhere", "test_anywhere"], default="dev_anywhere")
    p.add_argument("--begin", type=int)
    p.add_argument("--count", type=int)
    p.add_argument("--groups", nargs="+", choices=["reference", *groups], default=groups)
    p.add_argument(
        "--probe",
        action="store_true",
        help="Только CPU Kit с двумя одиночными движениями, без модели",
    )
    p.add_argument("--profile", choices=groups, help=argparse.SUPPRESS)
    p.add_argument("--kit", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    block = scheme["test" if a.split == "test_anywhere" else "pilot"]
    if a.begin is None:
        a.begin = block["begin"]
    if a.count is None:
        a.count = block["count"]
    if not __debug__ or (a.begin, a.count) != (block["begin"], block["count"]):
        p.error("Нарушены границы заранее определённой выборки или отключены проверки")
    if a.kit != (a.profile is not None) or len(a.groups) != len(set(a.groups)):
        p.error("Некорректный список профилей")
    if a.probe and a.split != "dev_anywhere":
        p.error("В физических пробах нет контрольных эпизодов")
    if "reference" in a.groups and (
        a.probe or a.split != "dev_anywhere" or "baseline" not in a.groups
    ):
        p.error("Для reference требуется пилот на dev с baseline и политикой")
    return a


def main():
    args = parse()
    os.environ.update(
        SIMV4_RTX_WHITE="0", SIMV4_VISION="yolo-gpu-retry-aim", NVIDIA_TF32_OVERRIDE="0"
    )
    if args.kit:
        child(args)
    else:
        parent(args)


if __name__ == "__main__":
    main()
