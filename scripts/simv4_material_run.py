"""Парные проверки массы и трения в отдельных сценах PhysX. Только симуляция."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
from types import SimpleNamespace

from simv4_budget import ROOT, OUT, check, kit
import simv4_material_scene as mat


def cpu_guard(required=2800):
    """Вариант без обращения к CUDA, Kit и nvidia-smi для CPU-проверок."""
    import ctypes as ct
    import psutil

    free = dict(
        ram_mib=psutil.virtual_memory().available // 2**20,
        disk_mib=shutil.disk_usage(ROOT).free // 2**20,
    )
    if os.name == "nt":
        # MEMORYSTATUSEX. ullAvailPageFile хранит оставшийся бюджет commit данного процесса.
        memory = ct.create_string_buffer(64)
        ct.c_uint32.from_buffer(memory).value = 64
        if not ct.windll.kernel32.GlobalMemoryStatusEx(ct.byref(memory)):
            raise OSError("GlobalMemoryStatusEx")
        free["commit_mib"] = ct.c_uint64.from_buffer(memory, 32).value // 2**20
    if (
        free.get("commit_mib", required + 1) <= required
        or free["ram_mib"] < 2250
        or free["disk_mib"] < 450
    ):
        raise RuntimeError(("Insufficient CPU headroom", free))
    print("CPU_HEADROOM", free, flush=True)
    return free


def read(path):
    return json.loads(Path(path).read_bytes())


def safe_name(name):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError("Используйте короткое имя серии")
    return name


def dependencies():
    files = [
        mat.PLAN,
        Path(__file__).resolve(),
        Path(mat.__file__).resolve(),
        ROOT / "scripts/simv4_material_audit.py",
        ROOT / "scripts/simv4_physx.py",
        ROOT / "scripts/simv4_adaptive.py",
        ROOT / "scripts/simv4_adaptive_audit.py",
        ROOT / "scripts/simv4_budget.py",
        ROOT / "scripts/simv4_tumble.py",
        ROOT / "scripts/simv4_online_run.py",
        ROOT / "scripts/simv4_online_audit.py",
        ROOT / "scripts/simv4_audit.py",
        ROOT / "scripts/simv4_pool.py",
        ROOT / "src/simv4_cases.py",
        ROOT / "src/simv4_score.py",
        ROOT / "experiments/rabbit-sim-v4/hull.json",
    ]
    return {**mat.asset_hashes(), **{p.relative_to(ROOT).as_posix(): mat.digest(p) for p in files}}


def options(a, group):
    import simv4_adaptive as adaptive

    run = safe_name(a.prefix) + "-" + group
    opts = dict(
        kit=True,
        run=run,
        split=a.split,
        begin=a.begin,
        count=a.count,
        snapshots=0,
        scene=None,
        level="mild",
        **adaptive.CONFIG,
    )
    opts.update(mat.plan()["controller"])
    assert opts["scale"] == adaptive.default_scale()
    if group != "reference":
        opts["material_profile"] = group
    return SimpleNamespace(**opts)


def setup(a):
    import simv4_adaptive as adaptive
    from src.simv4_cases import fingerprint

    cases = adaptive.scenes(options(a, "baseline"))
    assert len(cases) == a.count and len({c["seed"] for c in cases}) == a.count
    spec = mat.plan()
    for key in ("pilot", "test"):
        block = spec[key]
        if (a.split, a.begin, a.count) == (block["split"], block["begin"], block["count"]):
            assert block["cases_sha256"] == fingerprint(cases)
    if a.split == spec["test"]["split"]:
        expected = spec["test"]
        if (a.begin, a.count) != (expected["begin"], expected["count"]):
            raise ValueError("Контрольная серия должна совпадать с protocol.json")
        assert [cases[0]["seed"], cases[-1]["seed"]] == expected["seeds"]
    return dict(
        schema="material-suite-1",
        prefix=a.prefix,
        split=a.split,
        begin=a.begin,
        count=a.count,
        probe=a.probe,
        groups=a.groups,
        protocol=spec,
        files=dependencies(),
        cases=fingerprint(cases),
        seeds=[x["seed"] for x in cases],
    )


def child(a):
    """В дочернем процессе нет модели. Данные в канал отправляет исходный adaptive.Client."""
    import simv4_adaptive as adaptive
    import numpy as np
    from src.simv4_cases import save

    opts = options(a, a.profile)
    dest = OUT / opts.run
    if bool("SIMV4_PIPE" in os.environ) == a.probe:
        raise RuntimeError("Некорректный режим подключения модели")
    source = dependencies()
    app = adaptive.drop.boot()
    try:
        with mat.in_memory(a.profile) as (scene, usd):
            sim = adaptive.drop.DropSim()
            try:
                if sim.scene != scene:
                    raise RuntimeError("PhysX подключил другую сцену")
                if a.probe:
                    dest.mkdir(exist_ok=False)
                start = mat.snapshot(sim)
                print("PHYSX_MATERIAL", a.profile, start, flush=True)
                mat.check_snapshot(start, a.profile)
                if not a.probe:
                    adaptive.evaluate(sim, opts)
                end = mat.snapshot(sim)
                mat.check_snapshot(end, a.profile)
                if start != end:
                    raise RuntimeError("Физические параметры изменились в процессе")
                # Контрольные воздействия выполняются только после закрытия клиента.
                witness = mat.witness(sim)
                np.savez(dest / "physics-probe.npz", **witness)
                summary = mat.witness_summary(witness, a.profile)
                print("WITNESS", a.profile, summary, flush=True)
            finally:
                sim.close()
        assert source == dependencies()
        save(
            dest / "material.json",
            dict(
                schema="material-profile-1",
                profile=a.profile,
                probe_only=a.probe,
                usd=usd,
                tensors_before=start,
                tensors_after=end,
                witness=summary,
                witness_sha256=mat.digest(dest / "physics-probe.npz"),
                files=source,
            ),
        )
    finally:
        app.shutdown()


def launch(a, group):
    import simv4_adaptive as adaptive

    opts = options(a, group)
    common = ["--split", a.split, "--begin", str(a.begin), "--count", str(a.count)]
    if group == "reference":
        # Исходный скрипт с его обычным boot и DropSim. Без cache и study-кода.
        return kit(
            Path(adaptive.__file__).resolve(),
            [
                *common,
                "--run",
                opts.run,
                "--snapshots",
                "0",
                "--scale",
                str(opts.scale),
                "--effect",
                "clean",
                "--engine",
                "cal",
            ],
        )
    args = [*common, "--prefix", a.prefix, "--profile", group]
    if a.probe:
        args.append("--probe")
    return kit(Path(__file__).resolve(), args)


def compare_reference(first, second):
    """Сравнить все байты плотных массивов, включая команды, тело, силы и инерциальные состояния."""
    import numpy as np

    left = read(first / "run.json")
    right = read(second / "run.json")
    assert left["hash"] == right["hash"] and left["cases"] == right["cases"]
    records = 0

    def responses(row):
        return [
            (
                obs["count"],
                obs["response"]["rgb_sha256"],
                obs["response"].get("processed_sha256"),
                obs["response"].get("actions"),
                obs["response"].get("estimate"),
            )
            for d in row.get("decisions", [])
            for obs in d["observations"]
        ]

    with (first / "episodes.jsonl").open("rb") as f, (second / "episodes.jsonl").open("rb") as g:
        for case, p, q in zip(left["cases"], f, g, strict=True):
            rows = [json.loads(r) for r in (p, q)]
            assert case["id"] == rows[0]["id"] == rows[1]["id"]
            name = case["id"] + ".npz"
            with (
                np.load(first / name, allow_pickle=False) as one,
                np.load(second / name, allow_pickle=False) as two,
            ):
                assert set(one.files) == set(two.files)
                for key in one.files:
                    x, y = one[key], two[key]
                    if x.dtype != y.dtype or x.shape != y.shape or x.tobytes() != y.tobytes():
                        raise ValueError(("Baseline differs", name, key, x.shape, y.shape))
            assert rows[0]["initial"] == rows[1]["initial"]
            assert responses(rows[0]) == responses(rows[1]), name
            records += 1
    return dict(
        records=records,
        arrays_bit_identical=True,
        initial_states_equal=True,
        raw_and_balanced_rgb_equal=True,
        predictions_equal=True,
    )


def parent(a):
    import simv4_adaptive as adaptive
    from src.simv4_cases import save

    if "SIMV4_PIPE" in os.environ:
        raise RuntimeError("Нужен отдельный сервис")
    if a.probe:
        cpu_guard()
    else:
        check(6950, 4420, 1600, commit=6210)
    root = OUT / a.prefix
    if root.exists() or any((OUT / options(a, g).run).exists() for g in a.groups):
        raise FileExistsError("Укажите новый префикс")
    spec = setup(a)
    root.mkdir(exist_ok=False)
    save(root / "suite.json", spec)
    server = None
    receipt = dict(schema="material-receipt-1", suite=mat.digest(root / "suite.json"), runs={})
    try:
        if not a.probe:
            from simv4_bench_service import Service

            expected = adaptive.deps(options(a, "baseline"))
            server = adaptive.Stream(Service("cal"), "key4")
            os.environ.update(SIMV4_PIPE=server.path, SIMV4_NONCE=server.auth.hex())
        for group in a.groups:
            assert dependencies() == spec["files"]
            folder = OUT / options(a, group).run
            if a.probe:
                cpu_guard()
            else:
                check(3000, 1350, 1060, commit=1760)
                calls = server.calls
            print("BEGIN", group, folder, flush=True)
            code = launch(a, group)
            if code or (server and server.errors):
                raise RuntimeError((folder, code, server and server.errors))
            files = []
            if not a.probe:
                run = read(folder / "run.json")
                assert run["hash"] == spec["cases"] and run["files"] == expected
                assert run["args"] == vars(options(a, group)), run["args"]
                n = sum(
                    json.loads(line).get("queries", 0)
                    for line in (folder / "episodes.jsonl").read_bytes().splitlines()
                )
                assert server.calls - calls == n
                save(
                    folder / "transport.json",
                    dict(
                        n=n,
                        logs=mat.digest(folder / "episodes.jsonl"),
                        files=mat.digest(folder / "run.json"),
                    ),
                )
                files += [
                    "run.json",
                    "transport.json",
                    "result.json",
                    "policy.json",
                    "episodes.jsonl",
                ]
            if group != "reference":
                m = read(folder / "material.json")
                assert m["files"] == spec["files"] and m["profile"] == group
                files += ["material.json", "physics-probe.npz"]
            receipt["runs"][group] = {f: mat.digest(folder / f) for f in files}
            if {"reference", "baseline"} <= receipt["runs"].keys() and "legacy" not in receipt:
                receipt["legacy"] = compare_reference(
                    OUT / (a.prefix + "-reference"), OUT / (a.prefix + "-baseline")
                )
                print("BIT_FOR_BIT", receipt["legacy"], flush=True)
            save(root / "progress.json", receipt)
        assert dependencies() == spec["files"]
        if server:
            assert expected == adaptive.deps(options(a, "baseline"))
        save(root / "receipt.json", receipt)
        print("MATERIAL_RUN_COMPLETE", a.prefix, flush=True)
    finally:
        if server:
            server.close()
            os.environ.pop("SIMV4_PIPE", None)
            os.environ.pop("SIMV4_NONCE", None)


def parse(argv=None):
    profiles = list(mat.plan()["profiles"])
    pilot = mat.plan()["pilot"]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prefix", type=safe_name, required=True)
    p.add_argument("--split", choices=["dev_anywhere", "test_anywhere"], default=pilot["split"])
    p.add_argument("--begin", type=int, default=pilot["begin"])
    p.add_argument("--count", type=int, default=pilot["count"])
    p.add_argument("--groups", nargs="+", choices=["reference", *profiles], default=profiles)
    p.add_argument(
        "--probe", action="store_true", help="Только проверка физических параметров через CPU Kit"
    )
    p.add_argument("--profile", choices=profiles, help=argparse.SUPPRESS)
    p.add_argument("--kit", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    if not __debug__ or a.count < 1 or a.begin < 0 or a.begin + a.count > 1_000_000:
        p.error("Некорректный диапазон или отключены проверки")
    if a.kit != (a.profile is not None) or len(set(a.groups)) != len(a.groups):
        p.error("Некорректный набор профилей")
    if a.probe and "reference" in a.groups:
        p.error("Исходная программа не поддерживает пробы без модели")
    if "reference" in a.groups and ("baseline" not in a.groups or a.split != "dev_anywhere"):
        p.error("Для побитной проверки также нужен baseline")
    if a.probe and a.split != "dev_anywhere":
        p.error("У проб без политики нет контрольных эпизодов")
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
