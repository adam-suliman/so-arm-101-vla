"""Слепое испытание key4 у кромок белой цели и на близких стартах. Только симуляция."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from time import perf_counter
from types import SimpleNamespace

import simv4_adaptive as ad
import numpy as np
from src.simv4_cases import ROOT, OUT, EXP, HZ, CELL, SETUP, save, fingerprint
from src.simv4_manifest import digest
from src.simv4_square import SPLITS, sequence

HERE = Path(__file__).resolve()
PLAN = ROOT / "experiments/rabbit-sim-v4-square/protocol.json"
SETTINGS = dict(
    **ad.CONFIG,
    engine="cal",
    scale=0.72,
    attempts=2,
    full_scan=False,
    pulse="none",
    effect="clean",
    level="strong",
    snapshots=0,
    scene=None,
    begin=0,
)
FROZEN_FILES = (
    HERE,
    HERE.with_name("simv4_square_audit.py"),
    ROOT / "src/simv4_square.py",
    ROOT / "scripts/simv4_adaptive.py",
    ROOT / "scripts/simv4_adaptive_audit.py",
    ROOT / "scripts/simv4_online_run.py",
    ROOT / "scripts/simv4_online_audit.py",
    ROOT / "scripts/simv4_audit.py",
    ROOT / "scripts/simv4_bench_service.py",
    ROOT / "scripts/simv4_physx.py",
    ROOT / "scripts/simv4_six.py",
    ROOT / "src/simv4_cases.py",
    ROOT / "src/simv4_score.py",
    ROOT / "src/simv4_online.py",
    ROOT / "src/simv4_aim.py",
    ROOT / "src/rabbit_placement.py",
    ROOT / "src/simv4_balance.py",
    ROOT / "src/simv4_selfcal.py",
    ROOT / "src/simv4_rgb6.py",
    ROOT / "configs/sim_workcell.json",
    EXP / "hull.json",
    EXP / "selection-primary.json",
    EXP / "online-selection.json",
    OUT / "graph4b/verification.json",
    ROOT / "outputs/rabbit-sim-v4-selfcal/hand.json",
    ROOT / "outputs/rabbit-sim-v4-rgb6/first/weights.json",
)


def read(path):
    return json.loads(path.read_bytes())


def folder(name):
    if not re.fullmatch(r"square-[a-zA-Z0-9_-]{1,54}", name):
        raise ValueError("Ожидается имя square-... без пути")
    d = OUT / name
    if d.resolve() != OUT.resolve() / name:
        raise ValueError("Каталог находится за пределами эксперимента")
    return d


def fixed():
    selected = read(EXP / "selection-primary.json")
    assert (
        SETTINGS["scale"] == ad.default_scale() and SETTINGS["checkpoint"] == selected["checkpoint"]
    )
    assert SETTINGS["vision"] == selected["vision"]
    return dict(
        schema="square-v1",
        policy_sha256=selected["policy_sha256"],
        settings=SETTINGS,
        sources={p.relative_to(ROOT).as_posix(): digest(p) for p in FROZEN_FILES},
        inclusion="All starts, including resets, search misses and initial full overlaps.",
        primary="Last align, bilateral lift 6 ticks, release, overlap and settled last 30 ticks, measured home.",
        secondary="Entire projection in goal for those 30 ticks and measured home.",
        control="Also count successful placement with retained contact up to commanded release.",
        grouping="Report planned strata and measured initial geometry separately. Pilot excluded.",
    )


def freeze():
    """Записывает только проверочные суммы стартов. Ни политики, ни симуляции здесь нет."""
    if PLAN.exists():
        raise FileExistsError(PLAN)
    sets = {
        k: dict(first=first, count=n, sha256=fingerprint(sequence(k)))
        for k, (first, n) in SPLITS.items()
    }
    PLAN.parent.mkdir(exist_ok=True)
    with PLAN.open("x", encoding="utf8") as handle:
        json.dump(dict(**fixed(), sets=sets), handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    print("SQUARE_FREEZE", sets, digest(PLAN), flush=True)


def locked(suite):
    plan = read(PLAN)
    group = plan.pop("sets")
    if plan != fixed() or group.keys() != SPLITS.keys():
        raise RuntimeError("Изменилась зафиксированная реализация")
    cases = sequence(suite)
    first, count = SPLITS[suite]
    assert group[suite] == dict(first=first, count=count, sha256=fingerprint(cases))
    assert len(cases) == count and [c["seed"] for c in cases] == list(range(first, first + count))
    return cases


def deps(a):
    paths = ad.deps(a)
    for p in (*FROZEN_FILES, PLAN):
        key = p.relative_to(ROOT).as_posix()
        sha = digest(p)
        if key in paths:
            assert paths[key] == sha
        paths[key] = sha
    assert paths["outputs/rabbit-sim-v4/key4/best.safetensors"] == read(PLAN)["policy_sha256"]
    return paths


def approved(name):
    """Пилот проверяет целостность ввода и учёта. Порог качества для допуска отсутствует."""
    d = folder(name)
    a = read(d / "square-audit.json")
    assert a["suite"] == "pilot" and a["all"]["n"] == SPLITS["pilot"][1]
    assert a["plan"] == digest(PLAN) and a["name"] == name
    for part, sha in a["sources"].items():
        assert part in (
            "run.json",
            "episodes.jsonl",
            "result.json",
            "policy.json",
            "transport.json",
        )
        assert sha == digest(d / part)
    assert len(a["sources"]) == 5
    return digest(d / "square-audit.json")


def options(suite, name, pilot=None):
    assert suite in SPLITS and ((suite == "pilot") == (pilot is None))
    folder(name)
    return SimpleNamespace(
        **SETTINGS,
        kit=True,
        split="square_" + suite,
        suite=suite,
        run=name,
        count=SPLITS[suite][1],
        pilot=pilot,
    )


def q_hash(frames):
    q = np.asarray([sample[0] for sample in frames], dtype="<f8", order="C")
    assert q.shape == (len(frames), 6) and np.isfinite(q).all()
    return hashlib.sha256(q).hexdigest()


class Client(ad.Client):
    def predict(self, frames):
        self.hashes.append(q_hash(frames))
        return super().predict(frames)


class Recorder(ad.drop.DropSim):
    """Сохранение фактического reset, включая 30 штатных и до 90 дополнительных тактов."""

    def reset(self, pose, home, goal):
        self.initial = np.array(pose, copy=True)
        self.prefix = []
        self.remaining = 120
        return super().reset(pose, home, goal)

    def step(self, commands):
        trace = super().step(commands)
        n = min(self.remaining, len(trace))
        if n:
            self.prefix.append(trace[:n].copy())
            self.remaining -= n
        return trace

    def save_reset(self, dest, row):
        trace = np.vstack(self.prefix)[: 30 + row["extra_settle_steps"]]
        assert len(trace) == 30 + row["extra_settle_steps"] and trace[-1].tolist() == row["initial"]
        np.savez(dest, pose=self.initial, track=trace)
        return digest(dest)


def evaluate(sim, a):
    from src.simv4_render import Renderer
    from so101_kinematics import SO101Kinematics

    cases = locked(a.suite)
    pilot = approved(a.pilot) if a.pilot else None
    d = folder(a.run)
    d.mkdir(exist_ok=False)
    (d / "resets").mkdir()
    files = deps(a)
    save(
        d / "run.json",
        dict(
            schema="adaptive-1",
            args=vars(a),
            cases=cases,
            hash=fingerprint(cases),
            files=files,
            hz=HZ,
            setup=SETUP,
            cell=CELL,
            command=sys.argv[1:],
            square_plan=digest(PLAN),
            pilot_audit=pilot,
        ),
    )
    base = Renderer(SO101Kinematics(), SETUP, fast=True)
    client = Client(a.checkpoint)
    rows = []
    start = perf_counter()
    try:
        assert client.sha == files["outputs/rabbit-sim-v4/key4/best.safetensors"]
        save(
            d / "policy.json",
            dict(
                sha256=client.sha,
                checkpoint=a.checkpoint,
                views=ad.stations().tolist(),
                engine=a.engine,
            ),
        )
        with (d / "episodes.jsonl").open("x", encoding="utf8", buffering=1) as log:
            for i, case in enumerate(cases):
                before = perf_counter()
                client.hashes = []
                row = ad.trial(sim, base, client, case, d, a, False)
                row["q_sha256"] = client.hashes
                row["reset_sha256"] = sim.save_reset(d / "resets" / (case["id"] + ".npz"), row)
                row["wall"] = perf_counter() - before
                assert len(client.hashes) == row.get("queries", 0)
                rows.append(row)
                log.write(json.dumps(row, allow_nan=False) + "\n")
                print(
                    "SQUARE",
                    case["id"],
                    case["group"],
                    row.get("scan_views"),
                    row["outcome"],
                    row.get("returned"),
                    round(row["wall"], 2),
                    flush=True,
                )
                if i % 10 == 0:
                    save(d / "progress.json", ad.totals(rows))
    finally:
        client.close()
    result = dict(
        **ad.totals(rows), wall=perf_counter() - start, rows_sha256=digest(d / "episodes.jsonl")
    )
    save(d / "result.json", result)
    print("SQUARE_DONE", result, flush=True)


def parent(a):
    if "SIMV4_PIPE" in os.environ:
        raise RuntimeError("Уже запущен внешний сервис")
    ad.check(6950, 4420, 1600, commit=6210)
    # Только процесс симуляции строит стартовые позы. В политике нет обращения к sequence().
    expected = fixed()
    assert expected == {k: v for k, v in read(PLAN).items() if k != "sets"}
    if a.pilot:
        approved(a.pilot)
    manifest = deps(a)
    from simv4_bench_service import Service

    server = ad.Stream(Service(a.engine), a.checkpoint)
    try:
        os.environ.update(SIMV4_PIPE=server.path, SIMV4_NONCE=server.auth.hex())
        ad.check(3000, 1350, 1060, commit=1760)
        d = folder(a.run)
        code = ad.kit(HERE, sys.argv[1:])
        if code or server.errors or not (d / "result.json").is_file():
            raise RuntimeError((a.run, code, server.errors))
        run = read(d / "run.json")
        assert run["files"] == manifest == deps(a)
        calls = sum(
            json.loads(line).get("queries", 0)
            for line in (d / "episodes.jsonl").read_bytes().splitlines()
        )
        assert server.calls == calls
        save(
            d / "transport.json",
            dict(n=calls, logs=digest(d / "episodes.jsonl"), files=digest(d / "run.json")),
        )
    finally:
        server.close()


def main():
    if not __debug__:
        raise RuntimeError("Включите проверки Python")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("suite", choices=tuple(SPLITS), nargs="?")
    p.add_argument("--freeze", action="store_true")
    p.add_argument("--kit", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--run", help="Новый каталог square-... внутри outputs/rabbit-sim-v4")
    p.add_argument("--pilot", help="Проверенный пилот, по умолчанию square-pilot")
    p.add_argument("--online", action="store_true", help="Включён всегда")
    p.add_argument("--adaptive", action="store_true", help="Включён всегда")
    p.add_argument("--effect", choices=["clean"], default="clean")
    p.add_argument("--level", choices=["strong"], default="strong")
    flags = p.parse_args()
    if flags.freeze:
        if flags.suite or flags.kit or flags.run or flags.pilot:
            p.error("--freeze выполняется отдельно")
        return freeze()
    if not flags.suite or flags.suite == "pilot" and flags.pilot:
        p.error("Нужен pilot, edge или near. Сам pilot не зависит от другой серии")
    pilot = (flags.pilot or "square-pilot") if flags.suite != "pilot" else None
    a = options(flags.suite, flags.run or "square-" + flags.suite, pilot)
    if folder(a.run).exists():
        p.error("Имя занято. Выберите новый --run square-...")
    os.environ.update(SIMV4_RTX_WHITE="0", SIMV4_VISION=a.vision, NVIDIA_TF32_OVERRIDE="0")
    if not flags.kit:
        return parent(a)
    if "SIMV4_PIPE" not in os.environ:
        raise RuntimeError("Нет локального сервиса")
    app = ad.drop.boot()
    try:
        sim = Recorder()
        try:
            evaluate(sim, a)
        finally:
            sim.close()
    finally:
        app.shutdown()


if __name__ == "__main__":
    main()
