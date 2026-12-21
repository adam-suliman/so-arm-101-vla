"""Изолированный прогон альтернативного адаптера на неизменном журнале поиска YOLO."""

from __future__ import annotations
from pathlib import Path
import argparse
import json
import os
import re
import sys
import time

from simv4_budget import ROOT, OUT, check, kit

sys.path.insert(0, str(ROOT))
if "--kit" not in sys.argv:
    sys.path.append(str(ROOT / ".cache/simv4-extra"))
from simv4_sought_run import read, load_search, choice, repeat, operate, evaluate, totals, NOISE

DEV = "sought-yolo-dev24"
TEST = "sought-paired128"
PARTS = {DEV: (730000, 24), TEST: (760000, 128)}
PROTOCOL = ROOT / "experiments/rabbit-sim-v4/sought-pair-register.json"
SELECTION = ROOT / "experiments/rabbit-sim-v4/sought-pair-selection.json"
EXPERIMENT = "sought-ab-final128"


def require(flag, what):
    if not flag:
        raise ValueError(str(what))


def folder(name):
    if not isinstance(name, str) or not re.fullmatch("sought-ab-[a-z0-9-]{1,50}", name):
        raise ValueError("Укажите каталог с префиксом sought-ab-")
    return OUT / name


def adapter(name):
    from src.simv4_manifest import digest

    require(isinstance(name, str) and re.fullmatch("direct-[a-zA-Z0-9_-]{1,70}", name), name)
    data = OUT / name
    info = read(data / "info.json")
    result = read(data / "result.json")
    prior = read(OUT / "direct-brisk/info.json")
    require(
        info["schema"] == "simv4-raw-50"
        and info["trainer"] == "direct-v1"
        and info["config"]["run"] == name
        and info["source"] == prior["source"],
        name,
    )
    sha = digest(data / "best.safetensors")
    require(result["weights_sha256"] == sha, name)
    return dict(
        checkpoint=name,
        sha256=sha,
        adapter_info_sha256=digest(data / "info.json"),
        adapter_result_sha256=digest(data / "result.json"),
        base_sha256=info["source"]["sha256"],
    )


def assets():
    from src.simv4_manifest import digest
    from simv4_sought_env import sources

    table = sources("yolo", play=True)
    for key in ("branch", "pair", "audit"):
        rel = f"scripts/simv4_sought_{key}.py"
        table[rel] = digest(ROOT / rel)
    return table


def check_source(source):
    from src.simv4_manifest import digest

    require(source in PARTS, "Для сравнения разрешены только две закреплённые серии")
    directory = OUT / source
    header, tests, journal = load_search(directory)
    require(
        (header["begin"], header["count"]) == PARTS[source] and header["vision"] == "yolo", source
    )
    return (
        dict(
            run=source,
            hash=header["hash"],
            scan_sha256=digest(directory / "scan/result.json"),
            begin=header["begin"],
            count=header["count"],
            vision=header["vision"],
        ),
        tests,
        journal,
    )


def permit(name, source, checkpoint):
    from src.simv4_manifest import digest

    base = choice()
    selected = adapter(checkpoint)
    require(
        base["sha256"] != selected["sha256"],
        "Повторный запуск исходного адаптера не является альтернативой",
    )
    spec, tests, journal = check_source(source)
    protocol = read(PROTOCOL)
    require(
        protocol["sources"] == assets() and protocol["baseline"] == adapter(base["checkpoint"]),
        "Поменялись зависимости",
    )
    require(
        spec["hash"] == protocol["dev" if source == DEV else "test"]["hash"], "Изменён набор сцен"
    )
    if source == DEV:
        require(name != EXPERIMENT and spec["scan_sha256"] == protocol["dev"]["scan_sha256"], name)
    else:
        locked = read(SELECTION)
        require(
            locked["protocol_sha256"] == digest(PROTOCOL)
            and locked["selected"] == selected
            and name == EXPERIMENT
            and locked["paired_test"]
            and locked["test_source"] == source,
            "Открытие теста возможно только для выбранной модели",
        )
    return selected, spec, tests, journal


def execute(sim, a):
    import numpy as np
    from src.simv4_cases import HZ, SETUP, save
    from src.simv4_manifest import digest
    from simv4_sought_env import Episode, renderer
    from simv4_client import Client
    import simv4_sought_core as core

    selected, spec, tests, journal = permit(a.run, a.source, a.checkpoint)
    directory = folder(a.run)
    directory.mkdir(exist_ok=False)
    snapshot = assets()
    scene = renderer()
    started = time.perf_counter()
    client = Client(a.checkpoint, directory)
    rows = []
    try:
        require(client.sha == selected["sha256"], "Сменились веса")
        save(
            directory / "run.json",
            dict(
                schema="sought-branch-v1",
                run=a.run,
                search=spec,
                chosen=selected,
                hz=HZ,
                setup=SETUP,
                noise_base=NOISE,
                cycle=core.CYCLE,
                stride=core.STEP,
                sources=snapshot,
                protocol_sha256=digest(PROTOCOL),
                selection_sha256=digest(SELECTION) if a.source == TEST else None,
            ),
        )
        with (directory / "episodes.jsonl").open("x", encoding="utf8", buffering=1) as f:
            for j, (case, decision) in enumerate(zip(tests, journal)):
                t0 = time.perf_counter()
                uid = case["id"]
                scan = OUT / a.source / "scan" / (uid + ".npz")
                require(digest(scan) == decision["sha256"], uid)
                env = Episode(sim, scene, case)
                with np.load(scan, allow_pickle=False) as z:
                    playback, last = repeat(env.step, env.sensor, decision, z)
                index = decision["selected"]
                confirmed = index is not None
                active = confirmed and playback["ok"]
                if active:
                    last = core.bank()[index]
                result, profile = operate(
                    env.step, env.sensor, client, last, NOISE + spec["begin"] + j, active
                )
                issued, trace = env.archive()
                n = decision["steps"]
                stop = n + (core.CYCLE if active else 0)
                failure = "replay_mismatch" if confirmed else "search_" + decision["reason"]
                metrics = evaluate(env.initial, trace[n:stop], trace[stop:], case["goal"], failure)
                path = directory / (uid + ".npz")
                np.savez(
                    path,
                    initial=env.initial,
                    scan_commands=issued[:n].astype("f"),
                    scan_track=trace[:n],
                    commands=issued[n:stop],
                    track=trace[n:stop],
                    return_commands=issued[stop:].astype("f"),
                    return_track=trace[stop:],
                    **result,
                )
                row = dict(
                    id=uid,
                    scan_sha256=decision["sha256"],
                    selected=index,
                    scan_steps=n,
                    confirmed=confirmed,
                    started=active,
                    return_steps=len(trace) - stop,
                    total_steps=len(trace),
                    replay=playback,
                    sha256=digest(path),
                    wall=round(time.perf_counter() - t0, 4),
                    **profile,
                    **metrics,
                )
                print(json.dumps(row, allow_nan=False), file=f)
                rows.append(row)
                stats = totals(rows)
                save(directory / "progress.json", stats)
                print(
                    "BRANCH",
                    uid,
                    row["outcome"],
                    stats["complete"],
                    "/",
                    len(rows),
                    row["wall"],
                    flush=True,
                )
    finally:
        client.close()
    require(
        snapshot == assets() and selected == adapter(a.checkpoint),
        "Зависимости изменились во время прогона",
    )
    stats = dict(
        **totals(rows),
        schema="sought-branch-result-v1",
        wall=time.perf_counter() - started,
        header_sha256=digest(directory / "run.json"),
        journal_sha256=digest(directory / "episodes.jsonl"),
    )
    save(directory / "result.json", stats)
    print("BRANCH_RESULT", stats, flush=True)


def read_trial(name):
    from src.simv4_cases import SETUP, HZ
    from src.simv4_manifest import digest
    import simv4_sought_core as core

    path = OUT / name if name in PARTS else folder(name)
    h = read(path / "run.json")
    result = read(path / "result.json")
    require(
        result["header_sha256"] == digest(path / "run.json")
        and result["journal_sha256"] == digest(path / "episodes.jsonl"),
        name,
    )
    rows = [json.loads(line) for line in (path / "episodes.jsonl").read_bytes().splitlines()]
    require(all(result[k] == v for k, v in totals(rows).items()), name)
    require(
        h["run"] == name
        and h["hz"] == HZ
        and h["setup"] == SETUP
        and h["noise_base"] == NOISE
        and h["cycle"] == core.CYCLE
        and h["stride"] == core.STEP,
        name,
    )
    if name in PARTS:
        from simv4_sought_env import sources

        source = name
        a = adapter("direct-brisk")
        s, tests, journal = check_source(source)
        require(
            h["schema"] == "sought-native-v1"
            and h["hash"] == s["hash"]
            and h["scan_sha256"] == s["scan_sha256"]
            and h["chosen"] == choice()
            and h["chosen"]["sha256"] == a["sha256"]
            and h["sources"] == sources("yolo", play=True),
            name,
        )
    else:
        source = h["search"]["run"]
        a, s, tests, journal = permit(name, source, h["chosen"]["checkpoint"])
        require(
            h["schema"] == "sought-branch-v1"
            and h["search"] == s
            and h["chosen"] == a
            and h["sources"] == assets()
            and h["protocol_sha256"] == digest(PROTOCOL)
            and h["selection_sha256"] == (digest(SELECTION) if source == TEST else None),
            name,
        )
    require([r["id"] for r in rows] == [t["id"] for t in tests], name)
    return dict(
        name=name,
        source=source,
        items=rows,
        tests=tests,
        journal=journal,
        adapter=a,
        search=s,
        result_sha256=digest(path / "result.json"),
        totals=totals(rows),
    )


def inspect(name, rgb=False):
    from simv4_chunk_extra import memory_check
    from simv4_sought_audit import audit_search, audit_episode
    from simv4_sought_env import renderer
    from simv4_audit import interval
    from src.simv4_cases import save
    from src.simv4_manifest import digest

    memory_check(3400 if rgb else 2400)
    path = folder(name)
    data = read_trial(name)
    scene = renderer() if rgb else None
    details = []
    for j, (case, decision, row) in enumerate(
        zip(data["tests"], data["journal"], data["items"], strict=True)
    ):
        if j % 8 == 0:
            memory_check(1700)
        entry, observed = audit_search(OUT / data["source"], decision, "yolo", None)
        details.append(audit_episode(path, j, case, decision, row, entry, observed, scene))
        del observed
    proof = dict(
        schema="sought-branch-audit-v1",
        name=name,
        result_sha256=data["result_sha256"],
        hash=data["search"]["hash"],
        scan_sha256=data["search"]["scan_sha256"],
        audit_sha256=digest(ROOT / "scripts/simv4_sought_audit.py"),
        branch_sha256=digest(Path(__file__)),
        weights_sha256=data["adapter"]["sha256"],
        totals=data["totals"],
        recomputed_rgb=rgb,
        interval_95_pct={
            k: interval(data["totals"][k], len(details)) for k in ("complete", "complete_full")
        },
        peak_mib=memory_check(1500)["peak_commit_mib"],
    )
    save(path / ("audit-rgb.json" if rgb else "audit.json"), dict(**proof, episodes=details))
    print("BRANCH_AUDIT", name, proof["totals"], proof["interval_95_pct"], flush=True)
    return proof


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    p.add_argument("--source", choices=tuple(PARTS), default=DEV)
    p.add_argument("--checkpoint")
    p.add_argument("--audit", action="store_true")
    p.add_argument(
        "--rgb", action="store_true", help="Вместе с --audit заново отрисовать все входы SmolVLA"
    )
    p.add_argument("--check", action="store_true")
    p.add_argument("--kit", action="store_true")
    a = p.parse_args()
    os.environ.update(
        SIMV4_RTX_WHITE="0", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"
    )
    path = folder(a.run)
    if a.audit:
        if a.kit or a.check:
            p.error("Проверка выполняется отдельно от запуска")
        inspect(a.run, a.rgb)
        return
    if path.exists() or a.rgb:
        p.error("Для исполнения требуется новое имя каталога без --rgb")
    if not a.checkpoint and a.source == TEST:
        a.checkpoint = read(SELECTION)["selected"]["checkpoint"]
    if not a.checkpoint:
        p.error("Укажите --checkpoint direct-...")
    if not a.kit:
        from simv4_chunk_extra import memory_check

        memory_check(2400)
        ainfo, spec, _, _ = permit(a.run, a.source, a.checkpoint)
        print("BRANCH_READY", spec, ainfo, flush=True)
        if a.check:
            return
        check(5200, 3650, 1024, commit=5380)
        code = kit(Path(__file__).resolve(), sys.argv[1:])
        if not (path / "result.json").is_file():
            raise RuntimeError("Нет результата альтернативной политики")
        raise SystemExit(code)
    from simv4_physx import Sim, boot

    app = boot()
    try:
        sim = Sim()
        try:
            from simv4_sought_env import setup

            setup()
            execute(sim, a)
        finally:
            sim.close()
    finally:
        app.shutdown()


if __name__ == "__main__":
    main()
