"""Явная расстановка в проверенном секторе. Обзор и политика выполняются одним экземпляром PhysX."""

from pathlib import Path
from types import SimpleNamespace
import argparse
import json
import math
import os
import sys
import time

from simv4_budget import ROOT, OUT, check, kit

sys.path.insert(0, str(ROOT))


def scene(values, begin):
    from src.simv4_cases import CELL, requested_cases

    fixed = [round(v * 1000, 8) for v in CELL["goal_center_xy_m"]]
    points = [float(x) for x in values]
    if len(points) == 3:
        points += fixed
    if len(points) != 5 or not all(math.isfinite(v) for v in points):
        raise ValueError(
            "Укажите X, Y в мм и угол в градусах. Последние два числа задают фиксированный квадрат."
        )
    if points[-2:] != fixed:
        raise ValueError(f"В --sought квадрат закреплён в точке {fixed[0]:g} {fixed[1]:g} мм")
    x, y, a = points[:3]
    if math.hypot(x - fixed[0], y - fixed[1]) < 85.0:
        raise ValueError("При старте между центрами фигурки и квадрата нужно не меньше 85 мм.")
    r = math.hypot(x - 5, y - 20)
    phi = math.degrees(math.atan2(y - 20, x - 5))
    if not (
        186 - 1.0e-7 <= r <= 253 + 1.0e-7 and -9 - 1.0e-7 <= phi <= 36 + 1.0e-7 and -60 <= a <= 60
    ):
        raise ValueError(
            "Позиция вне сектора. От точки (5, 20) мм нужен радиус 186–253 мм, "
            "азимут от −9° до 36°, поворот зайца от −60° до 60°."
        )
    (case,) = requested_cases(SimpleNamespace(split="demo", count=1, begin=begin, scene=points))
    return points, case


def assets():
    from simv4_sought_env import sources
    from src.simv4_manifest import digest

    return dict(
        sources("yolo", play=True), **{"scripts/simv4_sought_manual.py": digest(Path(__file__))}
    )


def simulate(sim, args):
    import numpy as np
    import simv4_sought_run as play
    from simv4_sought_scan import search
    from simv4_sought_env import directory, renderer, Episode
    from simv4_sought_vision import Vision
    from simv4_sought_core import bank, CYCLE
    from simv4_client import Client
    from src.simv4_cases import fingerprint, save
    from src.simv4_manifest import digest

    started = time.perf_counter()
    samples, case = scene(args.scene, args.begin)
    folder = directory(args.run)
    scan = folder / "scan"
    scan.mkdir(exist_ok=False, parents=True)
    model = play.choice()
    manifest = assets()
    robot = renderer()
    uid = case["id"]
    cpu = Vision("yolo", scan)
    try:
        state = Episode(sim, robot, case)
        observation, packet = search(state.step, state.sensor, cpu)
        archive, trace = state.archive()
        path = scan / (uid + ".npz")
        np.savez(path, initial=state.initial, commands=archive, track=trace, **packet)
        observation.update(id=uid, sha256=digest(path))
        del packet
        print("SEARCH", uid, observation["reason"], observation["selected"], flush=True)
        save(scan / "decision.json", observation)
    finally:
        cpu.close()
    header = dict(
        schema="sought-manual-v1",
        run=args.run,
        scene=samples,
        begin=args.begin,
        vision="yolo",
        hash=fingerprint([case]),
        client=cpu.hello,
        chosen=model,
        sources=manifest,
        decision_sha256=digest(scan / "decision.json"),
    )
    save(folder / "run.json", header)
    enabled = observation["selected"] is not None
    env = Episode(sim, robot, case)
    with np.load(path, allow_pickle=False) as z:
        replay, last = play.repeat(env.step, env.sensor, observation, z)
    active = enabled and replay["ok"]
    client = None
    try:
        if active:
            client = Client(model["checkpoint"], folder)
            if client.sha != model["sha256"]:
                raise ValueError("Изменились веса")
            last = bank()[observation["selected"]]
        payload, profile = play.operate(
            env.step, env.sensor, client, last, play.NOISE + args.begin, active
        )
    finally:
        if client is not None:
            client.close()
    controls, history = env.archive()
    n = observation["steps"]
    stop = n + (CYCLE if active else 0)
    why = "replay_mismatch" if enabled else "search_" + observation["reason"]
    evaluation = play.evaluate(env.initial, history[n:stop], history[stop:], case["goal"], why)
    result = folder / path.name
    np.savez(
        result,
        initial=env.initial,
        scan_commands=controls[:n].astype("f"),
        scan_track=history[:n],
        commands=controls[n:stop],
        track=history[n:stop],
        return_commands=controls[stop:].astype("f"),
        return_track=history[stop:],
        **payload,
    )
    row = dict(
        id=uid,
        scan_sha256=observation["sha256"],
        selected=observation["selected"],
        scan_steps=n,
        confirmed=enabled,
        started=active,
        return_steps=len(history) - stop,
        total_steps=len(history),
        replay=replay,
        sha256=digest(result),
        wall=round(time.perf_counter() - started, 4),
        **profile,
        **evaluation,
    )
    with (folder / "episodes.jsonl").open("x", encoding="utf8") as stream:
        print(json.dumps(row, allow_nan=False), file=stream)
    totals = dict(
        **play.totals([row]),
        schema="sought-manual-result-v1",
        wall=row["wall"],
        header_sha256=digest(folder / "run.json"),
        journal_sha256=digest(folder / "episodes.jsonl"),
    )
    save(folder / "result.json", totals)
    print("SOUGHT_RESULT", totals, flush=True)


def load(folder):
    from src.simv4_cases import fingerprint
    from src.simv4_manifest import digest
    from simv4_sought_vision import digest as vision_sha
    from simv4_sought_run import read, choice

    header = read(folder / "run.json")
    observation = read(folder / "scan/decision.json")
    _, case = scene(header["scene"], header["begin"])
    if (
        header["schema"] != "sought-manual-v1"
        or header["hash"] != fingerprint([case])
        or header["run"] != folder.name
        or header["chosen"] != choice()
        or header["sources"] != assets()
        or header["client"]["digest"] != vision_sha("yolo")
        or observation["id"] != case["id"]
        or header["decision_sha256"] != digest(folder / "scan/decision.json")
    ):
        raise ValueError("Изменились данные или код")
    return header, [case], [observation]


def inspect(folder):
    from simv4_sought_audit import audit_search, audit_episode
    from simv4_sought_run import read, totals
    from src.simv4_cases import save
    from src.simv4_manifest import digest

    header, (case,), (scan,) = load(folder)
    rows = [json.loads(line) for line in (folder / "episodes.jsonl").read_bytes().splitlines()]
    result = read(folder / "result.json")
    if (
        len(rows) != 1
        or digest(folder / "run.json") != result["header_sha256"]
        or digest(folder / "episodes.jsonl") != result["journal_sha256"]
        or any(result[k] != v for k, v in totals(rows).items())
    ):
        raise ValueError("Изменились результаты")
    entry, sensors = audit_search(folder, scan, header["vision"], None)
    check = audit_episode(folder, 0, case, scan, rows[0], entry, sensors, None)
    output = dict(
        schema="sought-manual-audit-v1",
        result_sha256=digest(folder / "result.json"),
        totals=totals(rows),
        episodes=[check],
        weights_sha256=header["chosen"]["sha256"],
    )
    save(folder / "audit.json", output)
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    p.add_argument("--begin", type=int, default=750000)
    p.add_argument("--scene", nargs="+", type=float, required=True)
    p.add_argument("--kit", action="store_true")
    a = p.parse_args()
    if (
        not 720000 <= a.begin < 800000
        or not a.run.startswith("sought-")
        or Path(a.run).name != a.run
        or (OUT / a.run).exists()
    ):
        p.error("Нужен индекс 720000–799999 и новый каталог с префиксом sought-")
    os.environ["SIMV4_RTX_WHITE"] = "0"
    if not a.kit:
        sys.path.append(str(ROOT / ".cache/simv4-extra"))
        scene(a.scene, a.begin)
        check(5200, 3650, 1024, commit=5380)
        code = kit(Path(__file__).resolve(), sys.argv[1:])
        if not (OUT / a.run / "result.json").is_file():
            raise RuntimeError("Нет результата ручной сцены")
        raise SystemExit(code)
    from simv4_physx import Sim, boot

    app = boot()
    try:
        sim = Sim()
        try:
            from simv4_sought_env import setup

            setup()
            simulate(sim, a)
        finally:
            sim.close()
    finally:
        app.shutdown()


if __name__ == "__main__":
    main()
