"""Этап A. Девять физических станций, RGB-поиск и подтверждение обзора в трёх соседних кадрах."""

from pathlib import Path
import argparse
import json
import os
import sys
import time

from simv4_budget import ROOT, OUT, check, kit

sys.path.insert(0, str(ROOT))


def search(step, sensor, client):
    """Нет меток, изображения со стороны, идентификатора случая и доступа к состоянию движка."""
    import numpy as np
    import simv4_sought_core as core

    ticks, frames = [], []

    def packet(times):
        observed = [sensor(t) for t in times]
        ticks.extend(times)
        frames.extend(observed)
        return client.predict(observed)

    commands, marks = core.scan()
    step(commands)
    search_result = packet(marks)
    position = commands[-1]
    clock = len(commands)
    index = None
    attempts = []
    for proposal in search_result["ranked"]:
        i = proposal["index"]
        commands, marks = core.approach(position, i)
        step(commands)
        response = packet(clock + marks)
        clock += len(commands)
        position = commands[-1]
        attempts.append(dict(index=i, result=response))
        if response["ok"]:
            index = i
            break
    status = (
        "confirmed" if index is not None else ("rejected" if attempts else search_result["reason"])
    )
    return dict(
        decision=search_result, checks=attempts, selected=index, reason=status, steps=clock
    ), dict(
        ticks=np.array(ticks),
        q=np.stack([q for q, _ in frames]),
        rgb=np.stack([rgb for _, rgb in frames]),
    )


def run(sim, args):
    import numpy as np
    from src.simv4_cases import HZ, cases, fingerprint, save
    from src.simv4_manifest import digest
    from simv4_sought_vision import Vision
    from simv4_sought_env import directory, renderer, sources, Episode
    from simv4_sought_core import GATE
    from collections import Counter

    folder = directory(args.run) / "scan"
    folder.mkdir(parents=True, exist_ok=False)
    script_sha = sources(args.vision)
    scene = renderer()
    tests = cases("sector", args.count, args.begin)
    started = time.perf_counter()
    client = Vision(args.vision, folder)
    counts = Counter()
    peak = int(client.hello["peak_mib"])
    try:
        save(
            folder / "run.json",
            dict(
                schema="sought-scan-v1",
                run=args.run,
                begin=args.begin,
                count=args.count,
                hash=fingerprint(tests),
                split="sector",
                hz=HZ,
                vision=args.vision,
                gate=GATE,
                sources=script_sha,
                client=client.hello,
                policy_inputs=["wrist_rgb", "q_rad"],
            ),
        )
        with (folder / "episodes.jsonl").open("x", encoding="utf8", buffering=1) as log:
            for j, case in enumerate(tests):
                env = Episode(sim, scene, case)
                row, sensors = search(env.step, env.sensor, client)
                commands, track = env.archive()
                assert len(commands) == row["steps"]
                path = folder / (case["id"] + ".npz")
                np.savez(path, initial=env.initial, commands=commands, track=track, **sensors)
                del sensors
                row.update(id=case["id"], sha256=digest(path))
                counts[row["reason"]] += 1
                peak = max(
                    peak,
                    row["decision"]["peak_mib"],
                    *(v["result"]["peak_mib"] for v in row["checks"]),
                )
                print(json.dumps(row, allow_nan=False), file=log)
                if j < 6 or (j + 1) % 8 == 0 or j + 1 == len(tests):
                    print(
                        "SEARCH",
                        j + 1,
                        dict(counts),
                        "selected",
                        row["selected"],
                        "n",
                        len(row["checks"]),
                        "worker_peak_mib",
                        peak,
                        round(time.perf_counter() - started, 2),
                        flush=True,
                    )
    finally:
        client.close()
    if script_sha != sources(args.vision):
        raise RuntimeError("Изменились исходники поиска")
    summary = dict(
        schema="sought-scan-result-v1",
        count=len(tests),
        counts=dict(counts),
        confirmed=counts["confirmed"],
        peak_worker_mib=peak,
        wall_s=time.perf_counter() - started,
        header_sha256=digest(folder / "run.json"),
        journal_sha256=digest(folder / "episodes.jsonl"),
    )
    save(folder / "result.json", summary)
    print("SEARCH_RESULT", summary, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    p.add_argument("--kit", action="store_true")
    p.add_argument("--begin", type=int, default=720000)
    p.add_argument("--count", type=int, default=6)
    p.add_argument("--vision", choices=("multi", "yolo", "yolo-roi"), default="yolo")
    args = p.parse_args()
    if (
        not args.run.startswith("sought-")
        or Path(args.run).name != args.run
        or (OUT / args.run).exists()
    ):
        p.error("Нужен новый каталог с префиксом sought-")
    if not 1 <= args.count <= 256 or not 720000 <= args.begin <= 800000 - args.count:
        p.error("Требуется 1–256 новых эпизодов с индексами 720000–799999")
    os.environ["SIMV4_RTX_WHITE"] = "0"
    if not args.kit:
        check(3700, 0, 1024 + args.count * 17, commit=3700)
        code = kit(Path(__file__).resolve(), sys.argv[1:])
        if not (OUT / args.run / "scan/result.json").is_file():
            raise RuntimeError("Нет результата поиска в PhysX")
        raise SystemExit(code)
    from simv4_physx import Sim, boot

    app = boot()
    try:
        sim = Sim()
        try:
            from simv4_sought_env import setup

            setup()
            run(sim, args)
        finally:
            sim.close()
    finally:
        app.shutdown()


if __name__ == "__main__":
    main()
