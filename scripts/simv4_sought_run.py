"""Этап B. Повтор синхронного поиска в PhysX, затем 600 команд SmolVLA и физический возврат."""

from pathlib import Path
import argparse
import json
import os
import sys
import time

from simv4_budget import ROOT, OUT, check, kit

sys.path.insert(0, str(ROOT))

CHOICE = "cc51eea1961531fbece74c8be36ae3b9719688e1cdc49e870af85ffe01b41f1b"
NOISE = 86000000
MAX_HOME_ERROR_DEG = 1.0
MAX_REPLAY_MAE = 1.0
MAX_REPLAY_DEG = 0.05


def read(path):
    return json.loads(path.read_bytes())


def choice():
    from src.simv4_manifest import digest
    from src.benchmark_sources import matches_source

    path = ROOT / "experiments/rabbit-sim-v4/direct-choice.json"
    if digest(path) != CHOICE:
        raise ValueError("Изменился выбор политики")
    data = read(path)
    chosen = data["chosen"]
    if chosen["checkpoint"] != "direct-brisk":
        raise ValueError("Ожидается direct-brisk")
    checks = dict(data["runtime"])
    for name, key in [
        ("best.safetensors", "sha256"),
        ("info.json", "adapter_info_sha256"),
        ("result.json", "adapter_result_sha256"),
    ]:
        checks["outputs/rabbit-sim-v4/direct-brisk/" + name] = chosen[key]
    for p, sha in checks.items():
        if not matches_source(p, digest(ROOT / p), sha):
            raise ValueError(f"Изменился файл {p}")
    return chosen


def load_search(folder):
    from src.simv4_cases import cases, fingerprint
    from src.simv4_manifest import digest
    from simv4_sought_env import sources
    from simv4_sought_vision import digest as vision_digest

    s = folder / "scan"
    recorded = read(s / "result.json")
    header = read(s / "run.json")
    if (
        digest(s / "run.json") != recorded["header_sha256"]
        or digest(s / "episodes.jsonl") != recorded["journal_sha256"]
        or header["run"] != folder.name
        or header["schema"] != "sought-scan-v1"
        or header["client"]["digest"] != vision_digest(header["vision"])
        or header["sources"] != sources(header["vision"])
    ):
        raise ValueError("Поиск изменился после запуска")
    tests = cases("sector", header["count"], header["begin"])
    journal = [json.loads(line) for line in (s / "episodes.jsonl").read_bytes().splitlines()]
    if (
        fingerprint(tests) != header["hash"]
        or [c["id"] for c in tests] != [r["id"] for r in journal]
        or sum(r["selected"] is not None for r in journal) != recorded["confirmed"]
    ):
        raise ValueError("Порядок или состав случаев изменился")
    return header, tests, journal


def route(row):
    """Исключительно результаты RGB-поиска. Уставки повторно вычисляются по выбранным ракурсам."""
    import simv4_sought_core as core

    commands, marks = core.scan()
    yield commands, marks, row["decision"]
    accepted = None
    choices = row["decision"]["ranked"]
    if len(choices) > core.ATTEMPTS or len(row["checks"]) > len(choices):
        raise ValueError("Лишнее подтверждение")
    for proposal, event in zip(choices, row["checks"]):
        index = event["index"]
        if accepted is not None or index != proposal["index"] or not 0 <= index < len(core.bank()):
            raise ValueError("Ошибочный выбор позиции по RGB")
        commands, marks = core.approach(commands[-1], index)
        result = event["result"]
        expected = core.gate(result["observations"])
        if any(result[k] != v for k, v in expected.items()):
            raise ValueError("Ошибочный контроль ROI")
        yield commands, marks, result
        if result["ok"]:
            accepted = index
    if accepted != row["selected"] or (accepted is None and len(row["checks"]) != len(choices)):
        raise ValueError("Неверная передача управления")


def repeat(step, sensor, row, record):
    """Движение с самого первого кадра, без сброса на выбранную позицию."""
    import numpy as np
    import simv4_sought_core as core

    ticks, qs, imgs = record["ticks"], record["q"], record["rgb"]
    issued = record["commands"]
    offset = n = 0
    mae = []
    err = []
    hashes = []
    for commands, marks, decision in route(row):
        end = offset + len(commands)
        if not np.array_equal(issued[offset:end], commands) or not np.array_equal(
            ticks[n : n + len(marks)], offset + marks
        ):
            raise ValueError("Изменились команды поиска")
        step(commands)
        frames = [sensor(offset + i) for i in marks]
        hashes.append(core.frames_sha(frames))
        previous = list(zip(qs[n : n + len(marks)], imgs[n : n + len(marks)]))
        if core.frames_sha(previous) != decision["rgb_sha256"]:
            raise ValueError("Изменились кадры поиска")
        for (q, rgb), (prior_q, prior_rgb) in zip(frames, previous):
            mae.append(float(np.abs(rgb.astype("i2") - prior_rgb).mean()))
            err.append(float(np.rad2deg(abs(q - prior_q)).max()))
        offset = end
        n += len(marks)
    if (
        offset != len(issued)
        or row["steps"] != offset
        or n != len(ticks)
        or len(qs) != n
        or len(imgs) != n
    ):
        raise ValueError("Длина поиска изменилась")
    consistent = max(mae) < MAX_REPLAY_MAE and max(err) < MAX_REPLAY_DEG
    return dict(ok=consistent, mae=mae, q_error_deg=err, rgb_sha256=hashes), commands[-1]


def operate(step, sensor, client, start, seed, enabled):
    """Фиксированный горизонт VLA независимо от датчиков касания. Возврат после VLA не улучшает оценку."""
    import numpy as np
    import simv4_sought_core as core
    from src.rabbit_sim import MotionPlan

    outputs, measurements, hashes, latency = [], [], [], []
    peak = 0
    last = start
    if enabled:
        plan = MotionPlan(core.SETUP, core.LIMITS, start)
        for k in range(0, core.CYCLE, core.STEP):
            q, rgb = sensor()
            pred = client.predict([(q, rgb)], seed=seed if k == 0 else None)
            if "error" in pred:
                raise RuntimeError(pred)
            actions = np.array(pred["actions"])
            if actions.shape != (50, 6) or not np.isfinite(actions).all():
                raise ValueError("Неверный ответ SmolVLA")
            controls = np.array([u for u, _, _ in plan.block(actions, core.STEP)])
            step(controls)
            outputs.append(actions)
            measurements.append(q)
            hashes.append(pred["rgb_sha256"])
            latency.append(pred["policy_ms"])
            peak = max(peak, pred["peak_vram_mb"])
            last = controls[-1]
    depart, ends = core.go_home(last)
    step(depart)
    return (
        dict(
            raw=np.asarray(outputs).reshape(-1, 50, 6),
            q=np.asarray(measurements).reshape(-1, 6),
            policy_ms=np.asarray(latency),
            rgb_sha256=np.asarray(hashes, dtype="S64"),
            return_ends=ends,
        ),
        dict(
            queries=len(outputs),
            noise_seed=seed if enabled else None,
            peak_vram_mb=peak,
            inference_ms=np.percentile(latency, [50, 95]).tolist() if enabled else [],
        ),
    )


def evaluate(initial, policy, park, goal, failure):
    """Считаем перенос до возврата. Поза обзора имеет 30° раскрытия, проверяем отсутствие контактов."""
    import numpy as np
    from src.simv4_cases import HZ, vertices, TABLE, CELL
    from src.simv4_score import score
    from src.rabbit_placement import overlap

    movement = (
        score(policy, goal) if len(policy) else dict(outcome=failure, success=False, full=False)
    )
    last = park[-HZ:]
    error = float(np.rad2deg(abs(last[:, :6] - initial[:6])).max())
    clear = bool((last[:, 19:] < 0.005).all())
    stopped = bool((np.abs(np.diff(last[:, :6], axis=0)) < np.deg2rad(0.1)).all())
    home = clear and stopped and error <= MAX_HOME_ERROR_DEG
    pts = vertices(last[:, 6:13])
    rest = bool(
        (np.abs(pts[:, :, 2].min(1) - TABLE) < 0.008).all()
        and (np.linalg.norm(last[:, 13:16], axis=1) < 0.025).all()
        and (np.linalg.norm(last[:, 16:19], axis=1) < 0.5).all()
        and clear
    )
    area = min(overlap(v, goal, CELL["goal_size_xy_m"]) for v in pts)
    inside = bool((np.abs(pts[:, :, :2] - goal) <= np.asarray(CELL["goal_size_xy_m"]) / 2).all())
    no_retouch = bool((park[:, 19:] < 0.005).all())
    held = bool(movement["success"] and rest and area > 1.0e-6 and no_retouch)
    return dict(
        **movement,
        returned=home,
        return_error_deg=error,
        return_clear=clear,
        return_stopped=stopped,
        no_retouch=no_retouch,
        after_rest=rest,
        after_overlap_mm2=round(float(area), 2),
        after_inside=inside,
        kept=held,
        complete=held and home,
        complete_full=bool(held and home and inside and movement["full"]),
    )


def totals(rows):
    from src.simv4_score import summary

    return dict(
        **summary(rows),
        **{
            key: sum(bool(r[key]) for r in rows)
            for key in ("confirmed", "started", "returned", "kept", "complete", "complete_full")
        },
        replay_ok=sum(r["replay"]["ok"] for r in rows),
        max_replay_mae=max(max(r["replay"]["mae"]) for r in rows),
        max_replay_q_deg=max(max(r["replay"]["q_error_deg"]) for r in rows),
        max_return_deg=max(r["return_error_deg"] for r in rows),
        peak_vram_mb=max(r["peak_vram_mb"] for r in rows),
    )


def run(sim, args):
    import numpy as np
    from src.simv4_cases import HZ, SETUP, save
    from src.simv4_manifest import digest
    from simv4_client import Client
    from simv4_sought_env import directory, renderer, sources, Episode
    import simv4_sought_core as core

    folder = directory(args.run)
    header, tests, journal = load_search(folder)
    method = header["vision"]
    script_sha = sources(method, play=True)
    selected = choice()
    if (
        SETUP["policy_steps"] != core.CYCLE
        or core.CYCLE % core.STEP
        or read(ROOT / "configs/rabbit_search.json")["policy"]["actions_per_replan"] != core.STEP
    ):
        raise ValueError("Изменился контракт SmolVLA")
    scene = renderer()
    started = time.perf_counter()
    records = []
    client = Client(selected["checkpoint"], folder)
    try:
        if client.sha != selected["sha256"]:
            raise ValueError("Неверные веса SmolVLA")
        save(
            folder / "run.json",
            dict(
                schema="sought-native-v1",
                run=args.run,
                begin=header["begin"],
                count=len(tests),
                split="sector",
                hash=header["hash"],
                hz=HZ,
                vision=method,
                sources=script_sha,
                chosen=selected,
                noise_base=NOISE,
                cycle=core.CYCLE,
                stride=core.STEP,
                setup=SETUP,
                choice_sha256=CHOICE,
                scan_sha256=digest(folder / "scan/result.json"),
                policy_inputs=["wrist_rgb", "q_rad", "fixed_text"],
            ),
        )
        with (folder / "episodes.jsonl").open("x", encoding="utf8", buffering=1) as log:
            for j, (case, decision) in enumerate(zip(tests, journal)):
                t0 = time.perf_counter()
                path = folder / "scan" / (case["id"] + ".npz")
                if digest(path) != decision["sha256"]:
                    raise ValueError("Изменена запись поиска")
                env = Episode(sim, scene, case)
                with np.load(path, allow_pickle=False) as z:
                    replay, last = repeat(env.step, env.sensor, decision, z)
                index = decision["selected"]
                confirmed = index is not None
                enabled = confirmed and replay["ok"]
                if enabled:
                    last = core.bank()[index]
                payload, profile = operate(
                    env.step, env.sensor, client, last, NOISE + header["begin"] + j, enabled
                )
                cmds, track = env.archive()
                n = decision["steps"]
                end = n + (core.CYCLE if enabled else 0)
                assert len(track) == end + payload["return_ends"][-1]
                failure = "search_" + decision["reason"] if not confirmed else "replay_mismatch"
                evaluation = evaluate(env.initial, track[n:end], track[end:], case["goal"], failure)
                target = folder / path.name
                np.savez(
                    target,
                    initial=env.initial,
                    scan_commands=cmds[:n].astype("f"),
                    scan_track=track[:n],
                    commands=cmds[n:end],
                    track=track[n:end],
                    return_commands=cmds[end:].astype("f"),
                    return_track=track[end:],
                    **payload,
                )
                row = dict(
                    id=case["id"],
                    scan_sha256=decision["sha256"],
                    selected=index,
                    scan_steps=n,
                    confirmed=confirmed,
                    started=enabled,
                    return_steps=len(track) - end,
                    total_steps=len(track),
                    replay=replay,
                    sha256=digest(target),
                    wall=round(time.perf_counter() - t0, 4),
                    **profile,
                    **evaluation,
                )
                print(json.dumps(row, allow_nan=False), file=log)
                records.append(row)
                progress = totals(records)
                save(folder / "progress.json", progress)
                print(
                    "SOUGHT",
                    row["id"],
                    row["outcome"],
                    "home",
                    row["returned"],
                    "complete",
                    progress["complete"],
                    "/",
                    len(records),
                    "wall",
                    row["wall"],
                    "mae",
                    max(replay["mae"]),
                    flush=True,
                )
    finally:
        client.close()
    if script_sha != sources(method, play=True):
        raise RuntimeError("Изменились исходники")
    report = dict(
        **totals(records),
        schema="sought-native-result-v1",
        wall=time.perf_counter() - started,
        header_sha256=digest(folder / "run.json"),
        journal_sha256=digest(folder / "episodes.jsonl"),
    )
    save(folder / "result.json", report)
    print("SOUGHT_RESULT", report, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    p.add_argument("--kit", action="store_true")
    args = p.parse_args()
    folder = OUT / args.run
    if (
        not args.run.startswith("sought-")
        or Path(args.run).name != args.run
        or not (folder / "scan/result.json").is_file()
        or (folder / "run.json").exists()
    ):
        p.error("Нужен каталог с завершённым поиском без запущенной политики")
    os.environ["SIMV4_RTX_WHITE"] = "0"
    if not args.kit:
        check(5200, 3650, 1024, commit=5380)
        code = kit(Path(__file__).resolve(), sys.argv[1:])
        if not (folder / "result.json").is_file():
            raise RuntimeError("Нет результата PhysX и SmolVLA")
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
