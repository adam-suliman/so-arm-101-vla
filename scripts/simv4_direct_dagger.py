"""Сбор корректирующих демонстраций в PhysX. Только новые train-сцены без доступа к dev и тесту."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

from simv4_budget import ROOT, OUT, check, kit

sys.path.insert(0, str(ROOT))


def rollin(sim, case, initial, home, anchors, role, client, render):
    import numpy as np
    import simv4_direct_profile as dp
    import simv4_direct_coach as coach

    plan = dp.start_plan(home)
    observed, commands, actor = [], [], []
    current = initial
    perturb = None if client else coach.perturbation(home, anchors, case["seed"])
    for tick in range(0, 310, dp.STRIDE):
        if client:
            rgb = render.wrist(current[:6], current[6:13], case["goal"])
            pred = client.predict([(current[:6], rgb)], seed=case["seed"] if tick == 0 else None)
            if "error" in pred:
                raise RuntimeError(pred["error"])
            forecast = np.asarray(pred["actions"], dtype=np.float64)
        else:
            forecast = perturb[tick : tick + dp.HORIZON]
        if forecast.shape != (50, 6) or not np.isfinite(forecast).all():
            raise ValueError("Некорректная команда ученика")
        actor.append(forecast)
        cmd = np.asarray([q for q, _, _ in plan.block(forecast, dp.STRIDE)], dtype=np.float32)
        segment = sim.step(cmd)
        commands.extend(cmd)
        observed.extend(segment)
        current = segment[-1]
        status = coach.observation(np.asarray(observed), np.asarray(commands), case["goal"])
        mode = coach.trigger(role, status)
        if mode:
            return (
                plan,
                np.asarray(actor),
                np.asarray(commands),
                np.asarray(observed),
                mode,
                status,
            )
    raise RuntimeError("Нет условия завершения префикса")


def demonstration(sim, case, profile, role, view, home, client, renderer, directory):
    import numpy as np
    import simv4_direct_profile as dp
    import simv4_direct_coach as coach
    from src.simv4_score import score
    from src.simv4_cases import reset_pose
    from src.simv4_manifest import digest

    initial = sim.reset(reset_pose(case), home, case["goal"])
    original = dp.expert_keys(initial, case["goal"], profile)
    plan, actor, prior, trace, mode, status = rollin(
        sim, case, initial, home, original, role, client, renderer
    )
    tick = len(trace)
    row = dict(
        case=case,
        split="dagger" if client else "recovery",
        view=view,
        profile="brisk",
        request=role,
        mode=mode,
        status=status,
        first=tick,
        full=False,
        success=False,
    )
    if mode in ("finished", "no_suffix"):
        return dict(row, outcome=mode)
    try:
        # После промаха или небольшого сдвига цели пересчитываем демонстрацию по текущей позе.
        # Когда предмет уже в захвате, используем постоянные ориентиры для подъёма и заданной цели.
        anchor = (
            dp.expert_keys(trace[-1], case["goal"], profile)
            if mode in ("approach", "recover")
            else original
        )
        raw, ends, keys, index = coach.takeover(plan.q, home, anchor, mode, trace[-1], status)
    except ValueError as e:
        return dict(row, outcome="invalid_teacher", detail=str(e))
    if tick + len(raw) + dp.HORIZON + dp.STRIDE > dp.TICKS:
        return dict(row, outcome="short_suffix")
    ends = ends + tick
    raw, command = dp.play_expert(plan, raw, dp.TICKS - tick)
    tail = sim.step(command)
    track = np.vstack((trace, tail))
    all_commands = np.vstack((prior, command))
    assert raw.shape == (dp.TICKS - tick, 6) and track.shape == (dp.TICKS, 21)
    metrics = score(track, case["goal"])
    # Префикс и разметка разведены физически. В raw нет ни одной команды ученика.
    dest = directory / (case["id"] + "-correction.npz")
    np.savez(
        dest,
        initial=initial,
        track=track,
        commands=all_commands,
        home=home,
        actor=actor,
        raw=raw,
        ends=ends,
        keys=keys,
        first_primitive=index,
    )
    row.update(
        **metrics, file=dest.name, n=len(track), motion_end=int(ends[-1]), sha256=digest(dest)
    )
    return row


def collect(sim, a):
    import simv4_direct_profile as dp
    import simv4_direct_coach as coach
    from src.simv4_cases import CELL, SETUP, EXP, save, fingerprint
    from src.simv4_manifest import digest
    from src.simv4_score import summary
    from so101_kinematics import SO101Kinematics

    assert SETUP["policy_steps"] == dp.TICKS
    seq = dp.generated(a.split, a.train, a.offset)
    directory = OUT / a.run
    directory.mkdir(exist_ok=False)
    profile = json.loads((EXP / "local7.json").read_bytes())
    robot = SO101Kinematics()
    positions, cameras = dp.views(robot)
    renderer = client = None
    if a.checkpoint:
        from src.simv4_render import Renderer
        from simv4_client import Client

        renderer = Renderer(robot, SETUP, fast=True)
        client = Client(a.checkpoint, directory)
    started = time.perf_counter()
    try:
        if client and client.sha != digest(OUT / a.checkpoint / "best.safetensors"):
            raise RuntimeError("Загрузились другие веса")
        sources = [
            Path(__file__),
            Path(dp.__file__),
            Path(coach.__file__),
            ROOT / "scripts/simv4_teacher.py",
            ROOT / "scripts/simv4_native.py",
            ROOT / "scripts/simv4_predict.py",
            ROOT / "scripts/simv4_physx.py",
            ROOT / "src/simv4_cases.py",
            ROOT / "src/rabbit_sim.py",
            EXP / "local7.json",
        ]
        save(
            directory / "run.json",
            dict(
                schema="direct-dagger-v1",
                args=vars(a),
                cmd=sys.argv[1:],
                splits={a.split: fingerprint(seq)},
                profile=profile,
                setup=SETUP,
                cell=CELL,
                tick_count=dp.TICKS,
                actor="native" if client else "perturbed_teacher",
                sha256=client.sha if client else None,
                labels="Successful correction suffixes only, in radians before MotionPlan. No labels for actor prefix.",
                files={p.name: digest(p) for p in sources},
            ),
        )
        rows = []
        roles = coach.MIX if not a.roles else a.roles
        path = directory / (a.split + ".jsonl")
        with path.open("x", encoding="utf8", buffering=1) as stream:
            for i, case in enumerate(seq):
                view = dp.view_for(case, cameras)
                role = roles[i % len(roles)]
                row = demonstration(
                    sim, case, profile, role, view, positions[view], client, renderer, directory
                )
                rows.append(row)
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                if i < 3 or (i + 1) % 8 == 0:
                    print(
                        "CORRECTIONS",
                        i + 1,
                        summary(rows),
                        round(time.perf_counter() - started, 2),
                        flush=True,
                    )
        wall = time.perf_counter() - started
        modes = sorted({r["mode"] for r in rows})
        result = dict(
            sha256=digest(path),
            counts=summary(rows),
            actor_queries=sum(r["first"] for r in rows) // 10,
            modes={m: summary([r for r in rows if r["mode"] == m]) for m in modes},
        )
        save(
            directory / "result.json",
            dict(schema="direct-dagger-v1", splits={a.split: result}, wall_s=wall),
        )
        print("DIRECT_DAGGER", a.run, result, round(wall, 2), flush=True)
    finally:
        if client:
            client.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kit", action="store_true")
    p.add_argument("--run", required=True)
    p.add_argument("--train", type=int, default=96)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument(
        "--roles",
        nargs="+",
        choices=[
            "early",
            "align",
            "descent",
            "pinch",
            "postgrip",
            "ascent",
            "middle",
            "arrival",
            "lower",
            "release",
            "late",
        ],
    )
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--checkpoint", help="Префикс исходной SmolVLA на свежих RGB и измеренных суставах"
    )
    group.add_argument(
        "--perturb", action="store_true", help="Отдельная выборка возмущений учителя без GPU"
    )
    a = p.parse_args()
    a.split = "dagger" if a.checkpoint else "recovery"
    if not 1 <= a.train <= 4096 or not 0 <= a.offset <= 10000 - a.train:
        p.error("Неверное число сцен")
    if not a.run.startswith("direct-") or Path(a.run).name != a.run or (OUT / a.run).exists():
        p.error("Нужен новый каталог --run direct-...")
    if a.checkpoint:
        if (a.checkpoint != "chunk-extra-raw" and not a.checkpoint.startswith("direct-")) or Path(
            a.checkpoint
        ).name != a.checkpoint:
            p.error("Нужен адаптер прямой SmolVLA")
        if json.loads((OUT / a.checkpoint / "info.json").read_bytes())["schema"] != "simv4-raw-50":
            p.error("Нужна штатная версия 50×6")
    os.environ["SIMV4_RTX_WHITE"] = "0"
    if not a.kit:
        if a.checkpoint:
            check(5200, 3650, 1024 + a.train // 4, commit=5320)
        else:
            check(3500, 0, 1024 + a.train // 4, commit=3700)
        code = kit(Path(__file__).resolve(), sys.argv[1:])
        if not (OUT / a.run / "result.json").is_file():
            raise RuntimeError("Отсутствует результат сбора коррекций")
        raise SystemExit(code)
    from simv4_physx import Sim, boot

    app = boot()
    try:
        sim = Sim()
        try:
            collect(sim, a)
        finally:
            sim.close()
    finally:
        app.shutdown()


if __name__ == "__main__":
    main()
