"""Сравнение длительностей движений эксперта и новые демонстрации SmolVLA. Только PhysX."""

from pathlib import Path
import argparse
import json
import os
import sys
import time

from simv4_budget import ROOT, OUT, check, kit

sys.path.insert(0, str(ROOT))


def collect(sim, a):
    import numpy as np
    from src.simv4_cases import SETUP, CELL, EXP, HZ, fingerprint, reset_pose, save
    from src.simv4_score import score, summary
    from src.simv4_manifest import digest
    from src.simv4_action import motion
    from so101_kinematics import SO101Kinematics
    import simv4_direct_profile as dp

    assert SETUP["policy_steps"] == dp.TICKS == 600 and HZ == 30
    sequences = (
        {"pilot": dp.generated("pilot", a.pilot)}
        if a.pilot
        else {"val": dp.generated("val", a.val), a.split: dp.generated(a.split, a.train, a.offset)}
    )
    variants = dp.PROFILES if a.pilot else (a.profile,)
    directory = OUT / a.run
    directory.mkdir(exist_ok=False)
    profile = json.loads((EXP / "local7.json").read_bytes())
    positions, cameras = dp.views(SO101Kinematics())
    sources = [
        Path(__file__),
        Path(dp.__file__),
        ROOT / "scripts/simv4_physx.py",
        ROOT / "scripts/simv4_teacher.py",
        ROOT / "src/simv4_cases.py",
        ROOT / "src/simv4_action.py",
        ROOT / "src/rabbit_sim.py",
        EXP / "local7.json",
    ]
    save(
        directory / "run.json",
        dict(
            schema="direct-expert-v1",
            args=vars(a),
            cmd=sys.argv[1:],
            splits={k: fingerprint(v) for k, v in sequences.items()},
            variants=variants,
            profile=profile,
            tick_count=dp.TICKS,
            setup=SETUP,
            cell=CELL,
            files={p.name: digest(p) for p in sources},
            notes="Only expert labels use object poses. Gripper and joint goals stored in radians.",
        ),
    )
    started = time.perf_counter()
    totals = {}
    for split, seq in sequences.items():
        rows = {name: [] for name in variants}
        with (directory / (split + ".jsonl")).open("x", encoding="utf8", buffering=1) as stream:
            for i, case in enumerate(seq):
                view = dp.view_for(case, cameras)
                start = positions[view]
                for name in variants:
                    initial = sim.reset(reset_pose(case), start, case["goal"])
                    keys = dp.expert_keys(initial, case["goal"], profile)
                    raw, ends = dp.commands(start, keys, name)
                    if name == "original":
                        original, marks = motion(start, keys)
                        assert np.array_equal(raw, original) and np.array_equal(ends, marks)
                    assert len(raw) + 50 < dp.TICKS
                    raw, command = dp.play_expert(dp.start_plan(start), raw, dp.TICKS)
                    trace = sim.step(command)
                    metrics = score(trace, case["goal"])
                    diagnostics = dp.dwell(raw, command, trace, initial, ends)
                    path = directory / (case["id"] + "-" + name + ".npz")
                    np.savez(
                        path,
                        initial=initial,
                        track=trace,
                        commands=command,
                        raw=raw,
                        home=start,
                        keys=keys,
                        ends=ends,
                    )
                    row = dict(
                        **metrics,
                        case=case,
                        split=split,
                        file=path.name,
                        profile=name,
                        view=view,
                        n=len(trace),
                        first=0,
                        motion_end=int(ends[-1]),
                        dwell=diagnostics,
                        sha256=digest(path),
                    )
                    rows[name].append(row)
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
                if i == 0 or (i + 1) % 12 == 0:
                    print(
                        "DIRECT",
                        split,
                        i + 1,
                        {k: summary(v)["full"] for k, v in rows.items()},
                        round(time.perf_counter() - started, 2),
                        flush=True,
                    )
        stats = {}
        for name, subset in rows.items():
            lengths = [r["motion_end"] for r in subset]
            stats[name] = dict(
                **summary(subset),
                lengths=[min(lengths), max(lengths)],
                median_margin_mm=round(float(np.median([r["margin_mm"] for r in subset])), 2),
                dwell={
                    k: sum(r["dwell"][k] for r in subset)
                    for k in ("windows", "raw_slow", "issued_slow", "measured_slow")
                },
            )
        totals[split] = dict(variants=stats, sha256=digest(directory / (split + ".jsonl")))
        print("EXPERT", split, stats, flush=True)
    save(
        directory / "result.json",
        dict(schema="direct-expert-v1", splits=totals, wall_s=time.perf_counter() - started),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    p.add_argument("--kit", action="store_true")
    p.add_argument(
        "--pilot", type=int, default=0, help="Число сцен для парной проверки всех профилей"
    )
    p.add_argument("--profile", choices=("tight", "brisk"))
    p.add_argument("--split", choices=("train", "train2"), default="train")
    p.add_argument("--train", type=int, default=288)
    p.add_argument("--val", type=int, default=24)
    p.add_argument("--offset", type=int, default=0)
    a = p.parse_args()
    if not a.run.startswith("direct-") or Path(a.run).name != a.run or (OUT / a.run).exists():
        p.error("--run должен задавать новый каталог с префиксом direct-")
    if (
        not 0 <= a.pilot <= 200
        or not 1 <= a.train <= 4096
        or not 1 <= a.val <= 256
        or not 0 <= a.offset <= 10000 - a.train
    ):
        p.error("Неверное число сцен")
    if bool(a.pilot) == bool(a.profile):
        p.error("Выберите --pilot N или один --profile")
    os.environ["SIMV4_RTX_WHITE"] = "0"
    if not a.kit:
        check(3500, 0, 1024 if a.pilot else 1024 + a.train // 4, commit=3700)
        code = kit(Path(__file__).resolve(), sys.argv[1:])
        if not (OUT / a.run / "result.json").is_file():
            raise RuntimeError("Нет результата PhysX")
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
