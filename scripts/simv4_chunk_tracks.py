"""Только train/val для сравнения SmolVLA на штатных временных фрагментах по 50 действий."""

from pathlib import Path
import argparse
import json
import sys
import time
from simv4_budget import ROOT, OUT, check, kit

sys.path.insert(0, str(ROOT))


def collect(sim, a):
    import numpy as np
    from src.simv4_cases import cases, reset_pose, labels, EXP, SETUP, save, fingerprint, HZ, CELL
    from src.simv4_features import spatial
    from src.simv4_score import score, summary
    from simv4_teacher import anchors
    from src.simv4_action import motion, LIMITS
    from src.simv4_wrist import _camera, _project
    from src.rabbit_sim import stations as starts
    from src.rabbit_sim import state_for_policy, MotionPlan
    from so101_kinematics import SO101Kinematics
    from src.simv4_manifest import digest

    max_len = int(SETUP["policy_steps"])
    assert HZ == 30 and max_len == 600
    model = SO101Kinematics()
    positions = starts(dict(SETUP, scan_extra_deg=[[19, -17, 82, 0, 30], [-26, 32, 82, 0, 30]]))
    optics = [
        _camera(model, x + np.deg2rad([0, 1.3, 1.6, 0, 0, 0]), SETUP["wrist"]) for x in positions
    ]
    data = {
        k: cases("sector", n, offset)
        for k, n, offset in [("val", a.val, 400000), ("train", a.train, 300000)]
    }
    profile = json.loads((EXP / "local7.json").read_bytes())
    directory = OUT / a.run
    directory.mkdir(exist_ok=False)
    meta = dict(
        cmd=sys.argv[1:],
        splits={k: fingerprint(v) for k, v in data.items()},
        setup=SETUP,
        cell=CELL,
        profile=profile,
        label="PhysX state before the command, applied servo setpoint, RGB wrist pose",
        start="closest sector view, same rule as sector24, assigned before rollout",
        files={
            p.name: digest(p)
            for p in [
                Path(__file__).resolve(),
                ROOT / "scripts/simv4_physx.py",
                ROOT / "scripts/simv4_teacher.py",
                ROOT / "src/simv4_action.py",
                ROOT / "src/rabbit_sim.py",
            ]
        },
    )
    save(directory / "run.json", meta)
    t = time.perf_counter()
    totals = {}
    for split, seq in data.items():
        rows = []
        with (directory / (split + ".jsonl")).open("x", encoding="utf8", buffering=1) as out:
            for i, case in enumerate(seq):
                center = np.r_[np.array(case["start"]) * 1000, 18.0]
                view = int(
                    np.argmin(
                        [np.linalg.norm(_project(center, c) - [315.0, 235.0]) for c in optics]
                    )
                )
                start = positions[view]
                initial = sim.reset(reset_pose(case), start, case["goal"])
                xy, ang = labels(initial[6:13])
                keys, valid = anchors(spatial(xy[0], ang[0], case["goal"]), **profile)
                assert valid.all()
                goals, ends = motion(start, keys[0])
                plan = MotionPlan(SETUP, LIMITS, start)
                values = np.stack([state_for_policy(z, SETUP) for z in goals])
                horizon = 10
                extended = np.pad(values, ((0, 50), (0, 0)), mode="edge")
                commands = []
                for j in range(0, len(values), horizon):
                    commands.extend([z for z, _, _ in plan.block(extended[j : j + 50], horizon)])
                command = np.array(commands[: len(goals)], np.float32)
                assert len(command) + 10 < max_len
                trace = sim.step(command)
                metrics = score(trace, case["goal"])
                dest = directory / (case["id"] + ".npz")
                np.savez(
                    dest,
                    initial=initial,
                    track=trace,
                    commands=command,
                    raw=goals,
                    home=start,
                    keys=keys[0],
                    ends=ends,
                )
                row = dict(
                    **metrics,
                    case=case,
                    split=split,
                    file=dest.name,
                    view=view,
                    n=len(goals),
                    sha256=digest(dest),
                )
                rows.append(row)
                out.write(json.dumps(row, allow_nan=False) + "\n")
                if i % 24 == 0:
                    print(
                        split, i + 1, summary(rows), round(time.perf_counter() - t, 2), flush=True
                    )
        totals[split] = summary(rows)
        print("CHUNKS", split, totals[split], flush=True)
    save(directory / "result.json", dict(totals, wall_s=time.perf_counter() - t))


def run():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kit", action="store_true")
    ap.add_argument("--run", required=True)
    ap.add_argument("--train", type=int, default=288)
    ap.add_argument("--val", type=int, default=48)
    a = ap.parse_args()
    if not a.kit:
        check(3500, 0, 1024, commit=3700)
        raise SystemExit(kit(Path(__file__).resolve(), sys.argv[1:]))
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
    run()
