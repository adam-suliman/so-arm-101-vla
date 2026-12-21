"""Отдельная оценка key4 после свободного падения. Физика и policy запускаются только с --run."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time

from simv4_budget import ROOT, OUT, check, kit
from simv4_physx import Sim, boot

sys.path.insert(0, str(ROOT))
if "--kit" not in sys.argv:
    sys.path.append(str(ROOT / ".cache/simv4-extra"))
EXP = ROOT / "experiments/rabbit-sim-v4"
PLAN = EXP / "tumble-protocol.json"
SELECTION = EXP / "selection-primary.json"
SPLITS = {"dev": (74_000_000, 64), "control": (75_000_000, 256)}
MODEL = dict(
    mode="feedback", checkpoint="key4", vision="yolo-gpu-retry-aim", slip=False, save_tracks=True
)


def sequence(split):
    """Равномерная мера Хаара на SO(3) через единичную сферу в четырёх измерениях."""
    from src.simv4_cases import CELL

    origin, size = CELL["mat_center_xy_m"], CELL["mat_size_xy_m"]
    half_square = [x / 2 for x in CELL["goal_size_xy_m"]]
    start_seed, n = SPLITS[split]
    cases = []
    for i in range(n):
        seed = start_seed + i
        rng = random.Random(seed)
        a, u, v = rng.random(), rng.random() * math.tau, rng.random() * math.tau
        b, c = math.sqrt(a), math.sqrt(1 - a)
        quat = [
            round(x, 12)
            for x in (b * math.cos(u), b * math.sin(u), c * math.cos(v), c * math.sin(v))
        ]
        height = round(rng.uniform(0.010, 0.035), 12)
        xy = [
            round(origin[j] + rng.uniform(-1.0, 1.0) * (size[j] / 2 - 0.045), 12) for j in range(2)
        ]
        for _ in range(10_000):
            goal = [
                round(origin[j] + rng.uniform(-1.0, 1.0) * (size[j] / 2 - half_square[j]), 12)
                for j in range(2)
            ]
            if math.dist(xy, goal) >= 0.085:
                break
        else:
            raise RuntimeError("Не удалось выбрать цель")
        cases.append(
            dict(
                id=f"tumble_{split}-{i:06d}",
                source="sim",
                seed=seed,
                task=CELL["task_instruction"],
                start=xy,
                goal=goal,
                clearance_m=height,
                quaternion_wxyz=quat,
            )
        )
    return cases


def seed_book():
    """Проверка только метаданных сцен и разбиений. Журналы исходов не читаются."""
    from src.simv4_cases import fingerprint

    used = set()
    count = 0
    for pattern in ("*/run.json", "*/train-scenes.json", "*/val-scenes.json"):
        for p in OUT.glob(pattern):
            raw = p.read_bytes()
            if b'"tumble_' in raw and p.name == "run.json":
                continue
            used.update(map(int, re.findall(rb'"seed"\s*:\s*([0-9]+)', raw)))
            count += 1
    for first, n in SPLITS.values():
        if used.intersection(range(first, first + n)):
            raise ValueError("Seeds уже применялись в другом эксперименте")
    return dict(metadata_files=count, unique_seeds=len(used), sha256=fingerprint(sorted(used)))


def protocol():
    from src.simv4_cases import fingerprint
    from src.simv4_manifest import digest

    selection = json.loads(SELECTION.read_bytes())
    if any(selection[name] != MODEL[name] for name in ("checkpoint", "vision")):
        raise ValueError("Изменилась исходная конфигурация")
    return dict(
        schema="tumble-v1",
        model=MODEL,
        policy_sha256=selection["policy_sha256"],
        primary_selection_sha256=digest(SELECTION),
        sets={
            k: dict(n=n, first=first, sha256=fingerprint(sequence(k)))
            for k, (first, n) in SPLITS.items()
        },
        pilot_first_8_dev_sha256=fingerprint(sequence("dev")[:8]),
        sampler="SO(3) Haar WXYZ, projected bounds center 45 mm inset, bottom 10–35 mm above table, "
        "square within mat at least 85 mm from start center",
        settle="30 consecutive ticks at 30 Hz, linear <0.025 m/s, angular <0.5 rad/s, "
        "bottom within 8 mm of table, check every 15 ticks through 180",
        inclusion="Every drop counts. Unstable or center outside mat fails. Partial edge remains eligible.",
        objective="Same feedback score plus measured home return within 3 degrees on five axes. "
        "Pilot is a subset of dev. Separate from primary benchmark.",
    )


def frozen(split, begin, count):
    data = json.loads(PLAN.read_bytes())
    data.pop("prior_seed_book")
    if data != protocol():
        raise ValueError("Нарушена предварительная фиксация условий")
    cases = sequence(split)
    if not 0 <= begin < begin + count <= len(cases):
        raise ValueError("Диапазон за пределами серии")
    return cases[begin : begin + count]


def dependencies(args):
    from src.simv4_manifest import files, digest

    paths = files(args)
    for p in (
        PLAN,
        SELECTION,
        Path(__file__).resolve(),
        ROOT / "scripts/simv4_tumble_audit.py",
        ROOT / "scripts/simv4_audit.py",
        OUT / "key4/best.safetensors",
        OUT / "keyset4/train-scenes.json",
        OUT / "keyset4/val-scenes.json",
    ):
        paths[p.relative_to(ROOT).as_posix()] = digest(p)
    locked = json.loads(SELECTION.read_bytes())
    if paths["outputs/rabbit-sim-v4/key4/best.safetensors"] != locked["policy_sha256"]:
        raise ValueError("Подменены веса key4")
    for path, sha in locked["files"].items():
        if path in paths and paths[path] != sha:
            raise ValueError(f"Изменена зависимость key4 {path}")
    return paths


def release_pose(case):
    import numpy as np
    from src.simv4_cases import TABLE, vertices

    quat = case["quaternion_wxyz"]
    local = vertices(np.r_[0.0, 0.0, 0.0, quat])[0]
    offset = (local.min(0) + local.max(0)) / 2
    return np.r_[case["start"] - offset[:2], TABLE + case["clearance_m"] - local[:, 2].min(), quat]


def settled(track):
    import numpy as np
    from src.simv4_cases import HZ, TABLE, vertices

    last = track[-HZ:]
    return bool(
        len(last) == HZ
        and np.all(np.linalg.norm(last[:, 13:16], axis=1) < 0.025)
        and np.all(np.linalg.norm(last[:, 16:19], axis=1) < 0.5)
        and np.all(np.abs(vertices(last[:, 6:13])[:, :, 2].min(1) - TABLE) < 0.008)
    )


class DropLog:
    """Sim.reset сам выполняет 30 тактов. Записать их вместе с последующим ожиданием."""

    falling = None

    def step(self, commands):
        result = super().step(commands)
        if self.falling is not None:
            self.falling.append(result)
        return result

    def drop(self, pose, home, goal):
        import numpy as np

        self.falling = []
        try:
            self.reset(pose, home, goal)
            trace = np.vstack(self.falling)
            while len(trace) < 180 and not settled(trace):
                self.step(np.tile(home, (15, 1)))
                trace = np.vstack(self.falling)
            return trace
        finally:
            self.falling = None


class DropSim(DropLog, Sim):
    pass


def describe(case, trace):
    import numpy as np
    from src.simv4_cases import CELL, vertices

    hull = vertices(trace[:, 6:13])[:, :, :2]
    center = (hull.min(1) + hull.max(1)) / 2
    half, mat = np.asarray(CELL["mat_size_xy_m"]) / 2, CELL["mat_center_xy_m"]
    margin = (half - np.abs(hull - mat)).min((1, 2))
    off = bool((np.abs(center[-1] - mat) > half).any())
    unstable = not settled(trace)
    row = dict(
        id=case["id"],
        initial=trace[-1].tolist(),
        drop_steps=len(trace),
        extra_settle_steps=len(trace) - 30,
        reset_center_xy=center[-1].tolist(),
        reset_xy_drift_mm=float(np.linalg.norm(center[-1] - case["start"]) * 1000),
        reset_margin_mm=float(margin[-1] * 1000),
        ever_crossed_edge=bool(margin.min() < 0.0),
        reset_crossed_edge=bool(margin[-1] < 0.0),
        reset_outside=off,
        reset_unstable=unstable,
    )
    if off or unstable:
        row.update(
            outcome="reset_outside" if off else "reset_unstable",
            success=False,
            full=False,
            returned=False,
            scans=0,
            recovered=False,
        )
    return row


def totals(rows):
    from src.simv4_score import summary

    counts = summary(rows)
    counts.update(
        {
            k: sum(bool(r[k]) for r in rows)
            for k in (
                "returned",
                "recovered",
                "reset_outside",
                "reset_unstable",
                "reset_crossed_edge",
                "ever_crossed_edge",
            )
        }
    )
    return dict(
        counts,
        attempted=sum(r["scans"] > 0 for r in rows),
        retried=sum(r["scans"] > 1 for r in rows),
        first_success=sum(r["scans"] == 1 and r["success"] for r in rows),
        completed=sum(r["success"] and r["returned"] for r in rows),
        completed_full=sum(r["full"] and r["returned"] for r in rows),
    )


def evaluate(sim, args, cases):
    import numpy as np
    from simv4_client import connect
    from simv4_feedback_run import Episode
    from so101_kinematics import SO101Kinematics
    from src.simv4_render import Renderer
    from src.simv4_cases import SETUP, CELL, HZ, save, fingerprint
    from src.simv4_wrist import stations
    from src.simv4_manifest import digest

    folder = OUT / args.run
    hashes = dependencies(args)
    folder.mkdir(exist_ok=False)
    (folder / "drops").mkdir()
    save(
        folder / "run.json",
        dict(
            args=vars(args),
            cases=cases,
            hash=fingerprint(cases),
            hz=HZ,
            files=hashes,
            cell=CELL,
            setup=SETUP,
            cmd=sys.argv[1:],
        ),
    )
    renderer = Renderer(SO101Kinematics(), SETUP, fast=True)
    rows = []
    client = connect(args.checkpoint, folder)
    try:
        if client.sha != hashes["outputs/rabbit-sim-v4/key4/best.safetensors"]:
            raise ValueError("Контрольная сумма запущенной модели не совпадает")
        save(
            folder / "policy.json",
            dict(sha256=client.sha, checkpoint=args.checkpoint, views=stations().tolist()),
        )
        start = time.perf_counter()
        with (folder / "episodes.jsonl").open("x", encoding="utf8", buffering=1) as out:
            for j, case in enumerate(cases):
                before = time.perf_counter()
                key = case["id"] + ".npz"
                pose = release_pose(case)
                trace = sim.drop(pose, stations()[0], case["goal"])
                np.savez(folder / "drops" / key, pose=pose, track=trace)
                row = describe(case, trace)
                if "outcome" in row:
                    np.savez(folder / key, reset=trace[-1])
                else:
                    ep = Episode(sim, renderer, case, folder, j < args.snapshots, False)
                    row.update(ep.evaluate(client, True))
                row.update(
                    track_sha256=digest(folder / key),
                    drop_sha256=digest(folder / "drops" / key),
                    wall=time.perf_counter() - before,
                )
                rows.append(row)
                out.write(json.dumps(row, allow_nan=False) + "\n")
                print(
                    "TUMBLE",
                    row["id"],
                    row["outcome"],
                    row["returned"],
                    round(row["wall"], 2),
                    flush=True,
                )
                if j % 10 == 0:
                    save(folder / "progress.json", totals(rows))
        result = dict(
            totals(rows),
            wall=time.perf_counter() - start,
            logs_sha256=digest(folder / "episodes.jsonl"),
        )
        save(folder / "result.json", result)
        print("TUMBLE_RESULT", result, flush=True)
    finally:
        client.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument(
        "--plan", action="store_true", help="Проверить контрольные суммы двух серий без запуска Kit"
    )
    action.add_argument("--run", help="Имя нового каталога результатов")
    p.add_argument("--kit", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--split", choices=SPLITS, default="dev")
    p.add_argument("--begin", type=int, default=0)
    p.add_argument("--count", type=int)
    p.add_argument("--snapshots", type=int, default=1)
    p.set_defaults(**MODEL)
    args = p.parse_args()
    if args.count is None:
        args.count = SPLITS[args.split][1] - args.begin
    if args.plan:
        for split, (_, n) in SPLITS.items():
            frozen(split, 0, n)
        print("TUMBLE_PLAN", protocol()["sets"], seed_book())
        return
    if (
        not re.fullmatch(r"[A-Za-z0-9_-]+", args.run)
        or (OUT / args.run).exists()
        or args.snapshots < 0
    ):
        p.error("Нужно новое простое имя прогона и неотрицательное число снимков")
    os.environ.update(SIMV4_RTX_WHITE="0", SIMV4_VISION=args.vision, NVIDIA_TF32_OVERRIDE="0")
    if not args.kit:
        if "SIMV4_PIPE" in os.environ:
            check(2450, 1050, 1024, commit=1220)
        else:
            check(5200, 3650, 1024, commit=5320)
        if not 0 <= args.begin < args.begin + args.count <= SPLITS[args.split][1]:
            p.error("Диапазон за пределами серии")
        code = kit(Path(__file__).resolve(), sys.argv[1:])
        if code or not (OUT / args.run / "result.json").exists():
            raise RuntimeError(f"Незавершённый запуск Kit, код {code}")
        return
    app = boot()
    try:
        cases = frozen(args.split, args.begin, args.count)
        sim = DropSim()
        try:
            evaluate(sim, args, cases)
        finally:
            sim.close()
    finally:
        app.shutdown()


if __name__ == "__main__":
    main()
