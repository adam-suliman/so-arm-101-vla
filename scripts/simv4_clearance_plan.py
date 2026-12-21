"""Pinned paired mat layouts. Static calibration changes only the two planar coordinates."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

from simv4_budget import ROOT, OUT

sys.path.insert(0, str(ROOT))
if "--kit" not in sys.argv:
    sys.path.append(str(ROOT / ".cache/simv4-extra"))

import numpy as np
from simv4_clearance_physics import LAYOUTS, cell_for, mat_points, EPS
from src.simv4_cases import CELL, EXP, reset_pose, vertices, fingerprint
from src.simv4_manifest import digest

HERE = Path(__file__).resolve()
DOC = EXP.parent / "rabbit-sim-v4-clearance"
PLAN = DOC / "scenes.json"
LOCK = DOC / "selection.json"
COUNTS = {"pilot": 8, "test": 128, "scan": 256}
SEEDS = {"pilot": 192_000_000, "test": 193_000_000, "scan": 194_000_000}
CENTER = np.array(CELL["mat_center_xy_m"])
HALF = np.array(CELL["mat_size_xy_m"]) / 2
GOAL = np.array(CELL["goal_size_xy_m"]) / 2
EDGES = ("x-", "x+y+", "x+y-", "x-y+", "x-y-", "x+", "y-", "y+")


def read(path):
    return json.loads(path.read_bytes())


def seal(path, obj):
    if path.exists():
        if read(path) != obj:
            raise ValueError(f"Содержимое уже зафиксировано. {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def case(phase, index):
    seed = SEEDS[phase] + index
    rng = np.random.default_rng(seed)
    yaw = float(rng.uniform(-np.pi, np.pi))
    shape = vertices(reset_pose(dict(start=[0.0, 0.0], yaw=yaw)))[0]
    span = HALF - np.ptp(shape[:, :2], axis=0) / 2
    k = index % 8
    group = ("shoulder", "far", "field", "goal_edge")[k % 4]
    if phase == "scan":
        group = (
            "shoulder",
            "shoulder",
            "shoulder",
            "shoulder",
            "near_edge",
            "near_edge",
            "field",
            "far",
        )[k]
    face = None
    # No contact, dynamics, detection or rollout result enters scene generation.
    if group in ("shoulder", "near_edge"):
        gap = 0.0 if index % 2 == 0 else rng.uniform(0.0, 0.003)
        if phase != "scan":
            gap = 0.0 if k == 0 else rng.uniform(0.0, 0.003)
        y = rng.uniform(-0.015, 0.053) if group == "shoulder" else rng.uniform(-span[1], span[1])
        start = np.array([CENTER[0] - span[0] + gap, y])
    elif group == "far":
        sign = (-1 if k == 1 else 1) if phase != "scan" else (-1) ** (index // 8)
        gap = rng.uniform(0.0, 0.003, 2) if (index // 8) % 2 else np.zeros(2)
        start = CENTER + (span - gap) * [1.0, sign]
    else:
        start = CENTER + rng.uniform(-1.0, 1.0, 2) * span
    if group == "goal_edge":
        face = EDGES[(index // 4) % len(EDGES)]
    for _ in range(1000):
        goal = CENTER + rng.uniform(-1.0, 1.0, 2) * (HALF - GOAL)
        if face:
            for j, axis in enumerate("xy"):
                if axis in face:
                    sign = 1 if axis + "+" in face else -1
                    goal[j] = CENTER[j] + sign * (HALF[j] - GOAL[j])
            if face == "x-":
                goal[1] = rng.uniform(-0.015, 0.053)
        if np.linalg.norm(goal - start) >= 0.085:
            break
        if face:
            # Keep the prescribed square edge, resample only the uniform rabbit position.
            start = CENTER + rng.uniform(-1.0, 1.0, 2) * span
    else:
        raise ValueError((phase, index))
    return dict(
        id=f"clearance_{phase}-{index:06d}",
        seed=seed,
        source="sim",
        task=CELL["task_instruction"],
        start=start.tolist(),
        goal=goal.tolist(),
        yaw=yaw,
        group=group,
        edge=face,
    )


def placed(row, layout):
    offset = np.asarray(LAYOUTS[layout])
    return dict(row, start=(row["start"] + offset).tolist(), goal=(row["goal"] + offset).tolist())


def validate(rows):
    assert len({r["id"] for r in rows}) == len({r["seed"] for r in rows}) == len(rows)
    for item in rows:
        original = reset_pose(item)
        for layout, offset in LAYOUTS.items():
            r = placed(item, layout)
            pose = reset_pose(r)
            center = np.asarray(cell_for(layout)["mat_center_xy_m"])
            delta = np.r_[offset, np.zeros(5)]
            assert np.max(np.abs(pose - original - delta)) <= 1.0e-12
            assert np.max(np.abs(np.subtract(r["goal"], item["goal"]) - offset)) <= 1.0e-12
            assert np.linalg.norm(np.subtract(r["goal"], r["start"])) >= 0.085 - 1.0e-12
            extent = np.max(np.abs(vertices(pose)[0, :, :2] - center), axis=0)
            assert (extent <= HALF + 1.0e-12).all()
            assert (np.abs(r["goal"] - center) + GOAL <= HALF + 1.0e-12).all()


def plan():
    sets = {p: [case(p, i) for i in range(n)] for p, n in COUNTS.items()}
    validate(sum(sets.values(), []))
    inputs = [
        HERE,
        ROOT / "src/simv4_cases.py",
        EXP / "hull.json",
        ROOT / "configs/sim_workcell.json",
        ROOT / "sim/so101_pick_place.usda",
        ROOT / "sim/workcell.usda",
        ROOT / "sim/robot.usda",
        ROOT / "sim/vendor/leisaac/assets/robots/so101_follower.usd",
    ]
    return dict(
        schema="paired-mat-1",
        offsets={k: list(v) for k, v in LAYOUTS.items()},
        mesh={k: mat_points(k).tolist() for k in LAYOUTS},
        files={p.relative_to(ROOT).as_posix(): digest(p) for p in inputs},
        groups={s: dict(Counter(r["group"] for r in rows)) for s, rows in sets.items()},
        selection="Higher lexicographic development rank of frozen base and challenger. Ties use base.",
        motion="YOLO26s confidence 0.25, RGB6, SmolVLA 50x6, stride 10, two attempts, no routing.",
        endpoints="First-scan shoulder impulse, peak and final hull-centre drift >1 mm, completion and full return.",
        contact_epsilon_Ns=EPS,
        sets=sets,
    )


def registered(phase, layout):
    spec = read(PLAN)
    from src.benchmark_sources import matches_source

    for name, sha in spec["files"].items():
        assert matches_source(name, digest(ROOT / name), sha), name
    assert spec["offsets"][layout] == list(LAYOUTS[layout])
    assert spec["mesh"][layout] == mat_points(layout).tolist() and spec["contact_epsilon_Ns"] == EPS
    rows = spec["sets"][phase]
    assert rows == [case(phase, i) for i in range(COUNTS[phase])]
    return [placed(r, layout) for r in rows]


def selection():
    # Stream the two development journals only. Never use extended test or known outcomes.
    from simv4_slots_extended import P, LOCK as choice, BASE

    prior = read(choice)
    assert prior["plan"] == digest(P) and prior["base"] == BASE
    names = (BASE, prior["challenger"])
    assert names[0] != names[1] and set(prior["models"]) == set(names)
    models = {}
    for key in names:
        model = prior["models"][key]
        folder = OUT / f"tempo-{key}-extended-dev"
        checked = read(folder / "checked.json")
        assert checked["rows"] == digest(folder / "episodes.jsonl")
        assert checked["spec"] == digest(folder / "run.json") and checked["n"] == 96
        assert model["audit"] == digest(folder / "checked.json")
        assert model["model_sha"] == digest(OUT / key / "best.safetensors")
        assert model["sources"] == fingerprint(read(folder / "run.json")["files"])
        n = done = full = first = 0
        distances = []
        with (folder / "episodes.jsonl").open(encoding="utf8") as f:
            for line in f:
                row = json.loads(line)
                n += 1
                done += int(row["completed"])
                full += int(row["strict"])
                first += int(row["completed"] and row["scans"] == 1)
                if row["completed"]:
                    distances.append(row["distance_mm"])
        assert n == checked["n"] and done == checked["completed"] and full == checked["full_cycle"]
        rank = [done, full, first, -float(np.median(distances)) if distances else -1.0e6]
        assert model["rank"] == rank
        models[key] = model
    best = max(names, key=lambda name: models[name]["rank"])
    return dict(
        schema="paired-mat-choice-1",
        plan=digest(PLAN),
        choice=digest(choice),
        checkpoint=best,
        models=models,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--choose", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Проверки обязательны")
    if args.plan:
        manifest = plan()
        seal(PLAN, manifest)
        print("SCENES", digest(PLAN), manifest["groups"])
    else:
        registered("pilot", "original")
        selected = selection()
        seal(LOCK, selected)
        print("ADAPTER", selected["checkpoint"], digest(LOCK))


if __name__ == "__main__":
    main()
