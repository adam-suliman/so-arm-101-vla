"""Freeze independent matched placements and the nine camera times for all three clearance arms."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from pathlib import Path
import re

from simv4_clearance_plan import (
    ROOT,
    DOC,
    CELL,
    CENTER,
    HALF,
    GOAL,
    EDGES,
    LAYOUTS,
    read,
    seal,
    digest,
    reset_pose,
    vertices,
    validate,
    placed,
    fingerprint,
)
from simv4_clearance_angles import proposal, stations, scan_motion
import numpy as np

HERE = Path(__file__).resolve()
PLAN = DOC / "wide-plan.json"
ANGLES = DOC / "angles.json"
PREFIX = "tempo-clearance-wide-"
CUSTOM = "tempo-clearance-demo-"
DEMO_PATTERN = re.compile(CUSTOM + r"\d{8}-\d{6}-[0-9a-f]{4,8}")
COUNTS = {"pilot": 8, "test": 256}
SEEDS = {"pilot": 195_000_000, "test": 196_000_000, "demo": 197_000_000}
PROFILES = {"original": "original", "shifted": "shifted", "angles": "shifted"}
CORNERS = ("x-y-", "x+y+", "x-y+", "x+y-")
DESIGN = ("corner", "field", "corner", "goal_edge", "corner", "field", "corner", "shoulder")


def routine(profile):
    if profile not in PROFILES:
        raise ValueError("Неизвестная конфигурация обзора")
    poses = proposal() if profile == "angles" else stations()
    scan, ends = scan_motion(poses)
    assert scan.shape == (201, 6)
    np.testing.assert_array_equal(ends, [21, 42, 67, 90, 111, 133, 154, 178, 201])
    return poses, scan, ends


def route_info(profile):
    poses, commands, ends = routine(profile)
    return dict(
        layout=PROFILES[profile],
        poses_deg=np.rad2deg(poses).round(5).tolist(),
        ends=ends.tolist(),
        scan_sha256=hashlib.sha256(commands).hexdigest(),
    )


def edge_sign(edge, dim):
    return 1 if dim + "+" in edge else -1


def generated(seed, uid, slot):
    """Common mat reference. Uniform centers conditional on orientation and separation."""
    rng = np.random.default_rng(seed)
    yaw = float(rng.uniform(-np.pi, np.pi))
    hull = vertices(reset_pose(dict(start=[0.0, 0.0], yaw=yaw)))[0]
    bound = HALF - 0.5 * np.ptp(hull[:, :2], axis=0)
    group, repetition = DESIGN[slot % 8], slot // 8
    edge = None
    if group == "corner":
        edge = CORNERS[(slot % 8) // 2]
        gaps = np.zeros(2) if repetition % 2 == 0 else rng.uniform(0.0, 0.003, 2)
        xy = CENTER + (bound - gaps) * [edge_sign(edge, d) for d in "xy"]
    elif group == "shoulder":
        gap = 0.0 if repetition % 2 == 0 else float(rng.uniform(0.0, 0.003))
        xy = np.array([CENTER[0] - bound[0] + gap, rng.uniform(-0.015, 0.053)])
    else:
        xy = CENTER + rng.uniform(-1.0, 1.0, 2) * bound
        if group == "goal_edge":
            edge = EDGES[repetition % len(EDGES)]
    for _ in range(1000):
        goal = CENTER + rng.uniform(-1.0, 1.0, 2) * (HALF - GOAL)
        if group == "goal_edge":
            for j, d in enumerate("xy"):
                if d in edge:
                    goal[j] = CENTER[j] + edge_sign(edge, d) * (HALF[j] - GOAL[j])
        if np.linalg.norm(goal - xy) >= 0.085:
            break
        if group == "goal_edge":
            xy = CENTER + rng.uniform(-1.0, 1.0, 2) * bound
    else:
        raise RuntimeError("Не удалось разделить центры")
    return dict(
        seed=seed,
        id=uid,
        source="sim",
        task=CELL["task_instruction"],
        yaw=yaw,
        start=xy.tolist(),
        goal=goal.tolist(),
        group=group,
        edge=edge,
    )


def series(phase):
    return [generated(SEEDS[phase] + i, f"wide_{phase}-{i:06d}", i) for i in range(COUNTS[phase])]


def validate_set(phase, rows):
    validate(rows)
    n = COUNTS[phase] // 8
    assert Counter(r["group"] for r in rows) == dict(
        corner=4 * n, field=2 * n, goal_edge=n, shoulder=n
    )
    assert Counter(r["edge"] for r in rows if r["group"] == "corner") == {
        edge: n for edge in CORNERS
    }
    if phase == "test":
        assert Counter(r["edge"] for r in rows if r["group"] == "goal_edge") == {
            edge: 4 for edge in EDGES
        }
    for i, r in enumerate(rows):
        assert r["seed"] == SEEDS[phase] + i
        extent = np.max(np.abs(vertices(reset_pose(r))[0, :, :2] - CENTER), axis=0)
        gap = HALF - extent
        if r["group"] == "corner":
            sign = np.array([edge_sign(r["edge"], d) for d in "xy"])
            assert np.all((r["start"] - CENTER) * sign > 0.0)
            assert np.all(gap <= (0.003 if i // 8 % 2 else 1.0e-12))
        elif r["group"] == "shoulder":
            assert gap[0] <= (0.003 if i // 8 % 2 else 1.0e-12) and -0.015 <= r["start"][1] <= 0.053
        elif r["group"] == "goal_edge":
            for j, d in enumerate("xy"):
                if d in r["edge"]:
                    assert (
                        abs(
                            (r["goal"][j] - CENTER[j]) * edge_sign(r["edge"], d)
                            - (HALF[j] - GOAL[j])
                        )
                        <= 1.0e-12
                    )


def plan():
    verified = read(ANGLES)
    assert verified["files"][
        HERE.with_name("simv4_clearance_angles.py").relative_to(ROOT).as_posix()
    ] == digest(HERE.with_name("simv4_clearance_angles.py"))
    profiles = {p: route_info(p) for p in PROFILES}
    assert verified["poses_deg"] == profiles["angles"]["poses_deg"]
    assert verified["ends"] == profiles["angles"]["ends"]
    assert profiles["original"]["scan_sha256"] == profiles["shifted"]["scan_sha256"]
    assert profiles["original"]["scan_sha256"] != profiles["angles"]["scan_sha256"]
    scenes = {phase: series(phase) for phase in COUNTS}
    for phase, rows in scenes.items():
        validate_set(phase, rows)
    all_rows = sum(scenes.values(), [])
    assert len({r["seed"] for r in all_rows}) == len({r["id"] for r in all_rows}) == len(all_rows)
    registered = read(DOC / "scenes.json")
    previous = {r["seed"] for group in registered["sets"].values() for r in group}
    assert previous.isdisjoint(r["seed"] for r in all_rows)
    paths = [
        HERE,
        ANGLES,
        HERE.with_name("simv4_clearance_angles.py"),
        HERE.with_name("simv4_clearance_plan.py"),
        HERE.with_name("simv4_clearance_physics.py"),
        ROOT / "src/simv4_wrist.py",
        ROOT / "src/simv4_action.py",
        ROOT / "src/simv4_cases.py",
        ROOT / "experiments/rabbit-sim-v4/hull.json",
        ROOT / "configs/sim_workcell.json",
    ]
    return dict(
        schema="wide-mat-plan-1",
        offsets={k: list(v) for k, v in LAYOUTS.items()},
        profiles=profiles,
        scenarios=scenes,
        files={p.relative_to(ROOT).as_posix(): digest(p) for p in paths},
        anchors="Same selection as paired-mat-choice-1, development rank only. No test fitting.",
        contrasts=[["original", "shifted"], ["shifted", "angles"], ["original", "angles"]],
        primary=["first_shoulder", "first_peak_gt1", "completed", "full_cycle", "clean_completed"],
        diagnostics=[
            "search_failure",
            "returned",
            "retry",
            "first_xy_mm",
            "first_goal_mm",
            "first_axis_deg",
        ],
        inference="YOLO26s 0.25, RGB6, 50x6 SmolVLA, stride 10, two attempts, same exposure ticks.",
    )


def custom(name, begin, count, scene=None, once=False):
    """User-selected coordinates are in the new world frame, including the mat translation."""
    if not DEMO_PATTERN.fullmatch(name):
        raise ValueError("Ожидается отдельное имя демонстрации")
    if not 1 <= count <= 1024 or not 0 <= begin <= 1_000_000 - count:
        raise ValueError("Число сцен от 1 до 1024, начальный индекс и длина в пределах миллиона")
    if scene is not None and (count != 1 or len(scene) != 5 or not np.isfinite(scene).all()):
        raise ValueError("Для --scene нужны пять конечных чисел и --count 1")
    shift = np.asarray(LAYOUTS["shifted"])
    center = CENTER + shift
    items = []
    for i in range(begin, begin + count):
        seed = SEEDS["demo"] + i
        uid = f"wide_demo-{i:06d}"
        if scene is None:
            row = placed(generated(seed, uid, 1), "shifted")
        else:
            x, y, angle, gx, gy = map(float, scene)
            row = dict(
                id=uid,
                seed=seed,
                source="sim",
                task=CELL["task_instruction"],
                group="custom",
                edge=None,
                yaw=float(np.deg2rad(angle)),
                start=[x * 0.001, y * 0.001],
                goal=[gx * 0.001, gy * 0.001],
            )
        hull = vertices(reset_pose(row))[0, :, :2]
        if (abs(hull - center) > HALF + 1.0e-10).any():
            raise ValueError(
                "Угол и центр выводят фигурку за коврик X 80…380, Y −189,2091…230,7909 мм"
            )
        if (abs(row["goal"] - center) + GOAL > HALF + 1.0e-10).any():
            raise ValueError("Центр квадрата должен лежать в X 120…340 и Y −149,2091…190,7909 мм")
        items.append(row)
    return dict(
        schema="wide-mat-demo-1",
        name=name,
        begin=begin,
        count=count,
        scene=scene,
        attempts=1 if once else 2,
        profile="angles",
        cases=items,
        hash=fingerprint(items),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true", required=True)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Проверки обязательны")
    data = plan()
    seal(PLAN, data)
    print("WIDE_PLAN", digest(PLAN), {k: len(v) for k, v in data["scenarios"].items()}, flush=True)
