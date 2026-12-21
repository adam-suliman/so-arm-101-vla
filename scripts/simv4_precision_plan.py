"""Prospective paired scenes on the original mat. No test outcomes are used by this module."""

from __future__ import annotations

import random
import re
import sys
from pathlib import Path

from simv4_budget import OUT, ROOT

sys.path.insert(0, str(ROOT))
if "--kit" not in sys.argv:
    sys.path.append(str(ROOT / ".cache/simv4-extra"))

import numpy as np
import simv4_slots_extended as ext
from simv4_slots_extended import digest, read, fingerprint, seal
from src import simv4_square as square
from src.simv4_cases import CELL, cases, reset_pose, vertices

DOC = ROOT / "experiments/rabbit-sim-v4-precision"
PLAN = DOC / "plan.json"
KNOWN = DOC / "known-scenes.json"
RESERVE = DOC / "seeds.json"
ASSIGNMENT = DOC / "assignment.json"
SCHEMA = "simv4-precision-1"
CHOSEN = "slots-4"
ARMS = ("base", "refined")
SEEDS = dict(pilot=(198_000_000, 8), test=(199_000_000, 128))
GROUPS = ("field", "near", "edge", "far")
DIAGNOSTICS = (("test_flush", 861012), ("test_anywhere", 861040))
DEMO = re.compile(r"tempo-precision-demo-\d{8}-\d{6}-[a-f0-9]{4}")
RULE = (
    "Paired complete cycles, then full cycles, with return. Count all misses. "
    "Also report bilateral lift and carried to deliberate release, first-pass completions, "
    "fixed paired discordances and final distance. No assertion of population equivalence."
)


def fixture(phase, index):
    """Each start consumes one seed. The group assignment never consults a detection or action."""
    base, count = SEEDS[phase]
    assert 0 <= index < count
    seed = base + index
    uid = f"precision_{phase}-{index:06d}"
    j, k = divmod(index, len(GROUPS))
    label = GROUPS[k]
    if label == "edge":
        side = (square.CORNERS + square.SIDES)[j % 8]
        return dict(square.generate(seed, uid, side, "interior", None), stratum=label)
    if label == "near" and j % 2:
        # 8 partly covered and 8 mostly covered targets, with both internal and boundary goals.
        position = (
            "inside"
            if (j // 4) % 2 == 0
            else (square.CORNERS + square.SIDES)[(j // 8) * 2 + j % 4 // 2]
        )
        level = "low" if j % 4 == 1 else "high"
        return dict(square.generate(seed, uid, position, level, None), stratum=label)
    rng = random.Random(seed)
    yaw = round(rng.uniform(-np.pi, np.pi), 12)
    shape = vertices(reset_pose(dict(start=[0.0, 0.0], yaw=yaw)))[0, :, :2]
    half = np.ptp(shape, axis=0) * 0.5
    assert np.all(half < square.MARK)
    if label == "near":
        # 16 near-touches with zero overlap, across all four sides of the square.
        side = (j // 2) % 4
        sign = -1 if side % 2 == 0 else 1
        axis = side // 2
        goal = square.place(rng, square.MARK, "", 0.070)
        start = goal.copy()
        start[axis] += sign * (square.MARK[axis] + half[axis] + rng.uniform(0.00015, 0.003))
        kind = "gap"
    else:
        if label == "far":
            # 16 tangent to both positive edges, 16 independently inset on both axes.
            offset = [rng.uniform(0.00025, 0.003) for _ in range(2)] if j % 2 else [0.0, 0.0]
            start = square.CENTER + square.HALF - half - offset
            kind = "inset" if j % 2 else "corner"
        else:
            assert label == "field"
            start = square.place(rng, half, "", 0.0)
            kind = "uniform"
        for _ in range(10_000):
            goal = square.place(rng, square.MARK, "", 0.0)
            if (
                np.linalg.norm(start - goal) >= 0.085
                and square.overlap(shape, goal - start, 2 * square.MARK) == 0.0
            ):
                break
        else:
            raise ValueError("Нет допустимого положения цели")
    return dict(
        id=uid,
        source="sim",
        task=CELL["task_instruction"],
        seed=seed,
        yaw=yaw,
        stratum=label,
        group=kind,
        start=start.round(12).tolist(),
        goal=goal.round(12).tolist(),
    )


def validate(case):
    stats = square.measure(reset_pose(case), case["goal"])
    assert min(stats["figure_min_mm"], stats["square_min_mm"]) >= -1.0e-5
    np.testing.assert_allclose(stats["bbox_center"], case["start"], rtol=0.0, atol=1.0e-10)
    kind = case["group"]
    if case["stratum"] == "near":
        if kind == "gap":
            assert stats["initial_group"] == "clear" and 0.149 <= stats["distance_mm"] <= 3.001
        else:
            lo, hi = {"low": (15.0, 40.0), "high": (60.0, 85.0)}[kind]
            assert (
                stats["initial_group"] == kind and lo - 1.0e-5 <= stats["body_pct"] <= hi + 1.0e-5
            )
    else:
        assert stats["center_mm"] >= 84.99999 and stats["area_mm2"] < 1.0e-6
    if case["stratum"] == "edge":
        goals = stats["square_mat_mm"]
        assert all(abs(goals[s]) <= 1.0e-5 for s in square.SIDES if s in case["target"])
    if case["stratum"] == "far":
        for s in ("x+", "y+"):
            gap = stats["figure_mat_mm"][s]
            assert abs(gap) <= 1.0e-5 if kind == "corner" else 0.249 <= gap <= 3.001
    return {
        k: stats[k]
        for k in ("figure_min_mm", "square_min_mm", "center_mm", "body_pct", "distance_mm")
    }


def fresh():
    rows = {key: [fixture(key, i) for i in range(n)] for key, (_, n) in SEEDS.items()}
    all_rows = rows["pilot"] + rows["test"]
    assert len({r["id"] for r in all_rows}) == len({r["seed"] for r in all_rows}) == len(all_rows)
    assert len({tuple(r["start"] + r["goal"] + [r["yaw"]]) for r in all_rows}) == len(all_rows)
    starts = {r["id"]: validate(r) for r in all_rows}
    return rows, starts


def known_examples():
    return [dict(cases(split, 1, first)[0], stratum="known") for split, first in DIAGNOSTICS]


def reserve(rows):
    """Stream only explicit 'seed' fields from scene manifests. Never open test episodes or tracks."""
    ids = [r["seed"] for group in rows.values() for r in group]
    wanted = set(ids)
    assert len(wanted) == len(ids)
    if RESERVE.exists():
        previous = read(RESERVE)
        assert previous["seeds"] == ids and not previous["conflicts"]
        return
    pattern = re.compile(rb'"seed"\s*:\s*(19[89]\d{6})(?!\d)')
    files = {
        p
        for mask in ("*/run.json", "*/train-scenes.json", "*/val-scenes.json")
        for p in OUT.glob(mask)
    }
    for base in (ROOT / "experiments").glob("rabbit-sim-v4*"):
        if base != DOC:
            files.update(
                path
                for expr in ("*plan*.json", "*protocol*.json", "*scenes*.json")
                for path in base.glob(expr)
            )
    names = []
    for path in sorted(files):
        relative = path.relative_to(ROOT).as_posix()
        with path.open("rb") as stream:
            suffix = b""
            while chunk := stream.read(128 * 1024):
                block = suffix + chunk
                used = wanted.intersection(map(int, pattern.findall(block)))
                if used:
                    raise ValueError(f"Повтор seed {sorted(used)} в {relative}")
                suffix = block[-128:]
        names.append(relative)
    assert any("rabbit-sim-v4-clearance/wide-plan" in path for path in names)
    seal(
        RESERVE,
        dict(
            schema=SCHEMA,
            seeds=ids,
            conflicts=[],
            checked=len(names),
            checked_manifest_names_sha256=fingerprint(names),
        ),
    )


def assignment(rows, starts):
    """This scene lock can precede and is independent of the detector recipe choice."""
    from src.simv4_cases import CORNERS_PATH

    inputs = [
        Path(__file__).resolve(),
        ROOT / "src/simv4_cases.py",
        ROOT / "src/simv4_square.py",
        ROOT / "src/rabbit_placement.py",
        ROOT / "configs/sim_workcell.json",
        CORNERS_PATH,
        RESERVE,
    ]
    return dict(
        schema=SCHEMA,
        checkpoint=CHOSEN,
        comparison=RULE,
        groups=list(GROUPS),
        files={p.relative_to(ROOT).as_posix(): digest(p) for p in inputs},
        splits={k: dict(n=len(v), sha256=fingerprint(v)) for k, v in rows.items()},
        geometry_sha256=fingerprint(starts),
    )


def source_paths():
    parts = (
        "precision",
        "precision_plan",
        "precision_audit",
        "precision_local",
        "precision_vision",
        "precision_service",
        "clearance_goal",
        "clearance_target",
        "budget",
        "carry",
        "protocol",
        "slots_slip_core",
        "slots_slip_physical",
    )
    return [ROOT / "scripts" / ("simv4_" + s + ".py") for s in parts] + [
        ext.P,
        ext.LOCK,
        RESERVE,
        ASSIGNMENT,
    ]


def foundation():
    lock = read(ext.LOCK)
    assert lock["challenger"] == CHOSEN
    a, _, files = ext.setup("known", CHOSEN)
    assert a.checkpoint == CHOSEN and (a.windows, a.growth, a.vision, a.attempts) == (
        1,
        0.0,
        "six",
        2,
    )
    assert fingerprint(files) == lock["models"][CHOSEN]["sources"]
    expanded = dict(files)
    for path in source_paths():
        name = path.relative_to(ROOT).as_posix()
        key = digest(path)
        assert name not in expanded or expanded[name] == key
        expanded[name] = key
    return a, expanded


def register(*, scenes_only=False):
    rows, starts = fresh()
    reserve(rows)
    seal(ASSIGNMENT, assignment(rows, starts))
    print("SCENES", [(k, len(v), fingerprint(v)) for k, v in rows.items()])
    if scenes_only:
        return
    from simv4_precision_local import PROBES, v

    a, files = foundation()
    known = known_examples()
    assert not set(c["seed"] for c in known).intersection(read(RESERVE)["seeds"])
    old = (
        read(OUT / "tempo-slots-1-extended-test" / "run.json")["cases"]
        if not KNOWN.exists()
        else []
    )
    for case in known:
        if old:
            (entry,) = [r for r in old if r["id"] == case["id"]]
            assert all(case[k] == entry[k] for k in ("seed", "start", "goal", "yaw"))
    names = [v.spec(x)[0] for x in PROBES]
    assert len(set(names)) == len(PROBES) and len(PROBES) % v.BATCH == 0
    seal(
        KNOWN,
        dict(
            schema=SCHEMA,
            scope="known diagnostics only, excluded from all performance statistics",
            scenes=known,
            hash=fingerprint(known),
        ),
    )
    pack = dict(
        schema=SCHEMA,
        checkpoint=a.checkpoint,
        models=fingerprint(files),
        files=files,
        assignment=list(GROUPS),
        scenes=rows,
        geometry=starts,
        comparison=RULE,
        recipe=dict(
            confirm=v.CONF,
            primary="simv4_rgb6.localizer",
            extra=names,
            fallback_after=sorted(v.MISSES),
            target="edge consensus plus feasible projection",
        ),
        controls=dict(attempts=2, windows=1, growth=0.0, forecasts=50, stride=10, scans=9),
        holdout="pilot and control are disjoint and fixed. No diagnostic starts are paired in test.",
    )
    seal(PLAN, pack)


def request_path(name):
    if not DEMO.fullmatch(name):
        raise ValueError("Неверное имя пользовательского прогона")
    return DOC / "demo-requests" / (name + ".json")


def pair_path(phase):
    if phase not in (*SEEDS, "known"):
        raise ValueError(phase)
    return DOC / ("comparison-" + phase + ".json")


def setup(phase, arm, *, demo_name=None):
    if arm not in ARMS:
        raise ValueError(arm)
    plan = read(PLAN)
    a, files = foundation()
    assert (
        plan["schema"] == SCHEMA and plan["files"] == files and plan["models"] == fingerprint(files)
    )
    assert plan["checkpoint"] == CHOSEN
    assert read(ASSIGNMENT) == assignment(plan["scenes"], plan["geometry"])
    files[PLAN.relative_to(ROOT).as_posix()] = digest(PLAN)
    a.phase = phase
    a.precision = arm
    a.precision_sha = digest(PLAN)
    if phase == "demo":
        if arm != "refined":
            raise ValueError("Для демо выберите уточнённый режим")
        request = request_path(demo_name)
        spec = read(request)
        assert (
            spec["plan"] == digest(PLAN) and spec["run"] == demo_name and spec["schema"] == SCHEMA
        )
        a.run = demo_name
        a.split, a.begin, a.scene = spec["split"], spec["begin"], spec["scene"]
        a.attempts = spec["attempts"]
        assert a.attempts in (1, 2)
        rows = spec["cases"]
        assert spec["hash"] == fingerprint(rows) and spec["count"] == len(rows)
        files[request.relative_to(ROOT).as_posix()] = digest(request)
    else:
        if demo_name is not None:
            raise ValueError("Отдельное имя только для demo")
        a.split = "precision_" + phase
        a.run = "tempo-precision-" + arm + "-" + phase
        if phase == "known":
            archive = read(KNOWN)
            rows = archive["scenes"]
            assert archive["hash"] == fingerprint(rows) and len(rows) == len(DIAGNOSTICS)
            files[KNOWN.relative_to(ROOT).as_posix()] = digest(KNOWN)
        elif phase in SEEDS:
            rows = plan["scenes"][phase]
            base, count = SEEDS[phase]
            assert [row["seed"] for row in rows] == list(range(base, base + count))
            if phase == "test":
                pilot = read(pair_path("pilot"))
                assert pilot["phase"] == "pilot" and pilot["plan"] == a.precision_sha
                assert pilot["verified"] and pilot["n"] == SEEDS["pilot"][1]
        else:
            raise ValueError(phase)
    assert 1 <= len(rows) <= 4096
    assert len({row["id"] for row in rows}) == len(rows)
    assert all(re.fullmatch("[a-z0-9_-]{1,72}", r["id"]) for r in rows)
    a.count = len(rows)
    if "--kit" not in sys.argv:
        if phase == "demo":
            from src.simv4_cases import requested_cases

            assert requested_cases(a) == rows
        elif phase == "known":
            assert known_examples() == rows
        else:
            assert rows == [fixture(phase, i) for i in range(a.count)]
    return a, rows, files
