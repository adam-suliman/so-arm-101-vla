"""Дополнительные демонстрации horizon-1 для SmolVLA. Только виртуальная сцена SO-101."""

from __future__ import annotations

from collections import Counter
import argparse
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import random
import sys
from time import perf_counter, sleep

from simv4_budget import ROOT, OUT, check, kit

sys.path.insert(0, str(ROOT))
if "--kit" not in sys.argv:
    sys.path.append(str(ROOT / ".cache/simv4-extra"))

import numpy as np
import simv4_horizon_collect as h
import simv4_horizon_cache as cache
from src import simv4_square as sq
from src.simv4_cases import CELL, SETUP, EXP, HZ, fingerprint, labels, reset_pose, vertices
from src.simv4_inner import inner_mode, load_profile
from src.simv4_manifest import digest
from src.simv4_score import score, summary
from simv4_audit import independent

HERE = Path(__file__).resolve()
PLAN = ROOT / "experiments/rabbit-sim-v4-slots-teacher/protocol.json"
OLD = OUT / "horizon-1024"
RUN = {True: "horizon-extreme-pilot", False: "horizon-extreme"}
# Порядок столбцов: край цели, близкий старт, край фигуры, свободное поле.
MIX = {
    "train": (512, 384, 0, 256),
    "edges": (0, 0, 384, 0),
    "val": (32, 24, 24, 16),
    "pilot": (4, 4, 4, 4),
}
SEED = {"train": 181_000_000, "edges": 181_001_152, "val": 182_000_000, "pilot": 183_000_000}
NAMES = ("target", "near", "rabbit", "field")
WALLS = sq.CORNERS + sq.SIDES
SCAN, STOPS = h.scan_motion(h.stations())
TYPES = {
    "reset": ((21,), "float32"),
    "scan": ((len(SCAN), 21), "float32"),
    "initial": ((21,), "float32"),
    "track": ((h.STEPS, 21), "float32"),
    "commands": ((h.STEPS, 6), "float32"),
    "raw": ((h.STEPS, 6), "float32"),
    "keys": ((8, 6), "float64"),
    "f": ((2, 3), "float64"),
    "mode": ((), "int64"),
}


def read(path):
    return json.loads(path.read_bytes())


def emit(path, value):
    """Никакого перезаписывания ранее записанных частей."""
    with path.open("x", encoding="utf8") as log:
        json.dump(value, log, indent=2, ensure_ascii=False, allow_nan=False)
        log.write("\n")


def signatures():
    actual = {
        fn.__name__: list(inspect.signature(fn).parameters)
        for fn in (h.simulation, cache.samples, cache.load)
    }
    assert actual == dict(
        simulation=["sim", "case", "scan", "pilot"],
        samples=["d", "validation", "pilot"],
        load=["d", "row"],
    )
    assert (h.HORIZON, h.STRIDE, h.STEPS, len(h.XT), HZ) == (50, 10, 450, 45, 30)
    return actual


def rabbit_case(seed, uid, i):
    # Позицию зайца фиксируем первой. При неподходящем расстоянии меняется только цель.
    rng = random.Random(seed)
    yaw = round(rng.uniform(-math.pi, math.pi), 12)
    side = WALLS[i % 8]
    half = np.ptp(vertices(reset_pose(dict(start=[0.0, 0.0], yaw=yaw)))[0, :, :2], axis=0) / 2
    xy = sq.place(rng, half, side, 0.005, 0.0005)
    opposite = side.translate(str.maketrans("+-", "-+"))
    # У половины цель тоже у кромки. Во второй строке оба центра могут быть на дальнем краю.
    wall = (
        opposite,
        "x+y-" if xy[1] >= 0 else "x+y+",
        opposite[-2:],
        "inside",
        "inside",
        "inside",
    )[(i // 8) % 6]
    for _ in range(1 if wall in sq.CORNERS else 10000):
        goal = sq.place(rng, sq.MARK, wall, 0.005)
        if np.linalg.norm(xy - goal) >= 0.085:
            return dict(
                seed=seed,
                id=uid,
                source="sim",
                task=CELL["task_instruction"],
                yaw=yaw,
                goal=np.round(goal, 12).tolist(),
                start=np.round(xy, 12).tolist(),
                target=wall,
                group="flush",
                figure_edge=side,
            )
    raise ValueError((seed, wall, side))


def scene(seed, uid, kind, i, pilot=False):
    if kind == "rabbit":
        case = rabbit_case(seed, uid, i if not pilot else (0, 10, 11, 21)[i])
    elif kind == "target":
        wall = (sq.CORNERS[0], sq.CORNERS[3], "x-", "x+")[i] if pilot else WALLS[i % 8]
        band = i if pilot else i // 8
        forced = sq.SIDES[(i + band // 2) % 4] if band % 2 else None
        case = sq.generate(seed, uid, wall, "flush" if forced else "interior", forced)
    elif kind == "near":
        # По 96 на каждую степень перекрытия. Половина у точных углов.
        k = i // 4
        wall = (
            sq.CORNERS[(k // 2 + i % 4) % 4]
            if k % 2 == 0
            else sq.SIDES[(k // 4 + i % 4) % 4]
            if k % 4 == 1
            else "inside"
        )
        case = sq.generate(seed, uid, wall, sq.CLOSE[i % 4], None)
    elif kind == "field":
        case = sq.generate(seed, uid, "inside", "interior", None)
    else:
        raise ValueError(kind)
    case["design"] = kind
    return case


def sequence(part):
    counts = MIX[part]
    order = [
        (kind, i)
        for i in range(max(counts))
        for kind, n in zip(NAMES, counts, strict=True)
        if i < n
    ]
    if part == "val":
        # В маленькой val берём поровну положения с целью в глубине и на границе.
        order = [
            (kind, (i % 8) + 8 * (2 * (i // 8) + (i % 2)) if kind == "rabbit" else i)
            for kind, i in order
        ]
    if part != "pilot":
        random.Random(SEED[part] + 950_000).shuffle(order)
    return [
        scene(SEED[part] + index, f"extreme_{part}-{index:06d}", kind, i, part == "pilot")
        for index, (kind, i) in enumerate(order)
    ]


def check_scene(case):
    geom = sq.measure(reset_pose(case), case["goal"])
    assert geom["figure_min_mm"] >= 0 and geom["square_min_mm"] >= 0
    np.testing.assert_allclose(geom["bbox_center"], case["start"], atol=1.0e-10, rtol=0.0)
    for axis in sq.SIDES:
        goal_margin = geom["square_mat_mm"][axis]
        assert goal_margin == 0 if axis in case["target"] else goal_margin >= 5.0
        if axis in (case["figure_edge"] or ""):
            assert geom["figure_mat_mm"][axis] == 0.5
    if case["design"] == "near":
        assert geom["initial_group"] == case["group"] and geom["center_mm"] <= 84.00001
        if case["group"] == "high":
            assert 59.99999 <= geom["body_pct"] <= 85.00001
        if case["group"] == "low":
            assert 14.99999 <= geom["body_pct"] <= 40.00001
        if case["group"] == "clear":
            assert 0.99999 <= geom["distance_mm"] <= 17.00001
    else:
        assert geom["center_mm"] >= 84.99999 and geom["initial_group"] == "clear"
        if case["group"] == "interior":
            assert geom["figure_min_mm"] >= 5.0
    return geom


def pose_key(case):
    return tuple(round(float(v), 9) for v in (*case["start"], *case["goal"], case["yaw"]))


def files():
    paths = [
        ROOT / "scripts" / ("simv4_" + s + ".py")
        for s in (
            "teacher",
            "inner_train",
            "direct_profile",
            "physx",
            "budget",
            "audit",
            "horizon_collect",
            "horizon_cache",
        )
    ]
    paths += [
        ROOT / "src" / ("simv4_" + s + ".py")
        for s in (
            "action",
            "cases",
            "features",
            "feedback",
            "horizon",
            "inner",
            "intent",
            "manifest",
            "render",
            "score",
            "square",
            "wrist",
        )
    ]
    paths += [
        HERE,
        EXP / "inner_train.json",
        EXP / "local7.json",
        EXP / "teacher_reference.py",
        EXP / "hull.json",
        ROOT / "src/rabbit_sim.py",
        ROOT / "src/rabbit_placement.py",
        ROOT / "scripts/so101_kinematics.py",
        ROOT / "sim/so101_pick_place.usda",
        ROOT / "sim/robot.usda",
        ROOT / "sim/workcell.usda",
        ROOT / "configs/sim_workcell.json",
        ROOT / "configs/sim_rabbit_vla_smooth.json",
        ROOT / ".cache/simv4-render/raster_fast.dll",
        ROOT / ".cache/simv4-render/scene.npz",
    ]
    return {f.relative_to(ROOT).as_posix(): digest(f) for f in paths}


def stamp(part, index):
    """Пилот целиком, первая, последняя и каждая 64-я запись остальных частей."""
    return part == "pilot" or index % 64 == 0 or index == sum(MIX[part]) - 1


def register():
    if PLAN.exists():
        raise FileExistsError(PLAN)
    old_seeds, poses, ids = set(), set(), set()
    original = read(OLD / "result.json")
    assert original["schema"] == "horizon-1" and original["spec"] == digest(OLD / "run.json")
    for part, summary_row in original["parts"].items():
        path = OLD / (part + ".jsonl")
        assert summary_row["sha"] == digest(path)
        with path.open("rb") as log:
            for line in log:
                case = json.loads(line)["case"]
                old_seeds.add(case["seed"])
                poses.add(pose_key(case))
                ids.add(case["id"])
    used = old_seeds.copy()
    # Контрольные сцены не открываются. Проверяются только диапазоны разрешённых seed.
    for low, n in sq.SPLITS.values():
        used.update(range(low, low + n))
    groups = {}
    for part, counts in MIX.items():
        seq = sequence(part)
        assert Counter(c["design"] for c in seq) == Counter(dict(zip(NAMES, counts, strict=True)))
        for c in seq:
            check_scene(c)
            assert c["seed"] not in used and c["id"] not in ids and pose_key(c) not in poses
            used.add(c["seed"])
            ids.add(c["id"])
            poses.add(pose_key(c))
        groups[part] = dict(
            first=SEED[part],
            n=len(seq),
            mix=dict(zip(NAMES, counts, strict=True)),
            sha=fingerprint(seq),
            stamps=sum(stamp(part, j) for j in range(len(seq))),
            target=dict(Counter(c["target"] for c in seq)),
            group=dict(Counter(c["group"] for c in seq)),
        )
    PLAN.parent.mkdir(exist_ok=True)
    emit(
        PLAN,
        dict(
            schema="slots-teacher-1",
            parts=groups,
            files=files(),
            api=signatures(),
            original_sha256=digest(OLD / "result.json"),
            original_seeds=len(old_seeds),
            square_reserved=sq.SPLITS,
            steps=h.STEPS,
            stride=h.STRIDE,
            horizon=h.HORIZON,
        ),
    )
    print(
        "REGISTERED",
        digest(PLAN),
        {s: (v["n"], v["stamps"]) for s, v in groups.items()},
        flush=True,
    )


def locked(pilot):
    plan = read(PLAN)
    assert (
        plan["schema"] == "slots-teacher-1"
        and plan["api"] == signatures()
        and plan["files"] == files()
    )
    seqs = {k: sequence(k) for k in (("pilot",) if pilot else ("train", "edges", "val"))}
    for part, rows in seqs.items():
        spec = plan["parts"][part]
        assert spec["sha"] == fingerprint(rows) and len(rows) == spec["n"]
        assert [c["seed"] for c in rows] == list(range(spec["first"], spec["first"] + spec["n"]))
    return seqs


def metadata(pilot, samples):
    sizes = {p: len(samples.get(p, ())) for p in MIX}
    paths = read(PLAN)["files"] | {PLAN.relative_to(ROOT).as_posix(): digest(PLAN)}
    return dict(
        schema="horizon-1",
        args=dict(kit=True, run=RUN[pilot], offset=0, **sizes),
        parts={k: fingerprint(items) for k, items in samples.items()},
        cell=CELL,
        setup=SETUP,
        hz=HZ,
        steps=h.STEPS,
        stride=h.STRIDE,
        actions=h.HORIZON,
        times=h.DURATIONS.tolist(),
        scan_shape=STOPS.tolist(),
        files=paths,
    )


def frame_states(a):
    # XT=0 — измерение перед первой командой. Затем состояния после 10, 20, ... 440 тактов.
    return a["scan"][STOPS - 1], np.vstack((a["initial"], a["track"][:-1]))[:: h.STRIDE]


def pair_fingerprint(a):
    scan, state = frame_states(a)
    hsh = hashlib.sha256()
    for data in (scan, state, a["raw"], a["f"]):
        hsh.update(np.ascontiguousarray(data).view(np.uint8))
    return hsh.hexdigest()


def rgb_hash(camera, states, goal):
    sha = hashlib.sha256()
    for state in states:
        image = camera.wrist(state[:6], state[6:13], goal)
        assert image.dtype == np.uint8 and image.shape == (480, 640, 3)
        sha.update(np.ascontiguousarray(image))
    return sha.hexdigest()


def stamp_frames(camera, a, case):
    scan, policy = frame_states(a)
    return dict(
        scan=rgb_hash(camera, scan, case["goal"]), policy=rgb_hash(camera, policy, case["goal"])
    )


def pause_for_memory():
    while h.commit_mib() < 1800:
        print("TEACHER_WAIT", h.commit_mib(), "MiB", flush=True)
        sleep(10)


def collect(sim, pilot):
    from so101_kinematics import SO101Kinematics
    from src.simv4_render import Renderer

    d = OUT / RUN[pilot]
    seqs = locked(pilot)
    camera = Renderer(SO101Kinematics(), SETUP, fast=True, cache_views=0)
    d.mkdir(exist_ok=False)
    emit(d / "run.json", metadata(pilot, seqs))
    totals = {}
    for part, seq in seqs.items():
        rows = []
        start = perf_counter()
        path = d / (part + ".jsonl")
        with path.open("x", encoding="utf8", buffering=1) as log:
            for j, case in enumerate(seq):
                pause_for_memory()
                a, result = h.simulation(sim, case, SCAN, pilot)
                target = d / (case["id"] + ".npz")
                with target.open("xb") as out:
                    np.savez(out, **a)
                row = dict(
                    **result,
                    case=case,
                    part=part,
                    file=target.name,
                    sha256=digest(target),
                    states_sha256=pair_fingerprint(a),
                )
                if stamp(part, j):
                    row["rgb"] = stamp_frames(camera, a, case)
                del a
                log.write(json.dumps(row, allow_nan=False) + "\n")
                rows.append(result)
                if j == 0 or (j + 1) % 32 == 0 or j + 1 == len(seq):
                    print(
                        "TEACHER",
                        part,
                        j + 1,
                        summary(rows)["outcomes"],
                        round(perf_counter() - start, 2),
                        h.commit_mib(),
                        flush=True,
                    )
        totals[part] = dict(**summary(rows), sha=digest(path), wall=perf_counter() - start)
    assert read(d / "run.json") == metadata(pilot, seqs) and read(PLAN)["files"] == files()
    emit(d / "result.json", dict(schema="horizon-1", parts=totals, spec=digest(d / "run.json")))
    print("TEACHER_DONE", RUN[pilot], totals, flush=True)


def validate_arrays(a, case, row):
    """Проверка физического трека и входов без повторной симуляции и без сети."""
    assert set(a) == TYPES.keys()
    for k, (shape, dtype) in TYPES.items():
        assert a[k].shape == shape and a[k].dtype == np.dtype(dtype) and np.isfinite(a[k]).all(), k
    np.testing.assert_array_equal(a["initial"], a["scan"][-1])
    trace = np.vstack((a["reset"], a["scan"], a["track"]))
    np.testing.assert_allclose(np.linalg.norm(trace[:, 9:13], axis=1), 1.0, atol=1.0e-4)
    assert np.min(trace[:, 19:]) >= 0
    for key in ("keys", "raw", "commands"):
        assert np.max(np.abs(np.clip(a[key], *h.LIMITS.T) - a[key])) <= 1.0e-6
    # Идентичность кода памяти из фактического состояния после обзора.
    xy, yaw = labels(a["initial"][6:13])
    feat = h.spatial(xy[0], yaw[0], case["goal"])[None]
    mode = inner_mode(feat)
    assert int(a["mode"].item()) == int(mode[0]) == row["mode"]
    np.testing.assert_allclose(
        a["f"], h.encode(feat, mode, load_profile())[0], rtol=0.0, atol=1.0e-10
    )

    # Независимая нарезка 50-командных целей и повтор 45 переходов MotionPlan.
    raw = h.profile(h.stations()[-1], a["keys"])
    raw = np.pad(raw, ((0, h.STEPS - len(raw)), (0, 0)), mode="edge")
    np.testing.assert_allclose(raw, a["raw"], atol=1.0e-6, rtol=0.0)
    np.testing.assert_allclose(a["raw"][h.ENDS - 1], a["keys"], atol=1.0e-6, rtol=0.0)
    targets = raw[np.minimum(h.XT[:, None] + np.arange(h.HORIZON), h.STEPS - 1)]
    plan = h.start()
    issued = np.vstack([h.move(plan, step) for step in targets])
    np.testing.assert_allclose(issued, a["commands"], atol=1.0e-6, rtol=0.0)
    np.testing.assert_array_equal(frame_states(a)[1], np.vstack((a["initial"], a["track"]))[h.XT])

    # Сначала исходная метрика, затем независимая проверка подъёма и пересечения.
    truth = score(a["track"], case["goal"])
    for key, val in truth.items():
        assert row[key] == val, (case["id"], key, row[key], val)
    checked, _ = independent(a["track"], case["goal"])
    for key, val in checked.items():
        assert row[key] == val, (case["id"], key)
    assert not row["success"] or (
        row["contact"] and row["release"] and row["lift"] and row["settled"]
    )
    return feat, targets


def check_reader(folder, row, a, targets):
    """Читаем строго один эпизод стандартным загрузчиком, без накопления изображений."""
    images, q, feat, targets_cache, seed = cache.load(folder, row)
    assert (
        seed == row["case"]["seed"]
        and images.shape == (45, 480, 640, 3)
        and images.dtype == np.uint8
    )
    assert hashlib.sha256(images).hexdigest() == row["rgb"]["policy"]
    del images
    scan, state = frame_states(a)
    assert rgb_hash(cache.TLS.camera, scan, row["case"]["goal"]) == row["rgb"]["scan"]
    np.testing.assert_array_equal(q, state[:, :6])
    np.testing.assert_array_equal(feat, a["f"])
    np.testing.assert_array_equal(targets_cache, targets)


def audit(pilot):
    d = OUT / RUN[pilot]
    seqs = locked(pilot)
    spec = read(d / "run.json")
    report = read(d / "result.json")
    assert spec == metadata(pilot, seqs) and report["schema"] == "horizon-1"
    assert report["spec"] == digest(d / "run.json") and set(report["parts"]) == set(seqs)
    audit_log = {}
    train_seeds, valid_seeds = [], []
    for part, seq in seqs.items():
        log = d / (part + ".jsonl")
        summary_row = report["parts"][part]
        assert digest(log) == summary_row["sha"] and len(seq) == summary_row["n"]
        rows = []
        categories = {}
        sampled = 0
        max_drift = 0.0
        crossed = 0
        with log.open("rb") as stream:
            for j, (case, line) in enumerate(zip(seq, stream, strict=True)):
                pause_for_memory()
                row = json.loads(line)
                assert (
                    row["part"] == part
                    and row["case"] == case
                    and row["file"] == case["id"] + ".npz"
                )
                check_scene(case)
                path = d / row["file"]
                assert row["sha256"] == digest(path)
                with np.load(path, allow_pickle=False) as data:
                    a = {key: data[key] for key in data.files}
                assert pair_fingerprint(a) == row["states_sha256"]
                feat, targets = validate_arrays(a, case, row)
                keys, modes = h.inner_anchors(feat)
                np.testing.assert_allclose(a["keys"], keys[0], atol=1.0e-6, rtol=0.0)
                assert row["mode"] == int(modes[0])
                actual = sq.measure(a["initial"][6:13], case["goal"])
                crossed += int(actual["figure_min_mm"] < 0)
                max_drift = max(max_drift, 1000 * math.dist(actual["bbox_center"], case["start"]))
                assert ("rgb" in row) == stamp(part, j)
                if stamp(part, j):
                    check_reader(d, row, a, targets)
                    sampled += 1
                del a
                if row["success"]:
                    (valid_seeds if part == "val" else train_seeds).append(case["seed"])
                compact = {
                    k: row[k]
                    for k in ("success", "full", "lift", "contact", "release", "settled", "outcome")
                }
                rows.append(compact)
                categories.setdefault(case["design"], []).append(compact)
                if j == 0 or (j + 1) % 64 == 0:
                    print("AUDIT", part, j + 1, "stamps", sampled, flush=True)
        totals = summary(rows)
        assert all(summary_row[k] == v for k, v in totals.items())
        audit_log[part] = dict(
            **totals,
            design={k: summary(v) for k, v in categories.items()},
            rgb_samples=sampled,
            verified_scan_frames=sampled * len(STOPS),
            verified_policy_frames=sampled * len(h.XT),
            commands=len(seq) * h.STEPS,
            measured_edge_crossings=crossed,
            max_start_drift_mm=max_drift,
        )

    if pilot:
        valid_seeds = train_seeds[-3:]
        train_seeds = train_seeds[:-3]
    # Проверяем также задокументированный пропуск неудач и фактический порядок стандартного кэша.
    for validation, expected in ((False, train_seeds), (True, valid_seeds)):
        examples = cache.samples(d, validation, pilot)
        assert [r["case"]["seed"] for r in examples] == expected
        del examples
    assert set(train_seeds).isdisjoint(valid_seeds)
    result = dict(
        schema="slots-teacher-audit-1",
        source=digest(d / "result.json"),
        parts=audit_log,
        usable_train=len(train_seeds),
        usable_val=len(valid_seeds),
        ordered_train_sha256=fingerprint(train_seeds),
        ordered_val_sha256=fingerprint(valid_seeds),
    )
    path = d / "teacher-audit.json"
    if path.exists():
        assert read(path) == result
    else:
        emit(path, result)
    print("VERIFIED", RUN[pilot], len(train_seeds), len(valid_seeds), audit_log, flush=True)


def main():
    if not __debug__:
        raise RuntimeError("Нужны включённые assert")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("register", "pilot", "collect", "audit"))
    parser.add_argument("--kit", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--pilot", action="store_true", help="Аудит раздельного пилотного пакета")
    args = parser.parse_args()
    if args.pilot and args.task != "audit":
        parser.error("--pilot указывается только вместе с audit")
    os.environ.update(SIMV4_RTX_WHITE="0", PXR_WORK_THREAD_LIMIT="1")
    if args.task == "register":
        return register()
    if args.task == "audit":
        check(2160, 0, 256, commit=2050)
        return audit(args.pilot)
    pilot = args.task == "pilot"
    dest = OUT / RUN[pilot]
    if dest.exists():
        parser.error(f"Каталог {dest} уже существует, перезапись запрещена")
    if not args.kit:
        check(3800, 0, 1200 if pilot else 1720, commit=3100)
        assert read(PLAN)["files"] == files()
        exit_code = kit(HERE, sys.argv[1:])
        if exit_code or not (dest / "result.json").is_file():
            raise RuntimeError(f"Сбор {dest.name} не завершён, код {exit_code}")
        return
    from simv4_physx import Sim, boot

    app = boot()
    try:
        sim = Sim()
        try:
            collect(sim, pilot)
        finally:
            sim.close()
    finally:
        app.shutdown()


if __name__ == "__main__":
    main()
