"""План испытаний unified, геометрия стартов и воспроизводимые зависимости. Только симуляция."""

from __future__ import annotations

import math
from pathlib import Path
import random
import re
from types import SimpleNamespace

import numpy as np

import simv4_unified_core as core
from simv4_budget import OUT, ROOT
from simv4_horizon_run import CELL, read, digest, fingerprint, dependencies, requested_cases
from simv4_protocol import seal
from simv4_slots_run import dependency_set
from src.simv4_cases import vertices, reset_pose
import simv4_feedback_slots as locked
import simv4_slots_live_spec as early
import simv4_tumble as drop

HERE = Path(__file__).resolve()
FOLDER = ROOT / "experiments/rabbit-sim-v4-unified"
PLAN, CHOICE = FOLDER / "protocol.json", FOLDER / "choice.json"
PREFIX = "tempo-unified-"
PILOT, FINAL, DEMO = 213_000_000, 214_000_000, 215_000_000
WEIGHTS = locked.SHA
ARCH = dict(checkpoint="slots-4", vision="six", attempts=2, windows=1, growth=0.0, level="strong")
LOCALIZERS = ("six", "precision")
EFFECTS = ("clean", "camera", "combined")
# population, seed, count, camera, loss
LAYOUT = {
    "pilot": [
        ("field", PILOT, 2, "clean", "none"),
        ("goal-edge", PILOT + 2, 1, "clean", "none"),
        ("rabbit-edge", PILOT + 3, 1, "clean", "none"),
        ("drop", PILOT + 4, 2, "combined", "none"),
        ("field", PILOT + 6, 2, "clean", "transfer"),
        ("field", PILOT + 8, 2, "clean", "late"),
    ],
    "field": [("field", FINAL, 256, "clean", "none")],
    "goal-edge": [("goal-edge", FINAL + 256, 64, "clean", "none")],
    "rabbit-edge": [("rabbit-edge", FINAL + 320, 64, "clean", "none")],
    "shifted": [("drop", FINAL + 384, 128, "combined", "none")],
    "transfer": [("field", FINAL + 512, 64, "clean", "transfer")],
    "late": [("field", FINAL + 576, 64, "clean", "late")],
}
GROUPS = tuple(LAYOUT)
TEST = GROUPS[1:]


def checked_name(name):
    if name in GROUPS:
        return PREFIX + name
    if name.startswith(PREFIX) and name[len(PREFIX) :] in GROUPS:
        return name
    if re.fullmatch(PREFIX + r"demo-[0-9a-z-]{1,52}", name) and "slip" not in name:
        return name
    raise ValueError("Нужно имя зарегистрированной группы или tempo-unified-demo-...")


def bounds():
    return tuple(
        np.asarray(CELL[k]) * scale
        for k, scale in (("mat_center_xy_m", 1.0), ("mat_size_xy_m", 0.5), ("goal_size_xy_m", 0.5))
    )


def flat(seed, kind, distance):
    """Независимые XY, угол и цель. Стороны и углы поровну в каждой граничной группе."""
    rng = random.Random(seed)
    center, half, mark = bounds()
    yaw = round(rng.uniform(-math.pi, math.pi), 12)
    outline = vertices(reset_pose(dict(start=[0.0, 0.0], yaw=yaw)))[0, :, :2]
    radius = np.ptp(outline, axis=0) / 2

    def choose(span, edge):
        xy = np.array([rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)])
        if edge:
            i = seed % 8
            if i < 4:
                xy[i // 2] = -1 if i % 2 == 0 else 1
            else:
                xy[:] = [-1 if i % 2 == 0 else 1, -1 if i < 6 else 1]
        return (center + span * xy).round(12)

    # Граничный объект выбирается первым. Расстояние меняет только распределение второй точки.
    if kind == "goal-edge":
        goal = choose(half - mark, True)
    else:
        start = choose(half - radius, kind == "rabbit-edge")
    for _ in range(10000):
        if kind == "goal-edge":
            start = choose(half - radius, False)
        else:
            goal = choose(half - mark, False)
        if math.dist(start, goal) >= distance:
            break
    else:
        raise ValueError("Не удалось разместить вторую точку")
    row = dict(
        id=f"unified-{seed}",
        source="sim",
        seed=seed,
        task=CELL["task_instruction"],
        start=start.tolist(),
        goal=goal.tolist(),
        yaw=yaw,
    )
    rabbit = (half - abs(vertices(reset_pose(row))[0, :, :2] - center)).min(axis=0)
    target = half - mark - abs(goal - center)
    assert min(rabbit.min(), target.min()) > -1e-9
    if kind.endswith("-edge"):
        margin = rabbit if kind == "rabbit-edge" else target
        assert abs(margin.min()) <= 1e-9
        if seed % 8 >= 4:
            assert abs(margin.max()) <= 1e-9
    return row


def dropped(seed, count):
    key = "unified_drop"
    assert key not in drop.SPLITS
    drop.SPLITS[key] = seed, count
    try:
        cases = drop.sequence(key)
    finally:
        del drop.SPLITS[key]
    for r in cases:
        r["id"] = "unified-" + str(r["seed"])
    return cases


def cases(a):
    rows, effects, phases = [], [], []
    for kind, begin, count, effect, phase in a.parts:
        assert phase in core.PULSES and effect in EFFECTS
        if kind == "drop":
            seq = dropped(begin, count)
        elif kind == "scene":
            assert count == 1 and a.group == "demo" and a.scene is not None
            seq = requested_cases(
                SimpleNamespace(scene=a.scene, begin=begin - DEMO, count=1, split="demo")
            )
            seq[0].update(id=f"unified-{begin}", seed=begin)
        else:
            assert kind in ("field", "goal-edge", "rabbit-edge")
            seq = [
                flat(seed, kind, 0.140 if phase != "none" and a.group != "demo" else 0.085)
                for seed in range(begin, begin + count)
            ]
        rows.extend(seq)
        effects.extend([effect] * count)
        phases.extend([phase] * count)
    assert len(rows) == len({r["id"] for r in rows}) == len({r["seed"] for r in rows}) == a.count
    return rows, effects, phases


def design(group, variant, localization):
    if group not in GROUPS or variant not in core.live.VARIANTS or localization not in LOCALIZERS:
        raise ValueError("Проверьте имя группы, передачу и локализатор")
    parts = [list(x) for x in LAYOUT[group]]
    return SimpleNamespace(
        **ARCH,
        group=group,
        run=PREFIX + group,
        kit=True,
        variant=variant,
        localization=localization,
        parts=parts,
        count=sum(p[2] for p in parts),
        scene=None,
    )


def demo(name, split, begin, count, effect="clean", scene=None, phase="none"):
    if checked_name(name) != name or not name.startswith(PREFIX + "demo-"):
        raise ValueError("Для демонстрации задайте новое имя tempo-unified-demo-...")
    if not (
        split in ("demo_anywhere", "demo_drop")
        and effect in EFFECTS
        and phase in core.PULSES
        and type(count) is int
        and type(begin) is int
        and 1 <= count <= 4096
        and 0 <= begin <= 1_000_000 - count
    ):
        raise ValueError("Недопустимые параметры демонстрации")
    if scene is not None and (split != "demo_anywhere" or count != 1):
        raise ValueError("Для --scene задайте ровно один эпизод без --tumble")
    kind = "scene" if scene is not None else ("drop" if split == "demo_drop" else "field")
    variant, localization = chosen()
    # При одинаковом --begin начальные условия одни и те же, независимо от выбора --loss-phase.
    return SimpleNamespace(
        **ARCH,
        group="demo",
        run=name,
        kit=True,
        variant=variant,
        localization=localization,
        parts=[[kind, DEMO + begin, count, effect, phase]],
        count=count,
        scene=scene,
    )


def verify_model():
    assert locked.ACTOR == ARCH["checkpoint"] == read(locked.CHOICE)["challenger"]
    config = read(OUT / locked.ACTOR / "info.json")
    assert config["schema"] == "simv4-slots-1" and config["args"]["drop_q"] == 1.0
    assert WEIGHTS == read(OUT / locked.ACTOR / "result.json")["weights_sha256"]
    return {k: config["args"][k] for k in ("clock", "hint", "denoise", "drop_q")}


def files(localization):
    if localization not in LOCALIZERS:
        raise ValueError("Неизвестная версия зрения")
    src = ["selfcal", "balance", "online", "appearance", "slot_clock", "square"]
    other = [
        "adaptive",
        "bench",
        "protocol",
        "audit",
        "carry",
        "contact_loss",
        "horizon_audit",
        "slots_slip_physical",
        "slots_slip_core",
        "tumble",
        "rephysics",
        "online_run",
        "feedback_slots",
        "slots_live_core",
        "slots_live_spec",
        "slots_live_audit",
        "slots_space",
        "slots_space_audit",
        "slots_live_video",
        "slots_live_report",
        "online_video",
        "online_audit",
        "video",
    ]
    if localization == "precision":
        other.extend(["precision_local", "precision_vision", "clearance_goal", "clearance_target"])
    own = ("", "_core", "_spec", "_audit", "_loss", "_report", "_demo", "_video")
    hand = ROOT / "outputs/rabbit-sim-v4-selfcal/hand.npz"
    extra = [
        *(HERE.with_name("simv4_unified" + s + ".py") for s in own),
        *(HERE.with_name("simv4_" + s + ".py") for s in other),
        *(ROOT / "src" / ("simv4_" + s + ".py") for s in src),
        hand,
        hand.with_suffix(".json"),
        locked.CHOICE,
        ROOT / "tests/test_simv4_unified.py",
        HERE.with_name("simv4_slots_live_tests.py"),
    ]
    paths = {
        **dependencies(SimpleNamespace(**ARCH, split="test_anywhere")),
        **dependency_set(),
        **{p.relative_to(ROOT).as_posix(): digest(p) for p in extra},
    }
    trained = read(OUT / locked.ACTOR / "info.json")["sources"]
    for key in paths.keys() & trained.keys():
        assert paths[key] == trained[key], key
    assert paths["outputs/rabbit-sim-v4/slots-4/best.safetensors"] == WEIGHTS
    return paths


def protocol():
    from src.simv4_appearance import RANGES

    occupied, groups = set(), {}
    for name in GROUPS:
        a = design(name, "nine", "six")
        rows, effects, phases = cases(a)
        assigned = {r["seed"] for r in rows}
        assert not occupied & assigned
        occupied.update(assigned)
        groups[name] = dict(
            parts=a.parts,
            count=a.count,
            hash=fingerprint(rows),
            effects=fingerprint(effects),
            phases=fingerprint(phases),
        )
    assert occupied == set(range(PILOT, PILOT + 10)) | set(range(FINAL, FINAL + 640))
    return dict(
        schema="unified-1",
        architecture=ARCH,
        sha256=WEIGHTS,
        parameters=verify_model(),
        state_projection=locked.projection(),
        files=files("six"),
        groups=groups,
        camera={k: list(v) for k, v in RANGES["strong"].items()},
        selection="До контрольных запусков зафиксировать режим пилота six или precision. "
        "Пилот выполняет девять остановок. На контрольных стартах используем передачу, "
        "выбранную в slots-live на независимых сценах разработки.",
        scenes="Каждый seed используется один раз. 256 случайных пар, по 64 касания краёв "
        "квадратом и фигуркой, 128 сбросов SO(3) со сдвигом камеры, по 64 срыва двух видов. "
        "Центры разделены на 85 мм или больше, при испытании срыва на 140 мм или больше.",
        search="Префиксы 3, 6 и 9. До девятого вида нужны как минимум два согласованных "
        "наблюдения, площадь белого 5600 мм², YOLO 0.25, сторона опоры 0.85. "
        "При повторе используются все девять видов, прежняя память очищается.",
        monitor=dict(
            ticks=list(core.MONITOR),
            median_last=5,
            min_exclusive_deg=7.0,
            max_exclusive_deg=34.0,
            final_sample_at_340=True,
            max_attempts=2,
        ),
        perturbation=dict(
            onsets=core.PULSES,
            duration=core.WIDTH,
            ramp=core.RAMP,
            angle_rad=core.OPEN,
            description="Только уставка шестой оси первой попытки. Отсчёт с единицы. "
            "Импульс завершается сразу при переходе к повторному обзору.",
        ),
        recovery=dict(
            min_lift_ticks=6,
            bilateral_threshold_N=0.005,
            min_clearance_mm=20,
            min_free_ticks=3,
            max_ticks_to_surface=15,
            max_surface_mm=12,
            min_descent_mm=8,
            max_early_tick=340,
            max_grasp_gap_ticks=2,
            second_pick_required=True,
            second_start_overlap_m2=1e-6,
        ),
        endpoint="Захват выше 20 мм обеими губками на шести тактах, отпускание, устойчивое пересечение "
        "с целью всю последнюю секунду и возврат с отклонением до 3° на осях 1..5. "
        "Критерий полного попадания использует все вершины оболочки. Все старты включены.",
        controls="Во второй попытке всегда нужен новый подъём, в том числе при падении на квадрат. "
        "Цепочка требует подтверждённого падения, обзора, нового подъёма, переноса до "
        "штатного открытия, укладки и возврата. Публикуем доли по всем назначениям и по "
        "подтверждённым падениям, с разделением по пересечению перед вторым захватом.",
    )


def check_seeds():
    seed = re.compile(rb'"seed"\s*:\s*(\d+)')
    for pattern in ("*/run.json", "*/train-scenes.json", "*/val-scenes.json"):
        for file in OUT.glob(pattern):
            if file.parent.name.startswith(PREFIX):
                continue
            with file.open("rb") as stream:
                for line in stream:
                    if any(PILOT <= int(k) < DEMO + 1_000_000 for k in seed.findall(line)):
                        raise ValueError(f"Найден повтор назначения seed в {file}")
    for dataset in ("horizon-1024", "horizon-jitter"):
        for part in ("train", "edges", "val"):
            file = OUT / dataset / (part + ".jsonl")
            if file.exists():
                with file.open("rb") as stream:
                    for line in stream:
                        assert not any(
                            PILOT <= int(k) < DEMO + 1_000_000 for k in seed.findall(line)
                        )


def register():
    if not PLAN.exists():
        assert all(not (OUT / (PREFIX + g)).exists() for g in GROUPS)
        check_seeds()
    seal(PLAN, protocol())
    print("UNIFIED_PLAN", PLAN, digest(PLAN), flush=True)


def options(name, vision=None):
    if name == "pilot":
        return design(name, "nine", vision or "six")
    if name not in TEST or vision is not None:
        raise ValueError("Версия зрения фиксируется до тестирования")
    return design(name, *chosen())


def evidence(name):
    folder = OUT / checked_name(name)
    run = read(folder / "run.json")
    expected = options(name, run["args"]["localization"] if name == "pilot" else None)
    assert run["args"] == vars(expected) and run["schema"] == "unified-1"
    assert run["plan"] == digest(PLAN)
    assert run["lock"] == (None if name == "pilot" else digest(CHOICE))
    assert run["files"] == files(expected.localization)
    assert run["hash"] == fingerprint(run["cases"]) == read(PLAN)["groups"][name]["hash"]
    assert cases(expected) == (run["cases"], run["effects"], run["loss_phases"])
    checked = read(folder / "checked.json")
    result = read(folder / "result.json")
    assert all(checked[k] == v for k, v in result.items())
    assert checked["spec"] == digest(folder / "run.json") and checked["rows"] == digest(
        folder / "episodes.jsonl"
    )
    assert checked["execution"] == digest(folder / "execution.json")
    assert checked["per_case"] == digest(folder / "per-case.json") and checked["handoff"] == digest(
        folder / "handoff.csv"
    )
    exact = read(folder / "exact-replay.json")
    assert exact["exact"] and exact["original"] == digest(folder / "checked.json")
    assert exact["series"] == folder.name and exact["total"] == checked["n"] == expected.count
    assert all(checked[key] == exact[key] for key in ("movement_ticks", "drop_ticks"))
    return dict(
        run=folder.name,
        audit=exact["original"],
        exact=digest(folder / "exact-replay.json"),
        localization=expected.localization,
        n=expected.count,
    )


def freeze():
    assert read(PLAN) == protocol()
    if not CHOICE.exists():
        assert not any((OUT / (PREFIX + name)).exists() for name in TEST)
        check_seeds()
    pilot = evidence("pilot")
    variant = early.chosen_variant()
    local = pilot["localization"]
    seal(
        CHOICE,
        dict(
            schema="unified-choice-1",
            plan=digest(PLAN),
            pilot=pilot,
            variant=variant,
            localization=local,
            files=files(local),
            early=digest(early.CHOICE),
        ),
    )
    print("UNIFIED_CHOICE", variant, local, digest(CHOICE), flush=True)


def chosen():
    choice = read(CHOICE)
    assert choice["schema"] == "unified-choice-1" and choice["plan"] == digest(PLAN)
    assert choice["early"] == digest(early.CHOICE)
    assert choice["variant"] == read(early.CHOICE)["selected"]["variant"]
    assert choice["localization"] == choice["pilot"]["localization"]
    pilot = OUT / checked_name("pilot")
    assert choice["pilot"]["run"] == pilot.name
    assert choice["pilot"]["audit"] == digest(pilot / "checked.json")
    assert choice["pilot"]["exact"] == digest(pilot / "exact-replay.json")
    return choice["variant"], choice["localization"]


def verify(a):
    spec = read(PLAN)
    assert spec["schema"] == "unified-1" and spec["architecture"] == ARCH
    assert spec["parameters"] == verify_model() and spec["state_projection"] == locked.projection()
    paths = files(a.localization)
    assert all(paths[k] == v for k, v in spec["files"].items())
    if a.group != "pilot":
        assert paths == read(CHOICE)["files"]
    rows, effects, phases = cases(a)
    if a.group == "demo":
        kind, first, count, effect, phase = a.parts[0]
        split = "demo_drop" if kind == "drop" else "demo_anywhere"
        assert vars(a) == vars(demo(a.run, split, first - DEMO, count, effect, a.scene, phase))
    else:
        assert vars(a) == vars(options(a.group, a.localization if a.group == "pilot" else None))
        cohort = spec["groups"][a.group]
        assert fingerprint(rows) == cohort["hash"] and a.parts == cohort["parts"]
        assert fingerprint(effects) == cohort["effects"] and fingerprint(phases) == cohort["phases"]
    return rows, effects, phases, paths
