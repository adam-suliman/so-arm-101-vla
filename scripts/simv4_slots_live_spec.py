"""План сравнения и фиксация выбора slots-live. Только метаданные и проверенные dev-серии."""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

from simv4_budget import ROOT, OUT
from src.benchmark_sources import matches_files, matches_source

import simv4_slots_live_core as core
import simv4_slots_space as space
from simv4_horizon_run import read, digest, fingerprint
from simv4_protocol import seal

HERE = Path(__file__).resolve()
FOLDER = ROOT / "experiments/rabbit-sim-v4-slots-live"
PLAN = FOLDER / "protocol.json"
CHOICE = FOLDER / "choice.json"
PREFIX = "tempo-slots-live-"
DEV = ("pilot", "dev-direct", "dev-bridge", "dev-nine")
TEST = ("field", "drop", "shifted")
GROUPS = DEV + TEST
WEIGHTS = "449dbd945c80fe8c0c624be098403e07eade0f86304e867037bda48db26efdef"
ARCH = dict(checkpoint="slots-1", vision="six", attempts=2, windows=1, growth=0, level="strong")
BASELINES = dict(
    field=["tempo-slots-space-field", "ad-final-field"],
    drop=["tempo-slots-space-drop", "ad-final-drop"],
    shifted=["ad-final-shifted"],
)
# Контрольные группы — точные префиксы сравниваемых серий. Сцены разработки и пилота исключены.
LAYOUT = {
    "pilot": [
        ("dev_anywhere", 683000, 2, "clean"),
        ("dev_drop", 683000, 1, "clean"),
        ("dev_drop", 683001, 1, "combined"),
    ],
    "dev": [
        ("dev_anywhere", 683100, 8, "clean"),
        ("dev_drop", 683100, 8, "clean"),
        ("dev_drop", 683108, 8, "combined"),
    ],
    "field": [("test_anywhere", 178000, 256, "clean")],
    "drop": [("test_drop", 178000, 128, "clean")],
    "shifted": [("test_drop", 178000, 128, "combined")],
}


def checked_name(name):
    if name in GROUPS:
        return PREFIX + name
    if name.startswith(PREFIX) and name[len(PREFIX) :] in GROUPS:
        return name
    if re.fullmatch(PREFIX + r"demo-[0-9a-z-]{1,80}", name):
        return name
    raise ValueError("Нужно имя зарегистрированной серии или tempo-slots-live-demo-...")


def verify_model():
    chosen = space.model_options()
    assert chosen == {k: ARCH[k] for k in ("checkpoint", "windows", "growth")}
    info = read(space.B)["chosen"]["options"]
    assert all(
        info[k] == ARCH[k] for k in ("checkpoint", "windows", "growth", "vision", "attempts")
    )
    assert info["model"] == WEIGHTS
    train = read(OUT / ARCH["checkpoint"] / "info.json")
    assert train["schema"] == "simv4-slots-1"
    return {k: train["args"][k] for k in ("clock", "hint", "denoise")}


def files():
    """Явный список зависимостей, включая измерение ускорения и независимую физическую сверку."""
    src = ["selfcal", "balance", "online", "appearance", "slot_clock"]
    helpers = [
        "adaptive",
        "slots_space",
        "slots_space_audit",
        "slots_slip_physical",
        "slots_slip_core",
        "tumble",
        "bench",
        "protocol",
        "audit",
        "carry",
        "horizon_audit",
        "rephysics",
    ]
    own = [
        "simv4_slots_live" + suffix + ".py"
        for suffix in ("", "_core", "_spec", "_audit", "_report", "_tests")
    ]
    hand = ROOT / "outputs/rabbit-sim-v4-selfcal/hand.npz"
    extra = [
        *(HERE.with_name(name) for name in own),
        *(HERE.with_name("simv4_" + s + ".py") for s in helpers),
        *(ROOT / "src" / ("simv4_" + s + ".py") for s in src),
        hand,
        hand.with_suffix(".json"),
        space.B,
        space.EXP / "slots-protocol.json",
    ]
    # Ни одно разбиение здесь не использует ветку sides. Manifest совпадает для всех строк.
    standard = core.h.dependencies(SimpleNamespace(**ARCH, split="test_anywhere"))
    paths = {
        **standard,
        **space.dependency_set(),
        **{p.relative_to(ROOT).as_posix(): digest(p) for p in extra},
    }
    trained = read(OUT / ARCH["checkpoint"] / "info.json")["sources"]
    for key in paths.keys() & trained.keys():
        assert matches_source(key, paths[key], trained[key]), key
    assert paths["outputs/rabbit-sim-v4/slots-1/best.safetensors"] == WEIGHTS
    return paths


def design(group, variant=None):
    if group not in GROUPS:
        raise ValueError(group)
    if group in DEV:
        variant = "bridge" if group == "pilot" else group.removeprefix("dev-")
    assert variant in core.VARIANTS
    parts = LAYOUT["dev" if group.startswith("dev-") else group]
    return SimpleNamespace(
        **ARCH,
        run=PREFIX + group,
        group=group,
        kit=True,
        variant=variant,
        parts=[list(p) for p in parts],
        count=sum(p[2] for p in parts),
        scene=None,
    )


def demo(name, split, begin, count, effect="clean", scene=None):
    if checked_name(name) != name or not name.startswith(PREFIX + "demo-"):
        raise ValueError("Для демонстрации задайте --name tempo-slots-live-demo-...")
    if not (
        split in ("demo_anywhere", "demo_drop")
        and effect in ("clean", "camera", "combined")
        and isinstance(count, int)
        and isinstance(begin, int)
        and 1 <= count <= 4096
        and 0 <= begin <= 1000000 - count
    ):
        raise ValueError("Проверьте --demo, --begin, --count и --effect")
    if scene is not None and (split != "demo_anywhere" or count != 1):
        raise ValueError("Для --scene требуется --demo demo_anywhere и --count 1")
    return SimpleNamespace(
        **ARCH,
        run=name,
        group="demo",
        variant=chosen_variant(),
        kit=True,
        count=count,
        parts=[["demo" if scene is not None else split, begin, count, effect]],
        scene=scene,
    )


def cases(a):
    rows, effects = [], []
    for split, start, n, effect in a.parts:
        sub = space.kinds.scenes(SimpleNamespace(split=split, begin=start, count=n, scene=a.scene))
        assert len(sub) == n
        rows.extend(sub)
        effects.extend([effect] * n)
    assert len(rows) == len({r["id"] for r in rows}) == len({r["seed"] for r in rows}) == a.count
    return rows, effects


def protocol():
    from src.simv4_appearance import RANGES
    import json

    seen = set()
    group = {}
    for name in GROUPS:
        a = design(name, "direct")
        rows, effects = cases(a)
        if name in ("dev-bridge", "dev-nine"):
            assert group["dev-direct"]["hash"] == fingerprint(rows)
        elif name == "shifted":
            assert group["drop"]["hash"] == fingerprint(rows)
        else:
            ids = {item["seed"] for item in rows}
            assert not (ids & seen)
            seen.update(ids)
        group[name] = dict(
            run=a.run,
            parts=a.parts,
            count=a.count,
            hash=fingerprint(rows),
            effects_hash=fingerprint(effects),
            baseline=BASELINES.get(name, []),
            variant=a.variant if name in DEV else "dev_choice",
        )
    for dataset in ("horizon-1024", "horizon-jitter"):
        for part in ("train", "edges", "val"):
            f = OUT / dataset / (part + ".jsonl")
            if f.exists():
                with f.open(encoding="utf8") as stream:
                    for line in stream:
                        assert json.loads(line)["case"]["seed"] not in seen
    assert sum(group[g]["count"] for g in TEST) == 512 and len(seen) == 4 + 24 + 384
    return dict(
        schema="slots-live-1",
        model=ARCH,
        sha256=WEIGHTS,
        model_args=verify_model(),
        groups=group,
        files=files(),
        strong={k: list(v) for k, v in RANGES["strong"].items()},
        search="Проверка после 3, 6 и 9 ракурсов. Достаточно двух согласованных оценок, "
        "5600 мм² белого, YOLO 0.25 и уверенности в стороне опоры 0.85. "
        "На девятом ракурсе завершаем поиск. При повторе обязательны все девять.",
        arms="Прямая передача из текущей позиции или кубический переход к девятой без промежуточных "
        "остановок, минимум 0.35 с и выдержка 0.20 с. Девять видов в контрольной группе "
        "анализируются одним запросом, с тем же балансом цвета и самокалибровкой.",
        policy="Баланс и калибровка по пальцам только при поиске. Текущий исходный RGB, измеренные "
        "q6, полярная память и часы на каждом прогнозе 50×6. Исполняем по 10 команд из 50, "
        "45 прогнозов на полную попытку. Единственный повтор по зазору на 200 или 300 тактах.",
        selection="Между direct и bridge на dev24 выбираем большее число завершённых циклов. "
        "Далее больше полных циклов, меньше суммарное время первого обзора с переходом, "
        "меньше максимальная абсолютная дельта первой команды. При равенстве берём bridge.",
        endpoint="Шесть подряд тактов двустороннего захвата выше 20 мм, отпускание, стабильное "
        "пересечение в течение последней секунды и возврат с ошибкой до 3° на осях 1..5. "
        "Отдельно сообщаем полное попадание и удержание до раскрытия. Учитываем все старты.",
        paired="512 эпизодов на 384 разных стартах. В 128 испытаниях со сдвигом повторены те же "
        "сбросы, что в обычных условиях. Учитываем парность, сравниваем и назначения, "
        "и измеренные начальные состояния. Отбора по видимости или позе нет.",
    )


def register():
    if not PLAN.exists():
        assert all(not (OUT / (PREFIX + g)).exists() for g in GROUPS)
    seal(PLAN, protocol())


def evidence(group):
    folder = OUT / checked_name(group)
    spec = read(folder / "run.json")
    config = SimpleNamespace(**spec["args"])
    review = read(folder / "checked.json")
    physical = read(folder / "exact-replay.json")
    execution = read(folder / "execution.json")
    assert spec["plan"] == digest(PLAN) and matches_files(spec["files"], read(PLAN)["files"])
    assert vars(config) == vars(design(group, chosen_variant() if group in TEST else None))
    assert spec["lock"] == (digest(CHOICE) if group in TEST else None)
    assert spec["hash"] == fingerprint(spec["cases"]) == read(PLAN)["groups"][group]["hash"]
    assert spec["effects"] == cases(config)[1]
    assert review["spec"] == digest(folder / "run.json") and review["rows"] == digest(
        folder / "episodes.jsonl"
    )
    assert review["execution"] == digest(folder / "execution.json")
    assert review["per_case"] == digest(folder / "per-case.json")
    assert review["handoff"] == digest(folder / "handoff.csv")
    assert (
        execution["result"] == digest(folder / "result.json")
        and execution["files"] == spec["files"]
    )
    assert physical["original"] == digest(folder / "checked.json") and physical["exact"]
    assert physical["series"] == folder.name and physical["total"] == review["n"] == config.count
    assert all(physical[k] == review[k] for k in ("movement_ticks", "drop_ticks"))
    return dict(
        audit=physical["original"],
        exact=digest(folder / "exact-replay.json"),
        **{
            k: review[k]
            for k in ("completed", "full_cycle", "first_handoff_ticks", "max_first_jump_deg", "n")
        },
    )


def rank(entry):
    return (
        entry["completed"],
        entry["full_cycle"],
        -entry["first_handoff_ticks"],
        -entry["max_first_jump_deg"],
        entry["variant"] == "bridge",
    )


def freeze():
    assert read(PLAN) == protocol()
    if not CHOICE.exists():
        assert all(not (OUT / (PREFIX + k)).exists() for k in TEST)
    rows = {g: evidence(g) for g in DEV}
    options = [dict(rows["dev-" + v], variant=v) for v in ("direct", "bridge")]
    chosen = max(options, key=rank)
    seal(
        CHOICE,
        dict(
            schema="slots-live-choice-1",
            plan=digest(PLAN),
            dev=rows,
            selected=chosen,
            beats_or_ties_nine=chosen["completed"] >= rows["dev-nine"]["completed"],
        ),
    )
    print("CHOSEN", chosen, flush=True)


def chosen_variant():
    lock = read(CHOICE)
    assert lock["plan"] == digest(PLAN) and lock["schema"] == "slots-live-choice-1"
    assert lock["dev"] == {g: evidence(g) for g in DEV}
    winner = max([dict(lock["dev"]["dev-" + v], variant=v) for v in ("direct", "bridge")], key=rank)
    assert winner == lock["selected"]
    return winner["variant"]


def options(group):
    return design(group, chosen_variant() if group in TEST else None)


def verify(a):
    registered = read(PLAN)
    assert registered["schema"] == "slots-live-1" and registered["model_args"] == verify_model()
    current = files()
    assert matches_files(current, registered["files"])
    rows, effects = cases(a)
    if a.group != "demo":
        assert vars(a) == vars(options(a.group))
        record = registered["groups"][a.group]
        assert (
            fingerprint(rows) == record["hash"] and fingerprint(effects) == record["effects_hash"]
        )
    else:
        split, begin, n, effect = a.parts[0]
        split = "demo_anywhere" if a.scene is not None else split
        assert vars(a) == vars(demo(a.run, split, begin, n, effect, a.scene))
    return rows, effects, current
