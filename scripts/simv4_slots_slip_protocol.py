"""Регистрация выборок и проверка происхождения модели для эксперимента с перезахватом."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import re
import sys
from types import SimpleNamespace

from simv4_budget import ROOT, OUT

sys.path.insert(0, str(ROOT))
if "--kit" not in sys.argv:
    sys.path.append(str(ROOT / ".cache/simv4-extra"))

import simv4_horizon_run as base
from simv4_slots_run import dependency_set
from simv4_slots_slip_core import FIRST, LAST, RAMP, OPEN, STRIDE, need
from src.simv4_cases import cases, EXP, fingerprint, HZ
from src.simv4_manifest import digest

PROTOCOL = EXP.parent / "rabbit-sim-v4-slots-slip" / "protocol.json"
SLOTS = EXP / "slots-protocol.json"
CHOICE = EXP / "slots-choice.json"
LOCK = OUT / "tempo-slots-slip-lock" / "selection.json"
BEGIN = 666000
NAMES = dict(
    dev="tempo-slots-slip-dev", test="tempo-slots-slip-test", six="tempo-slots-slip-test-six"
)
SPLITS = dict(dev=("dev_anywhere", 4), test=("test_anywhere", 128))
PILOT = dict(checkpoint="slots-1", vision="six", windows=1, growth=0.0)
read = base.read


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def seal(path, record):
    if path.exists():
        need(read(path) == record, "Изменился зарегистрированный файл " + str(path))
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x", encoding="utf8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def stage_of(name):
    need(name in NAMES.values(), "Укажите отдельную серию tempo-slots-slip")
    return next(key for key, value in NAMES.items() if value == name)


def params(stage, policy):
    split, count = SPLITS["test" if stage == "six" else stage]
    need(
        re.fullmatch(r"slots-[a-z0-9-]+", policy["checkpoint"])
        and policy["vision"] in ("multi", "six")
        and policy["windows"] in range(1, 6)
        and -8 <= policy["growth"] <= 8,
        "Несовместимая политика",
    )
    return dict(
        run=NAMES[stage],
        split=split,
        count=count,
        begin=BEGIN,
        scene=None,
        attempts=2,
        checkpoint=policy["checkpoint"],
        windows=policy["windows"],
        growth=policy["growth"],
        vision="six" if stage == "six" else policy["vision"],
    )


def kit_args(config):
    return SimpleNamespace(
        kit=True, **{k: v for k, v in config.items() if k not in {"windows", "growth"}}
    )


def scripts():
    folder = ROOT / "scripts"
    paths = [
        folder / name
        for name in (
            "simv4_carry.py",
            "simv4_contact_loss.py",
            "simv4_horizon_audit.py",
            "simv4_audit.py",
            "simv4_slots_report.py",
            "simv4_horizon_video.py",
        )
    ]
    paths.extend(folder.glob("simv4_slots_slip*.py"))
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(paths)}


def signature(config):
    deps = base.dependencies(kit_args(config))
    return dict(
        policy=digest(OUT / config["checkpoint"] / "best.safetensors"),
        simulation=fingerprint(deps),
        slots=fingerprint(dependency_set()),
        scripts=scripts(),
    )


def unique(seeds, permit_dev=False):
    """Пораздельный проход по паспортам и демонстрациям без загрузки огромных JSON в память."""
    index = {
        f"{split}-{i:06d}".encode() for split, n in SPLITS.values() for i in range(BEGIN, BEGIN + n)
    }
    tags = tuple(sorted({str(n).encode() for n in seeds} | index))
    seen = 0

    def checked(path):
        nonlocal seen
        if permit_dev and path.parent == OUT / NAMES["dev"]:
            return
        with path.open("rb") as f:
            carry = b""
            first = True
            while chunk := f.read(1 << 16):
                blob = carry + chunk
                if b"666" in blob:
                    # Ищем номера сцен и целочисленные seed, не цифры в дробной части метрики.
                    for match in re.finditer(
                        rb'"seed"\s*:\s*(\d{8})\b|(?:dev|test)_anywhere-\d{6}\b', blob
                    ):
                        token = match.group(1) or match.group(0)
                        need(token not in tags, f"Совпадение {token!r} в {path}")
                if first and path.name == "run.json":
                    args = {
                        k: v
                        for k, v in re.findall(
                            rb'"(split|begin|count)"\s*:\s*"?([\w]+)', blob[:1024]
                        )
                    }
                    for split, n in SPLITS.values():
                        if (
                            args.get(b"split") == split.encode()
                            and b"begin" in args
                            and b"count" in args
                        ):
                            start, size = int(args[b"begin"]), int(args[b"count"])
                            need(not (start < BEGIN + n and start + size > BEGIN), path)
                carry, first = blob[-128:], False
        seen += 1

    for parent in OUT.parent.glob("rabbit-sim-v4*"):
        if parent.is_dir():
            for f in parent.rglob("run.json"):
                checked(f)
    for prefix in ("train", "val"):
        for f in OUT.glob("*/" + prefix + "-scenes.json"):
            checked(f)
    training = OUT / "horizon-1024"
    proof = read(training / "result.json")
    for part, info in proof["parts"].items():
        path = training / (part + ".jsonl")
        need(digest(path) == info["sha"], path)
        checked(path)
    return dict(files=seen, labels=len(index), seeds=len(seeds), conflicts=0)


def sets():
    data = {}
    used = set()
    for tag, (split, n) in SPLITS.items():
        seq = cases(split, n, BEGIN)
        selected = {r["seed"] for r in seq}
        need(len(selected) == n and used.isdisjoint(selected), "Пересечение наборов")
        used.update(selected)
        data[tag] = dict(
            split=split,
            begin=BEGIN,
            count=n,
            first_seed=min(selected),
            last_seed=max(selected),
            scene_sha256=fingerprint(seq),
        )
    return data, used


def design():
    need(
        HZ == 30
        and base.STRIDE == STRIDE
        and base.STEPS == 450
        and base.ENDS.tolist() == [90, 130, 160, 200, 300, 340, 370, 410],
        "Изменился ритм контроллера",
    )
    return dict(
        schema="simv4-slots-slip-1",
        runs=NAMES,
        sets=sets()[0],
        upstream=digest(SLOTS),
        demonstrations=digest(OUT / "horizon-1024/result.json"),
        controller=fingerprint(dependency_set()),
        attempts=2,
        dev=PILOT,
        main="Победитель slots-choice.json. Сохраняются веса, vision, windows и growth. На тесте две попытки.",
        paired="При победе multi до теста можно зарегистрировать вторую серию six с теми же весами и начальными сценами.",
        observation="Обзор из девяти кадров, затем один RGB с запястья и измеренные q каждые 10 команд. "
        "Выход SmolVLA 50 × 6. Выбор повтора остаётся за прежним контроллером на 200 и 300.",
        pulse=dict(
            first_one_based=FIRST,
            last_inclusive=LAST,
            ramp_steps=RAMP,
            open_target_rad=OPEN,
            axis_zero_based=5,
            hz=HZ,
            affected_attempt=1,
            rule="Счёт с 1 после первого обзора. Плавный переход к max(q, 1.15) по кубической функции "
            "u²(3−2u) с u=min(1,(t−220)/12,(256−t)/12). Обзор, отход и вторая попытка исключены.",
        ),
        loss="До воздействия не менее шести тактов двустороннего контакта выше 0,020 м. "
        "Каждая сила выше 0,005 Н, раскрытие меньше 0,65 рад. После подъёма до импульса нет трёх "
        "свободных тактов подряд. Последний двусторонний контакт в пределах пяти тактов до воздействия. "
        "Первая тройка тактов с обеими силами ниже 0,005 Н начинается в импульсе, до неё сохраняется "
        "хотя бы один контакт. В начале потери низ тела выше 20 мм, затем за 15 тактов достигает "
        "12 мм или ниже с уменьшением как минимум на 8 мм.",
        success="Падение до второго обзора, успешная повторная локализация и отдельный новый подъём. "
        "Для зачёта повторного переноса обязателен критерий carried из simv4_carry и штатный completed. "
        "Предыдущие метрики success, full, completed и full_cycle сохраняются отдельно.",
        denominator="Все 128 исходных размещений. Отдельный условный показатель по подтверждённым падениям.",
        verification="Стандартный slots-аудит, независимая проверка всех команд и повтор по применённой "
        "последовательности с побитовой сверкой 21 канала. Статистика Уилсона с уровнем 95 %.",
    )


def plan():
    expected = design()
    if not PROTOCOL.exists():
        need(
            not LOCK.exists() and all(not (OUT / name).exists() for name in NAMES.values()),
            "Регистрация должна предшествовать наблюдениям",
        )
        seal(PROTOCOL, dict(**expected, registered_utc=now(), coverage=unique(sets()[1])))
    actual = read(PROTOCOL)
    need(
        all(actual[k] == v for k, v in expected.items()) and actual["coverage"]["conflicts"] == 0,
        "План или набор изменён",
    )
    return actual


def picked():
    data = read(CHOICE)
    chosen = data["chosen"]
    need(
        data["lock"] == digest(SLOTS)
        and chosen == max(data["candidates"], key=lambda r: r["rank"]),
        "Нарушен порядок исходного выбора",
    )
    name = chosen["name"]
    need(re.fullmatch("tempo-slots-[a-z0-9-]+", name), "Неверное имя источника")
    d = OUT / name
    spec = read(d / "run.json")
    checked = read(d / "slots-checked.json")
    mix = read(d / "mixture.json")
    opts = chosen["options"]
    policy = {k: opts[k] for k in PILOT}
    params("test", policy)
    need(
        chosen["audit"] == digest(d / "slots-checked.json")
        and chosen["scores"] == checked
        and checked["spec"] == digest(d / "run.json")
        and checked["rows"] == digest(d / "episodes.jsonl")
        and checked["mixture"] == digest(d / "mixture.json")
        and checked["extra"] == digest(d / "slots.json")
        and spec["hash"] == read(SLOTS)["cases"]["selection"]["hash"],
        "Не подтверждён выбор slots",
    )
    need(
        all(mix["args"][k] == v for k, v in policy.items())
        and opts["model"] == digest(OUT / policy["checkpoint"] / "best.safetensors")
        and opts["files"] == fingerprint(spec["files"]),
        "Изменена модель или параметры",
    )
    return dict(name=name, policy=policy, choice_sha=digest(CHOICE), weights=opts["model"])


def binding(pair_six):
    chosen = picked()
    need(
        not pair_six or chosen["policy"]["vision"] == "multi",
        "Дополнительная ветка нужна только для multi",
    )
    stages = ("test", "six") if pair_six else ("test",)
    variants = {key: params(key, chosen["policy"]) for key in stages}
    evidence = OUT / NAMES["dev"]
    pilot = read(evidence / "slip-audit.json")
    need(
        pilot["n"] == SPLITS["dev"][1]
        and pilot["slip_sha"] == digest(evidence / "slip.json")
        and pilot["slots_checked_sha"] == digest(evidence / "slots-checked.json")
        and pilot["rows_sha"] == digest(evidence / "slip-episodes.jsonl"),
        "Пилот не проверен",
    )
    meta = read(evidence / "slip.json")
    need(
        meta["protocol_sha"] == digest(PROTOCOL)
        and meta["settings"] == params("dev", PILOT)
        and meta["signature"] == signature(meta["settings"]),
        "Изменились условия после пилота",
    )
    return dict(
        schema="slots-slip-choice-v1",
        chosen=chosen,
        protocol_sha=digest(PROTOCOL),
        pilot_sha=digest(evidence / "slip-audit.json"),
        variants=variants,
        signatures={k: signature(cfg) for k, cfg in variants.items()},
    )


def freeze(pair_six=False):
    plan()
    bound = binding(pair_six)
    if not LOCK.exists():
        need(not any((OUT / NAMES[k]).exists() for k in ("test", "six")), "Тест уже начат")
        coverage = unique(sets()[1], permit_dev=True)
        seal(LOCK, dict(**bound, coverage=coverage, registered_utc=now()))
    saved = read(LOCK)
    need(all(saved[k] == v for k, v in bound.items()), "Изменился выбор")
    return saved


def settings(stage):
    need(stage in NAMES and PROTOCOL.is_file(), "Нужен зарегистрированный план")
    plan()
    if stage == "dev":
        return params("dev", PILOT)
    need(LOCK.exists(), "До теста выполните --freeze")
    saved = freeze("six" in read(LOCK)["variants"])
    need(stage in saved["variants"], "Дополнительная ветка не была зарегистрирована")
    return saved["variants"][stage]


def evidence(stage, cfg):
    folder = OUT / cfg["run"]
    spec = read(folder / "run.json")
    run = read(folder / "result.json")
    roll = read(folder / "mixture.json")
    slots = read(folder / "slots.json")
    planned = read(PROTOCOL)["sets"]["test" if stage == "six" else stage]
    need(
        spec["args"] == vars(kit_args(cfg))
        and roll["args"] == cfg
        and spec["hash"] == planned["scene_sha256"]
        and spec["hash"] == fingerprint(spec["cases"]),
        "Другой набор или конфигурация",
    )
    need(
        run["spec"] == digest(folder / "run.json")
        and run["rows"] == digest(folder / "episodes.jsonl")
        and run["n"] == cfg["count"] == len(spec["cases"])
        and roll["result"] == digest(folder / "result.json")
        and slots["mixture"] == digest(folder / "mixture.json"),
        "Нарушены исходные результаты",
    )
    files = sorted((folder / "actuator").glob("*.npz"))
    need([p.name for p in files] == [f"{i:04d}.npz" for i in range(cfg["count"])], "Неполный архив")
    sig = signature(cfg)
    need(
        sig["simulation"] == fingerprint(spec["files"])
        and sig["slots"] == fingerprint(slots["files"]),
        "Изменился код",
    )
    return dict(
        schema="slots-slip-rollout-v1",
        stage=stage,
        settings=cfg,
        signature=sig,
        protocol_sha=digest(PROTOCOL),
        lock_sha=digest(LOCK) if stage != "dev" else None,
        slots_sha=digest(folder / "slots.json"),
        actuators=[digest(p) for p in files],
    )


def verify_run(name, with_audit=False):
    stage = stage_of(name)
    cfg = settings(stage)
    d = OUT / name
    need(read(d / "slip.json") == evidence(stage, cfg), "Изменился журнал или протокол")
    if with_audit:
        audit = read(d / "slip-audit.json")
        need(
            audit["run"] == name
            and audit["n"] == cfg["count"]
            and audit["slip_sha"] == digest(d / "slip.json")
            and audit["slots_checked_sha"] == digest(d / "slots-checked.json")
            and audit["rows_sha"] == digest(d / "slip-episodes.jsonl"),
            "Не подтверждён аудит",
        )
    return cfg
