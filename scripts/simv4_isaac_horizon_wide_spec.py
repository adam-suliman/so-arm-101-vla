"""План, независимые старты и выбор единственного контроллера для RTX. Без аппаратных интерфейсов."""

from __future__ import annotations

from collections import Counter
import json
import re
import statistics

import simv4_isaac_horizon as core
from simv4_isaac_compact import file_sha, insist, read

ROOT = core.ROOT
OUT = core.c.OUT
EXP = ROOT / "experiments/rabbit-sim-v4"
PLAN = EXP / "slots-extended-plan.json"
CHOICE = EXP / "slots-extended-choice.json"
EXTENDED = ROOT / "scripts/simv4_slots_extended.py"
SCHEMA = "slots-rtx-wide-1"
BASE = "slots-1"
BEGIN = 792000
N = 128
SPLITS = ("wide_dev", "wide_hold")
KINDS = ("anywhere", "flush")
GROUPS = {"anywhere": 96, "flush": 32}
# Пары означают число сцен на одну загрузку рендера при поиске и во время движения.
PROFILES = {"compact": (7, 64), "fast": (16, 128)}
RENDER_MIN = {"compact": 7720, "fast": 8050}


def description(split, profile):
    insist(split in SPLITS and profile in PROFILES, "Группа или профиль не объявлены")
    part = "test" if split == "wide_hold" else "dev"
    scan, move = PROFILES[profile]
    return dict(
        schema=SCHEMA,
        split=split,
        profile=profile,
        n=N,
        groups={part + "_" + k: dict(begin=BEGIN, count=n) for k, n in GROUPS.items()},
        order=["anywhere", "anywhere", "anywhere", "flush"],
        model=("winner on 96 dev, base wins exact tie" if part == "test" else BASE),
        vision="six",
        windows=1,
        growth=0.0,
        attempts=1,
        cpu_shards=4,
        physical_hz=120,
        control_hz=30,
        forecast=50,
        stride=10,
        rounds=45,
        scan_stations=9,
        scan_batch=scan,
        motion_batch=move,
        max_renders=N * 53,
        jobs_without_fallback=(N + scan - 1) // scan + 44 * ((N + move - 1) // move),
        max_rtx_jobs=(N + 6) // 7 + 44 * ((N + 63) // 64),
        initial_free_disk_mib=12288,
        min_render_commit_mib=RENDER_MIN["compact"],
        big_batch_min_mib=RENDER_MIN["fast"],
        primary="completed",
        secondary="full_cycle",
    )


def validate(opts):
    insist(
        opts["split"] in SPLITS
        and opts["profile"] in PROFILES
        and opts["count"] == N
        and opts["begin"] == BEGIN
        and opts["attempts"] == opts["windows"] == 1
        and opts["growth"] == 0
        and opts["vision"] == "six"
        and re.fullmatch(r"slots-[1-9][0-9]*", opts["checkpoint"]),
        "Параметры не соответствуют протоколу RTX",
    )
    if opts["split"] == "wide_dev":
        insist(opts["checkpoint"] == BASE, "В проверке механизма используется исходная модель")
    return "slots"


def winner(lock):
    """Только ранг на отложенной от обучения разработке. При равенстве остаётся slots-1."""
    roster = lock["all"]
    candidate = lock["challenger"]
    insist(
        lock["base"] == BASE
        and candidate != BASE
        and candidate in roster
        and lock["models"] == {k: roster[k] for k in (BASE, candidate)},
        "Не зафиксирована пара моделей",
    )
    rank = roster[candidate]["rank"]
    insist(rank == max(v["rank"] for k, v in roster.items() if k != BASE), "Неверный претендент")
    return candidate if rank > roster[BASE]["rank"] else BASE


def checked_rank(rows):
    insist(len(rows) == 96, "Нужны все 96 попыток разработки")
    done = [row for row in rows if row["completed"]]
    distances = [row["distance_mm"] for row in done]
    return [
        len(done),
        sum(row["strict"] for row in rows),
        sum(row["scans"] == 1 for row in done),
        -float(statistics.median(distances)) if done else -1.0e6,
    ]


def selection(split):
    if split == "wide_dev":
        return dict(model=BASE, pilot=True)
    insist(
        split == "wide_hold" and CHOICE.is_file(), "Сначала требуется slots-extended-choice.json"
    )
    lock = read(CHOICE)
    insist(lock["plan"] == file_sha(PLAN), "Подмена плана разработки")
    selected = winner(lock)
    common = None
    for name, expected in lock["all"].items():
        insist(re.fullmatch(r"slots-[1-9][0-9]*", name), "Имя контрольной точки")
        d = OUT / ("tempo-" + name + "-extended-dev")
        audit = read(d / "checked.json")
        spec = read(d / "run.json")
        cfg = spec["args"]
        insist(
            cfg["checkpoint"] == name
            and cfg["phase"] == "dev"
            and cfg["attempts"] == 2
            and cfg["vision"] == "six"
            and cfg["windows"] == 1
            and cfg["growth"] == 0
            and cfg["count"] == 96,
            "Неверный режим разработки " + name,
        )
        insist(
            audit["script"] == file_sha(EXTENDED)
            and spec["plan"] == lock["plan"]
            and audit["spec"] == file_sha(d / "run.json")
            and audit["rows"] == file_sha(d / "episodes.jsonl")
            and expected["model_sha"] == file_sha(OUT / name / "best.safetensors")
            and expected["sources"] == core.canonical(spec["files"])
            and expected["audit"] == file_sha(d / "checked.json"),
            "Не подтверждены веса или протокол " + name,
        )
        cases = spec["cases"]
        insist(
            Counter(x["stratum"] for x in cases)
            == dict.fromkeys(("field", "flush", "near", "edge", "right", "sides"), 16),
            "Состав разработки",
        )
        insist(
            spec["hash"] == core.canonical(cases) and common in (None, spec["hash"]),
            "Сцены разработок различаются",
        )
        common = spec["hash"]
        small = []
        with (d / "episodes.jsonl").open(encoding="utf8") as stream:
            for case, line in zip(cases, stream, strict=True):
                row = json.loads(line)
                insist(row["id"] == case["id"], "Нарушен порядок разработки")
                small.append(
                    {k: row.get(k) for k in ("completed", "strict", "scans", "distance_mm")}
                )
        rank = checked_rank(small)
        insist(
            rank == expected["rank"]
            and rank[:2] == [audit["completed"], audit["full_cycle"]]
            and expected["model"] == name,
            "Не совпал ранг " + name,
        )
    return dict(
        model=selected,
        pilot=False,
        choice=file_sha(CHOICE),
        plan=lock["plan"],
        cases_dev=common,
        candidates={m: r["rank"] for m, r in lock["all"].items()},
        model_sha=lock["all"][selected]["model_sha"],
    )


def scenes(args):
    """Задачи перемежаются в каждом пакете. В политику страта не передаётся."""
    from src.simv4_cases import cases

    validate(vars(args))
    prefix = "test" if args.split == "wide_hold" else "dev"
    groups = {k: cases(prefix + "_" + k, n, BEGIN) for k, n in GROUPS.items()}
    rows = []
    for i in range(GROUPS["flush"]):
        rows.extend(groups["anywhere"][3 * i : 3 * i + 3])
        rows.append(groups["flush"][i])
    check_order(rows, args.split)
    return rows


def check_order(rows, split):
    insist(
        split in SPLITS and len(rows) == N and len({row["seed"] for row in rows}) == N,
        "Нет 128 разных семян",
    )
    prefix = "test" if split == "wide_hold" else "dev"
    bases = (63000000, 62000000) if prefix == "test" else (59000000, 58000000)
    for i, row in enumerate(rows):
        edge = i % 4 == 3
        index = BEGIN + (i // 4 if edge else i // 4 * 3 + i % 4)
        name = f"{prefix}_{KINDS[int(edge)]}-{index:06d}"
        insist(
            row["id"] == name and row["seed"] == bases[int(edge)] + index,
            "Заменён участник " + name,
        )


def assert_fresh(rows):
    """Только идентификаторы seed из существующих манифестов. Файлы исходов не открываются."""
    seeds = {r["seed"] for r in rows}
    pattern = re.compile(rb'"seed"\s*:\s*([0-9]+)(?![0-9])')
    paths = sorted(
        p
        for base, names in (
            (OUT, ("run.json", "train-scenes.json", "val-scenes.json")),
            (core.HOME, ("spec.json",)),
        )
        for k in names
        for p in base.glob("*/" + k)
    )
    for path in paths:
        tail = b""
        with path.open("rb") as stream:
            while chunk := stream.read(1 << 18):
                chunk = tail + chunk
                insist(
                    seeds.isdisjoint(int(v) for v in pattern.findall(chunk)),
                    "Сид уже есть в " + str(path),
                )
                tail = chunk[-64:]
    return len(paths)


def summarize(cases, rows, split, interval):
    """Обе страты целиком, с отказами зрения и остальными незавершёнными исходами."""
    check_order(cases, split)
    bundles = {k: [] for k in (*KINDS, "combined")}
    for i, (case, r) in enumerate(zip(cases, rows, strict=True)):
        insist(
            r["id"] == case["id"]
            and r["complete"]
            and r["scans"] == 1
            and r["n_actions"] == (0 if r["outcome"] == "no_search" else 45),
            "Не завершён эпизод",
        )
        bundles[KINDS[int(i % 4 == 3)]].append(r)
        bundles["combined"].append(r)
    output = {}
    for name, items in bundles.items():
        n = len(items)
        insist(n == GROUPS.get(name, N), "Изменён знаменатель")
        out = dict(
            n=n,
            search=sum(x["outcome"] != "no_search" for x in items),
            outcomes=dict(Counter(x["outcome"] for x in items)),
        )
        for key in (
            "contact",
            "lift",
            "release",
            "settled",
            "success",
            "full",
            "returned",
            "completed",
            "strict",
        ):
            out["full_cycle" if key == "strict" else key] = sum(bool(x.get(key)) for x in items)
        for key in ("completed", "full_cycle"):
            out[key + "_pct"] = round(100 * out[key] / n, 4)
            out[key + "_ci95"] = interval(out[key], n)
        output[name] = out
    return output
