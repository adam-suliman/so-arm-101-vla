"""Проверить зафиксированные метрики. Для основной команды нужна только стандартная библиотека."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from math import degrees, isclose
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments" / "rabbit-sim-v4"
GROUPS = ("field", "flush", "near", "edge", "right", "sides")
COLUMNS = {"initial": "baseline", "tuned": "candidate"}
FLAGS = ("completed", "full", "first", "held_until_open", "contact", "lift", "home")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_results():
    """Восстановить пары из протокола до подсчёта успехов. Три повтора known не входят в тест."""
    table = EXP / "results-slots-extended.csv"
    report = json.loads(table.with_suffix(".json").read_bytes())
    for key, path in (
        ("table", table),
        ("plan", EXP / "slots-extended-plan.json"),
        ("lock", EXP / "slots-extended-choice.json"),
    ):
        require(digest(path) == report[key], f"Изменился {path.name}")
    plan = json.loads((EXP / "slots-extended-plan.json").read_bytes())["scenes"]
    with table.open(encoding="utf-8-sig", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["phase"] == "test"]
    require(len(rows) == len(plan["test"]) == 768, "Неполная выборка")
    require(
        len({r["seed"] for r in rows}) == len({r["id"] for r in rows}) == len(rows), "Дубликаты"
    )
    seeds = {int(r["seed"]) for r in rows}
    for split, cases in plan.items():
        if split != "test":
            require(seeds.isdisjoint(c["seed"] for c in cases), f"Пересечение с {split}")
    for index, (row, case) in enumerate(zip(rows, plan["test"], strict=True)):
        check_case(index, row, case)
    return rows, report["statistics"]["test"]


def check_case(index, row, case):
    uid = row["id"]
    require(int(row["index"]) == index and uid == case["id"], f"Порядок сцен, {uid}")
    require(int(row["seed"]) == case["seed"] and row["stratum"] == case["stratum"], uid)
    for point in ("start", "goal"):
        for axis, value in zip("xy", case[point], strict=True):
            require(float(row[f"{point}_{axis}_mm"]) == round(value * 1000, 3), uid)
    require(isclose(float(row["yaw_deg"]), degrees(case["yaw"]), abs_tol=0.000501), uid)
    for key in ("initial", "rgb"):
        a, b = row[f"initial_{key}"], row[f"tuned_{key}"]
        require(len(a) == 64 and a == b, f"Разные начальные условия ({key}), {uid}")
    for prefix in COLUMNS:
        for field in FLAGS:
            key = f"{prefix}_{field}"
            require(row[key] in ("True", "False"), f"Некорректный флаг {key}, {uid}")
            row[key] = row[key] == "True"
        done = row[f"{prefix}_completed"]
        if done:
            require(all(row[f"{prefix}_{k}"] for k in ("home", "contact", "lift")), uid)
        require(not row[f"{prefix}_full"] or done, f"Полная укладка без завершения, {uid}")
        require(row[f"{prefix}_first"] == (done and row[f"{prefix}_scans"] == "1"), uid)


def compare(rows, reference):
    """Сверить исходы и медианы по обеим моделям и направление изменения в каждой паре."""
    for prefix, model in COLUMNS.items():
        counts = {k: sum(row[f"{prefix}_{k}"] for row in rows) for k in FLAGS}
        offsets = [float(r[f"{prefix}_mm"]) for r in rows if r[f"{prefix}_completed"]]
        counts.update(
            n=len(rows),
            retries=sum(int(r[f"{prefix}_scans"]) > 1 for r in rows),
            median_seconds=median(float(r[f"{prefix}_sec"]) for r in rows),
            median_error_mm=median(offsets) if offsets else None,
            errors=Counter(r[f"{prefix}_result"] for r in rows if not r[f"{prefix}_completed"]),
        )
        for field, value in counts.items():
            require(reference[model][field] == value, f"Расхождение в {model}.{field}")
    for metric in ("completed", "full", "first", "held_until_open"):
        changes = Counter((r[f"initial_{metric}"], r[f"tuned_{metric}"]) for r in rows)
        pair = reference["paired"][metric]
        for key, flags in (
            ("gain", (False, True)),
            ("loss", (True, False)),
            ("both", (True, True)),
        ):
            require(changes[flags] == pair[key], f"Парное сравнение {metric}.{key}")


def detector():
    data = json.loads((EXP.parent / "rabbit-yolo-v1/nms/test.json").read_bytes())
    score = data["iou50"]
    tp = score["tp"]
    f1 = 2 * tp / (2 * tp + score["fp"] + score["fn"])
    require(isclose(f1, score["f1"]), "Расхождение в F1")
    require(tp + score["fn"] == data["positives"], "Пропущены детекции")
    print(
        f"YOLO26s  F1 {f1:.2%}  IoU ≥ 0.50  conf ≥ {score['confidence']:.2f}  {data['images']} кадров"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replay", action="store_true", help="Оценить трек PhysX из примера с NumPy и SciPy"
    )
    args = parser.parse_args()
    rows, report = read_results()
    compare(rows, report["total"])
    print("Полная укладка     slots-1   slots-4")
    for group in GROUPS:
        subset = [r for r in rows if r["stratum"] == group]
        require(len(subset) == 128, f"Размер группы {group}")
        scores = report["groups"][group]
        compare(subset, scores)
        print(
            f"  {group:14}     {scores['baseline']['full']:3}       {scores['candidate']['full']:3}"
        )
    for name, key in (("slots-1", "baseline"), ("slots-4", "candidate")):
        result = report["total"][key]
        print(
            f"{name}  цикл {result['completed']}/{len(rows)}  целиком {result['full']}/{len(rows)}"
            f"  медиана {result['median_seconds']:.1f} с"
        )
    pair = report["total"]["paired"]["full"]
    print(
        f"Полная укладка в паре  +{pair['gain']} / −{pair['loss']}  "
        f"({100 * (pair['gain'] - pair['loss']) / len(rows):+.2f} п. п.)"
    )
    detector()
    if args.replay:
        replay(rows[0])


def replay(row):
    """Оценить сохранённую физику первого случая. Сеть и физический движок не запускаются."""
    import numpy as np

    sys.path.insert(0, str(ROOT))
    from src.simv4_score import score
    from src.simv4_wrist import stations

    case = json.loads((EXP / "slots-extended-plan.json").read_bytes())["scenes"]["test"][0]
    path = ROOT / "tests/fixtures" / f"{row['id']}.npz"
    with np.load(path, allow_pickle=False) as data:
        track = data["track"]
    result = score(track, case["goal"])
    error = np.abs(np.rad2deg(track[-1, :5] - stations()[0, :5])).max()
    require(bool(error <= 3.0) == row["tuned_home"], "Возврат не совпал с протоколом")
    require(result["full"] and result["outcome"] == row["tuned_result"], "Укладка не подтверждена")
    for key, field in (("margin_mm", "margin_mm"), ("distance_mm", "mm"), ("seconds", "sec")):
        require(result[key] == float(row[f"tuned_{field}"]), f"Расхождение {key}")
    print(
        f"{row['id']}  {len(track)} тактов  подъём {result['height_mm']} мм  "
        f"запас {result['margin_mm']} мм  ошибка возврата {error:.2f}°"
    )


if __name__ == "__main__":
    main()
