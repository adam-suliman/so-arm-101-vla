"""Симуляция с произвольной целью, уточнением её границ и дополнительным подтверждением YOLO26s."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import secrets
from types import SimpleNamespace

from simv4_budget import ROOT, OUT, SIM, check, free
from simv4_precision_plan import (
    SCHEMA,
    CHOSEN,
    PLAN,
    foundation,
    read,
    seal,
    fingerprint,
    digest,
    pair_path,
    request_path,
)
from src.simv4_cases import HZ, SETUP, EXP, requested_cases


def explicit(args):
    if not 1 <= args.count <= 4096:
        raise ValueError("Укажите от 1 до 4096 эпизодов")
    if args.scene is not None and (args.count != 1 or getattr(args, "random_field", False)):
        raise ValueError("При явной расстановке допустима одна сцена")
    begin = args.begin if args.begin is not None else secrets.randbelow(1_000_001 - args.count)
    if not 0 <= begin <= 1_000_000 - args.count:
        raise ValueError("Начало серии вне диапазона")
    scene = None if args.scene is None else list(map(float, args.scene))
    spec = SimpleNamespace(
        split="demo" if scene is not None else "demo_anywhere",
        scene=scene,
        begin=begin,
        count=args.count,
        attempts=2 if args.recover else 1,
    )
    return spec, requested_cases(spec)


def prepare(args):
    if not __debug__:
        raise RuntimeError("Запуск с отключёнными проверками запрещён")
    spec, rows = explicit(args)
    if args.video and not (1 <= args.fps <= 30 and 0.1 <= args.speed <= 12):
        raise ValueError("Допустимы 1–30 кадров/с и скорость от 0.1 до 12")
    frozen = read(PLAN)
    _, files = foundation()
    assert (
        frozen["files"] == files and frozen["checkpoint"] == CHOSEN and frozen["schema"] == SCHEMA
    )
    weights = read(EXP.parent / "rabbit-real-v3-sim-v1/setup.json")["policy_bundle"]
    if digest(ROOT / weights["checkpoint"] / "model.safetensors") != weights["sha256"]:
        raise ValueError("Изменился исходный чекпоинт SmolVLA")
    if not (SIM / "python.bat").is_file():
        raise FileNotFoundError(SIM / "python.bat")
    print(
        f"SmolVLA {CHOSEN}, дополнительные ракурсы YOLO26s при пропуске и уточнение центра белого поля."
    )
    print(
        f"Обычная разметка коврика. 9 снимков, до {spec.attempts} попыток, новый прогноз 50 × 6 каждые 10 тактов."
    )
    if pair_path("test").exists():
        comparison = read(pair_path("test"))
        assert (
            comparison["plan"] == digest(PLAN)
            and comparison["verified"]
            and comparison["phase"] == "test"
        )
        report = comparison["overall"]["paired"]
        print(
            "Сопоставление по общим стартам, исходный и уточнённый режим. Завершено",
            report["completed"]["base"],
            report["completed"]["refined"],
            "целиком",
            report["strict"]["base"],
            report["strict"]["refined"],
            "из",
            comparison["n"],
        )
    else:
        print("Экспериментальная версия. Проверка на новом парном наборе ещё не завершена.")
    return spec, rows


def record(name, fps, speed):
    """Use existing horizon visualization with one active track at a time."""
    from simv4_horizon_video import Episode, v
    from simv4_precision_audit import episodes

    folder = OUT / name
    checked = read(folder / "checked.json")
    spec = read(folder / "run.json")
    assert checked["plan"] == digest(PLAN) and checked["spec"] == digest(folder / "run.json")
    assert checked["rows"] == digest(folder / "episodes.jsonl") and checked["n"] == len(
        spec["cases"]
    )
    profile = SimpleNamespace(**spec["args"])
    assert profile.precision == "refined" and profile.phase == "demo"

    class ClipList:
        def __len__(self):
            return len(spec["cases"])

        def __iter__(self):
            for case, row in episodes(folder, spec["cases"]):
                yield Episode(folder, profile, case, row)

    v.guard(start=True)
    dest = v.VIDEOS / name
    dest.mkdir(parents=True, exist_ok=False)
    renderer = v.Renderer(v.SO101Kinematics(), SETUP, fast=True, cache_views=0)
    info, stages = v.record(
        renderer, ClipList(), dest, SimpleNamespace(fps=fps, speed=speed, hold=1.5, highlight=0.5)
    )
    index = dict(
        schema="simv4-horizon-replay",
        run=name,
        source=digest(Path(__file__).resolve()),
        audited=digest(folder / "checked.json"),
        video=info,
        speed=speed,
        hz=HZ,
        episodes=stages,
        note="Physics replay from measured ticks. The camera box is inverse-projected to the original "
        "frame when the detector accepted a transformed view. Indices as in simv4_horizon_video.",
    )
    with (dest / "index.json").open("x", encoding="utf8") as file:
        json.dump(index, file, ensure_ascii=False, allow_nan=False)
        file.write("\n")
    print("Видеозапись", dest / "replay.mp4")


def run(args, check_only=False):
    from simv4_precision import reserve, cycle, STAGES

    spec, rows = prepare(args)
    limits = reserve(spec.count)
    if args.video:
        limits["disk"] += round(300 * spec.count / args.speed)
    points = ["--begin", str(spec.begin), "--count", str(spec.count)]
    if spec.scene is not None:
        points.extend(["--scene", *map(str, spec.scene)])
    if not args.recover:
        points.append("--no-recover")
    print("Повторить   python scripts/simv4_precision_demo.py", " ".join(points))
    if check_only:
        print("Свободно, МиБ", free())
        print("Для запуска требуется, МиБ", limits)
        return
    check(**limits)
    name = (
        "tempo-precision-demo-"
        + datetime.now().strftime("%Y%m%d-%H%M%S")
        + "-"
        + secrets.token_hex(2)
    )
    folder = OUT / name
    if folder.exists():
        raise FileExistsError(folder)
    request = dict(
        schema=SCHEMA, run=name, plan=digest(PLAN), cases=rows, hash=fingerprint(rows), **vars(spec)
    )
    seal(request_path(name), request)
    stages = tuple(STAGES) if getattr(args, "deep_check", False) else ("run", "audit")
    cycle("demo", "refined", demo_name=name, stages=stages)
    result = read(folder / "checked.json")
    print(
        f"Завершено с возвратом {result['completed']}/{result['n']}, целиком {result['full_cycle']}. "
        f"Повторных захватов {result['retry']}."
    )
    print("Физические треки", folder)
    print("Проверка поиска и захвата", folder / "inspection.json")
    if args.video:
        record(name, args.fps, args.speed)
    return name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scene",
        type=float,
        nargs=5,
        metavar=("X", "Y", "YAW_DEG", "TARGET_X", "TARGET_Y"),
        help="Координаты центров в мм и угол фигурки в градусах",
    )
    parser.add_argument("--random-field", action="store_true")
    parser.add_argument("--begin", type=int)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--recover", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--fps", type=int, default=16)
    parser.add_argument("--speed", type=float, default=2.0)
    parser.add_argument("--check", action="store_true", help="Проверить сцены и память без запуска")
    parser.add_argument(
        "--deep-check", action="store_true", help="Отдельно повторить YOLO и все состояния PhysX"
    )
    args = parser.parse_args()
    run(args, check_only=args.check)


if __name__ == "__main__":
    main()
