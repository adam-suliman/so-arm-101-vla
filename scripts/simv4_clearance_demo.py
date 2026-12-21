"""Пользовательская сцена SO-101 в PhysX на сдвинутом коврике. Только симулятор."""

from __future__ import annotations

import argparse
from datetime import datetime
import secrets
import subprocess
import sys

from simv4_budget import ROOT, OUT, SIM, check, free
from simv4_clearance_wide_plan import CUSTOM, PLAN, custom, seal, read, digest
from simv4_clearance_wide import HERE as RUNNER, inputs, placement_budget, request_path


def prepare(args, uid):
    if not __debug__:
        raise RuntimeError("Проверки обязательны")
    count = args.count
    if not 1 <= count <= 1024:
        raise ValueError("--count от 1 до 1024")
    if args.scene is not None and args.random_field:
        raise ValueError("Вместе с --scene удалите --random-field")
    if not 1 <= args.fps <= 30 or not 0.1 <= args.speed <= 12:
        raise ValueError("Частота 1…30 кадров/с, скорость 0,1…12")
    begin = (
        args.begin
        if args.begin is not None
        else (0 if args.scene else secrets.randbelow(1_000_001 - count))
    )
    request = custom(uid, begin, count, args.scene, once=not args.recover)
    if not PLAN.is_file():
        raise FileNotFoundError("Нет протокола wide-plan.json для новых ракурсов")
    if not (PLAN.parent / "selection.json").is_file():
        raise FileNotFoundError("Сначала зафиксируйте выбор checkpoint по результатам разработки")
    a, spec = inputs("demo", "angles", request)
    bundle = read(ROOT / "experiments/rabbit-real-v3-sim-v1/setup.json")["policy_bundle"]
    if digest(ROOT / bundle["checkpoint"] / "model.safetensors") != bundle["sha256"]:
        raise ValueError("Изменились исходные веса SmolVLA")
    if not (SIM / "python.bat").is_file():
        raise FileNotFoundError(SIM / "python.bat")
    budget = placement_budget(count)
    if args.video:
        budget["disk"] += round(300 * count / args.speed)
    return request, a, spec, budget


def invoke(script, uid, suffix, params):
    logfile = OUT / (uid + "-" + suffix + ".log")
    command = [sys.executable, "-B", "-u", "-X", "utf8", str(script), *map(str, params)]
    with logfile.open("xb") as record:
        with subprocess.Popen(
            command,
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ) as job:
            for raw in job.stdout:
                record.write(raw)
                if raw.startswith((b"WIDE ", b"TRANSPORT ", b"VERIFIED ", b"RENDER ", b"VIDEO ")):
                    record.flush()
                    print(raw.decode("utf8", "replace").rstrip(), flush=True)
    if job.returncode:
        with logfile.open("rb") as f:
            f.seek(max(0, logfile.stat().st_size - 10_000))
            error = f.read().decode("utf8", "replace").splitlines()
        print("\n".join(error[-18:]), file=sys.stderr)
        raise RuntimeError(f"Сбой шага {suffix}. Журнал {logfile}")


def run(args, check_only=False):
    """Entry point for rabbit-sim.cmd --clearance. Works also as an independent script."""
    uid = CUSTOM + datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(2)
    request, a, spec, budget = prepare(args, uid)
    print(f"SO-101 · {a.checkpoint} · YOLO26s · 9 ракурсов за 6,7 с · до {a.attempts} попыток")
    print("Виртуальный коврик 300 × 420 мм. Координаты мира в мм, X 80…380, Y −189,2091…230,7909")
    print("Проверено зависимостей", len(spec["files"]))
    repeat = ["--clearance", "--begin", str(a.begin), "--count", str(a.count)]
    if args.scene:
        repeat.extend(["--scene", *map(str, args.scene)])
    elif args.random_field:
        repeat.append("--random-field")
    if a.attempts == 1:
        repeat.append("--once")
    if args.video:
        repeat.extend(["--video", "--fps", str(args.fps), "--speed", str(args.speed)])
    print("Повторить   .\\rabbit-sim.cmd", " ".join(repeat), flush=True)
    if check_only:
        reserve = free()
        print("Свободно, МиБ", reserve)
        if any(reserve.get(key, float("inf")) < value for key, value in budget.items()):
            print("Перед запуском потребуется, МиБ", budget)
        return
    check(**budget)
    folder = OUT / uid
    if folder.exists() or request_path(uid).exists():
        raise FileExistsError(uid)
    seal(request_path(uid), request)
    print("Серия", uid, flush=True)
    control = ["demo", "--profile", "angles", "--name", uid]
    invoke(RUNNER, uid, "physics", ["--run", *control])
    invoke(RUNNER, uid, "audit", ["--audit", *control])
    result = read(folder / "result.json")
    verified = read(folder / "checked.json")
    assert result["n"] == verified["n"] == a.count and verified["result"] == digest(
        folder / "result.json"
    )
    m = result["summary"]["overall"]
    print(
        f"Укладки с возвратом {m['completed']}/{a.count}, целиком {m['full_cycle']}/{a.count}. "
        f"Повторный поиск {m['retry']}, контакт плеча при поиске {m['any_scan_shoulder']}."
    )
    print("Исходы", result["outcomes"])
    print("Журнал", folder / "episodes.jsonl")
    print("Просмотр   .\\rabbit-sim.cmd --review", uid, "0", flush=True)
    if args.video:
        invoke(
            RUNNER.with_name("simv4_clearance_video.py"),
            uid,
            "video",
            [
                "--run",
                uid,
                "--name",
                uid,
                "--fps",
                args.fps,
                "--speed",
                args.speed,
                "--indices",
                *range(a.count),
            ],
        )
        movie = ROOT / "outputs/rabbit-sim-v4-video" / uid / "replay.mp4"
        assert movie.is_file()
        print("Два ракурса", movie)
    return uid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--begin", type=int)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument(
        "--scene", type=float, nargs=5, metavar=("X_MM", "Y_MM", "YAW_DEG", "GOAL_X", "GOAL_Y")
    )
    parser.add_argument(
        "--random-field",
        action="store_true",
        help="Равномерная случайная сцена, режим по умолчанию",
    )
    parser.add_argument("--once", dest="recover", action="store_false", default=True)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--speed", type=float, default=2.0)
    parser.add_argument("--fps", type=int, default=24)
    args = parser.parse_args()
    run(args, check_only=args.check)


if __name__ == "__main__":
    main()
