"""Command-line entry point for the nine-view, single prediction policy. Simulator only."""

from __future__ import annotations

from datetime import datetime
import secrets
import subprocess
import sys
from types import SimpleNamespace
from simv4_budget import ROOT, OUT, SIM, check, free
from simv4_latent import NAME, PLAN, LOCK, read, digest, specification
from src.simv4_cases import EXP


def stage(script, options, filename):
    dest = OUT / (filename + ".log")
    run = [
        sys.executable,
        "-B",
        "-X",
        "utf8",
        "-u",
        str(ROOT / "scripts" / (script + ".py")),
        *options,
    ]
    with dest.open("xb") as stream:
        with subprocess.Popen(
            run, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, cwd=ROOT
        ) as task:
            for line in task.stdout:
                stream.write(line)
                if line.startswith((b"LATENT ", b"CPU_READY", b"VERIFIED ", b"RENDER ", b"VIDEO ")):
                    print(line.decode("utf8", "replace").rstrip(), flush=True)
    if task.returncode:
        print(
            "\n".join(dest.read_text("utf8", errors="replace").splitlines()[-24:]), file=sys.stderr
        )
        raise RuntimeError("Смотрите журнал " + str(dest))


def run(args, check_only=False):
    if not __debug__:
        raise ValueError("Нужны проверки Python")
    if not 1 <= args.count <= 4096:
        raise ValueError("Количество от 1 до 4096")
    if args.begin is None:
        args.begin = secrets.randbelow(1_000_001 - args.count)
    if not 0 <= args.begin <= 1_000_000 - args.count:
        raise ValueError("Некорректное начало серии")
    if args.scene and (args.count != 1 or args.random_field):
        raise ValueError("Явно укажите только одну сцену")
    name = NAME + "demo-" + datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(3)
    path = OUT / name
    idx = read(LOCK)
    if digest(PLAN) != idx["plan"]:
        raise ValueError("Изменился протокол")
    cfg = SimpleNamespace(
        kit=True,
        stage="demo",
        checkpoint=idx["model"],
        count=args.count,
        begin=args.begin,
        scene=args.scene,
        split="demo" if args.scene else "demo_anywhere",
        run=name,
    )
    spec = specification(cfg)
    if not (SIM / "python.bat").is_file():
        raise FileNotFoundError(SIM / "python.bat")
    setup = read(EXP.parent / "rabbit-real-v3-sim-v1/setup.json")["policy_bundle"]
    if digest(ROOT / setup["checkpoint"] / "model.safetensors") != setup["sha256"]:
        raise ValueError("Изменена основная модель")
    reserve = dict(ram=6910, vram=4490, commit=6590, disk=1540 + args.count * 2)
    if args.video:
        reserve["disk"] += round(300 * args.count / args.speed)
    params = ["--begin", str(args.begin), "--count", str(args.count)]
    if args.scene:
        params += ["--scene", *map(str, args.scene)]
    video = ["--video", "--fps", str(args.fps), "--speed", str(args.speed)] if args.video else []
    print(
        f"SmolVLA {cfg.checkpoint}. Заданный обзор в девяти положениях. Один прогноз на 546 тактов с возвратом."
    )
    print(
        "Во время исполнения прогноз не корректируется. Одна попытка. Проверено файлов",
        len(spec["files"]),
    )
    print("Повторить   .\\rabbit-sim.cmd --latent", " ".join(params + video), flush=True)
    if check_only:
        room = free()
        print("Свободно, МиБ", room)
        if any(room.get(k, 1.0e10) < v for k, v in reserve.items()):
            print("Для запуска требуется, МиБ", reserve)
        return
    check(**reserve)
    OUT.mkdir(exist_ok=True, parents=True)
    print("Новая серия", path, flush=True)
    stage("simv4_latent", ["--run", "demo", "--name", name, *params], name + "-run")
    assert spec == read(path / "run.json")
    stage("simv4_latent", ["--audit", name], name + "-audit")
    status = read(path / "checked.json")
    print(
        f"Завершено с возвратом {status['completed']}/{status['n']}, целиком в квадрате {status['full_cycle']}."
    )
    print("Журнал", path / "episodes.jsonl", flush=True)
    if video:
        stage(
            "simv4_latent_video",
            ["--run", name, "--name", name, *video[1:], "--indices", *map(str, range(args.count))],
            name + "-video",
        )
        mp4 = OUT.parent / "rabbit-sim-v4-video" / name / "replay.mp4"
        if not mp4.is_file():
            raise FileNotFoundError(mp4)
        print("Видеозапись", mp4, flush=True)
