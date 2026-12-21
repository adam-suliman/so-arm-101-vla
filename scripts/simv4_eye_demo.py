"""Интерактивная проверка выбранного варианта с нейросетевыми оценками запястных изображений."""

from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys
from datetime import datetime
from types import SimpleNamespace
from simv4_budget import OUT, ROOT, SIM, free, check, kit

sys.path.insert(0, str(ROOT))
from src.benchmark_sources import matches_fingerprint, matches_source
from src.simv4_cases import EXP, requested_cases
from src.simv4_manifest import digest


def read(path):
    return json.loads(path.read_bytes())


def config(name, begin, count, scene):
    from simv4_bench import hashes

    if not re.fullmatch(r"demo-eye-[a-z0-9-]+", name):
        raise ValueError("Имя серии")
    if not 1 <= count <= 4096 or not 0 <= begin <= 1_000_000 - count:
        raise ValueError("Количество от 1 до 4096 в пределах миллиона начальных значений")
    chosen = read(EXP / "eye-choice.json")
    if digest(EXP / "eye-protocol.json") != chosen["registration"]:
        raise ValueError("Изменён протокол")
    opt = chosen["chosen"]["options"]
    if not re.fullmatch(r"simv4_eye[a-z0-9_]*", opt["plugin"]):
        raise ValueError("Неверное имя модуля")
    if not re.fullmatch(r"eye[a-z0-9_-]+", opt["checkpoint"]):
        raise ValueError("Неверное имя модели")
    run = SimpleNamespace(
        run=name,
        begin=begin,
        count=count,
        split="demo" if scene else "demo_anywhere",
        scene=scene,
        engine="custom",
        plugin=opt["plugin"],
        checkpoint=opt["checkpoint"],
        vision="wrist",
        effect="clean",
        level="mild",
        mode="feedback",
        slip=False,
        snapshots=2,
        save_tracks=True,
        kit=True,
    )
    d = OUT / run.checkpoint
    assert (
        digest(d / "best.safetensors")
        == opt["weights"]
        == read(d / "result.json")["weights_sha256"]
    )
    assert digest(d / "info.json") == opt["model"]
    for path, sha in read(d / "info.json")["sources"].items():
        assert matches_source(path, digest(ROOT / path), sha), path
    assert matches_fingerprint(hashes(run), opt["sources"])
    return run, requested_cases(run)


def parameters(a):
    p = ["--run", a.run, "--begin", str(a.begin), "--count", str(a.count)]
    if a.scene:
        p.extend(["--scene", *map(str, a.scene)])
    return p


def drive(a):
    from simv4_pool import Broker
    from importlib import import_module

    check(6670, 4470, 1800, commit=6250)
    server = Broker(import_module(a.plugin).Service(a.checkpoint), a.checkpoint)
    try:
        os.environ.update(SIMV4_PIPE=server.path, SIMV4_NONCE=server.auth.hex())
        check(3530, 1450, 1100, commit=1890)
        code = kit(Path(__file__).resolve(), parameters(a))
        d = OUT / a.run
        if code or server.errors or not (d / "result.json").exists():
            raise RuntimeError((a.run, code, server.errors))
        rows = list(map(json.loads, (d / "episodes.jsonl").read_bytes().splitlines()))
        assert server.calls == sum(r.get("scans", 0) for r in rows)
    finally:
        server.close()


def invoke(name, module, args):
    log = OUT / (name + "-" + module + ".log")
    with log.open("xb") as stream:
        with subprocess.Popen(
            [
                sys.executable,
                "-B",
                "-u",
                "-X",
                "utf8",
                str(ROOT / "scripts" / ("simv4_" + module + ".py")),
                *args,
            ],
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        ) as p:
            for line in p.stdout:
                stream.write(line)
                if line.startswith(
                    (b"BENCH", b"CLIENT_READY", b"CPU_READY", b"VERIFIED", b"VIDEO ")
                ):
                    print(line.decode("utf8", "replace").rstrip(), flush=True)
                    stream.flush()
    if p.returncode:
        print(
            "\n".join(log.read_text("utf8", errors="replace").splitlines()[-16:]), file=sys.stderr
        )
        raise RuntimeError("Ошибка симуляции, журнал " + str(log))


def run(args, check_only=False):
    if not __debug__:
        raise RuntimeError("Не отключайте проверки")
    if args.scene and (args.count != 1 or args.random_field):
        raise ValueError("Одна заданная расстановка")
    name = "demo-eye-" + datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(3)
    if args.begin is None:
        if not 1 <= args.count <= 4096:
            raise ValueError("Количество эпизодов от 1 до 4096")
        args.begin = secrets.randbelow(1000001 - args.count)
    a, scenes = config(name, args.begin, args.count, args.scene)
    base = read(EXP.parent / "rabbit-real-v3-sim-v1/setup.json")["policy_bundle"]
    if digest(ROOT / base["checkpoint"] / "model.safetensors") != base["sha256"]:
        raise ValueError("Исходная модель изменена")
    if not (SIM / "python.bat").is_file():
        raise FileNotFoundError(SIM / "python.bat")
    opt = read(EXP / "eye-choice.json")["chosen"]["options"]
    print("SmolVLA и обучаемые визуальные ориентиры. Режим", opt["checkpoint"], opt["weights"])
    print("Девять синхронных кадров и поз. До двух попыток, затем возврат в обзор.")
    reserve = dict(ram=6720, vram=4500, commit=6310, disk=1800 + args.count * 2)
    if args.video:
        reserve["disk"] += round(300 * args.count / args.speed)
    if check_only:
        print("Файлы сверены. Сейчас доступно, МиБ", free(), "Потребуется, МиБ", reserve)
        return
    check(**reserve)
    folder = OUT / name
    print("Серия", a.split, "с индекса", a.begin)
    print("Журнал", folder / "episodes.jsonl", flush=True)
    invoke(name, "eye_demo", parameters(a))
    assert read(folder / "run.json")["cases"] == scenes
    invoke(name, "bench_audit", [name])
    result = read(folder / "bench.json")
    print(
        f"Цикл с возвратом выполнен {result['completed']}/{result['n']}, "
        f"целиком в квадрате {result['completed_full']}, повторов {result['retried']}."
    )
    if args.video:
        rows = list(map(json.loads, (folder / "episodes.jsonl").read_bytes().splitlines()))
        ids = [str(i) for i, r in enumerate(rows) if r["outcome"] != "reset_unstable"]
        if not ids:
            print("Нет устойчивых начальных положений для видео.")
            return
        invoke(
            name,
            "video",
            [
                "--run",
                name,
                "--name",
                name,
                "--fps",
                str(args.fps),
                "--speed",
                str(args.speed),
                "--indices",
                *ids,
            ],
        )
        print("Два ракурса", OUT.parent / "rabbit-sim-v4-video" / name / "replay.mp4")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    p.add_argument("--kit", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--begin", type=int, required=True)
    p.add_argument("--count", type=int, required=True)
    p.add_argument("--scene", nargs=5, type=float)
    a = p.parse_args()
    if not __debug__:
        p.error("Нужны проверки")
    os.environ.update(SIMV4_RTX_WHITE="0", SIMV4_VISION="wrist", NVIDIA_TF32_OVERRIDE="0")
    cfg, _ = config(a.run, a.begin, a.count, a.scene)
    if not a.kit:
        if "SIMV4_PIPE" in os.environ:
            raise RuntimeError("Для запуска нужен отдельный процесс политики")
        return drive(cfg)
    from simv4_bench import physical, boot, Sim

    app = boot()
    try:
        sim = Sim()
        try:
            physical(sim, cfg)
        finally:
            sim.close()
    except BaseException:
        import traceback

        traceback.print_exc()
        raise
    finally:
        app.shutdown()


if __name__ == "__main__":
    main()
