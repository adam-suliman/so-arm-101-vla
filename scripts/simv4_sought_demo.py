"""Пользовательский режим --sought. Только симуляция SO-101, фиксированный сектор и квадрат."""

from datetime import datetime
import argparse
import json
import secrets
import subprocess
import sys

from simv4_budget import ROOT, OUT, free, check
from simv4_chunk_train import read, sha, require
from simv4_direct_demo import verify_assets, validate_arguments


def inputs(args):
    from simv4_sought_manual import scene

    count, begin, fps, speed = validate_arguments(args)
    if count > 256:
        raise ValueError("В одной серии --sought от 1 до 256 расстановок")
    requested = getattr(args, "scene", None)
    if begin is None:
        if requested is not None:
            begin = 750000
        else:
            # Не открывать случайно расстановки, закреплённые для будущей парной проверки.
            lower = 760000 - 750000 - count + 1
            upper = 800000 - 760128 - count + 1
            offset = secrets.randbelow(lower + upper)
            begin = 750000 + offset if offset < lower else 760128 + (offset - lower)
    if not 720000 <= begin <= 800000 - count:
        raise ValueError(
            "--sought поддерживает индексы 720000–799999. Для новой серии можно убрать --begin."
        )
    if requested is not None:
        if count != 1:
            raise ValueError("С --scene запускается один эпизод")
        requested, _ = scene(requested, begin)
    return count, begin, fps, speed, requested


def assets(check_only):
    from simv4_sought_run import choice
    from simv4_sought_vision import digest
    from src.simv4_yolo import EXP, PROFILE

    chosen = choice()
    selected = verify_assets(extended=check_only)
    require(selected == chosen, "Смена политики")
    export = read(EXP / "export.json")
    require(export["profile"] == read(PROFILE) and not export["end2end"], "Ожидается YOLO26s с NMS")
    require(sha(EXP / export["file"]) == export["sha256"], "Смена весов YOLO26s")
    for module in ("scan", "run", "manual", "audit", "core", "video", "vision", "env"):
        if not (ROOT / "scripts" / f"simv4_sought_{module}.py").is_file():
            raise FileNotFoundError(module)
    return dict(policy=chosen["sha256"], vision=digest("yolo"), detector=export["sha256"])


def invoke(name, stage, options):
    log = OUT / (name + "-" + stage + ".log")
    command = [
        sys.executable,
        "-B",
        "-u",
        "-X",
        "utf8",
        f"scripts/simv4_sought_{stage}.py",
        "--run",
        name,
        *options,
    ]
    with log.open("xb") as stream:
        p = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        try:
            for line in p.stdout:
                stream.write(line)
                if line.startswith(
                    (b"CPU_READY", b"CLIENT_READY", b"SEARCH", b"SOUGHT", b"RENDER", b"VIDEO")
                ):
                    print(line.decode("utf8", errors="replace").rstrip(), flush=True)
                    stream.flush()
        finally:
            code = p.wait()
    if code:
        print(
            "\n".join(log.read_text("utf8", errors="replace").splitlines()[-18:]),
            file=sys.stderr,
            flush=True,
        )
        raise RuntimeError(f"Журнал ошибки {log}")


def run(args, check_only=False):
    count, begin, fps, speed, manual = inputs(args)
    expected = assets(check_only)
    budget = dict(ram=5200, vram=3650, commit=5380, disk=1200 + count * 18)
    if getattr(args, "video", False):
        budget["disk"] += round(640 * min(3, count) / speed)
    print(
        "SO-101 в PhysX. Обзор с 9 позиций, YOLO26s и проверка видимости, 600 тактов SmolVLA, возврат.",
        flush=True,
    )
    print(
        "Квадрат 80 × 80 мм с центром (220, −130) мм. Повторного захвата в этом режиме нет.",
        flush=True,
    )
    if check_only:
        available = free()
        print("Файлы и контрольные суммы проверены.", expected, flush=True)
        print("Доступно, МиБ", available, flush=True)
        if any(available.get(k, 10**8) < v for k, v in budget.items()):
            print("Сейчас мало памяти. Для запуска требуется, МиБ", budget, flush=True)
        else:
            print("Стартовый запас памяти достаточен.", flush=True)
        return
    check(**budget)
    name = "sought-demo-" + datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(3)
    repeat = [r".\rabbit-sim.cmd", "--sought", "--begin", str(begin), "--count", str(count)]
    options = ["--begin", str(begin)]
    if manual is not None:
        coordinates = ["--scene", *map(str, manual)]
        repeat.extend(coordinates)
        options.extend(coordinates)
    else:
        options.extend(["--count", str(count), "--vision", "yolo"])
    if getattr(args, "video", False):
        repeat.extend(["--video", "--fps", str(fps), "--speed", str(speed)])
    print("Повторить командой", " ".join(repeat), flush=True)
    OUT.mkdir(exist_ok=True, parents=True)
    print("Журналы", OUT / name, flush=True)
    if manual is None:
        invoke(name, "scan", options)
        invoke(name, "run", [])
        from simv4_sought_audit import audit

        proof = audit(name)
    else:
        invoke(name, "manual", options)
        from simv4_sought_manual import inspect

        proof = inspect(OUT / name)
    total = proof["totals"]
    with (OUT / name / "repeat.json").open("x", encoding="utf8") as f:
        json.dump(
            dict(command=repeat, sources=expected, results=total), f, ensure_ascii=False, indent=2
        )
    print(
        f"Подтверждён поиск {total['confirmed']}/{count}, подъём {total['lift']}/{count}, "
        f"возврат {total['returned']}/{count}. Полный цикл с пересечением {total['complete']}/{count}, "
        f"с полной укладкой {total['complete_full']}/{count}.",
        flush=True,
    )
    print("Проверка траекторий", OUT / name / "audit.json", flush=True)
    if getattr(args, "video", False):
        if count > 3:
            print("В ролик включены первые три эпизода без отбора по результату.", flush=True)
        invoke(name, "video", ["--fps", str(fps), "--speed", str(speed)])
        print("Файл", OUT.parent / "rabbit-sim-v4-video" / name / "replay.mp4", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--begin", type=int)
    p.add_argument("--count", type=int, default=1)
    p.add_argument("--scene", type=float, nargs="+")
    p.add_argument("--check", action="store_true")
    p.add_argument("--video", action="store_true")
    p.add_argument("--speed", type=float, default=2.0)
    p.add_argument("--fps", type=int, default=24)
    options = p.parse_args()
    run(options, options.check)
