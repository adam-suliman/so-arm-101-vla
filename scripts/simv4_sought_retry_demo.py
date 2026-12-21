"""Один вызов для прямой SmolVLA, самостоятельного решения о повторе и второго поиска."""

from __future__ import annotations
import argparse
from datetime import datetime
import json
import secrets
import subprocess
import sys

from simv4_chunk_train import ROOT, OUT, read, require
from simv4_budget import check, free
from simv4_direct_demo import validate_arguments
from simv4_sought_retry import PRIMARY, FINAL, FINAL_BEGIN, FINAL_COUNT, validate_registration


def options(args):
    count, begin, fps, speed = validate_arguments(args)
    manual = getattr(args, "scene", None)
    if getattr(args, "registered", False):
        require(
            manual is None and args.begin is None and count in (1, FINAL_COUNT),
            "У зарегистрированной серии собственный список сцен",
        )
        return FINAL_COUNT, FINAL_BEGIN, None, fps, speed, PRIMARY, FINAL
    require(count <= 256, "В одной демонстрации не больше 256 стартов")
    if manual is None:
        if begin is None:
            begin = 840000 + secrets.randbelow(60000 - count + 1)
        require(840000 <= begin <= 900000 - count, "Для случайного режима номера 840000–899999")
    else:
        from simv4_sought_manual import scene

        require(count == 1, "Ручная расстановка задаёт ровно одну сцену")
        if begin is None:
            begin = 750000
        require(
            720000 <= begin < 800000,
            "С --scene индекс задаёт только шум политики, диапазон 720000–799999",
        )
        manual, _ = scene(manual, begin)
    run = (
        "sought-retry-demo-" + datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(3)
    )
    return count, begin, manual, fps, speed, run + "-base", run


def stages(base, run, count, begin, manual, video=False, fps=30, speed=1.0):
    start = ["--run", base, "--begin", str(begin)]
    if manual is not None:
        yield "initial", "manual", [*start, "--scene", *map(str, manual)]
    else:
        yield "scan", "retry", [*start, "--phase", "initial", "--count", str(count)]
        yield "first", "run", ["--run", base]
        yield "first-audit", "audit", ["--run", base]
    yield "review", "retry", ["--run", run, "--source", base, "--phase", "rescan"]
    yield "second", "retry", ["--run", run, "--phase", "retry"]
    yield "verify", "retry_audit", ["--run", run]
    if run == FINAL:
        yield "registered", "retry_register", ["--result"]
    if video:
        yield "video", "retry_video", ["--run", run, "--fps", str(fps), "--speed", str(speed)]


def invoke(run, phase, module, options):
    path = OUT / (run + "-" + phase + ".log")
    cmd = [sys.executable, "-B", "-X", "utf8", "-u", f"scripts/simv4_sought_{module}.py", *options]
    print("Этап", phase, "журнал", path, flush=True)
    with path.open("xb") as log:
        child = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        try:
            for line in child.stdout:
                log.write(line)
                if line.startswith(
                    (
                        b"SEARCH ",
                        b"CPU_READY",
                        b"CLIENT_READY",
                        b"SOUGHT ",
                        b"RETRY ",
                        b"GATE ",
                        b"RETRY_RESULT",
                        b"RETRY_SCAN ",
                        b"VIDEO ",
                        b"RENDER ",
                    )
                ):
                    print(line.decode("utf8", errors="replace").rstrip(), flush=True)
                    log.flush()
        finally:
            code = child.wait()
    if code:
        print(
            "\n".join(path.read_text("utf8", errors="replace").splitlines()[-18:]), file=sys.stderr
        )
        raise RuntimeError("Сбой этапа " + phase + " в " + str(path))


def reuse_if_no_review(base, name):
    """Когда повтор не нужен ни одной сцене, сохраняем решение без новой загрузки Kit."""
    from types import SimpleNamespace
    from simv4_sought_retry import original_data, prefix, rescan, execute

    previous = original_data(base)
    if any(prefix(previous, j)[0]["gate"]["retry"] for j in range(len(previous.cases))):
        return False
    args = SimpleNamespace(run=name, source=base, pilot=False)
    rescan(None, args)
    execute(None, args)
    print("Повтор не потребовался. Дополнительного движения нет.", flush=True)
    return True


def run(args, check_only=False):
    from simv4_sought_demo import assets
    from simv4_sought_retry import sources

    count, begin, manual, fps, speed, base, name = options(args)
    expected = assets(check_only)
    dependencies = sources()
    registered = name == FINAL
    if registered:
        validate_registration()
    need = dict(ram=5200, vram=3650, commit=5380, disk=1400 + count * 35)
    if args.video:
        need["disk"] += round(780 / speed)
    print(
        "Симуляция SO-101. YOLO26s, прямая SmolVLA, проверка захвата по суставам и до одного нового поиска.",
        flush=True,
    )
    print(
        "Положение квадрата (220, −130) мм. Для выбора повтора используются углы и уставки первой попытки.",
        flush=True,
    )
    if check_only:
        sample = free()
        print("Сверено файлов", len(dependencies), "модели", expected, flush=True)
        print("Доступно, МиБ", sample, "на старте нужно, МиБ", need, flush=True)
        if any(sample.get(k, 10**9) < v for k, v in need.items()):
            print("Проверка файлов пройдена. Сейчас недостаточно памяти для запуска.", flush=True)
        return
    check(**need)
    require(not (OUT / name).exists() and not (OUT / base).exists(), "Нужны новые имена каталогов")
    OUT.mkdir(exist_ok=True, parents=True)
    if registered:
        repeat = [
            sys.executable,
            "-B",
            "-X",
            "utf8",
            "scripts/simv4_sought_retry_demo.py",
            "--registered",
        ]
    else:
        repeat = [
            r".\rabbit-sim.cmd",
            "--sought-retry",
            "--count",
            str(count),
            "--begin",
            str(begin),
        ]
        if manual is not None:
            repeat.extend(["--scene", *map(str, manual)])
    if args.video:
        repeat.extend(["--video", "--speed", str(speed), "--fps", str(fps)])
    print("Параметры запуска", " ".join(repeat), flush=True)
    reused = False
    for phase, module, params in stages(base, name, count, begin, manual, args.video, fps, speed):
        if phase == "review":
            reused = reuse_if_no_review(base, name)
        if phase in ("review", "second") and reused:
            continue
        invoke(name, phase, module, params)
        if phase == "initial":
            from simv4_sought_manual import inspect

            inspect(OUT / base)
    report = read(OUT / name / "audit.json")
    totals = report["totals"]
    matrix = totals["matrix"]
    require(totals["n"] == count, "Потеряны сцены")
    print(
        f"До повтора {totals['before']}/{count}, после {totals['after']}/{count}. "
        f"Улучшено {matrix['rescued']}, потеряно {matrix['lost']}, полностью в цели {totals['after_full']}/{count}.",
        flush=True,
    )
    print("Исходный опыт", OUT / base, "аудит сравнения", OUT / name / "audit.json", flush=True)
    if args.video:
        print(
            "Выбран первый исправленный промах, при его отсутствии первый повтор либо первая сцена.",
            report["video_id"],
            OUT.parent / "rabbit-sim-v4-video" / name / "replay.mp4",
            flush=True,
        )
    with (OUT / name / "repeat.json").open("x", encoding="utf8") as f:
        json.dump(
            dict(command=repeat, baseline=base, run=name, assets=expected, totals=totals),
            f,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
    return totals


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--count", type=int, default=1)
    p.add_argument("--begin", type=int)
    p.add_argument("--scene", type=float, nargs=5)
    p.add_argument("--video", action="store_true")
    p.add_argument("--fps", type=int, default=24)
    p.add_argument("--speed", type=float, default=2.0)
    p.add_argument("--check", action="store_true")
    p.add_argument(
        "--registered",
        action="store_true",
        help="Однократный запуск предварительно закрытых 128 сцен",
    )
    a = p.parse_args()
    run(a, a.check)
