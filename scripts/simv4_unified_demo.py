"""Точка входа rabbit-sim --unified. Работает только с локальным симулятором."""

from __future__ import annotations

from datetime import datetime
import secrets
import subprocess
import sys

from simv4_budget import check, free, OUT, ROOT, SIM
import simv4_unified_spec as s
from simv4_unified_spec import digest, read


def invoke(stage, name, params):
    script = (
        ROOT / "scripts" / ("simv4_unified_video.py" if stage == "video" else "simv4_unified.py")
    )
    log = OUT / (name + "-" + stage + ".log")
    with log.open("xb") as out:
        with subprocess.Popen(
            [sys.executable, "-B", "-u", "-X", "utf8", str(script), *params],
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        ) as child:
            for line in child.stdout:
                out.write(line)
                if line.startswith((b"UNIFIED", b"VERIFIED", b"RENDER", b"VIDEO ", b"EXACT")):
                    print(line.decode("utf8", "replace").rstrip(), flush=True)
                    out.flush()
    if child.returncode:
        print(
            "\n".join(log.read_text("utf8", errors="replace").splitlines()[-20:]), file=sys.stderr
        )
        raise RuntimeError("Журнал сбоя записан в " + str(log))


def run_unified(args, check_only=False):
    """Один вызов для проверки ресурсов либо для чистого прогона, аудита, повтора и видео."""
    if not __debug__:
        raise ValueError("Запустите Python с включёнными проверками")
    if not s.CHOICE.is_file():
        raise ValueError("Сначала завершите пилот и фиксацию simv4_unified.py --freeze")
    if not 1 <= args.count <= 4096:
        raise ValueError("Задайте от 1 до 4096 эпизодов")
    if args.scene and (args.count != 1 or getattr(args, "random_field", False) or args.tumble):
        raise ValueError("Явная поза задаёт один эпизод без --random-field и --tumble")
    if args.begin is None:
        args.begin = secrets.randbelow(1_000_001 - args.count)
    split = "demo_drop" if args.tumble else "demo_anywhere"
    mode = args.effect or "clean"
    phase = getattr(args, "loss_phase", None) or "none"
    name = (
        s.PREFIX + "demo-" + datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(2)
    )
    a = s.demo(name, split, args.begin, args.count, mode, args.scene, phase)
    rows, effects, phases, files = s.verify(a)
    weights = read(ROOT / "experiments/rabbit-real-v3-sim-v1/setup.json")["policy_bundle"]
    if digest(ROOT / weights["checkpoint"] / "model.safetensors") != weights["sha256"]:
        raise ValueError("Хеш исходной SmolVLA изменился")
    if not (SIM / "python.bat").is_file():
        raise FileNotFoundError(SIM / "python.bat")
    speed, fps = getattr(args, "speed", 1.0) or 1.0, getattr(args, "fps", 30) or 30
    video = getattr(args, "video", False)
    reserve = dict(ram=7080, vram=4590, disk=1600 + 4 * a.count, commit=6680)
    params = ["--begin", str(args.begin), "--count", str(a.count), "--effect", mode]
    if phase != "none":
        params.extend(["--loss-phase", phase])
    if args.scene:
        params.extend(["--scene", *map(str, args.scene)])
    replay = ["--unified", *params]
    if args.tumble:
        replay.append("--tumble")
    if video:
        if not (0.1 <= speed <= 12 and 1 <= fps <= 30):
            raise ValueError("Проверьте скорость и частоту записи видео")
        reserve["disk"] += round(300 * a.count / speed)
        replay.extend(["--video", "--fps", str(fps), "--speed", str(speed)])
    print(
        f"SmolVLA {a.checkpoint}, локализация {a.localization}, передача {a.variant}. "
        f"Самокалибровка и контроль удержания до открытия. Проверено файлов {len(files)}."
    )
    print("Повторить   .\\rabbit-sim.cmd", " ".join(replay))
    if check_only:
        room = free()
        print("Свободно, МиБ", room)
        if any(room.get(k, 1e9) < v for k, v in reserve.items()):
            print("Для запуска требуется, МиБ", reserve)
        return
    check(**reserve)
    folder = OUT / name
    print("Новая серия", folder, flush=True)
    invoke("run", name, ["--demo", split, "--name", name, *params])
    spec = read(folder / "run.json")
    assert (spec["cases"], spec["effects"], spec["loss_phases"]) == (rows, effects, phases)
    invoke("audit", name, ["--audit", name])
    invoke("physical", name, ["--physical", name])
    checked = read(folder / "checked.json")
    proof = read(folder / "exact-replay.json")
    assert proof["exact"] and proof["original"] == digest(folder / "checked.json")
    print(
        f"Полный цикл {checked['completed']}/{a.count}, целиком {checked['full_cycle']}, "
        f"с удержанием до раскрытия {checked['carry_cycle']}."
    )
    loss = checked["loss"]
    if loss["assigned"]:
        print(
            f"Срывов назначено {loss['assigned']}, подтверждено падение с высоты {loss['fallen']}, "
            f"повторных подъёмов {loss['lifted_again']}, полных цепочек {loss['recovered']}."
        )
    print("Журнал", folder / "episodes.jsonl")
    print("Сверка изображений и прогнозов", folder / "checked.json")
    print("Повтор в PhysX", folder / "exact-replay.json")
    if video:
        for i in range(0, a.count, 12):
            clip = name if a.count <= 12 else name + "-" + str(i // 12 + 1)
            invoke(
                "video",
                clip,
                [
                    "--run",
                    name,
                    "--name",
                    clip,
                    "--fps",
                    str(fps),
                    "--speed",
                    str(speed),
                    "--indices",
                    *map(str, range(i, min(i + 12, a.count))),
                ],
            )
            print("Видеозапись", OUT.parent / "rabbit-sim-v4-video" / clip / "replay.mp4")
