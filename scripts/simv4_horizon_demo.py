"""Запуск зафиксированного 50-командного контроллера в PhysX. Доступа к COM и USB нет."""

from __future__ import annotations
from datetime import datetime
import json
import secrets
import subprocess
import sys
from types import SimpleNamespace
from simv4_budget import check, free, ROOT, OUT, SIM
from simv4_horizon_run import dependencies, read
from src.benchmark_sources import matches_files, matches_fingerprint, matches_source
from src.simv4_cases import EXP, requested_cases
from src.simv4_manifest import digest


def invoke(stage, run, params, temporal=False, slots=False, points=False, space=False, live=False):
    prefix = "simv4_temporal_" if temporal and stage != "video" else "simv4_horizon_"
    if slots and stage != "video":
        prefix = "simv4_slots_"
    script = ROOT / "scripts" / (prefix + stage + ".py")
    if points and stage != "video":
        script = ROOT / "scripts/simv4_points_demo.py"
        if stage == "audit":
            params = ["--audit", *params]
    if space and stage != "video":
        script = (
            ROOT
            / "scripts"
            / ("simv4_slots_space.py" if stage == "run" else "simv4_slots_space_audit.py")
        )
    if live:
        script = (
            ROOT
            / "scripts"
            / ("simv4_slots_live_video.py" if stage == "video" else "simv4_slots_live.py")
        )
    log = OUT / (run + "-" + stage + ".log")
    with log.open("xb") as out:
        with subprocess.Popen(
            [sys.executable, "-B", "-u", "-X", "utf8", str(script), *params],
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        ) as job:
            for line in job.stdout:
                out.write(line)
                if line.startswith(
                    (b"HORIZON ", b"RESULT", b"VERIFIED", b"RENDER", b"VIDEO ", b"SLOTS_LIVE")
                ):
                    print(line.decode("utf8", "replace").rstrip(), flush=True)
                    out.flush()
    if job.returncode:
        print(
            "\n".join(log.read_text("utf8", errors="replace").splitlines()[-18:]), file=sys.stderr
        )
        raise RuntimeError("Подробный журнал " + str(log))


def prepare(args):
    if not __debug__:
        raise ValueError("Необходимы assert")
    if not 1 <= args.count <= 4096:
        raise ValueError("Количество от 1 до 4096")
    if args.begin is None:
        args.begin = secrets.randbelow(1_000_001 - args.count)
    if not 0 <= args.begin <= 1_000_000 - args.count:
        raise ValueError("Начало серии вне диапазона")
    if args.scene and (args.count != 1 or args.random_field):
        raise ValueError("Явная расстановка задаёт один эпизод")
    slots = getattr(args, "slots", False)
    family = "slots" if slots else "horizon"
    profile = EXP / (family + "-choice.json")
    if not profile.is_file():
        raise FileNotFoundError("Сначала зафиксируйте 50-командный вариант по horizon.md")
    choice = read(profile)
    protocol = EXP / (family + "-protocol.json")
    if digest(protocol) != choice["lock"]:
        raise ValueError("Изменился протокол")
    opt = choice["chosen"]["options"]
    settings = SimpleNamespace(
        checkpoint=opt["checkpoint"],
        vision=opt["vision"],
        scene=args.scene,
        count=args.count,
        begin=args.begin,
        split="demo" if args.scene else "demo_anywhere",
    )
    scenes = requested_cases(settings)
    parts = dependencies(settings)
    if not matches_fingerprint(parts, opt["files" if slots else "execution"]):
        raise ValueError("Изменился набор библиотек, конфигураций или весов")
    model = OUT / settings.checkpoint / "best.safetensors"
    if digest(model) != opt["model" if slots else "sha"]:
        raise ValueError("Изменился адаптер")
    if slots:
        from simv4_slots_run import dependency_set

        expected = read(protocol)["files"]
        if any(not matches_source(k, v, expected[k]) for k, v in dependency_set().items()):
            raise ValueError("Изменён код модели")
        settings.windows = opt["windows"]
        settings.growth = opt["growth"]
        print("Индивидуальный код времени, прогнозов на такт до", settings.windows)
        if getattr(args, "slots_tuned", False):
            from simv4_slots_extended import LOCK, setup

            if not LOCK.exists():
                raise ValueError("Дообученная модель ещё не выбрана на разработке")
            choice = read(LOCK)
            selected = choice["challenger"]
            if choice["base"] != settings.checkpoint:
                raise ValueError("Изменился исходный вариант")
            # Use only the frozen dependency and options manifest. The user supplies the actual scene.
            cfg, _, sealed = setup("known", selected)
            settings.checkpoint = selected
            for key in ("windows", "growth", "vision"):
                if getattr(cfg, key) != getattr(settings, key):
                    raise ValueError("Иной профиль исполнения " + key)
            parts = dependencies(settings)
            if any(sealed.get(k) != v for k, v in parts.items()):
                raise ValueError("Изменена зависимость для дообученной модели")
            print("Дообучение на крайних положениях, профиль", selected)
        if getattr(args, "slots_points", False):
            from simv4_points_demo import verify

            print("Обученные ориентиры на девяти снимках, проверено файлов", len(verify()))
            settings.vision = "points"
            parts = dependencies(settings)
    weights = read(EXP.parent / "rabbit-real-v3-sim-v1/setup.json")["policy_bundle"]
    if digest(ROOT / weights["checkpoint"] / "model.safetensors") != weights["sha256"]:
        raise ValueError("Изменён исходный чекпоинт SmolVLA")
    if not (SIM / "python.bat").is_file():
        raise FileNotFoundError(SIM / "python.bat")
    settings.attempts = opt["attempts"] if args.recover else 1
    if getattr(args, "temporal", False):
        from simv4_temporal_run import hashes

        p = EXP / "temporal-protocol.json"
        t = read(EXP / "temporal-choice.json")
        assert t["primary"] == digest(profile) and t["protocol"] == digest(p)
        assert t["chosen"]["base"] == opt and matches_files(hashes(), read(p)["files"])
        settings.windows = t["chosen"]["options"]["windows"]
        settings.growth = t["chosen"]["options"]["growth"]
        print("Число согласуемых прогнозов", settings.windows, "коэффициент", settings.growth)
    print(
        f"SmolVLA {settings.checkpoint}. Обзор с 9 позиций, {settings.vision}, новый прогноз 50 × 6 каждые 10 тактов."
    )
    print(
        f"Число попыток до {settings.attempts}. Возврат в обзор после переноса. Проверено файлов {len(parts)}."
    )
    return settings, scenes


def run_live(args, check_only=False):
    """Подтверждение по запястью и передача управления без повторной загрузки политики."""
    import simv4_slots_live_spec as suites

    if not __debug__:
        raise ValueError("Необходимы assert")
    if not suites.CHOICE.is_file():
        raise ValueError("Нет результатов отбора для --slots-live")
    if not 1 <= args.count <= 4096:
        raise ValueError("Количество от 1 до 4096")
    if args.scene and (args.count != 1 or args.random_field):
        raise ValueError("Явная расстановка задаёт один эпизод")
    if args.begin is None:
        args.begin = secrets.randbelow(1_000_001 - args.count)
    name = (
        suites.PREFIX
        + "demo-"
        + datetime.now().strftime("%Y%m%d-%H%M%S")
        + "-"
        + secrets.token_hex(2)
    )
    folder = OUT / name
    split = "demo_drop" if args.tumble else "demo_anywhere"
    mode = args.effect or "clean"
    a = suites.demo(name, split, args.begin, args.count, mode, args.scene)
    scenes, effects, files = suites.verify(a)
    weights = read(EXP.parent / "rabbit-real-v3-sim-v1/setup.json")["policy_bundle"]
    if digest(ROOT / weights["checkpoint"] / "model.safetensors") != weights["sha256"]:
        raise ValueError("Изменён исходный чекпоинт SmolVLA")
    if not (SIM / "python.bat").is_file():
        raise FileNotFoundError(SIM / "python.bat")
    reserve = dict(ram=7080, vram=4590, disk=1600 + 4 * a.count, commit=6680)
    if args.video:
        reserve["disk"] += round(300 * a.count / args.speed)
    print(
        f"SmolVLA {a.checkpoint}, самокалибровка, 3, 6 или 9 ракурсов, передача {a.variant}. Проверено файлов {len(files)}."
    )
    replay = ["--slots-live", "--begin", str(args.begin), "--count", str(a.count), "--effect", mode]
    if args.scene:
        replay.extend(["--scene", *map(str, args.scene)])
    if args.tumble:
        replay.append("--tumble")
    print("Повторить   .\\rabbit-sim.cmd", " ".join(replay))
    if check_only:
        room = free()
        print("Свободно, МиБ", room)
        if any(room.get(k, 1e9) < v for k, v in reserve.items()):
            print("Для запуска требуется, МиБ", reserve)
        return
    check(**reserve)
    params = [
        "--demo",
        split,
        "--begin",
        str(args.begin),
        "--count",
        str(a.count),
        "--effect",
        mode,
        "--name",
        name,
    ]
    if args.scene:
        params.extend(["--scene", *map(str, args.scene)])
    print("Новая серия", folder, flush=True)
    invoke("run", name, params, live=True)
    meta = read(folder / "run.json")
    if meta["cases"] != scenes or meta["effects"] != effects:
        raise ValueError("Изменились начальные условия")
    invoke("audit", name, ["--audit", name], live=True)
    result = read(folder / "checked.json")
    print(f"Полный цикл {result['completed']}/{a.count}, целиком {result['full_cycle']}.")
    print("Журнал", folder / "episodes.jsonl")
    print("Сверка входов, прогнозов и команд", folder / "checked.json")
    if args.video:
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
                    str(args.fps),
                    "--speed",
                    str(args.speed),
                    "--indices",
                    *map(str, range(i, min(i + 12, a.count))),
                ],
                live=True,
            )
            print("Видеозапись", OUT.parent / "rabbit-sim-v4-video" / clip / "replay.mp4")


def run_space(args, check_only=False):
    """Проверка выбранного варианта с YOLO при изменении начальной опоры фигурки."""
    import simv4_slots_space as suites

    if not __debug__:
        raise ValueError("Необходимы assert")
    if not 1 <= args.count <= 4096:
        raise ValueError("Количество от 1 до 4096")
    if args.begin is None:
        args.begin = secrets.randbelow(1_000_001 - args.count)
    n = args.count
    name = (
        suites.PREFIX
        + "demo-"
        + datetime.now().strftime("%Y%m%d-%H%M%S")
        + "-"
        + secrets.token_hex(2)
    )
    folder = OUT / name
    split = "demo_drop" if args.tumble else "sides_demo"
    if not 0 <= args.begin <= 1_000_000 - n:
        raise ValueError("Начало серии вне диапазона")
    record = SimpleNamespace(
        group="demo", run=name, split=split, begin=args.begin, count=n, scene=None, paired=None
    )
    a = suites.options("demo", demo=record)
    if not suites.L.exists():
        raise FileNotFoundError("Нужен протокол slots-space-lock.json")
    scenes, files = suites.verify(a)
    weights = read(EXP.parent / "rabbit-real-v3-sim-v1/setup.json")["policy_bundle"]
    if digest(ROOT / weights["checkpoint"] / "model.safetensors") != weights["sha256"]:
        raise ValueError("Изменён исходный чекпоинт SmolVLA")
    if not (SIM / "python.bat").is_file():
        raise FileNotFoundError(SIM / "python.bat")
    reserve = dict(ram=7080, vram=4590, disk=1600 + 4 * n, commit=6680)
    if args.video:
        reserve["disk"] += round(300 * n / args.speed)
    print(
        f"SmolVLA {a.checkpoint}, YOLO и шесть опор, 50 × 6, до двух попыток. Сверено файлов {len(files)}."
    )
    mode = "--tumble" if args.tumble else "--sides"
    print(f"Повторить   .\\rabbit-sim.cmd --slots {mode} --begin {args.begin} --count {n}")
    if check_only:
        room = free()
        print("Свободно, МиБ", room)
        if any(room.get(k, 1e9) < v for k, v in reserve.items()):
            print("Для запуска требуется, МиБ", reserve)
        return
    check(**reserve)
    print("Новая серия", folder, flush=True)
    params = ["--demo", split, "--begin", str(args.begin), "--count", str(n), "--name", name]
    invoke("run", name, params, space=True)
    if read(folder / "run.json")["cases"] != scenes:
        raise ValueError("Изменилась расстановка")
    invoke("audit", name, [name], space=True)
    result = read(folder / "checked.json")
    print(
        f"Полный цикл {result['completed']}/{n}, целиком {result['full_cycle']}. Повторов {result['retry']}."
    )
    print("Журнал", folder / "episodes.jsonl")
    print("Сверка входов, прогнозов и команд", folder / "checked.json")
    if args.video:
        rows = (folder / "episodes.jsonl").read_bytes().splitlines()
        indices = [str(i) for i, line in enumerate(rows) if json.loads(line)["scans"]]
        if len(indices) < n:
            print("Сцен без движения после сброса", n - len(indices))
        if not indices:
            return
        if args.tumble:
            print("Ролик начинается с первого такта обзора после падения.")
        invoke(
            "video",
            name,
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
                *indices,
            ],
        )
        print("Видеозапись", OUT.parent / "rabbit-sim-v4-video" / name / "replay.mp4")


def run(args, check_only=False):
    settings, scenes = prepare(args)
    reserve = dict(ram=6510, vram=4280, commit=6260, disk=1500 + args.count * 2)
    points = getattr(args, "slots_points", False)
    if getattr(args, "slots", False):
        reserve.update(ram=6600, vram=4460, commit=6400, disk=1520 + args.count * 3)
    if points:
        reserve.update(ram=6890, vram=4580, commit=6500, disk=1600 + args.count * 4)
    if args.video:
        reserve["disk"] += round(300 * args.count / args.speed)
    if check_only:
        room = free()
        print("Свободно, МиБ", room)
        if any(room.get(k, 1e9) < v for k, v in reserve.items()):
            print("Для запуска требуется, МиБ", reserve)
        return
    check(**reserve)
    temporal = getattr(args, "temporal", False)
    slots = getattr(args, "slots", False)
    name = (
        ("tempo-slots-demo-" if slots else "tempo-demo-" if temporal else "demo-horizon-")
        + datetime.now().strftime("%Y%m%d-%H%M%S")
        + "-"
        + secrets.token_hex(2)
    )
    folder = OUT / name
    print("Новая серия", folder, flush=True)
    options = ["--run", name]
    for k, val in vars(settings).items():
        if k != "scene":
            options.extend(["--" + k, str(val)])
    if args.scene:
        options.extend(["--scene", *map(str, args.scene)])
    invoke("run", name, options, temporal, slots, points)
    if read(folder / "run.json")["cases"] != scenes:
        raise ValueError("Расстановка изменилась")
    invoke("audit", name, [name], temporal, slots, points)
    result = read(folder / "checked.json")
    print(
        f"Цикл полностью выполнен {result['completed']}/{result['n']}. "
        f"Целиком в квадрате с возвратом {result['full_cycle']}. Повторов {result['retry']}."
    )
    print("Журнал", folder / "episodes.jsonl")
    print("Сверка входных кадров и команд", folder / "checked.json")
    if args.video:
        invoke(
            "video",
            name,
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
                *map(str, range(len(scenes))),
            ],
        )
        print("Видеозапись", OUT.parent / "rabbit-sim-v4-video" / name / "replay.mp4")
