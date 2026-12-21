"""Поиск и перенос в виртуальной сцене SO-101. Скрипт не работает с физическими приводами."""

from datetime import datetime
import argparse
import json
from pathlib import Path
import secrets
import subprocess
import sys
from simv4_budget import check, OUT, ROOT


def readiness(args):
    """Проверить текущую установку до загрузки CUDA, без запуска Kit и записи эпизодов."""
    from importlib.metadata import version
    from src.simv4_cases import EXP
    from src.benchmark_sources import matches_source
    from src.simv4_manifest import digest, files
    from simv4_budget import SIM, free
    from types import SimpleNamespace

    selection = json.loads((EXP / "selection-primary.json").read_bytes())
    name = args.checkpoint
    weights = OUT / name / "best.safetensors"
    record = json.loads((OUT / name / "result.json").read_bytes())
    if digest(weights) != record["weights_sha256"]:
        raise ValueError("Изменены веса адаптера")
    base = json.loads((ROOT / "experiments/rabbit-real-v3-sim-v1/setup.json").read_bytes())[
        "policy_bundle"
    ]
    path = ROOT / base["checkpoint"] / "model.safetensors"
    if digest(path) != base["sha256"]:
        raise ValueError("Изменены исходные веса")
    for asset in (
        SIM / "python.bat",
        ROOT / ".cache/backbone/4cde9d208e19519c36917aa170fffc7e381aa0ad/config.json",
    ):
        if not asset.is_file():
            raise FileNotFoundError(asset)
    pinned = name == selection["checkpoint"] and args.vision == selection["vision"]
    manifest = files(
        SimpleNamespace(
            mode="feedback" if args.recover else "learned",
            checkpoint=name,
            vision=args.vision,
            split="sides_demo" if args.sides else "demo",
        )
    )
    if pinned:
        if record["weights_sha256"] != selection["policy_sha256"]:
            raise ValueError("Изменён выбранный адаптер")
        for src, sha in manifest.items():
            if not matches_source(src, sha, selection["files"].get(src)):
                raise ValueError("Изменился файл эксперимента " + src)
    print("Базовая модель", path.relative_to(ROOT))
    print("Адаптер", name, record["weights_sha256"])
    print("Обработка камеры", args.vision)
    if args.online:
        from simv4_graph_service import validate
        from simv4_replay import available

        validate(name)
        if not available():
            print(
                "Для битовой сверки теста с потерей нужен NumPy из .cache/simv4-audit126, см. reproduction.md"
            )
        print("Обзор с ранней остановкой, CUDA Graph и контроль захвата до отпускания")
        print("Множитель времени движения от подхода до ухода", args.scale)
        if args.adaptive:
            from simv4_adaptive import deps, CONFIG

            records = deps(
                SimpleNamespace(**CONFIG, engine="cal", effect=args.effect, split="demo")
            )
            profile = EXP / "adaptive-protocol.json"
            if profile.exists():
                known = json.loads(profile.read_bytes())["files"]
                for k, v in records.items():
                    if not matches_source(k, v, known.get(k)):
                        raise ValueError("Изменился компонент адаптивной серии " + k)
            print("Загружены сведения о компонентах адаптивного режима", len(records))
            print(
                "Модель шести положений, баланс, калибровка по захвату. Условия",
                args.effect,
                args.level,
            )
    print("Сверено файлов с зафиксированным прогоном", len(manifest) if pinned else 0)
    for package in ("torch", "transformers", "lerobot", "safetensors", "numpy", "scipy"):
        print(package, version(package))
    mem = free()
    print("Сейчас доступно, МиБ", mem)
    need = (
        dict(ram=5550, commit=5850, vram=3840, disk=1200)
        if args.online
        else dict(ram=5200, commit=5380, vram=3650, disk=1200)
    )
    if args.adaptive:
        need.update(ram=6950, commit=6210, vram=4420, disk=1600)
    if any(mem.get(k, 1e9) < v for k, v in need.items()):
        print("Для новой симуляции сейчас мало свободной памяти. Проверка файлов пройдена.")
    else:
        print("Проверка файлов и начального запаса памяти пройдена.")


def launch(args):
    from src.simv4_cases import requested_cases
    from types import SimpleNamespace

    if args.scene:
        if args.count != 1:
            raise ValueError("Явная расстановка рассчитана на один эпизод")
        if args.random_field or args.sides:
            raise ValueError("Выберите один способ задания расстановки")
    if args.drop_test:
        args.recover = True
    if args.online and (args.drop_test or args.loss_phase):
        from simv4_replay import available

        if not available():
            raise RuntimeError(
                "Сначала установите NumPy для сверки в .cache/simv4-audit126 по reproduction.md"
            )
    if args.begin is None:
        args.begin = secrets.randbelow(1_000_000 - args.count)
    if (
        args.count < 1
        or args.count > 10000
        or args.begin < 0
        or args.begin + args.count > 1_000_000
    ):
        raise ValueError("Неверное количество или начало серии")
    split = "sides_demo" if args.sides else ("demo_anywhere" if args.random_field else "demo")
    if args.tumble:
        split = "demo_drop"
    cmd = [sys.executable, "-X", "utf8", "-B", "-u"]
    run = "demo-" + datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(2)
    path = OUT / run
    mode = "feedback" if args.recover else "learned"
    choose = requested_cases
    if args.adaptive:
        from simv4_adaptive import scenes

        choose = scenes
    samples = choose(
        SimpleNamespace(split=split, begin=args.begin, count=args.count, scene=args.scene)
    )
    if not (OUT / args.checkpoint / "best.safetensors").is_file():
        raise FileNotFoundError(args.checkpoint)
    if not (ROOT / ".cache/simv4-render/raster_fast.dll").is_file():
        raise FileNotFoundError("Соберите CPU-рендер")
    params = [
        "--run",
        run,
        "--mode",
        mode,
        "--split",
        split,
        "--begin",
        str(args.begin),
        "--count",
        str(args.count),
        "--checkpoint",
        args.checkpoint,
        "--vision",
        args.vision,
        "--snapshots",
        "2",
        "--save-tracks",
    ]
    if args.online:
        params = [
            "--run",
            run,
            "--graph",
            "--split",
            split,
            "--begin",
            str(args.begin),
            "--count",
            str(args.count),
        ]
        if args.adaptive:
            params.remove("--graph")
            params.extend(["--engine", "cal", "--level", args.level, "--effect", args.effect])
        params.extend(["--scale", str(args.scale)])
        if not args.recover:
            params.extend(["--attempts", "1"])
        if args.drop_test:
            params.extend(["--pulse", "transfer"])
        if args.loss_phase:
            params.extend(["--pulse", args.loss_phase])
    elif args.drop_test:
        params.append("--slip")
    if args.scene:
        params.extend(["--scene", *map(str, args.scene)])
    print("SO-101 | PhysX |", args.checkpoint, "|", args.vision, "|", run, flush=True)
    print("Серия", split, "с индекса", args.begin, flush=True)
    repeat = [
        ".\\rabbit-sim.cmd",
        "--begin",
        str(args.begin),
        "--count",
        str(args.count),
        "--checkpoint",
        args.checkpoint,
        "--vision",
        args.vision,
    ]
    if args.scene:
        repeat.extend(["--scene", *map(str, args.scene)])
    if args.random_field:
        repeat.append("--random-field")
    if args.sides:
        repeat.append("--sides")
    if args.online:
        repeat.extend(["--adaptive" if args.adaptive else "--online", "--scale", str(args.scale)])
    if args.adaptive:
        repeat.extend(["--level", args.level, "--effect", args.effect])
    if args.tumble:
        repeat.append("--tumble")
    if args.loss_phase:
        repeat.extend(["--loss-phase", args.loss_phase])
    if args.drop_test:
        repeat.append("--drop-test")
    elif not args.recover:
        repeat.append("--once")
    if args.video:
        repeat.extend(["--video", "--fps", str(args.fps), "--speed", str(args.speed)])
    print("Повторить командой", " ".join(repeat), flush=True)
    print("Журнал", path / "episodes.jsonl", flush=True)
    check(5200, 3650, 1200, commit=5380)
    OUT.mkdir(exist_ok=True, parents=True)

    def call(name, options, log):
        dest = OUT / (run + "-" + log + ".log")
        with dest.open("xb") as stream:
            process = subprocess.Popen(
                cmd + ["scripts/" + name + ".py", *options],
                cwd=ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            try:
                for line in process.stdout:
                    stream.write(line)
                    if line.startswith(
                        (
                            b"EP ",
                            b"FEEDBACK ",
                            b"ONLINE ",
                            b"ADAPTIVE ",
                            b"CLIENT_READY",
                            b"VERIFIED",
                            b"CPU_READY",
                            b"VIDEO",
                        )
                    ):
                        print(line.decode("utf8", "replace").strip(), flush=True)
            finally:
                code = process.wait()
        if code != 0:
            print(
                "\n".join(dest.read_text("utf8", errors="replace").splitlines()[-18:]),
                file=sys.stderr,
            )
            raise RuntimeError("Журнал сбоя " + str(dest))

    if args.adaptive:
        call("simv4_adaptive", params, "physics")
        call("simv4_replay", [run], "audit")
    elif args.online:
        call("simv4_online_run", params, "physics")
        call("simv4_replay", [run], "audit")
    else:
        call("simv4_physx", params, "physics")
        call("simv4_audit", [run, "--check-files"], "audit")
    result = json.loads((path / "result.json").read_bytes())
    assert len(samples) == result["n"]
    print(
        f"Укладок с пересечением {result['success']}/{result['n']}, целиком {result['full']}/{result['n']}"
    )
    if args.online:
        print(
            f"Возврат в обзор {result['returned']}/{result['n']}. Повторный обзор {result['reobserved']}. Успешных перезахватов {result['regrasp']}."
        )
        print("Ракурсы первого обзора и число эпизодов", result["scan_counts"])
    elif args.recover:
        print(
            f"Возврат в обзор {result['returned']}/{result['n']}. Повторных попыток {result['retried']}, из них успешных {result['recovered']}."
        )
    print(
        "Независимая проверка",
        path
        / (
            "adaptive-rgb.json"
            if args.adaptive
            else "online-rgb.json"
            if args.online
            else "audit.json"
        ),
    )
    if args.video:
        records = [json.loads(x) for x in (path / "episodes.jsonl").read_bytes().splitlines()]
        ids = [i for i, r in enumerate(records) if args.tumble or r["outcome"] != "reset_unstable"]
        if not ids:
            print("В этой расстановке фигурка не была неподвижна при старте. См. журнал.")
            return
        video = (
            "simv4_adaptive_video"
            if args.adaptive
            else "simv4_online_video"
            if args.online
            else "simv4_video"
        )
        call(
            video,
            [
                "--run",
                run,
                "--name",
                run,
                "--fps",
                str(args.fps),
                "--speed",
                str(args.speed),
                "--indices",
                *map(str, ids),
            ],
            "video",
        )
        movie = ROOT / "outputs/rabbit-sim-v4-video" / run / "replay.mp4"
        assert movie.exists()
        print("Два ракурса", movie)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--gui",
        action="store_true",
        help="Расставить зайца и цель мышью, запустить один перенос и открыть результат",
    )
    p.add_argument(
        "--gallery",
        action="store_true",
        help="Карта уже выполненных переносов с фильтрами и просмотром траекторий на CPU",
    )
    p.add_argument(
        "--latent",
        action="store_true",
        help="Один прогноз SmolVLA на 546 тактов по 9 RGB и измеренным углам. Без YOLO, IK и подсказок фазы",
    )
    p.add_argument(
        "--review",
        nargs="+",
        metavar="СЕРИЯ",
        help="Просмотр трека из имени серии и необязательного номера с нуля. Совместно с --check только проверяет кадры",
    )
    p.add_argument(
        "--check",
        action="store_true",
        help="Сверить файлы и текущую память, не запускать симуляцию",
    )
    p.add_argument(
        "--online",
        action="store_true",
        help="Ускоренный key4. Остановка после 3, 6 или 9 ракурсов, контроль опускания и возврат",
    )
    p.add_argument(
        "--adaptive",
        action="store_true",
        help="Ускоренный key4 с оценкой положения камеры по изображению пальцев и коррекцией освещения",
    )
    p.add_argument(
        "--direct",
        action="store_true",
        help="Прямая SmolVLA в отдельном секторе с фиксированной целью и видимым зайцем. Без поиска",
    )
    p.add_argument(
        "--sought",
        action="store_true",
        help="Поиск YOLO и прямая SmolVLA в секторе, затем возврат. Цель на прежнем месте",
    )
    p.add_argument(
        "--sought-retry",
        action="store_true",
        help="Как --sought с проверкой удержания по суставам и одним повторным поиском при потере",
    )
    p.add_argument(
        "--horizon",
        action="store_true",
        help="Поиск на всём коврике и SmolVLA с памятью обзора. Каждые 10 тактов новая последовательность из 50 команд",
    )
    p.add_argument(
        "--temporal",
        action="store_true",
        help="Те же 50 команд с объединением перекрывающихся прогнозов",
    )
    p.add_argument(
        "--slots",
        action="store_true",
        help="50 команд с отдельным кодом времени для каждой позиции",
    )
    p.add_argument(
        "--slots-live",
        action="store_true",
        help="Остановить обзор после 3, 6 или 9 ракурсов. Самокалибровка и SmolVLA 50 × 6",
    )
    p.add_argument(
        "--clearance",
        action="store_true",
        help="Коврик с отступом от плеча и новыми ракурсами. X 80…380, Y −189,2091…230,7909 мм",
    )
    p.add_argument(
        "--slots-tuned",
        action="store_true",
        help="Те же 50 команд после дообучения у кромки, по результатам отдельного отбора на разработке",
    )
    p.add_argument(
        "--slots-points",
        action="store_true",
        help="Те же 50 команд с поиском по выученным ориентирам вместо калиброванного локализатора",
    )
    p.add_argument(
        "--eye",
        action="store_true",
        help="SmolVLA с обучаемыми ориентирами из запястных RGB. Без передачи позы объекта",
    )
    p.add_argument(
        "--effect",
        choices=("clean", "light", "camera", "combined", "noise", "translate", "rotate"),
        help="Возмущения запястной камеры в адаптивном режиме. По умолчанию clean",
    )
    p.add_argument(
        "--level", choices=("mild", "strong"), help="Величина изменений камеры, по умолчанию mild"
    )
    p.add_argument("--count", type=int, default=1, help="Количество новых симуляций")
    p.add_argument("--begin", type=int, help="Для повторения укажите индекс первого эпизода")
    p.add_argument(
        "--scene",
        type=float,
        nargs=5,
        metavar=("X_MM", "Y_MM", "YAW_DEG", "GOAL_X_MM", "GOAL_Y_MM"),
        help="Центр фигурки на коврике, угол вокруг вертикали, центр квадрата. Система координат USD",
    )
    poses = p.add_mutually_exclusive_group()
    poses.add_argument(
        "--random-field",
        action="store_true",
        help="До самых краёв с учётом размера повёрнутой фигурки",
    )
    poses.add_argument(
        "--sides", action="store_true", help="Цикл по четырём наблюдавшимся положениям покоя"
    )
    poses.add_argument(
        "--tumble",
        action="store_true",
        help="Сначала дать фигурке упасть в произвольной ориентации. По умолчанию --adaptive, можно совместить с --slots",
    )
    from simv4_budget import VISION

    p.add_argument(
        "--vision", choices=VISION, default="yolo-gpu-retry-aim", help="Обработка запястной камеры"
    )
    p.add_argument(
        "--checkpoint", default="key4", help="Каталог адаптера SmolVLA внутри outputs/rabbit-sim-v4"
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--recover",
        action="store_true",
        default=True,
        help="Проверка удержания, один перезахват и возврат (по умолчанию)",
    )
    mode.add_argument(
        "--once",
        dest="recover",
        action="store_false",
        help="Один перенос, без повтора. При --online возврат сохраняется",
    )
    mode.add_argument(
        "--loss-phase",
        choices=["lift", "transfer", "late", "lower", "release"],
        help="Проверить потерю при подъёме, в пути или в конце движения. Включает --online",
    )
    mode.add_argument(
        "--drop-test",
        action="store_true",
        help="Намеренно приоткрыть пальцы при первом переносе в симуляции",
    )
    p.add_argument("--video", action="store_true", help="Сохранить двухракурсный MP4")
    p.add_argument("--speed", type=float, default=2.0, help="Скорость повтора")
    p.add_argument(
        "--scale",
        type=float,
        help="Множитель времени подхода и переноса в --online, от 0.55 до 1.3. Меньше означает быстрее. Скорость видео задаётся отдельно.",
    )
    p.add_argument("--fps", type=int, default=24)
    args = p.parse_args()
    if args.gallery:
        if len(sys.argv) != 2:
            p.error("Укажите только --gallery. Группу и расстановку можно выбрать в окне.")
        from simv4_gallery import main as gallery

        return gallery()
    if args.review:
        if len(args.review) > 2 or len(sys.argv) != len(args.review) + 2 + int(args.check):
            p.error("Для просмотра используйте --review имя_серии [номер_или_id] [--check]")
        if args.review[0].startswith("tempo-clearance-"):
            from simv4_clearance_video import open_review
        else:
            from simv4_review import open_review
        return open_review(*args.review, verify_only=args.check)
    if args.gui:
        if len(sys.argv) != 2:
            p.error("Укажите только --gui. Остальные параметры задаются в окне.")
        from simv4_gui import main as panel

        return panel()
    if args.sought and args.sought_retry:
        p.error("Выберите один из режимов --sought и --sought-retry")
    if args.sought_retry:
        args.sought = True
    if args.tumble and args.scene:
        p.error("Укажите либо --tumble, либо --scene")
    if args.latent:
        if (
            any(
                (
                    args.direct,
                    args.sought,
                    args.online,
                    args.adaptive,
                    args.eye,
                    args.horizon,
                    args.temporal,
                    args.slots,
                    args.slots_points,
                    args.slots_tuned,
                    args.slots_live,
                    args.tumble,
                    args.sides,
                    args.clearance,
                    args.effect,
                    args.level,
                    args.loss_phase,
                    args.drop_test,
                )
            )
            or args.scale is not None
            or args.checkpoint != "key4"
            or args.vision != "yolo-gpu-retry-aim"
            or not 1 <= args.fps <= 30
            or not 0.1 <= args.speed <= 12
        ):
            p.error(
                "Для --latent доступны --scene, --count, --begin, --random-field, --video, --speed, --fps, --once, --check"
            )
        from simv4_latent_demo import run

        return run(args, check_only=args.check)
    if args.clearance:
        if (
            any(
                (
                    args.direct,
                    args.sought,
                    args.online,
                    args.adaptive,
                    args.eye,
                    args.horizon,
                    args.temporal,
                    args.slots,
                    args.slots_points,
                    args.slots_tuned,
                    args.slots_live,
                    args.tumble,
                    args.sides,
                    args.effect,
                    args.level,
                    args.loss_phase,
                    args.drop_test,
                )
            )
            or args.scale is not None
            or args.checkpoint != "key4"
            or args.vision != "yolo-gpu-retry-aim"
        ):
            p.error(
                "Для --clearance доступны --scene, --count, --begin, --random-field, --video, --speed, --fps, --once, --check"
            )
        from simv4_clearance_demo import run

        return run(args, check_only=args.check)
    if args.slots_live:
        if (
            any(
                (
                    args.direct,
                    args.sought,
                    args.online,
                    args.adaptive,
                    args.eye,
                    args.horizon,
                    args.temporal,
                    args.slots,
                    args.slots_points,
                    args.slots_tuned,
                    args.sides,
                    args.level,
                    args.loss_phase,
                    args.drop_test,
                )
            )
            or args.scale is not None
            or not args.recover
            or args.checkpoint != "key4"
            or args.effect not in (None, "clean", "camera", "combined")
            or args.vision != "yolo-gpu-retry-aim"
            or not 1 <= args.fps <= 30
            or not 0.1 <= args.speed <= 12
        ):
            p.error(
                "Для --slots-live доступны --scene, --tumble, --effect clean|camera|combined, --count, --begin, --random-field, --video, --speed, --fps, --check"
            )
        from simv4_horizon_demo import run_live

        return run_live(args, check_only=args.check)
    if args.slots and (args.tumble or args.sides):
        if (
            any(
                (
                    args.direct,
                    args.sought,
                    args.online,
                    args.adaptive,
                    args.eye,
                    args.horizon,
                    args.temporal,
                    args.slots_points,
                    args.slots_tuned,
                    args.effect,
                    args.level,
                    args.loss_phase,
                    args.drop_test,
                    args.scene,
                )
            )
            or args.scale is not None
            or not args.recover
            or args.checkpoint != "key4"
            or args.vision != "yolo-gpu-retry-aim"
            or not 1 <= args.fps <= 30
            or not 0.1 <= args.speed <= 12
        ):
            p.error(
                "Для --slots с --tumble или --sides доступны --count, --begin, --video, --speed, --fps, --check"
            )
        from simv4_horizon_demo import run_space

        return run_space(args, check_only=args.check)
    if args.tumble or args.effect or args.level:
        args.adaptive = True
    if args.adaptive:
        args.online = True
    args.effect = args.effect or "clean"
    args.level = args.level or "mild"
    if args.loss_phase:
        args.online = True
    if not 1 <= args.fps <= 30 or not 0.1 <= args.speed <= 12:
        p.error("Укажите от 1 до 30 fps и скорость от 0,1 до 12")
    if (
        sum(
            (args.eye, args.horizon, args.temporal, args.slots, args.slots_points, args.slots_tuned)
        )
        > 1
    ):
        p.error(
            "Выберите один из --eye, --horizon, --temporal, --slots, --slots-points и --slots-tuned"
        )
    if args.slots_points or args.slots_tuned:
        args.slots = True
    if args.eye:
        if (
            args.direct
            or args.sought
            or args.online
            or args.sides
            or args.drop_test
            or args.scale is not None
            or args.checkpoint != "key4"
            or args.vision != "yolo-gpu-retry-aim"
            or not args.recover
        ):
            p.error(
                "Для --eye доступны --count, --begin, --scene, --random-field, --video, --speed, --fps, --check"
            )
        from simv4_eye_demo import run

        return run(args, check_only=args.check)
    if args.horizon or args.temporal or args.slots:
        if (
            args.direct
            or args.sought
            or args.online
            or args.sides
            or args.drop_test
            or args.scale is not None
            or args.checkpoint != "key4"
            or args.vision != "yolo-gpu-retry-aim"
        ):
            p.error(
                "Для --horizon доступны --count, --begin, --scene, --random-field, --once, --video, --speed, --fps, --check"
            )
        from simv4_horizon_demo import run

        return run(args, check_only=args.check)
    if args.direct or args.sought:
        if (
            (args.scene and args.direct)
            or (args.direct and args.sought)
            or args.online
            or args.sides
            or args.random_field
            or args.drop_test
            or args.scale is not None
            or args.checkpoint != "key4"
            or args.vision != "yolo-gpu-retry-aim"
            or not args.recover
        ):
            p.error(
                "Для --direct, --sought и --sought-retry доступны --begin, --count, --video, --speed, --fps и --check. Для режимов с поиском также --scene."
            )
        if args.sought_retry:
            from simv4_sought_retry_demo import run
        elif args.sought:
            from simv4_sought_demo import run
        else:
            from simv4_direct_demo import run
        return run(args, check_only=args.check)
    if args.scale is not None and not args.online:
        p.error("Параметр --scale доступен с --online или --loss-phase")
    if args.scale is None:
        profile = ROOT / "experiments/rabbit-sim-v4/online-selection.json"
        args.scale = (
            float(json.loads(profile.read_bytes())["scale"])
            if args.online and profile.exists()
            else 1.0
        )
    if not 0.55 <= args.scale <= 1.3:
        p.error("Допустимый --scale от 0.55 до 1.3")
    if args.online and (args.checkpoint != "key4" or args.vision != "yolo-gpu-retry-aim"):
        p.error("Проверенный CUDA Graph рассчитан на key4 с yolo-gpu-retry-aim")
    if args.checkpoint != Path(args.checkpoint).name or args.checkpoint in (".", ".."):
        p.error("Ожидалось имя локального чекпоинта")
    if args.check:
        readiness(args)
    else:
        launch(args)


if __name__ == "__main__":
    main()
