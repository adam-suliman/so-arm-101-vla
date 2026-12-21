"""SO-101 and NVIDIA ASPIRE. Defaults to a local replay without hardware or inference."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys

from real import codex_profiles as profiles

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs/real"


def parser():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--check",
        action="store_true",
        help="Повторить решения по записям, только стандартная библиотека",
    )
    mode.add_argument(
        "--check-cap",
        action="store_true",
        help="Повторить решения через NVlabs и два канала MCP, без модели",
    )
    mode.add_argument(
        "--list-models",
        action="store_true",
        help="Показать доступные модели Codex с поддержкой изображений",
    )
    mode.add_argument(
        "--show-config", action="store_true", help="Показать параметры всех трёх этапов"
    )
    mode.add_argument(
        "--ready",
        action="store_true",
        help="Проверить локальные зависимости стенда без USB и запросов к модели",
    )
    mode.add_argument(
        "--plan", action="store_true", help="Измерения и запрос к модели, без команд движения"
    )
    mode.add_argument(
        "--run", action="store_true", help="Проверка, затем один физический эпизод под наблюдением"
    )
    mode.add_argument(
        "--review", metavar="EPISODE", help="Повторить разбор локального эпизода без движения"
    )
    mode.add_argument(
        "--stop", action="store_true", help="Записать сигнал STOP. Сигнал сохраняется после выхода"
    )
    p.add_argument(
        "--continuous", action="store_true", help="Серия под наблюдением, только с --run"
    )
    p.add_argument(
        "--no-learn", action="store_true", help="Пропустить эволюцию после разбора, только с --run"
    )
    p.add_argument("--overhead", type=int, metavar="ID", help="Отдельная верхняя камера DirectShow")
    p.add_argument(
        "--grana-port", type=int, metavar="PORT", help="Необязательный локальный сервер Grana"
    )
    profiles.options(p)
    return p


@contextmanager
def owner():
    """Keep launchers from racing on the USB bus, journal or mutable skill library."""
    import msvcrt

    RUNS.mkdir(parents=True, exist_ok=True)
    with (RUNS / "launcher.lock").open("a+b") as f:
        f.seek(0)
        try:
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise RuntimeError("Стенд занят другим процессом ASPIRE") from exc
        yield


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if (args.continuous or args.no_learn) and not args.run:
        p.error("--continuous и --no-learn требуют --run")
    if args.stop:
        RUNS.mkdir(parents=True, exist_ok=True)
        (RUNS / "STOP").touch()
        print("Записан STOP", RUNS / "STOP")
        return 0
    if args.overhead is not None or args.grana_port is not None:
        if not (args.plan or args.run):
            p.error("Дополнительные наблюдатели доступны только с --plan или --run")
        if args.overhead is not None and args.overhead < 0:
            p.error("Индекс камеры должен быть неотрицательным")
        if args.grana_port is not None and not 1 <= args.grana_port <= 65535:
            p.error("Недопустимый порт Grana")
    live = args.run or args.plan or args.ready or args.review is not None
    if not (live or args.list_models or args.show_config):
        if profiles.customized(args):
            p.error("Выберите режим. Для проверки параметров используйте --show-config")
        from replay import replay

        replay(native=args.check_cap)
        return 0
    try:
        models = profiles.catalog()
        if args.list_models:
            profiles.list_models(models)
            return 0
        settings = profiles.resolve(args, models, base="astra", cap=True)
    except ValueError as exc:
        p.error(str(exc))
    if args.show_config:
        print(json.dumps(settings, ensure_ascii=False, indent=2))
        return 0
    if os.name != "nt":
        p.error("Стенд и Codex CLI настроены под Windows. Доступны --check и --check-cap")
    env = os.environ.copy()
    env[profiles.SETTINGS_ENV] = json.dumps(settings, sort_keys=True)
    env["ASPIRE_CODEX_PROFILE"] = "astra"
    for key, value in [("ASPIRE_OVERHEAD", args.overhead), ("ASPIRE_GRANA_PORT", args.grana_port)]:
        env.pop(key, None)
        if value is not None:
            env[key] = str(value)
    env["ASPIRE_NO_LEARN"] = "1" if args.no_learn else "0"
    command = [sys.executable, "-B", "-X", "utf8", "-u", str(ROOT / "real/astra.py")]
    if args.review is not None:
        command += ["--review", args.review]
    elif args.ready:
        command += ["--ready"]
    elif args.plan:
        command += ["--plan"]
    elif args.run:
        command += ["--run"]
        if args.continuous:
            command += ["--continuous"]
    else:
        p.error("Укажите режим работы")
    with owner():
        return subprocess.call(command, cwd=ROOT / "real", env=env)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (Exception, KeyboardInterrupt) as exc:
        print("ASPIRE ·", str(exc) or type(exc).__name__, file=sys.stderr)
        raise SystemExit(1) from None
