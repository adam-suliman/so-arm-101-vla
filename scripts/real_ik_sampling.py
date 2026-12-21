"""Один повтор после переноса. Ни на одном шаге не имитирует подтверждение оператора."""

import argparse
from pathlib import Path
import subprocess
import sys

from real_ik_preview import main as preview


def run(stage, source=None):
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-X",
            "utf8",
            "-u",
            Path(__file__).with_name("real_ik_pilot.py"),
            "--stage",
            stage,
            "--run",
            *(["--source", source] if source else []),
        ],
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run", action="store_true", help="Включить отдельные окна с ручным удержанием"
    )
    parser.add_argument(
        "--at-pick", action="store_true", help="Начинать с раскладки, рука уже в обзоре"
    )
    parser.add_argument("--source", help="Предыдущая завершённая укладка")
    parser.add_argument(
        "--retract", action="store_true", help="Восстановление из проверенной позы в центре"
    )
    parser.add_argument("--center", action="store_true", help="Завершить возврат из центра")
    parser.add_argument(
        "--retry", action="store_true", help="Отменённый подход, предмет ещё не трогали"
    )
    args = parser.parse_args()
    if args.run and args.retry:
        run("retry", args.source)
        run("pick")
        return
    if args.run and not args.at_pick:
        run("center" if args.center else "retract" if args.retract else "ready", args.source)
    print("CAMERA_ONLY", flush=True)
    if preview(next_check=args.run) and args.run:
        print("NEW_TRIAL", flush=True)
        run("pick")
    else:
        print("CAMERA_CLOSED", flush=True)


if __name__ == "__main__":
    main()
