"""Автономные проверки или полный набор с локальными весами, USD и записями."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
TESTS = ROOT / "tests"
# Для этого набора достаточно requirements-review.txt и файлов текущей ревизии.
PORTABLE = (
    "benchmark_sources",
    "rabbit_metrics",
    "rabbit_placement",
    "rabbit_rollouts",
    "rabbit_search",
    "rabbit_sim",
    "rabbit_v3",
    "simv4_ablate",
    "simv4_carry",
    "simv4_contact_loss",
    "simv4_disturb",
    "simv4_feedback",
    "simv4_horizon",
    "simv4_online",
    "simv4_pairs",
    "simv4_report",
    "simv4_slot_clock",
    "simv4_slots_slip",
    "simv4_slots_slip_memory",
    "simv4_temporal",
    "simv4_tumble",
    "teleop_align",
)


def local():
    """Изолировать нативные библиотеки, пиковую память и ограничения Windows Job между тестами."""
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        map(str, (ROOT, ROOT / "scripts", ROOT / ".cache/simv4-extra"))
    )
    failures = []
    for path in sorted(TESTS.glob("test_*.py")):
        print(path.name, flush=True)
        command = [sys.executable, "-B", "-X", "utf8"]
        if path.stem == "test_simv4_isaac_horizon_wide":
            # Только при отдельном запуске модуль проверяет вложенные Windows Job.
            command.append(str(path))
        else:
            command.extend(["-m", "unittest", "discover", "-s", "tests", "-p", path.name])
        if subprocess.run(command, cwd=ROOT, env=env).returncode:
            failures.append(path.name)
    if failures:
        print("Ошибки в модулях", ", ".join(failures), file=sys.stderr)
    return int(bool(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", action="store_true", help="Все модули на подготовленной машине")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Запустите без -O")
    os.chdir(ROOT)
    if args.local:
        return local()
    sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(TESTS)]
    names = [f"test_{name}" for name in PORTABLE]
    suite = unittest.defaultTestLoader.loadTestsFromNames(names)
    result = unittest.TextTestRunner(buffer=True).run(suite)
    return int(not result.wasSuccessful())


if __name__ == "__main__":
    raise SystemExit(main())
