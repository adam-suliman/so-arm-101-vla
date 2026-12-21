"""Быстрые тесты симулятора по модулям с независимыми пиками памяти. Без обучения и запуска Isaac."""

from simv4_budget import check, ROOT
import argparse
import subprocess
import sys
import re
import time


def run(pattern):
    check(3200, 0, 256, commit=2620)
    modules = sorted((ROOT / "tests").glob(pattern))
    if not modules or not __debug__:
        raise ValueError(pattern)
    start = time.perf_counter()
    n = 0
    for f in modules:
        if not re.fullmatch("test_simv4_[a-z0-9_]+.py", f.name):
            raise ValueError(f)
        sys.stdout.write(f.stem + " ")
        sys.stdout.flush()
        out = subprocess.run(
            [
                sys.executable,
                "-X",
                "utf8",
                "-B",
                "-m",
                "unittest",
                "discover",
                "-s",
                "tests",
                "-p",
                f.name,
            ],
            cwd=ROOT,
            stderr=subprocess.STDOUT,
            stdout=subprocess.PIPE,
        )
        message = out.stdout.decode("utf8", errors="replace")
        match = re.search(r"Ran (\d+) tests? in ([\d.]+)s", message)
        if out.returncode or not match or "OK" not in message:
            print(message, flush=True)
            raise RuntimeError(f.name)
        print("ok", match.group(1), match.group(2), flush=True)
        n += int(match.group(1))
    print(
        "PASSED",
        n,
        "tests in",
        len(modules),
        "modules",
        round(time.perf_counter() - start, 3),
        "seconds",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pattern", default="test_simv4_*.py")
    run(parser.parse_args().pattern)
