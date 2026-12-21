"""Сверка с тем же NumPy, что у Isaac Sim. Не изменяет численное окружение процесса управления."""

import argparse
import json
import re
from pathlib import Path
import sys
from simv4_budget import check, ROOT, OUT

NUMPY126 = ROOT / ".cache/simv4-audit126"


def available():
    return (NUMPY126 / "numpy/__init__.py").is_file() and (
        NUMPY126 / "numpy-1.26.0.dist-info"
    ).exists()


def main():
    if not __debug__:
        raise RuntimeError("Нужны проверки Python")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+")
    a = p.parse_args()
    check(1950, 0, 157, commit=1680)
    jobs = []
    for name in a.runs:
        if not re.fullmatch("[A-Za-z0-9_-]+", name):
            p.error("Укажите имя каталога серии")
        run = json.loads((OUT / name / "run.json").read_bytes())
        if run.get("schema") not in ("adaptive-1", "online-1"):
            p.error("Нужна серия --online или --adaptive")
        jobs.append((name, run["schema"], run["args"]["pulse"]))
    if any(j[2] != "none" for j in jobs):
        if not available():
            raise RuntimeError(
                "Для битовой сверки треков с потерей установите .cache/simv4-audit126 по reproduction.md"
            )
        if "numpy" in sys.modules:
            raise RuntimeError("Запустите в отдельном процессе")
        sys.path.insert(0, str(NUMPY126))
        import numpy as np

        assert np.__version__ == "1.26.0" and Path(np.__file__).resolve().is_relative_to(
            NUMPY126.resolve()
        )
        print("Isaac Sim replay | NumPy", np.__version__, flush=True)
    from simv4_adaptive_audit import audit as adaptive
    from simv4_online_audit import audit as online

    for name, schema, _ in jobs:
        if schema == "adaptive-1":
            adaptive(name)
        else:
            online(name, True)


if __name__ == "__main__":
    main()
