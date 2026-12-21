"""Проверить наличие и хеши ресурсов для запуска slots-4 в PhysX без импорта CUDA и Kit."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
RELEASE = EXP / "rabbit-sim-v4/release"


def assets():
    """Обязательные файлы опубликованного примера. None означает только проверку наличия."""
    demo = json.loads((RELEASE / "demo.json").read_bytes())
    files = dict(demo["input_files_sha256"])
    files.update(json.loads((RELEASE / "runtime.json").read_bytes()))
    backbone = json.loads((EXP / "rabbit-search-v1/backbone.json").read_bytes())
    for entry in backbone["files"]:
        if entry["path"] != "model.safetensors":  # Веса VLM уже включены в real-v3.
            files[f".cache/backbone/{backbone['revision']}/{entry['path']}"] = entry["sha256"]
    files[".cache/isaac/sim/python.bat"] = None
    files[".cache/policy-env/Scripts/python.exe"] = None
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="Корень проверяемой установки")
    args = parser.parse_args()
    missing, changed = [], []
    files = assets()
    for name, expected in sorted(files.items()):
        path = args.root / name
        if not path.is_file():
            missing.append(name)
        elif expected:
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    changed.append(name)
    for title, names in (("Отсутствуют", missing), ("Другая версия", changed)):
        if names:
            print(title, *names, sep="\n  ")
    print(f"Всего {len(files)}, отсутствуют {len(missing)}, отличаются {len(changed)}.")
    return int(bool(missing or changed))


if __name__ == "__main__":
    sys.exit(main())
