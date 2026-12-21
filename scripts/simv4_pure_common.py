"""Shared manifests for the sensor-only recurrent simulation experiment."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import sys

from simv4_budget import ROOT, OUT, check as check, free

sys.path.insert(0, str(ROOT))
if "--kit" not in sys.argv:
    sys.path.append(str(ROOT / ".cache/simv4-extra"))

HERE = Path(__file__).resolve().parent
EXP = ROOT / "experiments/rabbit-sim-v4-pure"
PLAN = EXP / "protocol.json"
LOCK = EXP / "choice.json"
BASE = ROOT / "experiments/rabbit-real-v3-sim-v1/setup.json"
SENSOR = OUT / "marksnet2/best.safetensors"
SENSOR_SHA = "279ba8516319db13bd82a5d7b9ea5f26a3092ef610a1e8938f0ddd099482566e"
CHUNK = 50
STRIDE = 30
LIMIT = 36  # timeout, never an input or a successful stop
WIDTH = 256
DESCRIPTOR = 73
INSTRUCTION = "Pick up the rabbit figure and place it on the white square."
SCHEMA = "simv4-pure-1"


def read(path):
    return json.loads(path.read_bytes())


def write(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x", encoding="utf8") as stream:
        json.dump(obj, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def seal(path, obj):
    if path.exists():
        assert obj == read(path), path
    else:
        write(path, obj)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def code_hash(*suffixes):
    files = [HERE / ("simv4_pure" + name + ".py") for name in suffixes]
    return hashes(files)


def hashes(files):
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in files}


def verify(files):
    for key, expected in files.items():
        if sha(ROOT / key) != expected:
            raise ValueError("Поменялась зависимость " + key)


def directory(name):
    if not re.fullmatch(r"pure-[a-z0-9-]{1,56}", name):
        raise ValueError("Требуется уникальное имя pure-...")
    return OUT / name


def guard(commit=1050, ram=1600, vram=1180):
    room = free()
    if room["ram"] < ram or room.get("commit", 1e6) < commit or room["vram"] < vram:
        raise MemoryError(f"Недостаточно запаса во время расчёта {room}")
    return room


def require_asserts():
    if not __debug__:
        raise RuntimeError("Запускайте без -O, проверки обязательны")


def slots():
    assert sha(SENSOR) == SENSOR_SHA
    source = read(BASE)["policy_bundle"]
    assert sha(ROOT / source["checkpoint"] / "model.safetensors") == source["sha256"]
    return source["sha256"]
