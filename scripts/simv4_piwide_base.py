"""Изолированные пути эксперимента π. Только симуляция, без доступа к механике."""

from __future__ import annotations
from pathlib import Path
import ctypes
import hashlib
import json
import os
import sys
import time
from simv4_budget import ROOT, OUT as ORIGINAL, free as gpu_free

if "--kit" in sys.argv:
    # В изолированной среде Kit пакет загрузки моделей не требуется.
    CACHE = ROOT / ".cache/simv4-pi"
    SHA = PI0_SHA = TOKEN_SHA = None
    SIZE = PI0_SIZE = 0
else:
    from simv4_pi_fetch import CACHE, SHA, PI0_SHA, SIZE, PI0_SIZE, TOKEN_SHA as TOKEN_SHA

OUT = ORIGINAL.parent / "rabbit-sim-v4-piwide"
EXP = ROOT / "experiments/rabbit-sim-v4-piwide"
SELECTION = ROOT / "experiments/rabbit-sim-v4/selection-primary.json"
SETUP = json.loads((ROOT / "configs/sim_rabbit_vla_smooth.json").read_bytes())
CELL = json.loads((ROOT / "configs/sim_workcell.json").read_bytes())
ORIGINAL_TASK = CELL["task_instruction"]
BEGIN = 610000
COUNTS = {"pilot": 4, "dev": 64, "test": 128}
KEY = "key4"
VISION = "yolo-gpu-retry-aim"
TRAIN = 256
TRAIN_SEED = 612059
RNG = 612060
MODELS = {
    "pi0": (CACHE / "pi0/model.safetensors", PI0_SIZE, PI0_SHA),
    "pi05": (CACHE / "model.safetensors", SIZE, SHA),
}
STAGES = ("train", "pilot", "dev", "test")
LOCK = EXP / "holdout.json"
MIN_FREE = 1750
MAX_PRIVATE = 5100
MAX_VRAM = 4300

sys.path.insert(0, str(ROOT))
if "--kit" not in sys.argv:
    sys.path.append(str(ROOT / ".cache/simv4-extra"))
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "TBB_NUM_THREADS"):
    os.environ[key] = "1"
os.environ.update(SIMV4_RTX_WHITE="0", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")


def need(cond, detail="Проверка не пройдена"):
    if not cond:
        raise ValueError(str(detail))


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fingerprint(obj):
    return hashlib.sha256(
        json.dumps(
            obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf8")
    ).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def save(path, data, replace=False):
    actual = Path(path)
    actual.parent.mkdir(parents=True, exist_ok=True)
    tmp = actual.with_suffix(actual.suffix + ".part")
    tmp.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8"
    )
    if not replace:
        need(not actual.exists(), actual)
    tmp.replace(actual)


def save_npz(path, **arrays):
    import numpy as np

    actual = Path(path)
    actual.parent.mkdir(parents=True, exist_ok=True)
    temp = actual.with_suffix(".tmp")
    with temp.open("wb") as file:
        np.savez(file, **arrays)
    temp.replace(actual)


class Memory(ctypes.Structure):
    _fields_ = [("size", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [
        (k, ctypes.c_uint64) for k in ("total", "avail", "limit", "commit", "v", "vfree", "extra")
    ]


def memory():
    import psutil

    info = psutil.Process().memory_info()
    m = Memory()
    m.size = ctypes.sizeof(m)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
        raise OSError("GlobalMemoryStatusEx")
    return dict(
        free_mib=m.avail // 2**20,
        commit_mib=m.commit // 2**20,
        private_mib=info.private // 2**20,
        peak_private_mib=info.peak_pagefile // 2**20,
        peak_rss_mib=info.peak_wset // 2**20,
    )


def reserve(extra=0, minimum=MIN_FREE, max_private=MAX_PRIVATE):
    until = os.environ.get("PIWIDE_CPU_UNTIL")
    if until and time.time() >= float(until) - 2.0:
        print("PIWIDE_PAUSE CPU slot finished", flush=True)
        raise SystemExit(71)
    halt = os.environ.get("PIWIDE_HOST_PAUSE")
    if halt and Path(halt).exists():
        raise MemoryError("Приостановка на границе блока по запросу мониторинга")
    m = memory()
    if (
        min(m["free_mib"], m["commit_mib"]) < minimum + extra
        or m["private_mib"] + extra > max_private
        or m["peak_private_mib"] > max_private
    ):
        raise MemoryError(f"Стоп перед резервированием {extra} МиБ, {m}")
    return m


def light():
    return reserve(0, 2700, 225)


def preflight(commit=6800, vram=5800, disk=7300, ram=6000):
    d = gpu_free()
    need(
        d["commit"] >= commit and d["vram"] >= vram and d["disk"] >= disk and d["ram"] >= ram,
        f"Недостаточно ресурсов. Нужны commit {commit}, RAM {ram}, VRAM {vram}, disk {disk} МиБ. Доступно {d}",
    )
    print("PIWIDE_CHECK", d, flush=True)
    return d


def gpu_setup(cap):
    need(1200 <= cap <= MAX_VRAM, "Предел VRAM")
    start = preflight()
    configure = dict(precision="bfloat16", gpu_budget=cap, initial=start)
    if not (CACHE / "deps/sentencepiece").exists():
        raise FileNotFoundError("Нет отдельного пакета SentencePiece")
    import torch

    reserve(540)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    need(
        torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        "Для этого прогона требуется BF16",
    )
    free, total = torch.cuda.mem_get_info()
    need(free >= 2**20 * (cap + 1100), "Изменился объём свободной VRAM")
    torch.cuda.set_per_process_memory_fraction(cap * 2**20 / total, 0)
    torch.manual_seed(RNG)
    torch.backends.cuda.matmul.allow_tf32 = False
    configure.update(
        torch=torch.__version__,
        card=torch.cuda.get_device_name(),
        cuda=torch.version.cuda,
        after_context=reserve(210),
    )
    print("PIWIDE_CONTEXT", configure, flush=True)
    return torch, configure


def device_memory(torch, extra=0, margin=1250):
    host = reserve(extra)
    free, _ = torch.cuda.mem_get_info()
    gpu = dict(
        vram_mib=free // 2**20,
        peak_cuda_mib=torch.cuda.max_memory_reserved() // 2**20,
        allocated_mib=torch.cuda.memory_allocated() // 2**20,
        reserved_mib=torch.cuda.memory_reserved() // 2**20,
    )
    if gpu["vram_mib"] < margin or gpu["peak_cuda_mib"] > MAX_VRAM:
        raise MemoryError("Исчерпан выделенный запас VRAM " + str(gpu))
    return dict(**host, **gpu)


def header(path):
    with Path(path).open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        need(0 < n < 1_000_000, "Заголовок safetensors")
        index = json.loads(f.read(n))
    index.pop("__metadata__", None)
    return 8 + n, index


def weights(tag, verify=True):
    path, n, digest = MODELS[tag]
    need(path.stat().st_size == n, path)
    if verify:
        need(sha(path) == digest, path)
    return path


def selection():
    spec = read(SELECTION)
    need(spec["checkpoint"] == KEY and spec["vision"] == VISION, "Изменена версия ориентира")
    need(sha(ORIGINAL / KEY / "best.safetensors") == spec["policy_sha256"], KEY)
    return spec


def split(stage):
    need(stage in COUNTS, "Неизвестная серия")
    if stage == "test":
        need(LOCK.exists(), "До фиксации выбора тест не открывается")
    return dict(
        split="train_anywhere" if stage == "pilot" else stage + "_anywhere",
        begin=BEGIN + 500 if stage == "pilot" else BEGIN,
        count=COUNTS[stage],
    )


def source(stage):
    need(stage in STAGES, stage)
    if stage == "test":
        need(LOCK.exists(), "Проверка закрыта")
    return OUT / stage / "input"


def cached(tag, stage):
    need(stage in STAGES and tag in MODELS)
    return OUT / tag / "cache" / stage


def inputs(stage):
    folder = source(stage)
    spec = read(folder / "index.json")
    need(spec["stage"] == stage and spec["schema"] == "piwide-input-v1", stage)
    need(spec["task"] == ORIGINAL_TASK, stage)
    need(all(q["key"] == f"{i:04d}" for i, q in enumerate(spec["rows"])), stage)
    return folder, spec


def batch(folder, spec, indices, images=True):
    import numpy as np

    rows = []
    for i in indices:
        row = spec["rows"][int(i)]
        path = folder / (row["key"] + ".npz")
        need(sha(path) == row["sha256"], path)
        with np.load(path, allow_pickle=False) as z:
            need(set(z.files) == {"q_rad", "rgb", "x"}, path)
            rows.append({k: z[k] for k in (z.files if images else ("q_rad", "x"))})
    return {k: np.stack([r[k] for r in rows]) for k in rows[0]}


def log(event, **extra):
    print(
        json.dumps(
            dict(event=event, utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **extra),
            ensure_ascii=False,
            allow_nan=False,
        ),
        flush=True,
    )
