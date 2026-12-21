"""Исторические кадры RTX → key4 → свежий CPU PhysX. Только диагностика без обучения."""

from __future__ import annotations

import argparse
import ctypes
import os
from pathlib import Path
import re
import sys

from simv4_budget import ROOT, check, kit

BASE = ROOT / "outputs/rabbit-sim-v4-isaac"
SCRIPT = Path(__file__).resolve()
CPU = {"reset", "replay"}


def guard():
    """Лёгкие стадии. Только CPU, без nvidia-smi и импортов среды Isaac."""
    import psutil

    m = psutil.Process().memory_info()
    peak = max(m.rss, getattr(m, "peak_wset", 0), getattr(m, "peak_pagefile", 0)) // 2**20
    free = psutil.virtual_memory().available // 2**20
    if os.name == "nt":
        info = (ctypes.c_ulonglong * 8)(64)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(info)):
            raise OSError("GlobalMemoryStatusEx")
        free = info[4] // 2**20
    if free <= 2250 or peak >= 190:
        raise RuntimeError(f"Недостаточный резерв памяти. Доступный commit {free}, пик {peak} МиБ")
    return dict(peak_mib=peak, free_commit_mib=free)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "reset", "predict", "replay", "verify"))
    p.add_argument("--run", default="rtx-archive-transfer-v1")
    p.add_argument("--kit", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    folder = BASE / args.run
    if (
        not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,66}", args.run)
        or folder.resolve().parent != BASE.resolve()
    ):
        p.error("Некорректное имя каталога запуска")
    if args.kit and args.stage not in CPU:
        p.error("Стадия без Kit")
    if args.stage != "verify" and (folder / args.stage / "result.json").exists():
        raise FileExistsError("Стадия уже завершена " + args.stage)
    if args.stage != "prepare" and not (folder / "prepare/result.json").is_file():
        raise FileNotFoundError("Сначала выполнить prepare")
    if (
        args.stage in ("predict", "replay", "verify")
        and not (folder / "reset/result.json").is_file()
    ):
        raise FileNotFoundError("Сначала выполнить reset")
    if args.stage in ("replay", "verify") and not (folder / "predict/result.json").is_file():
        raise FileNotFoundError("Сначала выполнить predict")
    for var in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[var] = "1"
    for var in ("SIMV4_PIPE", "SIMV4_NONCE"):
        os.environ.pop(var, None)
    sys.path.insert(0, str(ROOT))
    if args.stage in CPU:
        if not args.kit:
            check(2500, 0, 512, commit=2250)
            status = kit(SCRIPT, [args.stage, "--run", args.run])
            if status or not (folder / args.stage / "result.json").is_file():
                raise RuntimeError(f"Не завершён CPU PhysX, код {status}")
            return
        from simv4_physx import Sim, boot

        app = boot()
        try:
            from simv4_isaac_transfer_eval import physical

            sim = Sim()
            try:
                physical(folder, sim, args.stage)
            finally:
                sim.close()
        except BaseException:
            import traceback

            traceback.print_exc()
            raise
        finally:
            app.shutdown()
        return
    sys.path.insert(0, str(ROOT / ".cache/simv4-extra"))
    if args.stage == "predict":
        check(4200, 3600, 512, commit=4500)
        os.environ.update(
            SIMV4_RTX_WHITE="1", SIMV4_VISION="yolo-gpu-retry-aim", NVIDIA_TF32_OVERRIDE="0"
        )
        from simv4_isaac_transfer_eval import predict

        predict(folder / "prepare/observations", folder / "predict")
        return
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", OPENCV_OPENCL_RUNTIME="disabled")
    print("CPU_RESERVE", guard(), flush=True)
    from simv4_isaac_transfer_eval import prepare, verify

    (prepare if args.stage == "prepare" else verify)(folder, guard)
    print("CPU_DONE", guard(), flush=True)


if __name__ == "__main__":
    main()
