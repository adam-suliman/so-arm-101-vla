"""Локальная проверка бюджета памяти перед вычислениями и отдельный запуск симулятора."""

from pathlib import Path
import ctypes
import os
import json
import subprocess
import sys
import shutil
from time import sleep

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/rabbit-sim-v4"
SIM = ROOT / ".cache/isaac/sim"
VISION = (
    "wrist",
    "rgb",
    "multi",
    "multi-aim",
    "yolo",
    "yolo25",
    "yolo25-aim",
    "yolo-gpu",
    "yolo-gpu-aim",
    "yolo-gpu-retry",
    "yolo-gpu-retry-aim",
    "marks",
    "marks-aim",
    "landmarks",
    "landmarks-aim",
)


def free():
    import psutil

    info = psutil.virtual_memory()
    values = {"ram": int(info.available / 2**20), "disk": int(shutil.disk_usage(ROOT).free / 2**20)}
    if os.name == "nt":

        class Mem(ctypes.Structure):
            _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [
                (name, ctypes.c_uint64)
                for name in ("phy", "avail", "tot", "commit", "virt", "vfree", "extra")
            ]

        m = Mem()
        m.length = ctypes.sizeof(m)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
            raise OSError("GlobalMemoryStatusEx")
        values.update(commit=m.commit // 2**20, limit=m.tot // 2**20)
    gpu = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=memory.free,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=10,
    )
    values["vram"], values["gpu_used"], values["gpu_pct"] = map(int, gpu.splitlines()[0].split(","))
    return values


def check(ram, vram=0, disk=512, wait=False, commit=0):
    while True:
        sample = free()
        print("FREE_MiB", json.dumps(sample), flush=True)
        if (
            sample["ram"] >= ram
            and sample["vram"] >= vram
            and sample["disk"] >= disk
            and sample.get("commit", 1e6) >= commit
        ):
            return sample
        if not wait:
            raise RuntimeError(
                f"Недостаточно памяти, ожидается RAM {ram} VRAM {vram} commit {commit}"
            )
        sleep(30)


def kit(script, args, rtx=False):
    OUT.mkdir(exist_ok=True, parents=True)
    tmp = ROOT / ".cache/simv4-tmp"
    tmp.mkdir(exist_ok=True)
    paths = [SIM / "exts/omni.isaac.ml_archive/pip_prebundle"]
    paths.extend(SIM.glob("extscache/omni.kit.pip_archive-*/pip_prebundle"))
    env = os.environ.copy()
    env.pop("PYTHONEXE", None)
    env.update(
        PYTHONUTF8="1",
        PYTHONUNBUFFERED="1",
        PYTHONPATH=os.pathsep.join(map(str, paths)),
        ISAACSIM_PATH=str(SIM),
        OMNI_KIT_ACCEPT_EULA="YES",
        PRIVACY_CONSENT="0",
        TMP=str(tmp),
        TEMP=str(tmp),
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        TBB_NUM_THREADS="4",
    )
    if not rtx:
        env["CUDA_VISIBLE_DEVICES"] = "-1"
    return subprocess.call(
        [str(SIM / "python.bat"), "-B", "-u", str(script), "--kit", *args], cwd=ROOT, env=env
    )


if __name__ == "__main__":
    if len(sys.argv) == 1:
        print(free())
    else:
        args = list(map(int, sys.argv[1:]))
        if len(args) > 4:
            raise SystemExit("RAM [VRAM [disk [commit]]] in MiB")
        check(*args[:3], commit=args[3] if len(args) == 4 else 0)
