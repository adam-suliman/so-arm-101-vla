"""Локальная проверка YOLO на кадрах запястья и подбор траектории."""

import os
from pathlib import Path
import subprocess
from stand import a, np, ARM


def worker_python():
    return Path(
        os.environ.get("ASPIRE_VISION_PYTHON", ARM / ".cache/yolo-env/Scripts/python.exe")
    ).resolve()


def yolo(stack, folder):
    cmd = [worker_python(), "-B", "-X", "utf8", "-u", ARM / "scripts/sim_rabbit_worker.py", "yolo"]
    err = stack.enter_context((folder / "yolo.log").open("xb"))
    proc = stack.enter_context(
        subprocess.Popen(
            cmd,
            cwd=ARM,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=err,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
    )
    stack.callback(proc.stdin.close)
    sha = a.read(a.CFG["detector"]["inference_profile"])["sha256"]
    a.insist(a.reply(proc) == dict(ready="yolo", sha256=sha), "Отличаются веса YOLO")
    for _ in range(2):
        a.detect(proc, np.zeros((480, 640, 3), np.uint8))
    return proc, sha
