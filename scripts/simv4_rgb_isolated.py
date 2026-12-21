"""Один инференс без чтения сцены, меток, геометрии, рендерера и эталонных ответов."""

from __future__ import annotations

import json
from pathlib import Path
import os
import sys
import hashlib
import psutil

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/rabbit-sim-v4-rgb"
MODEL = ROOT / "experiments/rabbit-sim-v4-rgb/weights.npz"
OBS = OUT / "observation.npz"
JOINTS = OUT / "joints.json"
sys.path.insert(0, str(ROOT))
sys.path.append(str(ROOT / ".cache/simv4-extra"))
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.dont_write_bytecode = True


def main():
    if psutil.virtual_memory().available < 1800 * 2**20:
        raise MemoryError("Недостаточный резерв")
    import numpy as np
    import cv2

    cv2.setNumThreads(1)

    assets = {OBS, JOINTS, MODEL}
    source = {
        ROOT / p
        for p in (
            "src/__init__.py",
            "src/simv4_wrist.py",
            "src/simv4_rgb.py",
            __file__,
            "scripts/so101_kinematics.py",
        )
    }
    libs = [ROOT / ".cache/policy-env", ROOT / ".cache/simv4-extra", Path(sys.base_prefix)]
    read, denied = set(), []

    def audit(event, data):
        if event != "open" or not isinstance(data[0], (str, bytes)):
            return
        path = Path(os.path.abspath(os.fsdecode(data[0])))
        if ROOT not in path.parents or any(d in path.parents for d in libs):
            return
        if path.suffix == ".pyc" and path.parent.name == "__pycache__":
            path = path.parent.parent / (path.name.split(".")[0] + ".py")
        if path in source:
            return
        if path not in assets:
            denied.append(path.as_posix())
            raise PermissionError("Неожиданный файл проекта " + path.as_posix())
        read.add(path)

    sys.addaudithook(audit)
    from src.simv4_rgb import estimate
    from so101_kinematics import SO101Kinematics

    class Rig:
        forward = SO101Kinematics.forward

        def __init__(self):
            data = json.loads(JOINTS.read_bytes())
            self.base = np.array(data["base"])
            self.links = [
                (a, b, np.array(u), np.array(v), np.array(w)) for a, b, u, v, w in data["links"]
            ]

    with np.load(OBS, allow_pickle=False) as z:
        if set(z.files) != {"q", "rgb", "position", "rotation_opengl_wxyz", "horizontal_fov_deg"}:
            raise ValueError("Недопустимые входы")
        frames = list(zip(z["q"], z["rgb"], strict=True))
        wrist = {
            k: z[k].tolist() for k in ("position", "rotation_opengl_wxyz", "horizontal_fov_deg")
        }
    pred = estimate(Rig(), frames, wrist)
    if denied or read != assets:
        raise AssertionError((read, denied))
    forbidden = {"src.simv4_cases", "src.simv4_render", "pxr", "torch"}
    if forbidden.intersection(sys.modules):
        raise AssertionError("Загружен посторонний модуль")
    report = dict(
        estimate=pred,
        opened={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(assets)},
        rejected=denied,
    )
    print(json.dumps(report, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
