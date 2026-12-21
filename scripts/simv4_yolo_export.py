"""Offline CPU conversion of the deployed single-class YOLO26s to raw XYWH ONNX."""

import os
import sys
import json
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/rabbit-sim-v4-yolo"
EXP = ROOT / "experiments/rabbit-sim-v4-yolo"
sys.path.insert(0, str(ROOT / ".cache/simv4-yolo-onnx314"))
os.environ.update(
    CUDA_VISIBLE_DEVICES="-1",
    YOLO_AUTOINSTALL="false",
    YOLO_OFFLINE="true",
    YOLO_CONFIG_DIR=str(OUT / "ultralytics"),
    MPLCONFIGDIR=str(OUT / "matplotlib"),
    MKL_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    import psutil

    if os.name == "nt":
        import ctypes

        memory = (ctypes.c_ulonglong * 8)(64)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)):
            raise OSError("GlobalMemoryStatusEx")
        if (memory[4] >> 20) < 5750 or (memory[2] >> 20) < 2200:
            raise RuntimeError("Мало свободной виртуальной или физической памяти для экспорта")
    p = psutil.Process()

    def report(tag):
        info = p.memory_info()
        print(tag, "commit", info.pagefile >> 20, "peak", info.peak_pagefile >> 20, flush=True)

    import torch
    import numpy as np
    import ultralytics
    import onnx

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    report("libraries")
    profile = json.loads((ROOT / "models/rabbit-yolo26s-nms-v1/inference.json").read_bytes())
    pt = ROOT / profile["weights"]
    if sha(pt) != profile["sha256"]:
        raise RuntimeError("checkpoint mismatch")
    net = ultralytics.YOLO(str(pt), verbose=False).model.cpu().float().eval()
    head = net.model[-1]
    head.end2end = False
    head.export = True
    head.format = "onnx"
    head.dynamic = False
    head.xyxy = False
    net.fuse(verbose=False)
    if head.end2end or net.end2end or head.nc != 1:
        raise RuntimeError("Expected NMS single-class head")
    report("weights")
    EXP.mkdir(exist_ok=True, parents=True)
    dest = EXP / "rabbit-yolo26s.onnx"
    src = OUT / "dev96/dev-800000"
    j = json.loads(src.with_suffix(".json").read_bytes())["multi"]["frame"]
    with np.load(src.with_suffix(".npz")) as z:
        rgb = z["rgb"][j]
    image = np.full((1, 3, 640, 640), 114, dtype=np.float32)
    image[0, :, 80:560] = rgb.transpose(2, 0, 1)
    image /= 255.0
    x = torch.from_numpy(image)
    with torch.no_grad():
        y = net(x)
        if y.shape != (1, 5, 8400):
            raise ValueError(y.shape)
        print("REFERENCE", j, y.shape, y[0, 4].max().item())
        np.savez(OUT / "reference.npz", rgb=rgb, native=y.numpy())
        report("native")
        torch.onnx.export(
            net,
            x,
            str(dest),
            input_names=["images"],
            output_names=["predictions"],
            dynamo=False,
            opset_version=17,
            external_data=False,
            do_constant_folding=True,
        )
    report("export")
    data = dict(
        profile=profile,
        sha256=sha(dest),
        file=dest.name,
        torch=torch.__version__,
        onnx=onnx.__version__,
        ultralytics=ultralytics.__version__,
        dims=[1, 5, 8400],
        dtype="float32",
        end2end=False,
        opset=17,
    )
    (EXP / "export.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print("DONE", data["sha256"])


if __name__ == "__main__":
    main()
