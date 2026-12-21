"""Время от декодированного BGR до рамок на CPU. Без камеры, привода и записи предсказаний."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
from time import perf_counter

os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(".cache/ultralytics").resolve()))
os.environ["YOLO_OFFLINE"] = "true"
os.environ["YOLO_AUTOINSTALL"] = "false"

import cv2
import numpy as np
import torch
import ultralytics
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--iterations", type=int, default=300)
    args = parser.parse_args()
    if not torch.cuda.is_available() or min(args.iterations, args.warmup) < 1:
        parser.error("Требуются CUDA и положительные количества измерений и прогрева.")
    paths = sorted(f for f in args.images.glob("*") if f.suffix in {".png", ".jpg"})
    if not paths:
        parser.error("В папке нет кадров.")
    frames = [cv2.imread(str(f)) for f in paths]
    if any(x is None or x.shape != (480, 640, 3) for x in frames):
        raise ValueError("Ожидались кадры wrist 640×480")
    model = YOLO(args.weights.resolve(strict=True))
    options = dict(
        device=0,
        imgsz=640,
        rect=True,
        quantize=16,
        batch=1,
        verbose=False,
        conf=0.25,
        save=False,
        show=False,
    )
    if args.weights.stem.startswith("yolo26"):
        options["nms"] = False

    def predict(index):
        result = model.predict(frames[index % len(frames)], **options)[0]
        result.boxes.data.cpu()
        torch.cuda.synchronize()

    for i in range(args.warmup):
        predict(i)
    if not model.predictor.model.fp16:
        raise ValueError("Ожидался FP16")
    torch.cuda.reset_peak_memory_stats()
    ms = []
    for i in range(args.iterations):
        start = perf_counter()
        predict(i)
        ms.append(1000 * (perf_counter() - start))
    report = {
        "schema_version": 1,
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "ultralytics": ultralytics.__version__,
        "python": platform.python_version(),
        "os": platform.platform(),
        "opencv": cv2.__version__,
        "numpy": np.__version__,
        "weights": args.weights.name,
        "sha256": hashlib.sha256(args.weights.read_bytes()).hexdigest(),
        "options": options,
        "end2end": bool(model.predictor.model.end2end),
        "warmup": args.warmup,
        "iterations": len(ms),
        "frames": len(frames),
        "source": args.images.as_posix(),
        "p50_ms": round(float(np.percentile(ms, 50)), 3),
        "p95_ms": round(float(np.percentile(ms, 95)), 3),
        "p99_ms": round(float(np.percentile(ms, 99)), 3),
        "over_33ms": sum(t > 1000 / 30 for t in ms),
        "peak_torch_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20, 1),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
