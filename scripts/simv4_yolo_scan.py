"""Сырые предсказания на 96 обзорах. Доступны только кадры RGB, метки читает eval."""

import argparse
import os
from pathlib import Path
import sys
import hashlib
import json
import ctypes
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/rabbit-sim-v4-yolo"
sys.path.insert(0, str(ROOT))
os.environ.update(
    OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="-1"
)
import psutil
import numpy as np
from src import simv4_yolo as model

process = psutil.Process()


def budget(start=False):
    free = psutil.virtual_memory().available >> 20
    commit = 999999
    if os.name == "nt":
        data = (ctypes.c_ulonglong * 8)(64)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(data)):
            raise OSError("GlobalMemoryStatusEx")
        commit = data[4] >> 20
    mem = process.memory_info()
    peak = getattr(mem, "peak_pagefile", mem.rss) >> 20
    current = getattr(mem, "private", mem.rss) >> 20
    if free < 1800 or commit < (2700 if start else 1400) or peak > 440:
        raise RuntimeError(f"RAM {free}, free commit {commit}, current {current}, peak {peak} MiB")
    return dict(peak=peak, current=current, free=free, commit=commit)


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    print("START", budget(True), flush=True)
    desc = json.loads((model.EXP / "export.json").read_bytes())
    model.session()
    import onnxruntime

    print("ORT", onnxruntime.__version__, budget(), flush=True)
    with np.load(OUT / "reference.npz", allow_pickle=False) as data:
        result = model.predict(data["rgb"])
        native = data["native"]
        detected = model.decode(result)
        expected = model.decode(native)
        delta = abs(result - native)
        ref = dict(
            native=expected,
            onnx=detected,
            peak_logit_delta=float(delta[:, 4].max()),
            peak_box_delta=float(delta[:, :4].max()),
            ort=onnxruntime.__version__,
            budget=budget(),
            onnx_sha256=desc["sha256"],
        )
        print("REFERENCE", ref, flush=True)
        if not expected or len(expected) != len(detected):
            raise RuntimeError("Detector outputs disagree")
        np.testing.assert_allclose(result[:, :4], native[:, :4], rtol=2.0e-5, atol=2.0e-3)
        np.testing.assert_allclose(result[:, 4], native[:, 4], rtol=2.0e-5, atol=2.0e-5)
        write(OUT / "reference.json", ref)
    if args.probe:
        return
    folder = OUT / "predictions"
    folder.mkdir(exist_ok=True)
    start = time.perf_counter()
    for i in range(96):
        src = OUT / f"dev96/dev-{800000 + i:06}.npz"
        dst = folder / src.with_suffix(".json").name
        if dst.exists() and json.loads(dst.read_bytes())["onnx_sha256"] == desc["sha256"]:
            continue
        with np.load(src, allow_pickle=False) as z:
            rgbs = z["rgb"]
        frames = []
        for rgb in rgbs:
            t = time.perf_counter()
            y = model.predict(rgb)
            det = model.decode(y, 0.05)
            frames.append(
                dict(detections=det, maximum=float(y[0, 4].max()), seconds=time.perf_counter() - t)
            )
        write(
            dst,
            dict(
                id=src.stem,
                frames=frames,
                onnx_sha256=desc["sha256"],
                rgb_sha256=hashlib.sha256(rgbs).hexdigest(),
            ),
        )
        del rgb, rgbs
        info = budget()
        if i == 0 or not (i + 1) % 8:
            print("SCENES", i + 1, info, "time", round(time.perf_counter() - start, 2), flush=True)
    print("DONE", budget())


if __name__ == "__main__":
    main()
