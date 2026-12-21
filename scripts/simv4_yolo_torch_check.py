"""Проверка TorchScript на тех же RGB, что и CPU ONNX. Только dev96."""

from pathlib import Path
import argparse
import hashlib
import ctypes
import time
import json
import sys
import os

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/rabbit-sim-v4-yolo"
sys.path.insert(0, str(ROOT))
sys.path.append(str(ROOT / ".cache/simv4-extra"))
os.environ.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")


def memory():
    import psutil

    info = psutil.Process().memory_info()
    free = 99999
    if os.name == "nt":
        v = (ctypes.c_ulonglong * 8)(64)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(v)):
            raise OSError("GlobalMemoryStatusEx")
        free = v[4] >> 20
    return dict(
        free_commit=free,
        free_ram=psutil.virtual_memory().available >> 20,
        private=getattr(info, "private", info.rss) >> 20,
        peak=getattr(info, "peak_pagefile", info.rss) >> 20,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=("cpu", "cuda"), required=True)
    p.add_argument("--indices", type=int, nargs="+", default=[0, 11, 1])
    p.add_argument("--all-dev", action="store_true")
    p.add_argument("--batch", type=int, choices=range(1, 10), default=3)
    p.add_argument("--direct", action="store_true", help="Recompute ONNX on first scan")
    p.add_argument("--vram", type=int, default=1500, help="minimum initially free MiB")
    args = p.parse_args()
    indices = range(96) if args.all_dev else args.indices
    if not all(0 <= i < 96 for i in indices):
        p.error("Expected indices 0..95")
    sample = memory()
    print("BEFORE", sample, flush=True)
    cuda = args.device == "cuda"
    if cuda:
        os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    if not cuda:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        if sample["free_commit"] <= 5100 or sample["free_ram"] < 2200:
            raise RuntimeError("Low RAM/commit")
    else:
        from simv4_budget import check

        check(3100, args.vram, commit=3900)
    import numpy as np
    import torch
    from src import simv4_yolo_torch as backend
    from src import simv4_yolo as base
    from src.simv4_cases import SETUP
    from so101_kinematics import SO101Kinematics
    import cv2

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if cuda:
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats()
    print("TORCH", torch.__version__, memory(), flush=True)
    model = SO101Kinematics.__new__(SO101Kinematics)
    data = json.loads((OUT.parent / "rabbit-sim-v4-rgb/joints.json").read_bytes())
    model.base = np.array(data["base"])
    model.links = [(a, b, np.array(c), np.array(d), np.array(e)) for a, b, c, d, e in data["links"]]
    meta = json.loads((base.EXP / "torchscript.json").read_bytes())
    backend.session(args.device)

    def vram():
        if not cuda:
            return {}
        return dict(
            peak_reserved=round(torch.cuda.max_memory_reserved() / 2**20, 2),
            peak_allocated=round(torch.cuda.max_memory_allocated() / 2**20, 2),
        )

    errors = []
    scores = []
    boxes = []
    direct = []
    times = []
    checks = []
    for j, i in enumerate(indices):
        key = f"dev-{800000 + i:06d}"
        with np.load(OUT / f"dev96/{key}.npz", allow_pickle=False) as z:
            frames = list(zip(z["q"], z["rgb"]))
        old = json.loads((OUT / f"predictions/{key}.json").read_bytes())
        if (
            old["onnx_sha256"] != meta["onnx_sha256"]
            or old["rgb_sha256"] != hashlib.sha256(np.stack([im for _, im in frames])).hexdigest()
        ):
            raise RuntimeError("Mismatched RGB or ONNX cache")
        tic = time.perf_counter()
        outs = []
        for start in range(0, 9, args.batch):
            rgbs = [im for _, im in frames[start : start + args.batch]]
            outs.extend(backend.predict_batch(rgbs, device=args.device))
        times.append((time.perf_counter() - tic) * 1000.0)
        if j == 0 and args.direct:
            for (_, rgb), pred in zip(frames, outs):
                d = abs(base.predict(rgb)[0] - pred)
                direct.append([float(d[:4].max()), float(d[4].max())])
            print("RAW", np.max(direct, axis=0), flush=True)
        for threshold in (0.25, 0.70):
            native = []
            reference = []
            for k, (pred, item) in enumerate(zip(outs, old["frames"])):
                det = base.decode(pred[None], threshold)
                ref = [r for r in item["detections"] if r["score"] > threshold]
                scores.append(abs(float(pred[4].max()) - item["maximum"]))
                if len(det) != len(ref):
                    errors.append([key, k, threshold, "count", len(ref), len(det)])
                for a, b in zip(det, ref):
                    delta = np.max(abs(np.subtract(a["xyxy"], b["xyxy"])))
                    boxes.append(float(delta))
                    if delta > 0.1 or abs(a["score"] - b["score"]) > 0.001:
                        errors.append([key, k, threshold, "box", float(delta)])
                native.append((k, det))
                reference.append((k, ref))

            def locate(sequence):
                try:
                    if sequence is None:
                        loc = backend.estimate(
                            model,
                            frames,
                            SETUP["wrist"],
                            confidence=threshold,
                            device=args.device,
                            batch=args.batch,
                        )
                    else:
                        loc = base.associate(
                            model, frames, SETUP["wrist"], iter(sequence), confidence=threshold
                        )
                except ValueError as exc:
                    return str(exc)
                return [
                    loc[k] for k in ("xy", "angle", "goal", "frame", "goal_frame", "yolo_frame")
                ]

            current = locate(native)
            if current != locate(reference):
                errors.append([key, threshold, "association"])
            if j == 0 and threshold == 0.25 and current != locate(None):
                errors.append([key, threshold, "direct_estimate"])
            checks.append([key, threshold, current])
        status = memory()
        if j == 0 or (j + 1) % 8 == 0:
            print("SCANS", j + 1, round(times[-1], 2), status, vram(), flush=True)
        if status["free_commit"] < 1400:
            raise RuntimeError("Low commit")
    summary = dict(
        device=args.device,
        batch=args.batch,
        torch=torch.__version__,
        sha256=meta["sha256"],
        scans=len(indices),
        frames=9 * len(indices),
        max_conf_delta=max(scores),
        max_box_delta=max(boxes, default=0.0),
        raw_direct=direct,
        errors=errors,
        forward_ms=times,
        commit_mib=memory(),
        vram_mib=vram(),
    )
    print(
        "RESULT",
        json.dumps({k: v for k, v in summary.items() if k not in ("raw_direct", "errors")}),
        "errors",
        len(errors),
        flush=True,
    )
    path = OUT / f"torch-{args.device}-b{args.batch}-n{len(indices)}.json"
    path.write_text(
        json.dumps(dict(summary=summary, results=checks), indent=2) + "\n", encoding="utf-8"
    )
    if errors:
        raise RuntimeError(errors[:4])


if __name__ == "__main__":
    main()
