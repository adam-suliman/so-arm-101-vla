"""Локальное дообучение YOLO26s на двух версиях одного и того же разбиения."""

import argparse
import csv
import json
import os
from pathlib import Path
import platform
from time import perf_counter

os.environ.update(
    YOLO_OFFLINE="true",
    YOLO_AUTOINSTALL="false",
    YOLO_VERBOSE="false",
    YOLO_CONFIG_DIR=str(Path(".cache/ultralytics").resolve()),
    MPLCONFIGDIR=str(Path(".cache/ultralytics/mpl").resolve()),
    OMP_NUM_THREADS="4",
)
import numpy as np
import cv2
import psutil
import torch
import ultralytics
from ultralytics import YOLO
from rabbit_yolo_data import BOXES, EXP, MANIFEST, ROOT, RUNS, sha, sources

WEIGHTS = Path(".cache/yolo/yolo26s.pt")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=["pilot", "rgb", "clahe"])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--patience", type=int, default=15, help="0 отключает раннюю остановку")
    parser.add_argument("--name")
    args = parser.parse_args()
    pilot = args.variant == "pilot"
    variant = "rgb" if pilot else args.variant
    name = args.name or args.variant
    sources()
    if not torch.cuda.is_available():
        raise RuntimeError("Нужно окружение с CUDA")
    initial = json.loads(Path("experiments/rabbit-search-v1/yolo26s.json").read_bytes())
    if sha(WEIGHTS.read_bytes()) != initial["sha256"]:
        raise ValueError("Неверные стартовые веса")
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    model = YOLO(WEIGHTS)
    train_ms, starts, mem, inference = [], [], [], []
    proc = psutil.Process()

    def begin(t):
        if pilot:
            torch.cuda.synchronize()
        starts.append(perf_counter())

    def batch(t):
        if pilot:
            torch.cuda.synchronize()
        train_ms.append(1000 * (perf_counter() - starts[-1]))
        if pilot or len(train_ms) % 8 == 0:
            mem.append(proc.memory_info().rss / 2**20)
        if pilot and not torch.isfinite(t.loss).all():
            raise ValueError("Неконечная ошибка обучения")

    def epoch(t):
        print(
            f"epoch {t.epoch + 1}, seconds {perf_counter() - start:.1f}, "
            f"VRAM {torch.cuda.max_memory_reserved() / 2**20:.0f} MiB",
            t.metrics,
            flush=True,
        )

    model.add_callback("on_train_batch_start", begin)
    model.add_callback("on_train_batch_end", batch)
    model.add_callback("on_fit_epoch_end", epoch)
    cfg = dict(
        data=str((ROOT / variant / "data.yaml").resolve()),
        imgsz=640,
        batch=args.batch,
        epochs=2 if pilot else args.epochs,
        seed=42,
        device=0,
        workers=0,
        deterministic=True,
        cache="ram",
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.05,
        weight_decay=0.0005,
        momentum=0.9,
        nbs=16,
        cos_lr=True,
        warmup_epochs=1.0 if pilot else 3.0,
        warmup_bias_lr=0.0,
        patience=args.patience,
        amp=True,
        plots=False,
        val=True,
        save=True,
        verbose=False,
        mosaic=0.45,
        close_mosaic=0 if pilot else 8,
        mixup=0.0,
        cutmix=0.0,
        degrees=20.0,
        translate=0.10,
        scale=0.35,
        fliplr=0.25,
        flipud=0.0,
        hsv_h=0.01,
        hsv_s=0.35,
        hsv_v=0.3,
        project=str(RUNS.resolve()),
        name=name,
    )
    start = perf_counter()
    model.train(**cfg)
    duration = perf_counter() - start
    out = Path(model.trainer.save_dir)
    ckpt = out / "weights/best.pt"
    peak = torch.cuda.max_memory_reserved() / 2**20
    metrics = list(csv.DictReader((out / "results.csv").open()))
    if not metrics or not all(np.isfinite(float(x)) for r in metrics for x in r.values()):
        raise ValueError("Проверьте results.csv")
    loaded = YOLO(ckpt)
    if loaded.names != {0: "flora_rabbit"}:
        raise ValueError("Неверный класс")
    frames = [
        cv2.imread(str(p)) for p in sorted((ROOT / variant / "images/val").glob("*.png"))[:20]
    ]
    for im in frames:
        ms = perf_counter()
        result = loaded.predict(
            im, device=0, imgsz=640, rect=True, quantize=16, nms=False, verbose=False
        )[0]
        if not torch.isfinite(result.boxes.data.cpu()).all():
            raise ValueError("Неконечные координаты")
        torch.cuda.synchronize()
        inference.append((perf_counter() - ms) * 1000)
    cfg.update(data=f"{ROOT.as_posix()}/{variant}/data.yaml", project=RUNS.as_posix())
    report = dict(
        run=out.name,
        config=cfg,
        schema_version=1,
        gpu=torch.cuda.get_device_name(0),
        memory_mib=torch.cuda.get_device_properties(0).total_memory // 2**20,
        host_ram_gib=round(psutil.virtual_memory().total / 2**30, 1),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        ultralytics=ultralytics.__version__,
        python=platform.python_version(),
        platform=platform.platform(),
        opencv=cv2.__version__,
        numpy=np.__version__,
        boxes_sha256=BOXES,
        manifest_sha256=MANIFEST,
        initial_sha256=initial["sha256"],
        amp=bool(model.trainer.amp),
        accumulate=model.trainer.accumulate,
        epochs=len(metrics),
        batches=len(train_ms),
        seconds=round(duration, 2),
        peak_reserved_mib=round(peak, 1),
        sampled_process_rss_mib=round(max(mem), 1),
        median_batch_ms=round(float(np.median(train_ms[5:])), 2) if pilot else None,
        median_predict_ms=round(float(np.median(inference[5:])), 2),
        best_sha256=sha(ckpt.read_bytes()),
        weights=ckpt.resolve().relative_to(Path.cwd()).as_posix(),
    )
    (EXP / f"{out.name}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
