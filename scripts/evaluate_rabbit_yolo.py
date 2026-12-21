"""Выбор модели на val и независимая проверка неизменного рабочего порога на test."""

import argparse
import csv
import json
import os
from pathlib import Path
import shutil
from time import perf_counter

os.environ.update(
    YOLO_OFFLINE="true",
    YOLO_AUTOINSTALL="false",
    YOLO_VERBOSE="false",
    YOLO_CONFIG_DIR=str(Path(".cache/ultralytics").resolve()),
    MPLCONFIGDIR=str(Path(".cache/ultralytics/mpl").resolve()),
    OMP_NUM_THREADS="4",
)
import cv2
import numpy as np
import torch
from ultralytics import YOLO

from scripts.rabbit_yolo_data import (
    EXP as TRAIN,
    RUNS as OUTPUTS,
    SOURCE,
    ROOT,
    preprocess,
    sha,
    sources,
)
from src.rabbit_metrics import counts, iou, score, choose_threshold

PROTOCOL = Path("configs/rabbit_yolo_nms.json")
CFG = json.loads(PROTOCOL.read_bytes())
FINAL = Path("models/rabbit-yolo26s-nms-v1")
EXP, RUNS = TRAIN / "nms", OUTPUTS / "nms"
SPLIT_SIZES = {"val": (62, 49), "test": (46, 42)}


def save(path, data):
    path.write_text(
        json.dumps(data, indent=2, allow_nan=False, ensure_ascii=False) + "\n", encoding="utf8"
    )


def load_model(path, checksum):
    if sha(path.read_bytes()) != checksum:
        raise ValueError(f"Изменены веса {path}")
    model = YOLO(path)
    # В Ultralytics 8.4.234 режим выбирается в копии модели внутри AutoBackend.
    if model.names != {0: "flora_rabbit"} or not hasattr(model.model.model[-1], "one2one_cv3"):
        raise ValueError("Нужен одноклассовый детектор YOLO26 end-to-end")
    return model


def infer(model, frame, variant, threshold):
    conf = {**CFG["predict"], "conf": threshold}
    result = model.predict(preprocess(frame, variant), **conf)[0]
    boxes = result.boxes.data.cpu().numpy()
    if not np.isfinite(boxes).all() or not (boxes[:, -1] == 0).all():
        raise ValueError("Неверное предсказание")
    return boxes


def evaluate(split, variant, model, fixed=None):
    rows, boxes = sources()
    items = [r for r in rows if r["split"] == split]
    if (len(items), sum(r["file"] in boxes for r in items)) != SPLIT_SIZES[split]:
        raise ValueError("Изменилось разбиение")
    raw, samples, times = [], [], []
    for i, r in enumerate(items):
        n = r["file"]
        frame = cv2.imread(str(SOURCE / "images" / n))
        if not np.array_equal(
            preprocess(frame, variant), cv2.imread(str(ROOT / variant / "images" / split / n))
        ):
            raise ValueError("Обработка при инференсе отличается от обучения")
        t = perf_counter()
        pred = infer(model, frame, variant, CFG["predict"]["conf"])
        torch.cuda.synchronize()
        if i >= 5:
            times.append((perf_counter() - t) * 1000)
        candidates = [
            (float(conf), iou(list(map(float, xyxy)), boxes[n]) if n in boxes else 0.0)
            for *xyxy, conf, _ in pred
        ]
        raw.append({"name": n, "predictions": pred.tolist()})
        samples.append(
            {"name": n, "uid": r["uid"], "positive": n in boxes, "candidates": candidates}
        )
    if (
        model.predictor.model.end2end != (CFG["predict"]["nms"] is False)
        or not model.predictor.model.fp16
    ):
        raise ValueError("Проверьте ветвь модели и режим FP16")
    save(RUNS / f"{variant}-{split}-predictions.json", raw)
    grid = CFG["thresholds"]
    thresholds = (
        np.arange(grid["start"], grid["stop"] + grid["step"] / 2, grid["step"]).round(4).tolist()
    )
    curve = [score(samples, x) for x in thresholds]
    with (EXP / f"{variant}-{split}.csv").open("w", newline="", encoding="utf8") as f:
        wr = csv.DictWriter(f, list(curve[0]))
        wr.writeheader()
        wr.writerows(curve)
    if fixed is None:
        if split != "val":
            raise ValueError("Подбор порога разрешён только на val")
        point, plateau = choose_threshold(curve)
        threshold = point["confidence"]
    else:
        threshold = fixed
        point, plateau = score(samples, fixed), None
    failed = []
    for s in samples:
        tp, fp, fn = counts(s, threshold, 0.5)
        if fp + fn:
            failed.append(dict(file=s["name"], tp=tp, fp=fp, fn=fn, top=s["candidates"][:3]))
    return dict(
        variant=variant,
        split=split,
        images=len(samples),
        episodes=len({s["uid"] for s in samples}),
        positives=sum(s["positive"] for s in samples),
        threshold=threshold,
        val_plateau=plateau,
        iou50=point,
        iou75=score(samples, threshold, 0.75),
        errors=failed,
        p50_ms=float(np.median(times)),
        p95_ms=float(np.percentile(times, 95)),
    )


def select():
    if (EXP / "test.json").exists():
        raise FileExistsError(
            "Проверка на test уже проведена. При повторе используйте сохранённый порог."
        )
    reports = []
    for variant in CFG["candidates"]:
        name = CFG["runs"][variant]
        run = json.loads((TRAIN / f"{name}.json").read_bytes())
        if run["epochs"] != 50 or run["run"] != name:
            raise ValueError("Сравниваются только полные запуски по 50 эпох")
        model = load_model(Path(run["weights"]), run["best_sha256"])
        metrics = evaluate(CFG["selection_split"], variant, model)
        metrics.update(weights=run["weights"], sha256=run["best_sha256"])
        reports.append(metrics)
        print(variant, metrics["iou50"], metrics["iou75"], metrics["val_plateau"], flush=True)
    r = max(
        reports,
        key=lambda x: (
            x["iou50"]["f1"],
            x["iou75"]["f1"],
            -x["iou50"]["fp"],
            x["variant"] == "rgb",
        ),
    )
    FINAL.mkdir(exist_ok=True, parents=True)
    shutil.copyfile(r["weights"], FINAL / "best.pt")
    lock = dict(
        schema_version=1,
        protocol_sha256=sha(PROTOCOL.read_bytes()),
        variant=r["variant"],
        weights=(FINAL / "best.pt").as_posix(),
        sha256=r["sha256"],
        threshold=r["threshold"],
        input="BGR uint8 640x480",
        class_id=0,
        class_name="flora_rabbit",
        predict=CFG["predict"],
    )
    lock["predict"] = dict(lock["predict"], conf=r["threshold"])
    if r["variant"] == "clahe":
        lock["preprocessing"] = {
            "space": "OpenCV Lab",
            "channel": "L",
            "clip_limit": 2.0,
            "tile_grid": [8, 8],
        }
    save(EXP / "validation.json", reports)
    save(EXP / "selection.json", lock)
    save(FINAL / "inference.json", lock)
    print("Selected", lock, flush=True)


def frozen():
    lock = json.loads((EXP / "selection.json").read_bytes())
    if sha(PROTOCOL.read_bytes()) != lock["protocol_sha256"] or lock != json.loads(
        (FINAL / "inference.json").read_bytes()
    ):
        raise ValueError("Изменён протокол или порог")
    return lock, load_model(Path(lock["weights"]), lock["sha256"])


def main():
    global EXP, RUNS, FINAL, PROTOCOL, CFG
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["select", "test"])
    p.add_argument("--end2end", action="store_true", help="Воспроизвести исходную проверку без NMS")
    args = p.parse_args()
    if args.end2end:
        EXP, RUNS = TRAIN, OUTPUTS
        FINAL = Path("models/rabbit-yolo26s-v1")
        PROTOCOL = Path("configs/rabbit_yolo_eval.json")
        CFG = json.loads(PROTOCOL.read_bytes())
    EXP.mkdir(exist_ok=True, parents=True)
    RUNS.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    if args.phase == "select":
        select()
    else:
        lock, model = frozen()
        r = evaluate(CFG["locked_split"], lock["variant"], model, lock["threshold"])
        r.update(
            weights=lock["weights"], sha256=lock["sha256"], passed=r["iou50"]["f1"] >= CFG["min_f1"]
        )
        save(EXP / "test.json", r)
        print(r, flush=True)


if __name__ == "__main__":
    main()
