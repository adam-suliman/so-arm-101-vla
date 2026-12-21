"""Повторный счёт детекций и ошибок центра на сохранённых предсказаниях."""

import json
from math import dist

import numpy as np

from scripts.rabbit_yolo_data import EXP as TRAIN, RUNS as OUTPUTS, SOURCE, sha, sources
from src.rabbit_metrics import iou

EXP, RUNS = TRAIN / "nms", OUTPUTS / "nms"


def center(box):
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def check(result):
    rows, targets = sources()
    part = result["split"]
    path = RUNS / f"{result['variant']}-{part}-predictions.json"
    predictions = json.loads(path.read_bytes())
    assert [p["name"] for p in predictions] == [r["file"] for r in rows if r["split"] == part]
    errors, overlaps = [], []
    detections = positives = false_on_background = 0
    for p in predictions:
        name = p["name"]
        assert sha((SOURCE / "images" / name).read_bytes()) == next(
            r["sha256"] for r in rows if r["file"] == name
        )
        boxes = [b for b in p["predictions"] if b[4] >= result["threshold"]]
        detections += len(boxes)
        if name not in targets:
            false_on_background += len(boxes)
            continue
        positives += 1
        target = targets[name]
        for box in sorted(boxes, key=lambda b: -b[4]):
            overlap = iou(box[:4], target)
            if overlap >= 0.5:
                errors.append(dist(center(box), center(target)))
                overlaps.append(overlap)
                break
    tp = len(errors)
    metric = result["iou50"]
    assert (tp, detections - tp, positives - tp) == (metric["tp"], metric["fp"], metric["fn"])
    assert abs(metric["f1"] - 2 * tp / (positives + detections)) < 1e-9
    return dict(
        variant=result["variant"],
        split=part,
        threshold=result["threshold"],
        matched=tp,
        fp_on_background=false_on_background,
        median_iou=float(np.median(overlaps)) if tp else None,
        center_error_px_median=float(np.median(errors)) if tp else None,
        center_error_px_p95=float(np.percentile(errors, 95)) if tp else None,
    )


if __name__ == "__main__":
    all_runs = json.loads((EXP / "validation.json").read_bytes()) + [
        json.loads((EXP / "test.json").read_bytes())
    ]
    summary = [check(r) for r in all_runs]
    report = json.dumps(summary, indent=2, allow_nan=False)
    (EXP / "localization.json").write_text(report + "\n", encoding="utf8")
    print(report)
