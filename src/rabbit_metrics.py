"""Проверка детекции одного объекта или фона. Каждая лишняя рамка — FP."""

from itertools import groupby


def iou(box, target):
    a, b, c, d = box
    x, y, z, w = target[:4]
    inter = max(0, min(z, c) - max(x, a)) * max(0, min(w, d) - max(y, b))
    return inter / ((c - a) * (d - b) + (z - x) * (w - y) - inter)


def counts(sample, confidence, min_iou):
    kept = [overlap for score, overlap in sample["candidates"] if score >= confidence]
    hit = int(sample["positive"] and max(kept, default=0) >= min_iou)
    return hit, len(kept) - hit, int(sample["positive"]) - hit


def score(samples, confidence, min_iou=0.5):
    tp, fp, fn = (sum(column) for column in zip(*(counts(x, confidence, min_iou) for x in samples)))
    return dict(
        confidence=confidence,
        tp=tp,
        fp=fp,
        fn=fn,
        precision=tp / max(1, tp + fp),
        recall=tp / max(1, tp + fn),
        f1=2 * tp / max(1, 2 * tp + fp + fn),
    )


def choose_threshold(curve):
    best = max(x["f1"] for x in curve)
    runs = [
        list(values) for winning, values in groupby(curve, key=lambda x: x["f1"] == best) if winning
    ]
    plateau = max(runs, key=lambda run: (len(run), -run[0]["fp"]))
    return plateau[(len(plateau) - 1) // 2], [plateau[0]["confidence"], plateau[-1]["confidence"]]
