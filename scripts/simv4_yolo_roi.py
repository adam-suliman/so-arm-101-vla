"""Одиночный пространственный фильтр прежнего поиска. Проверок по времени здесь нет."""

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/rabbit-sim-v4-yolo"
sys.path.insert(0, str(ROOT))
from src.rabbit_search import Search, Detection


def overlap(a, b):
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))

    def area(r):
        return (r[2] - r[0]) * (r[3] - r[1])

    return w * h / max(1.0e-9, area(a) + area(b) - w * h)


def compare(rows, threshold):
    config = json.loads((ROOT / "configs/rabbit_search.json").read_bytes())
    config["gate"]["min_confidence"] = threshold
    gate = Search(config, range(9), 0.0)
    left, top, right, bottom = gate.cfg["roi_xyxy"]
    summary = Counter()
    for key, labels, images, outcome in rows:
        if outcome["id"] != key or len(images) != 9:
            raise ValueError("Predictions out of order")
        summary["n"] += 1
        confirmed = outcome["confirm"].get("result")
        if confirmed:
            summary["confirmed"] += 1
            i = confirmed["yolo_frame"]
            summary["selected_iou50"] += int(
                overlap(confirmed["yolo_bbox"], labels[i]["xyxy"]) >= 0.5
            )
            summary["stable_vla_view"] += int(i == confirmed["frame"])
        count = Counter()
        for j, (label, record) in enumerate(zip(labels, images)):
            real = label["xyxy"]
            candidates = [
                Detection(gate.label, d["score"], tuple(d["xyxy"]))
                for d in record["detections"]
                if d["score"] > threshold
            ]
            ok = [d for d in candidates if overlap(d.xyxy, real) >= 0.5]
            if not ok:
                continue
            count["detected"] += 1
            if j == outcome["multi"]["result"]["frame"]:
                count["vla_input_detected"] += 1
            if any(
                left <= (d.xyxy[0] + d.xyxy[2]) / 2 <= right
                and top <= (d.xyxy[1] + d.xyxy[3]) / 2 <= bottom
                for d in ok
            ):
                count["center_in_roi"] += 1
                if gate._candidate(candidates):
                    count["spatial_gate"] += 1
        for field in ("detected", "vla_input_detected", "center_in_roi", "spatial_gate"):
            summary[field] += int(count[field] > 0)
    return dict(summary)


def development():
    metadata = json.loads((OUT / "dev96.json").read_bytes())["rows"]
    pairs = json.loads((OUT / "pairs.json").read_bytes())
    result = {}
    for threshold in (0.70, 0.25):
        rows = []
        for item, guess in zip(metadata, pairs[str(threshold)]):
            key = item["case"]["id"]
            log = json.loads((OUT / "predictions" / (key + ".json")).read_bytes())
            rows.append((key, item["labels"], log["frames"], guess))
        result[str(threshold)] = compare(rows, threshold)
    return result


def confirmation():
    rows = []
    for i in range(800096, 800128):
        key = f"dev-{i:06}"
        log = json.loads((OUT / "control" / (key + "-positive.json")).read_bytes())
        if log["threshold"] != 0.25 or log["empty"]:
            raise ValueError("Wrong control split")
        rows.append((key, log["labels"], log["records"], log["result"]))
    return compare(rows, 0.25)


if __name__ == "__main__":
    summary = dict(dev96=development(), control32=confirmation())
    print(json.dumps(summary, indent=2))
    (OUT / "roi.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
