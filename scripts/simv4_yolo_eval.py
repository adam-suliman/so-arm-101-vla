"""Оценка на неизменённых прогнозах YOLO и сравнение с локализатором multi."""

from simv4_yolo_scan import ROOT as ROOT, OUT, budget, model as detector, write
from simv4_rgb_data import Calibration, SETUP
from src import simv4_multiface as multi
from collections import Counter
import json
import hashlib
import argparse
import numpy as np

WRIST = SETUP["wrist"]
THRESHOLDS = (0.70, 0.50, 0.25, 0.10, 0.05)


def frequency(rows, field):
    return sum(bool(r[field]) for r in rows)


def stats(values):
    x = np.array(values, dtype=float)
    if not len(x):
        return None
    return dict(
        median=float(np.median(x)),
        p95=float(np.percentile(x, 95)),
        max=float(x.max()),
        mean=float(x.mean()),
    )


def check_pair(key, obs, log):
    if log["id"] != key or log["rgb_sha256"] != obs["rgb_sha256"]:
        raise ValueError("Mismatched scans")
    if len(log["frames"]) != 9 or len(obs["labels"]) != 9:
        raise ValueError("Incomplete scan")


def score_frame(label, row, threshold):
    boxes = [b for b in row["detections"] if b["score"] > threshold]
    visible = label["pixels"] > 0
    overlap = [float(detector.iou(label["xyxy"], b["xyxy"])) for b in boxes]
    ok = bool(visible and max(overlap, default=0) >= 0.5)
    if not visible:
        group = "empty"
    elif label["pixels"] < 180:
        group = "tiny"
    elif label["clipped"]:
        group = "clipped"
    else:
        group = "interior"
    return dict(
        group=group,
        positive=visible,
        tp=int(ok),
        fp=len(boxes) - int(ok),
        fn=int(visible and not ok),
        iou=max(overlap, default=0),
        maximum=row["maximum"],
        seconds=row["seconds"],
        present=bool(boxes),
    )


def frame_scores(rows):
    tp = sum(r["tp"] for r in rows)
    fp = sum(r["fp"] for r in rows)
    fn = sum(r["fn"] for r in rows)
    return dict(
        n=len(rows),
        positive=frequency(rows, "positive"),
        tp=tp,
        fp=fp,
        fn=fn,
        precision=tp / max(1, tp + fp),
        recall=tp / max(1, tp + fn),
        f1=2 * tp / max(1, 2 * tp + fp + fn),
        max_score=max([r["maximum"] for r in rows], default=0),
    )


def errors(loc, y):
    d = loc["angle"] - y[2]
    xy = float(np.linalg.norm(np.array(loc["xy"]) * 1000 - y[:2]))
    angle = float(abs(np.rad2deg(np.arctan2(np.sin(2 * d), np.cos(2 * d)) * 0.5)))
    goal = float(np.linalg.norm(np.array(loc["goal"]) * 1000 - y[4:]))
    return dict(xy=xy, axis=angle, goal=goal, usable=xy < 3 and angle < 4 and goal < 3)


def scoring(rows):
    valid = [r for r in rows if r.get("result") is not None]
    perf = {name: stats([r[name] for r in valid]) for name in ("xy", "axis", "goal")}
    return dict(
        n=len(rows),
        returned=len(valid),
        usable=frequency(valid, "usable"),
        errors=dict(Counter(r["error"] for r in rows if "error" in r)),
        changed_pose=frequency(valid, "changed_pose"),
        changed_input=frequency(valid, "changed_input"),
        frame_with_iou50=frequency(valid, "detected_origin"),
        attempted=stats([r["attempts"] for r in rows]),
        seconds=stats([r["seconds"] for r in rows]),
        **perf,
    )


def pose_row(location, ref, prior, items):
    k = location.get("yolo_frame", location["frame"])
    n = location.get("yolo_attempted", 0)
    return dict(
        result=location,
        **errors(location, ref),
        changed_pose=any(location[key] != prior[key] for key in ("xy", "angle", "goal")),
        changed_input=any(location[key] != prior[key] for key in ("frame", "goal_frame")),
        detected_origin=bool(items[k]["tp"]),
        attempts=n,
        seconds=sum(r["seconds"] for r in items[:n]),
    )


def score_case(model, frames, obs, log, threshold, smoke=False):
    items = [score_frame(a, b, threshold) for a, b in zip(obs["labels"], log["frames"])]
    active = frequency(items, "present")
    hits = frequency(items, "tp")
    ref = np.array(obs["truth_mm"])
    prior = obs["multi"]
    if threshold == THRESHOLDS[0]:
        fresh = multi.estimate(model, frames, WRIST)
        if prior != fresh:
            raise ValueError("Different multi output on the same bytes")
    row = dict(
        id=log["id"],
        frames=items,
        any_detection=active > 0,
        any_iou50=hits > 0,
        r_mm=float(np.linalg.norm(ref[:2])),
        max_conf=max(t["maximum"] for t in items),
        visible=frequency(items, "positive"),
        multi=pose_row(prior, ref, prior, items),
    )
    for mode in ("confirm", "matched"):
        table = ((i, item["detections"]) for i, item in enumerate(log["frames"]))
        try:
            result = detector.associate(
                model, frames, WRIST, table, strategy=mode, confidence=threshold
            )
        except ValueError as err:
            if str(err) not in ("yolo_missing", "yolo_unmatched", "rabbit_missing"):
                raise
            row[mode] = dict(error=str(err), attempts=9, seconds=sum(t["seconds"] for t in items))
        else:
            row[mode] = pose_row(result, ref, prior, items)
        if smoke:
            try:
                online = detector.estimate(
                    model, frames, WRIST, strategy=mode, confidence=threshold
                )
            except ValueError as err:
                if str(err) != row[mode].get("error"):
                    raise
            else:
                if online != row[mode].get("result"):
                    raise RuntimeError("Direct YOLO call disagrees with cache")
    return row


def aggregate(rows):
    items = [item for row in rows for item in row["frames"]]
    failures = [
        dict(
            id=r["id"],
            confidence=r["max_conf"],
            radius=r["r_mm"],
            visible=r["visible"],
            explanation=r["confirm"]["error"],
        )
        for r in rows
        if "error" in r["confirm"]
    ]
    ranges = {}
    for left, right in ((0, 113), (113, 220), (220, 310), (310, 999)):
        subset = [r for r in rows if left <= r["r_mm"] < right]
        ranges[str(left)] = dict(
            n=len(subset),
            any_iou50=frequency(subset, "any_iou50"),
            returned=sum("result" in r["confirm"] for r in subset),
        )
    return dict(
        n=len(rows),
        frames=frame_scores(items),
        any_detection=frequency(rows, "any_detection"),
        any_iou50=frequency(rows, "any_iou50"),
        per_frame_seconds=stats([t["seconds"] for t in items]),
        groups={
            name: frame_scores([t for t in items if t["group"] == name])
            for name in ("empty", "tiny", "clipped", "interior")
        },
        pose={k: scoring([r[k] for r in rows]) for k in ("multi", "confirm", "matched")},
        ranges_mm=ranges,
        failures=failures,
    )


def check_decoder():
    # Две почти совпадающие рамки, отдельная обрезанная рамка и слабый кандидат.
    output = np.zeros((1, 5, 8400), np.float32)
    output[0, :, :4] = np.array(
        [
            [130, 180, 60, 40, 0.91],
            [131, 180, 60, 40, 0.86],
            [628, 550, 48, 40, 0.81],
            [200, 200, 20, 20, 0.45],
        ]
    ).T
    assert detector.decode(output * 0) == []
    rows = detector.decode(output)
    assert [d["xyxy"] for d in rows] == [[100, 80, 160, 120], [604, 450, 640, 480]]
    assert len(detector.decode(output, 0.25)) == 3
    assert np.isclose(detector.iou([0, 0, 3, 3], [1, 0, 4, 3]), 0.5)
    assert detector.stations().shape == (9, 6)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--smoke", action="store_true", help="Also run the detector directly on 2 scenes"
    )
    args = parser.parse_args()
    print("START", budget(True), flush=True)
    check_decoder()
    model = Calibration()
    data = json.loads((OUT / "dev96.json").read_bytes())
    desc = json.loads((detector.EXP / "export.json").read_bytes())
    rows = {t: [] for t in THRESHOLDS}
    for i, obs in enumerate(data["rows"]):
        key = obs["case"]["id"]
        if key != f"dev-{800000 + i:06}":
            raise RuntimeError("Unexpected split")
        with np.load(OUT / "dev96" / (key + ".npz"), allow_pickle=False) as z:
            q, rgb = z["q"], z["rgb"]
        frames = list(zip(q, rgb))
        log = json.loads((OUT / "predictions" / (key + ".json")).read_bytes())
        if (
            log["onnx_sha256"] != desc["sha256"]
            or log["rgb_sha256"] != hashlib.sha256(rgb).hexdigest()
        ):
            raise RuntimeError("Prediction hash mismatch")
        check_pair(key, obs, log)
        for t in THRESHOLDS:
            test = args.smoke and ((i == 0 and t == 0.7) or (i == 11 and t in (0.7, 0.25)))
            rows[t].append(score_case(model, frames, obs, log, t, smoke=test))
        if not (i + 1) % 16:
            print("DEV", i + 1, budget(), flush=True)
    if len(data["rows"]) != 96:
        raise RuntimeError("Expected 96 complete scenes")
    report = dict(
        onnx=desc["sha256"],
        split=data["cases_sha256"],
        native=json.loads((OUT / "reference.json").read_bytes()),
        summary={str(t): aggregate(r) for t, r in rows.items()},
        smoke=args.smoke,
        budget=budget(),
    )
    write(OUT / "evaluation.json", report)
    write(OUT / "pairs.json", rows)
    for t, d in report["summary"].items():
        print(
            "THRESHOLD",
            t,
            "FRAMES",
            d["frames"],
            "SCENES",
            d["any_detection"],
            d["any_iou50"],
            "POSE",
            [r["usable"] for r in d["pose"].values()],
        )


if __name__ == "__main__":
    main()
