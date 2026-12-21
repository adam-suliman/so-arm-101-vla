"""Независимая серия. Зафиксировано 0,25, 32 новых положения и 32 пустые сцены."""

from simv4_yolo_eval import (
    Calibration,
    SETUP,
    detector,
    WRIST,
    multi,
    budget,
    OUT,
    write,
    score_case,
    aggregate,
)
from simv4_rgb_data import Renderer, cases, scan, truth, jitter, LABELS, fingerprint
import hashlib
import json
import time

import numpy as np
import cv2

THRESHOLD = 0.25
FOLDER = OUT / "control"


def capture(renderer, case, q, empty):
    pose, ref = truth(case)
    if empty:
        # Полностью за камерой. Отсутствие объекта проверяется по маске каждого кадра.
        pose[2] = 2.0
    frames, labels = [], []
    for joints in q:
        rgb, semantics, _ = renderer.debug(joints, pose, case["goal"])
        frames.append((joints, rgb))
        obj = (semantics == LABELS["rabbit"]).astype(np.uint8)
        x, y, w, h = cv2.boundingRect(obj)
        labels.append(
            dict(
                xyxy=[x, y, x + w, y + h],
                pixels=int(obj.sum()),
                clipped=bool(w and (x == 0 or y == 0 or x + w == 640 or y + h == 480)),
                hand_px=int(np.sum(semantics >= LABELS["link"])),
                field_px=int(np.sum(semantics == LABELS["goal"])),
            )
        )
    if empty:
        if any(label["pixels"] for label in labels):
            raise RuntimeError("Negative contains rabbit")
        if not all(label["hand_px"] for label in labels) or not any(
            label["field_px"] for label in labels
        ):
            raise RuntimeError("Expected gripper in every frame and square in scan")
    return frames, labels, ref


def predict(frames):
    records = []
    for _, rgb in frames:
        t = time.perf_counter()
        y = detector.predict(rgb)
        boxes = detector.decode(y, THRESHOLD)
        records.append(
            dict(
                detections=boxes,
                maximum=float(y[0, 4].max()),
                seconds=time.perf_counter() - t,
                rgb_sha256=hashlib.sha256(rgb).hexdigest(),
            )
        )
    return records


def negative(model, frames, labels, records):
    attempts = ((i, r["detections"]) for i, r in enumerate(records))
    try:
        result = detector.associate(model, frames, WRIST, attempts, confidence=THRESHOLD)
    except ValueError as exc:
        if str(exc) not in ("yolo_missing", "yolo_unmatched", "rabbit_missing"):
            raise
        outcome = str(exc)
    else:
        outcome = result
    try:
        raw = multi.estimate_object(model, frames, WRIST)
    except ValueError as exc:
        if str(exc) != "rabbit_missing":
            raise
        raw = str(exc)
    return dict(
        result=outcome,
        multi=raw,
        maximum=max(r["maximum"] for r in records),
        detections=sum(bool(r["detections"]) for r in records),
        hand_frames=sum(label["hand_px"] > 0 for label in labels),
        hand_field_frames=sum(label["hand_px"] > 0 and label["field_px"] > 0 for label in labels),
        hashes=[r["rgb_sha256"] for r in records],
    )


def main():
    print("START", budget(True), flush=True)
    model = Calibration()
    renderer = Renderer(model, SETUP, fast=True, cache_views=9)
    positions = scan()
    data = cases("dev", 32, 800096)
    FOLDER.mkdir(exist_ok=True, parents=True)
    positive, blank = [], []
    desc = json.loads((detector.EXP / "export.json").read_bytes())
    for empty in [False, True]:
        for i, case in enumerate(data):
            key = case["id"]
            suffix = "blank" if empty else "positive"
            file = FOLDER / f"{key}-{suffix}.json"
            q = jitter(positions, case["seed"], 0.5) if empty else positions
            if file.exists():
                snapshot = json.loads(file.read_bytes())
                if (
                    snapshot["case"] != case
                    or snapshot["weights"] != desc["sha256"]
                    or snapshot["threshold"] != THRESHOLD
                    or snapshot["q"] != q.tolist()
                ):
                    raise RuntimeError("Stale control file")
                result = snapshot["result"]
            else:
                frames, labels, ref = capture(renderer, case, q, empty)
                records = predict(frames)
                if empty:
                    result = negative(model, frames, labels, records)
                else:
                    baseline = multi.estimate(model, frames, WRIST)
                    obs = dict(truth_mm=ref.tolist(), multi=baseline, labels=labels)
                    result = score_case(model, frames, obs, dict(id=key, frames=records), THRESHOLD)
                write(
                    file,
                    dict(
                        case=case,
                        weights=desc["sha256"],
                        threshold=THRESHOLD,
                        q=q.tolist(),
                        empty=empty,
                        records=records,
                        labels=labels,
                        result=result,
                    ),
                )
                del frames
            (blank if empty else positive).append(result)
            info = budget()
            if not (i + 1) % 8:
                print(suffix, i + 1, info, flush=True)
        if not empty:
            summary = aggregate(positive)
            write(OUT / "control_positive.json", summary)
            print(
                "POSITIVE",
                summary["any_iou50"],
                summary["pose"]["confirm"]["usable"],
                summary["pose"]["matched"]["usable"],
                flush=True,
            )
    stats = dict(
        scenes=len(blank),
        frames=sum(len(b["hashes"]) for b in blank),
        distinct=len({sha for b in blank for sha in b["hashes"]}),
        both=sum(b["hand_field_frames"] for b in blank),
        hand=sum(b["hand_frames"] for b in blank),
        maximum=max(b["maximum"] for b in blank),
        fp_frames=sum(b["detections"] for b in blank),
        fp_scenes=sum(b["detections"] > 0 for b in blank),
        accepted=sum(isinstance(b["result"], dict) for b in blank),
        baseline_accepted=sum(isinstance(b["multi"], dict) for b in blank),
    )
    write(
        OUT / "control.json",
        dict(
            threshold=THRESHOLD,
            split=fingerprint(data),
            onnx=desc["sha256"],
            positive=summary,
            empty=stats,
            budget=budget(),
        ),
    )
    print("EMPTY", stats)


if __name__ == "__main__":
    main()
