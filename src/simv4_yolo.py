"""Запястный RGB → YOLO26s (NMS, CPU) → оценка позы по нескольким ракурсам."""

from __future__ import annotations

from pathlib import Path
from functools import lru_cache
import hashlib
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments/rabbit-sim-v4-yolo"
PROFILE = ROOT / "models/rabbit-yolo26s-nms-v1/inference.json"
CONF = 0.7
IOU = 0.7


def stations():
    from src.simv4_multiface import stations as scan

    return scan()


@lru_cache(maxsize=1)
def session():
    """Используется только CPUExecutionProvider, без загрузки PyTorch и Ultralytics."""
    data = json.loads((EXP / "export.json").read_bytes())
    weights = EXP / data["file"]
    profile = json.loads(PROFILE.read_bytes())
    if (
        data["profile"] != profile
        or profile["threshold"] != CONF
        or profile["predict"]["iou"] != IOU
        or data["end2end"]
    ):
        raise ValueError("YOLO26s profile changed")
    with weights.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != data["sha256"]:
            raise ValueError("YOLO26s ONNX hash mismatch")
    private = ROOT / ".cache/simv4-yolo-ort312"
    if sys.version_info[:2] == (3, 12) and private.is_dir() and str(private) not in sys.path:
        sys.path.append(str(private))
    import onnxruntime as ort

    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 1
    opt.inter_op_num_threads = 1
    opt.enable_cpu_mem_arena = False
    opt.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    runtime = ort.InferenceSession(str(weights), opt, providers=["CPUExecutionProvider"])
    if runtime.get_providers() != ["CPUExecutionProvider"]:
        raise RuntimeError("Only CPU expected")
    return runtime


def predict(rgb):
    """Вход уже RGB. Пиксели изображения 640×480 не интерполируются."""
    if rgb.dtype != np.uint8 or rgb.shape != (480, 640, 3):
        raise ValueError("Expected RGB uint8[480,640,3]")
    run = session()
    image = np.full((1, 3, 640, 640), 114, dtype=np.float32)
    image[0, :, 80:560] = rgb.transpose(2, 0, 1)
    image /= 255.0
    return run.run(["predictions"], {"images": image})[0]


def iou(box, boxes):
    b = np.asarray(boxes)
    a = np.asarray(box)
    side = np.maximum(0, np.minimum(a[2:], b[..., 2:]) - np.maximum(a[:2], b[..., :2]))
    overlap = np.prod(side, axis=-1)
    union = np.prod(a[2:] - a[:2]) + np.prod(b[..., 2:] - b[..., :2], axis=-1) - overlap
    return overlap / np.maximum(1.0e-9, union)


def decode(output, confidence=CONF):
    if not 0.05 <= confidence < 1.0:
        raise ValueError("Expected 0.05 ≤ confidence < 1")
    if output.shape != (1, 5, 8400) or not np.isfinite(output).all():
        raise ValueError("Expected raw, finite NMS-head outputs")
    candidates = output[0].T
    candidates = candidates[candidates[:, 4] > confidence]
    if not len(candidates):
        return []
    boxes = np.c_[
        candidates[:, :2] - candidates[:, 2:4] * 0.5, candidates[:, :2] + candidates[:, 2:4] * 0.5
    ]
    order = np.argsort(-candidates[:, 4], kind="stable")
    detections = []
    while order.size and len(detections) < 300:
        k = order[0]
        order = order[1:]
        order = order[iou(boxes[k], boxes[order]) <= IOU]
        box = boxes[k].copy()
        box[1::2] -= 80.0
        box = np.clip(box, 0, [640.0, 480.0, 640.0, 480.0])
        detections.append(dict(score=float(candidates[k, 4]), xyxy=box.tolist()))
    return detections


def detect(rgb, *, confidence=CONF):
    return decode(predict(rgb), confidence)


def associate(
    model, frames, wrist, detection_iter, *, strategy="confirm", target=True, confidence=CONF
):
    """Принимает итератор (номер кадра, список рамок). Удобно и для воспроизведения.

    При confirm первая подтверждённая рамка разрешает объединить все ракурсы.
    При matched учитываются только наблюдения, совпавшие с детектором.
    """
    from src import simv4_multiface as multi
    from src import simv4_rgb as rgb
    from src.simv4_wrist import _project

    if strategy not in {"confirm", "matched"}:
        raise ValueError("Unknown YOLO strategy")
    if not 0.05 <= confidence < 1.0:
        raise ValueError("Expected 0.05 ≤ confidence < 1")
    objects = None
    accepted = []
    attempted = 0
    seen = 0
    for i, rows in detection_iter:
        attempted += 1
        candidates = [row for row in rows if row["score"] > confidence]
        if not candidates:
            continue
        seen += 1
        if objects is None:
            objects, white = rgb.measurements(model, frames, wrist, rgb.load())
            by_frame = {o["frame"]: o for o in objects}
        if i not in by_frame:
            continue
        obs = by_frame[i]
        # Центр видимого силуэта, спроецированный в пиксели этого же кадра.
        u, v = _project(np.r_[obs["origin"], 0.0], white[i][1])
        for row in candidates:
            x0, y0, x1, y1 = row["xyxy"]
            if x0 <= u <= x1 and y0 <= v <= y1:
                accepted.append((obs, row))
                break
        if accepted and strategy == "confirm":
            break
    if not accepted:
        raise ValueError("yolo_unmatched" if seen else "yolo_missing")
    result = multi.solve(
        objects if strategy == "confirm" else [o for o, _ in accepted], multi.DEFAULT
    )
    if target:
        center, index, area = rgb._target(white)
        result.update(goal=(center / 1000.0).tolist(), goal_frame=index, white_mm2=area)
    selected, box = next(
        ((o, b) for o, b in accepted if o["frame"] == result["frame"]), accepted[0]
    )
    result.update(
        yolo_frame=selected["frame"],
        yolo_conf=box["score"],
        yolo_bbox=box["xyxy"],
        yolo_attempted=attempted,
        yolo_accepted=len(accepted),
        yolo_strategy=strategy,
        yolo_threshold=confidence,
    )
    return result


def estimate(model, frames, wrist, *, strategy="confirm", confidence=CONF):
    """Вход и выход совместимы с simv4_multiface. Без совпадения возбуждается ValueError."""
    scans = ((i, detect(image, confidence=confidence)) for i, (_, image) in enumerate(frames))
    return associate(model, frames, wrist, scans, strategy=strategy, confidence=confidence)
