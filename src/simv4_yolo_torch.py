"""TorchScript backend for the calibrated YOLO26s → multi pipeline.

The NMS, association, and downstream pose estimate are shared with simv4_yolo.
This module does not import Ultralytics, ORT, or create another worker.
"""

from __future__ import annotations

from functools import lru_cache
import hashlib
import json
import numpy as np

from src import simv4_yolo as base
from src.simv4_yolo import associate, decode

CONF = 0.25
DEFAULT_BATCH = 3


@lru_cache(maxsize=2)
def session(device="cuda"):
    import torch

    info = json.loads((base.EXP / "torchscript.json").read_bytes())
    profile = json.loads(base.PROFILE.read_bytes())
    if (
        info["profile"] != profile
        or info["end2end"]
        or info["dtype"] != "float32"
        or profile["predict"]["iou"] != base.IOU
    ):
        raise ValueError("YOLO26s TorchScript and NMS profiles disagree")
    weights = base.EXP / info["file"]
    with weights.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != info["sha256"]:
            raise ValueError("YOLO26s TorchScript hash mismatch")
    # map_location также переносит константы привязки рамок внутри traced-графа.
    return torch.jit.load(str(weights), map_location=torch.device(device)).eval()


def predict_batch(images, *, device="cuda"):
    """Ровно один вызов модели. Внешний autocast SmolVLA на него не влияет."""
    import torch

    batch = len(images)
    if not batch or any(im.dtype != np.uint8 or im.shape != (480, 640, 3) for im in images):
        raise ValueError("Expected a nonempty batch of 480×640 RGB uint8 images")
    dev = torch.device(device)
    run = session(device)
    # Сохраняем полную точность свёрток для сравнения с ONNX. TF32 меняет NMS у близких рамок.
    with (
        torch.inference_mode(),
        torch.autocast(device_type=dev.type, enabled=False),
        torch.backends.cudnn.flags(enabled=True, allow_tf32=False),
    ):
        source = torch.from_numpy(np.stack(images)).to(dev)
        tensor = torch.full((batch, 3, 640, 640), 114.0, device=dev, dtype=torch.float32)
        tensor[:, :, 80:560].copy_(source.permute(0, 3, 1, 2))
        tensor.div_(255.0)
        del source
        output = run(tensor)
        if output.shape != (batch, 5, 8400) or output.dtype != torch.float32:
            raise ValueError("Expected batched float32 XYWH and score")
        return output.cpu().numpy()


def detect(rgb, *, confidence=CONF, device="cuda"):
    return decode(predict_batch([rgb], device=device), confidence)


def detections(frames, *, confidence=CONF, device="cuda", batch=DEFAULT_BATCH):
    """После подтверждения ближайшие оставшиеся батчи не вычисляются."""
    if not isinstance(batch, int) or batch < 1 or batch > 9:
        raise ValueError("Expected a batch size of 1..9")
    for start in range(0, len(frames), batch):
        block = frames[start : start + batch]
        predictions = predict_batch([image for _, image in block], device=device)
        for k in range(len(block)):
            yield start + k, decode(predictions[k : k + 1], confidence)


def estimate(
    model, frames, wrist, confidence=CONF, *, device="cuda", batch=DEFAULT_BATCH, strategy="confirm"
):
    scans = detections(frames, confidence=confidence, device=device, batch=batch)
    return associate(model, frames, wrist, scans, strategy=strategy, confidence=confidence)
