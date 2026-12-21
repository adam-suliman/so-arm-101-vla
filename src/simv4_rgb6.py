"""Необязательная модель шести опор. На входе только RGB с запястья, q и калибровка."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import hashlib
import json

from src import simv4_multiface as multi
from src.simv4_intent import prepare_observation

DEFAULT = Path(__file__).resolve().parents[1] / "outputs/rabbit-sim-v4-rgb6/first/weights.npz"


@lru_cache(maxsize=4)
def validate(weights=DEFAULT):
    path = Path(weights)
    manifest = json.loads(path.with_suffix(".json").read_bytes())
    with path.open("rb") as file:
        actual = hashlib.file_digest(file, "sha256").hexdigest()
    if manifest["schema"] != "rgb6-1" or manifest["sha256"] != actual:
        raise ValueError("Несовместимая контрольная сумма RGB6")
    _, heads = multi.load(path)
    if len(heads) != 6:
        raise ValueError("Ожидалось шесть регрессоров")
    return actual


def refine(model, frames, wrist, confirmed, *, weights=DEFAULT):
    """Повторная оценка фигурки после подтверждения YOLO. Квадрат и рамка остаются прежними."""
    if "error" in confirmed:
        raise ValueError(confirmed["error"])
    if "yolo_bbox" not in confirmed or not 0.25 <= confirmed["yolo_conf"] <= 1.0:
        raise ValueError("yolo_missing")
    validate(weights)
    result = {
        k: v
        for k, v in confirmed.items()
        if k not in ("aim_features", "approach_mode", "predicted_drift_mm")
    }
    result.update(multi.estimate_object(model, frames, wrist, weights=Path(weights)))
    result["pose_model"] = "rgb6-1"
    return result


def estimate(model, frames, wrist, *, weights=DEFAULT):
    """Исходная подтверждённая детекция, затем геометрия наблюдения до поправки прицеливания."""
    from src.simv4_yolo_retry import estimate as detector

    confirmed = detector(model, frames, wrist)
    return refine(model, frames, wrist, confirmed, weights=weights)


def localizer(model, frames, wrist, *, weights=DEFAULT):
    """Вариант для присваивания policy.localizer при проверке key4 с ранней остановкой обзора."""
    return prepare_observation(
        estimate(model, frames, wrist, weights=weights), inner=True, compensate=True
    )
