"""Политика с независимой коррекцией освещения по запястным кадрам."""

import hashlib
import time

from simv4_budget import ROOT
from simv4_six import Service as Original


def calibration_files():
    # Проверка файлов внутри Kit не должна подгружать OpenCV из окружения модели.
    hand = ROOT / "outputs/rabbit-sim-v4-selfcal/hand.npz"
    return [
        ROOT / "src/simv4_selfcal.py",
        hand,
        hand.with_suffix(".json"),
        ROOT / ".cache/simv4-render/raster_fast.dll",
        ROOT / "src/simv4_render.py",
    ]


def hash_rgb(frames):
    h = hashlib.sha256()
    for _, image in frames:
        h.update(image)
    return h.hexdigest()


class Service(Original):
    def __init__(self, variant):
        if variant not in ("balance", "cal"):
            raise ValueError(variant)
        from src.simv4_balance import apply

        self.process = apply
        super().__init__("six")
        self.variant = variant
        self.diagnostics = None
        if self.variant == "cal":
            from src.simv4_selfcal import calibrate

            localize = self.policy.localizer

            def calibrated(model, frames, wrist):
                fitted, self.diagnostics = calibrate(frames, wrist)
                return localize(model, frames, fitted)

            self.policy.localizer = calibrated

    def predict(self, frames):
        self.diagnostics = None
        t = time.perf_counter()
        raw = hash_rgb(frames)
        changed = self.process(frames)
        milliseconds = 1000 * (time.perf_counter() - t)
        assert hash_rgb(frames) == raw
        pred = super().predict(changed)
        pred["processed_sha256"] = pred["rgb_sha256"]
        pred["rgb_sha256"] = raw
        pred["balance_ms"] = milliseconds
        if "vision_ms" in pred:
            pred["vision_ms"] += milliseconds
        if self.diagnostics is not None:
            pred["selfcal"] = self.diagnostics
        return pred
