"""Proposals for a second confirmation pass after the unchanged YOLO26s 0.25 search fails."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if "--kit" not in sys.argv:
    sys.path.append(str(ROOT / ".cache/simv4-extra"))

import cv2
import numpy as np
from src import simv4_rgb6 as six
from src import simv4_yolo_retry as old
from src import simv4_yolo as yolo
from simv4_clearance_goal import refine as goal_refine
from src.simv4_intent import prepare_observation

CONF = 0.25
BATCH = 3
MISSES = frozenset(("yolo_missing", "yolo_unmatched"))
# All image transforms are global, including the background and the gripper. No synthetic contour.
# name -> contrast, offset, blue and green white-balance factors, blur sigma in output pixels
LIGHT = {
    "day": (2.85, -48.0, 1.19, 1.02, 0.85),
    "bright": (3.65, -71.0, 1.25, 1.04, 1.10),
    "light": (2.20, -24.0, 1.13, 1.02, 0.65),
    "plain": (1.0, 0.0, 1.0, 1.0, 0.0),
    "soft": (1.6, 0.0, 1.0, 1.0, 0.80),
    "sharp": (3.2, -60.0, 1.20, 1.03, 0.0),
}
# Input rank, direction of the estimated head in RGB (+y downward), longest span, color LUT, mirror.
PROBES = (
    (0, 135.0, 205.0, "day", False),
    (0, 90.0, 175.0, "bright", False),
    (0, -45.0, 218.0, "light", True),
    (0, -90.0, 210.0, "day", False),
    (0, 45.0, 157.0, "day", True),
    (0, 180.0, 174.0, "sharp", False),
    (0, 0.0, 140.0, "bright", False),
    (0, 120.0, 120.0, "soft", True),
    (0, -135.0, 260.0, "light", False),
    (1, 135.0, 215.0, "bright", False),
    (2, -90.0, 190.0, "light", False),
    (1, 90.0, 178.0, "day", True),
)
EXPLORATORY = PROBES + tuple(
    (0, rot, span, color, mirror)
    for rot in (0.0, 45.0, 90.0, 135.0, 180.0, -135.0, -90.0, -45.0)
    for span, color, mirror in (
        (154.0, "day", False),
        (212.0, "bright", True),
        (184.0, "plain", False),
        (258.0, "soft", True),
        (208.0, "sharp", False),
        (138.0, "light", True),
    )
)


def spec(variant):
    rank, angle, width, light, mirror = variant
    name = f"prec-{rank}-{int(angle)}-{int(width)}-{light}-{'m' if mirror else 'n'}"
    return name, rank, angle, width, 1.0


@lru_cache(maxsize=6)
def lookup(light):
    contrast, offset, blue, green, _ = LIGHT[light]
    lut = (np.arange(256)[:, None] * contrast + offset) * np.array([1.0, green, blue])
    return np.rint(np.clip(lut, 0.0, 255.0)).astype(np.uint8)[None, :]


@dataclass
class Proposal(old.Proposal):
    light: str

    def image(self, frames):
        original = super().image(frames)
        if self.light == "plain":
            return original
        adjusted = cv2.LUT(original, lookup(self.light))
        sigma = LIGHT[self.light][-1]
        if sigma > 0.0:
            adjusted = cv2.GaussianBlur(adjusted, (5, 5), sigma)
        return adjusted


def prepare(model, frames, wrist, variants=PROBES):
    raw = old.prepare(model, frames, wrist, tuple(map(spec, variants)))
    if not raw:
        return []
    proposals = []
    for old_view, variant in zip(raw, variants, strict=True):
        affine = old_view.affine.copy()
        if variant[-1]:
            affine[0] *= -1.0
            affine[0, 2] += 639.0
        outline = old.apply(old_view.source.outline, affine)
        roi = np.r_[outline.min(0), outline.max(0)]
        proposals.append(Proposal(old_view.name, old_view.source, affine, roi, 1.0, variant[-2]))
    return proposals


def restored(model, frames, wrist, proposal, box, attempted, previous):
    """Repeat association on the original frame and use only the original q/RGB pair for RGB6."""
    score = float(box["score"])
    if not CONF < score <= 1.0 or previous not in MISSES or not proposal.matches(box["xyxy"]):
        raise ValueError("yolo_unmatched")
    rect, poly = proposal.register(box["xyxy"])
    key = proposal.source.index
    obs = yolo.associate(
        model, frames, wrist, [(key, [dict(score=score, xyxy=rect.tolist())])], confidence=CONF
    )
    obs.update(
        yolo_retry=True,
        yolo_initial_error=previous,
        yolo_variant=proposal.name,
        yolo_attempted=len(frames) + len(old.DEFAULT) + attempted,
        yolo_retry_box=box["xyxy"],
        yolo_retry_poly=poly.tolist(),
        yolo_retry_affine=proposal.affine.tolist(),
        yolo_extra=attempted,
        yolo_probe_sha=hashlib.sha256(proposal.image(frames)).hexdigest(),
    )
    return six.refine(model, frames, wrist, obs)


def extra(model, frames, wrist, previous, *, variants=PROBES, device="cuda", audit=None):
    if previous not in MISSES:
        raise ValueError(previous)
    proposals = prepare(model, frames, wrist, variants)
    if not proposals:
        raise ValueError(previous)
    accepted, any_box = old.review(frames, proposals, CONF, device=device, batch=BATCH, audit=audit)
    if accepted is None:
        raise ValueError("yolo_unmatched" if any_box else previous)
    return restored(model, frames, wrist, *accepted, previous)


def finish(model, frames, wrist, raw):
    refined, info = goal_refine(model, frames, wrist, raw)
    if info["changed"]:
        refined["square_adjustment"] = dict(
            original=raw["goal"], edge=info["edge"]["changed"], projection_mm=info["projection_mm"]
        )
    return prepare_observation(refined, inner=True, compensate=True)


def estimate(model, frames, wrist):
    """Fixed old search first. No recovery for target_missing, malformed observations or execution errors."""
    try:
        raw = six.estimate(model, frames, wrist)
    except ValueError as exc:
        if str(exc) not in MISSES:
            raise
        raw = extra(model, frames, wrist, str(exc))
    return finish(model, frames, wrist, raw)
