"""Optional precision search. Ordinary YOLO/RGB6 first, extra confirmed views only after a miss."""

from __future__ import annotations

import numpy as np
import simv4_precision_vision as v

# Chosen globally before the paired test. Individual cases never choose a repeat recipe.
PROBES = v.PROBES


def estimate(model, frames, wrist):
    """Same signature as simv4_rgb6.localizer. No scene variables, application or execution clock."""
    try:
        raw = v.six.estimate(model, frames, wrist)
    except ValueError as err:
        if str(err) not in v.MISSES:
            raise
        raw = v.extra(model, frames, wrist, str(err), variants=PROBES)
    return v.finish(model, frames, wrist, raw)


def diagnostics(saved):
    """Small side log. The policy reads only the standard output of observed_features."""
    delta = 0.0
    change = saved.get("square_adjustment")
    if change:
        delta = float(np.linalg.norm(np.subtract(saved["goal"], change["original"])) * 1000.0)
    return dict(
        extra_yolo=bool(saved.get("yolo_extra")),
        extra_variant=saved["yolo_variant"] if "yolo_extra" in saved else None,
        adjusted=bool(change),
        delta_mm=delta,
        edge=bool(change and change["edge"]),
        projected=bool(change and change["projection_mm"] > 0.0),
    )


def _agree(actual, stored, key="estimate"):
    if isinstance(stored, dict):
        assert isinstance(actual, dict) and actual.keys() == stored.keys(), key
        for name, value in stored.items():
            _agree(actual[name], value, key + "." + name)
    elif isinstance(stored, list):
        assert isinstance(actual, list) and len(stored) == len(actual), key
        for a, b in zip(actual, stored, strict=True):
            _agree(a, b, key)
    elif isinstance(stored, float):
        assert np.isfinite(stored) and abs(float(actual) - stored) <= 1.0e-8, key
    else:
        assert type(actual) is type(stored) and actual == stored, key


def _rectangle(values):
    box = np.asarray(values, float)
    assert box.shape == (4,) and np.isfinite(box).all()
    assert np.all(box >= 0.0) and np.all(box <= [640.0, 480.0, 640.0, 480.0])
    assert np.all(box[2:] > box[:2])
    return box.tolist()


def original_detection(model, frames, wrist, saved):
    """CPU replay of registration, association and RGB6, with YOLO evidence from the saved scan."""
    j = saved["yolo_frame"]
    score = saved["yolo_conf"]
    assert saved["pose_model"] == "rgb6-1" and saved["yolo_strategy"] == "confirm"
    assert 0 <= j < len(frames) and v.CONF < score <= 1.0 and saved["yolo_threshold"] == v.CONF
    item = dict(score=score, xyxy=_rectangle(saved["yolo_bbox"]))
    if not saved["yolo_retry"]:
        it = [(i, []) for i in range(j)] + [(j, [item])]
        raw = v.yolo.associate(model, frames, wrist, it, confidence=v.CONF)
        raw["yolo_retry"] = False
        return v.six.refine(model, frames, wrist, raw)
    reason = saved["yolo_initial_error"]
    assert reason in v.MISSES
    box = dict(score=score, xyxy=_rectangle(saved["yolo_retry_box"]))
    if "yolo_extra" in saved:
        order = saved["yolo_extra"]
        assert 1 <= order <= len(PROBES)
        proposals = v.prepare(model, frames, wrist, PROBES)
        assert len(proposals) == len(PROBES)
        chosen = proposals[order - 1]
        assert chosen.name == saved["yolo_variant"] and chosen.source.index == j
        return v.restored(model, frames, wrist, chosen, box, order, reason)
    order = saved["yolo_attempted"] - len(frames)
    proposals = v.old.prepare(model, frames, wrist)
    assert 1 <= order <= len(proposals) == len(v.old.DEFAULT)
    chosen = proposals[order - 1]
    assert (
        chosen.name == saved["yolo_variant"]
        and chosen.source.index == j
        and chosen.matches(box["xyxy"])
    )
    rect, poly = chosen.register(box["xyxy"])
    raw = v.yolo.associate(
        model, frames, wrist, [(j, [dict(score=score, xyxy=rect.tolist())])], confidence=v.CONF
    )
    raw.update(
        yolo_retry=True,
        yolo_initial_error=reason,
        yolo_attempted=len(frames) + order,
        yolo_variant=chosen.name,
        yolo_retry_box=box["xyxy"],
        yolo_retry_poly=poly.tolist(),
        yolo_retry_affine=chosen.affine.tolist(),
    )
    return v.six.refine(model, frames, wrist, raw)


def verify(model, frames, wrist, saved, *, enhanced=True):
    """No Torch import. Re-run deterministic steps downstream of the accepted detection."""
    if not __debug__:
        raise RuntimeError("Checks required")
    if not enhanced and ("yolo_extra" in saved or "square_adjustment" in saved):
        raise ValueError("Unexpected precision data on baseline")
    raw = original_detection(model, frames, wrist, saved)
    actual = (
        v.finish(model, frames, wrist, raw) if enhanced else v.prepare_observation(raw, True, True)
    )
    _agree(actual, saved)
    return actual
