"""Optional post-detection correction for a partly covered square. Uses only calibrated RGB and q."""

from __future__ import annotations

import cv2
import numpy as np
from src.simv4_wrist import _warp, _back, _target
from src import simv4_rgb as rgb

# Coordinates in mm, referred to the calibrated mat, identical to simv4_wrist._warp.
_ORIGIN = np.array([60.0, -210.0])
_MIN = _ORIGIN + 40.0
_MAX = _ORIGIN + [260.0, 380.0]


def _edge_candidates(mask, rough, dim):
    """Vote for a straight edge at the minimum or maximum of each visible row."""
    view = mask if dim == 0 else mask.T
    x, y = np.rint(rough - _ORIGIN).astype(int)[:: 1 if dim == 0 else -1]
    yy = view[max(0, y - 40) : y + 41]
    cols = np.arange(view.shape[1])
    region = yy & (abs(cols - x) <= 65)
    region = region[region.sum(axis=1) >= 5]
    if len(region) < 20:
        return x, 0, 0
    left = region.argmax(axis=1)
    right = region.shape[1] - 1 - region[:, ::-1].argmax(axis=1)
    left = left[(left > 3) & (left > x - 65)]
    right = right[(right < view.shape[1] - 4) & (right < x + 65)]
    votes = np.r_[left + 40, right - 40]
    votes = votes[(votes >= 39) & (votes < view.shape[1] - 39)]
    count = np.bincount(votes, minlength=view.shape[1])
    score = np.convolve(count, [1, 2, 1], mode="same")
    low, high = 40, view.shape[1] - 41
    peak = low + int(score[low : high + 1].argmax())
    support = int((abs(votes - peak) <= 1).sum())
    baseline = int((abs(votes - x) <= 2).sum())
    return peak, support, baseline


def _subpixel(gray_views, guess, change):
    """Use only edge points within two millimetres of the proposed straight segments."""
    samples = [[], []]
    for gray, camera in gray_views:
        for dim in range(2):
            edges = (
                cv2.absdiff(gray[:, :-1], gray[:, 1:])
                if dim == 0
                else cv2.absdiff(gray[:-1], gray[1:])
            )
            pix = cv2.findNonZero(edges)
            if pix is None:
                continue
            uv = pix[:, 0, :].astype(float)
            uv[:, dim] += 0.5
            pt = _back(uv, camera, 0.6)
            delta = pt - guess
            for axis in np.flatnonzero(change):
                good = (abs(abs(delta[:, axis]) - 40.0) < 2.0) & (abs(delta[:, 1 - axis]) < 36.0)
                good &= abs(pt[:, axis] - [210.0, 0.0][axis]) < [149.9, 209.9][axis]
                samples[axis].extend(pt[good, axis] - np.sign(delta[good, axis]) * 40.0)
    loc = guess.copy()
    for i in np.flatnonzero(change):
        values = np.asarray(samples[i])
        if len(values) >= 16:
            robust = values[abs(values - np.median(values)) < 1.1]
            if len(robust) >= 12:
                loc[i] = float(np.mean(robust))
    return np.clip(loc, _MIN, _MAX)


def correct(gray_views, initial=None):
    """Return the center in mm and diagnostics. Preserve the baseline whenever evidence is weak."""
    if initial is None:
        initial = _target(gray_views)[0]
    initial = np.asarray(initial, float)
    if initial.shape != (2,) or not np.isfinite(initial).all():
        raise ValueError("Expected finite two-vector")
    mos = np.bitwise_or.reduce([_warp(m, c) for m, c in gray_views])
    mos[:3] = mos[-3:] = mos[:, :3] = mos[:, -3:] = 0
    mos = cv2.morphologyEx(mos, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    scores = [_edge_candidates(mos, initial, axis) for axis in range(2)]
    loc = initial.copy()
    changes = np.zeros(2, bool)
    for i, (index, support, baseline) in enumerate(scores):
        proposed = _ORIGIN[i] + index
        if support >= 24 and support >= baseline + 8 and abs(proposed - initial[i]) > 1.5:
            loc[i] = proposed
            changes[i] = True
    details = dict(origin_mm=initial.tolist(), votes=scores, changed=False)
    if not changes.any():
        return initial.copy(), details
    refined = _subpixel(gray_views, loc, changes)
    center = np.rint(refined - _ORIGIN).astype(int)
    score = cv2.boxFilter(
        mos, cv2.CV_32F, (81, 81), normalize=False, borderType=cv2.BORDER_CONSTANT
    )
    peak = float(score[40:381, 40:261].max())
    visible = float(score[center[1], center[0]])
    if visible < max(1300.0, 0.98 * peak):
        return initial.copy(), dict(details, rejected="coverage")
    out = np.where(changes, refined, initial)
    return out, dict(details, changed=True, center_mm=out.tolist())


def refine(model, frames, wrist, local):
    """After YOLO and RGB6, before MatFrame.world and before computing aim_features. New dict."""
    if "aim_features" in local or "predicted_drift_mm" in local:
        raise ValueError("Apply square refinement before calculating arm features")
    _, gray = rgb.measurements(model, frames, wrist, rgb.load())
    estimate, info = correct(gray, np.asarray(local["goal"]) * 1000.0)
    out = dict(local)
    if info["changed"]:
        out["goal"] = (estimate * 0.001).tolist()
    return out, info
