"""Метрики только для оценки по результатам PhysX, с явным контролем захвата."""

import numpy as np
from src.simv4_cases import TABLE, CELL, HZ, vertices
from src.rabbit_placement import overlap


def score(track, goal, phases=None):
    # 6 measured q + 7 rigid pose (xyz,wxyz) + 6 world velocity + 2 finger forces.
    assert track.ndim == 2 and track.shape[1] == 21 and np.isfinite(track).all()
    p = vertices(track[:, 6:13])
    center = (p.min(1) + p.max(1)) / 2
    bottom = p[:, :, 2].min(1) - TABLE
    margin = (np.array(CELL["goal_size_xy_m"]) / 2 - np.abs(p[:, :, :2] - goal)).min((1, 2))
    linear = np.linalg.norm(track[:, 13:16], axis=1)
    spin = np.linalg.norm(track[:, 16:19], axis=1)
    forces = track[:, 19:21]
    jaw = track[:, 5]
    grasp = (forces.min(1) > 0.005) & (jaw < 0.65)
    height = bottom > 0.020
    count = max(1, round(HZ * 0.2))
    streaks = np.flatnonzero(
        np.convolve((height & grasp).astype(int), np.ones(count, int), "valid") >= count
    )
    lifted = len(streaks) > 0
    free = (forces.max(1) < 0.005) & (jaw > 0.8)
    rest = (np.abs(bottom) < 0.008) & (linear < 0.025) & (spin < 0.5) & free
    settled = bool(len(rest) >= HZ and rest[-HZ:].all())
    released = bool(lifted and free[streaks[0] + count :].any())
    strict = bool(released and settled and min(margin[-HZ:]) >= 0.0)
    area = (
        min(overlap(pts, goal, CELL["goal_size_xy_m"]) for pts in p[-HZ:])
        if released and settled
        else 0.0
    )
    success = bool(area > 1e-6)
    fault = (
        "no_contact"
        if not grasp.any()
        else "no_lift"
        if not lifted
        else "not_released"
        if not released
        else "unstable"
        if not settled
        else "miss"
        if not success
        else "partial"
        if not strict
        else "full"
    )
    return dict(
        success=success,
        full=strict,
        lift=bool(lifted),
        contact=bool(grasp.any()),
        release=released,
        settled=settled,
        outcome=fault,
        pair_steps=int(grasp.sum()),
        overlap_mm2=round(area, 2),
        margin_mm=round(float(margin[-1] * 1000), 3),
        offset_mm=((center[-1, :2] - goal) * 1000).round(3).tolist(),
        distance_mm=round(float(np.linalg.norm(center[-1, :2] - goal) * 1000), 3),
        height_mm=round(float(max(bottom) * 1000), 2),
        steps=len(track),
        seconds=round(len(track) / HZ, 3),
    )


def summary(rows):
    from collections import Counter

    n = len(rows)
    return dict(
        n=n,
        **{
            key: sum(bool(r.get(key)) for r in rows)
            for key in ("contact", "lift", "release", "settled", "success", "full")
        },
        outcomes=dict(Counter(r["outcome"] for r in rows)),
    )
