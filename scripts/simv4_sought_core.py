"""Контроллер обзора SO-101. Доступны измерения энкодеров, RGB, калибровка и команды самой руки."""

from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np

from src.simv4_action import scan_motion, interpolate, LIMITS
from src.simv4_cases import SETUP, HZ
from src.simv4_wrist import stations, _camera, _project
from src.rabbit_sim import stations as candidates

ROOT = Path(__file__).resolve().parents[1]
GATE = json.loads((ROOT / "configs/rabbit_search.json").read_bytes())["gate"]
VISION = ("multi", "yolo", "yolo-roi")
STEP = 10
CYCLE = 600
ATTEMPTS = 3
FRAMES = GATE["min_frames"]


def overview():
    return stations()[0].copy()


def scan():
    st = stations()
    commands, marks = scan_motion(st)
    assert len(st) == 9 and np.array_equal(commands[-1], st[-1].astype("f"))
    return commands, marks


def bank():
    return np.asarray(
        candidates(dict(SETUP, scan_extra_deg=[[19, -17, 82, 0, 30], [-26, 32, 82, 0, 30]]))
    )


def rank(model, xy):
    """Проекция оценки, полученной от локализатора. Координаты среды сюда не передаются."""
    if np.shape(xy) != (2,) or not np.isfinite(xy).all():
        raise ValueError("invalid_visual_estimate")
    position = np.r_[np.asarray(xy) * 1000.0, 18.0]
    result = []
    for index, q in enumerate(bank()):
        camera = _camera(model, q + np.deg2rad([0, 1.3, 1.6, 0, 0, 0]), SETUP["wrist"])
        if (position - camera[0]) @ camera[1][:, 2] <= 0.0:
            continue
        uv = _project(position, camera)
        error = float(np.linalg.norm(uv - [315.0, 235.0]))
        result.append(dict(index=index, score_px=error, uv=uv.tolist()))
    if not result:
        raise ValueError("no_camera_view")
    return sorted(result, key=lambda c: c["score_px"])[:ATTEMPTS]


def approach(q, index):
    goal = bank()[index]
    # После подъезда 30 тактов в покое. Для подтверждения берём три последовательных снимка.
    commands, marks = interpolate(q, [goal], [1.35], [1.0])
    return commands, np.arange(int(marks[0]) - FRAMES + 1, int(marks[0]) + 1, dtype=int)


def go_home(q):
    """После окончания политики. Сначала разжать, поднять без разворота основания, затем обзор."""
    start = np.clip(np.asarray(q, dtype=float), *LIMITS.T)
    final = overview()
    opened = start.copy()
    opened[5] = max(1.15, opened[5])
    high = stations()
    via = high[np.argmin(abs(high[:, 0] - start[0]))].copy()
    via[[0, 4, 5]] = opened[[0, 4, 5]]
    before = final.copy()
    before[5] = opened[5]
    commands, marks = interpolate(
        start, [opened, via, before, final], [0.8, 1.55, 1.7, 0.75], [0.25, 0.28, 0.28, 1.2]
    )
    return commands, marks


def gate(candidates_per_image):
    """Центр рамки, запас по краям, размер и дрейф в синхронных кадрах. Симуляция идёт при 30 Гц."""
    if len(candidates_per_image) != FRAMES or 1000 / HZ > GATE["max_gap_ms"]:
        raise ValueError("bad_confirmation_cadence")
    w, h = GATE["image_size"]
    a, b, c, d = GATE["roi_xyxy"]
    low, high = GATE["area_fraction"]
    picked = []
    centers = []
    for boxes in candidates_per_image:
        reason = "missing"
        for item in boxes:
            if "score" in item and item["score"] < GATE["min_confidence"]:
                reason = "confidence"
                continue
            x0, y0, x1, y1 = item["xyxy"]
            x, y = (x0 + x1) / 2, (y0 + y1) / 2
            if not (a <= x <= c and b <= y <= d):
                reason = "outside_roi"
            elif min(x0, y0, w - x1, h - y1) < GATE["border_px"]:
                reason = "border"
            elif not low <= ((x1 - x0) * (y1 - y0) / (w * h)) <= high:
                reason = "area"
            else:
                picked.append(item)
                centers.append([x, y])
                break
        else:
            return dict(ok=False, reason=reason, centers=centers, picked=picked)
    points = np.array(centers)
    drift = float(np.linalg.norm(points[:, None] - points[None, :], axis=-1).max())
    ok = drift <= GATE["max_drift_px"]
    return dict(
        ok=ok, reason="confirmed" if ok else "drift", centers=centers, picked=picked, drift_px=drift
    )


def frames_sha(frames):
    checksum = hashlib.sha256()
    for q, rgb in frames:
        if (
            np.asarray(q).shape != (6,)
            or not np.isfinite(q).all()
            or rgb.shape != (480, 640, 3)
            or rgb.dtype != np.uint8
        ):
            raise ValueError("Некорректное показание камеры")
        checksum.update(rgb.tobytes())
    return checksum.hexdigest()
