"""Слепые старты с целями на границах и поверхностями, частично занятыми фигуркой.

Этот модуль вызывают генератор сцен и оценка. Политика его не использует.
"""

from __future__ import annotations

import math
import random
import numpy as np
from scipy.spatial import ConvexHull

from src.rabbit_placement import overlap
from src.simv4_cases import CELL, reset_pose, vertices

SPLITS = {"pilot": (176_000_000, 8), "edge": (177_000_000, 256), "near": (178_000_000, 128)}
CENTER = np.array(CELL["mat_center_xy_m"])
HALF = np.array(CELL["mat_size_xy_m"]) / 2
MARK = np.array(CELL["goal_size_xy_m"]) / 2
CORNERS = ("x-y-", "x-y+", "x+y-", "x+y+")
SIDES = ("x-", "x+", "y-", "y+")
CLOSE = ("full", "high", "low", "clear")
PILOT = (
    ("x-y-", "interior"),
    ("x+y+", "flush"),
    ("x+", "interior"),
    ("y-", "flush"),
    ("inside", "full"),
    ("x-y+", "high"),
    ("x+y-", "low"),
    ("y+", "clear"),
)


def design(suite, i):
    """Граница цели, положение зайца, принудительная грань зайца или None."""
    if suite == "pilot":
        target, group = PILOT[i]
        return target, group, {1: "x-", 3: "y+"}.get(i)
    if suite == "edge":
        target = (CORNERS + SIDES)[i % 8]
        if (i // 8) % 2:
            return target, "flush", SIDES[(i // 16 + i % 8) % 4]
        return target, "interior", None
    if suite == "near":
        k = i // 4
        target = (CORNERS + SIDES)[(k // 2 + i % 4) % 8] if k % 2 else "inside"
        return target, CLOSE[i % 4], None
    raise ValueError(suite)


def place(rng, half, side, inset, fixed=0.0):
    xy = CENTER.copy()
    for i, letter in enumerate("xy"):
        room = HALF[i] - half[i]
        if letter in side:
            sign = 1 if letter + "+" in side else -1
            xy[i] += sign * (room - fixed)
        else:
            xy[i] += rng.uniform(-room + inset, room - inset)
    return xy


def group_of(area, total, margin):
    if margin >= 0:
        return "full"
    if area <= 1.0e-6:
        return "clear"
    return "high" if area >= 0.5 * total else "low"


def gap(xy, goal):
    """Кратчайшее расстояние между непересекающимися выпуклыми контурами в метрах."""
    square = goal + MARK * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    poly = xy[ConvexHull(xy).vertices]

    def distance(a, b):
        d = np.roll(b, -1, axis=0) - b
        r = a[:, None, :] - b
        t = np.clip(np.sum(r * d, axis=-1) / np.sum(d * d, axis=-1), 0.0, 1.0)
        return np.linalg.norm(r - t[..., None] * d, axis=-1).min()

    return float(min(distance(poly, square), distance(square, poly)))


def margins(lo, hi):
    values = np.stack((lo - CENTER + HALF, CENTER + HALF - hi), axis=1).ravel()
    return {k: round(float(1000 * v), 6) for k, v in zip(SIDES, values, strict=True)}


def measure(pose, goal):
    """Только метрики физической 46-вершинной оболочки. Все площади в мм²."""
    goal = np.asarray(goal)
    xy = vertices(pose)[0, :, :2]
    total = ConvexHull(xy).volume * 1.0e6
    area = overlap(xy, goal, MARK * 2)
    target = float((MARK - np.abs(xy - goal)).min())
    lo, hi = xy.min(0), xy.max(0)
    center = (lo + hi) / 2
    figure = margins(lo, hi)
    square = margins(goal - MARK, goal + MARK)
    return dict(
        initial_group=group_of(area, total, target),
        bbox_center=center.tolist(),
        figure_mat_mm=figure,
        square_mat_mm=square,
        figure_min_mm=min(figure.values()),
        square_min_mm=min(square.values()),
        center_mm=float(np.linalg.norm(center - goal) * 1000),
        area_mm2=area,
        body_mm2=float(total),
        body_pct=float(100 * area / total),
        square_pct=float(100 * area / (np.prod(MARK) * 4.0e6)),
        target_margin_mm=target * 1000,
        distance_mm=1000 * gap(xy, goal) if area <= 1.0e-6 else 0.0,
    )


def _near(rng, centered, half, goal, group):
    total = ConvexHull(centered).volume * 1.0e6
    if group == "full":
        # Проекция целиком в поле, с запасом по каждой из четырёх сторон.
        return goal + 0.65 * (MARK - half) * [rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)]
    for _ in range(10_000):
        angle = rng.uniform(-math.pi, math.pi)
        radius = rng.uniform(
            *{"high": (0.010, 0.039), "low": (0.039, 0.071), "clear": (0.054, 0.084)}[group]
        )
        offset = radius * np.array([math.cos(angle), math.sin(angle)])
        xy = goal + offset
        if (np.abs(xy - CENTER) + half > HALF - 0.0005).any():
            continue
        ratio = overlap(centered, -offset, MARK * 2) / total
        if group == "high" and 0.60 <= ratio <= 0.85:
            return xy
        if group == "low" and 0.15 <= ratio <= 0.40 and (np.abs(offset) > MARK).any():
            return xy
        if group == "clear" and ratio == 0 and 0.001 <= gap(centered, -offset) <= 0.017:
            return xy
    raise RuntimeError("Нет подходящей близкой позиции")


def generate(seed, uid, target, group, forced):
    """Один независимый старт. Отбор использует только заявленную геометрию."""
    rng = random.Random(seed)
    yaw = round(rng.uniform(-math.pi, math.pi), 12)
    relative = vertices(reset_pose(dict(start=[0.0, 0.0], yaw=yaw)))[0, :, :2]
    half = np.ptp(relative, axis=0) / 2
    assert (half < MARK).all()
    goal = place(rng, MARK, target, 0.005)
    if group in CLOSE:
        start = _near(rng, relative, half, goal, group)
    else:
        assert (group, bool(forced)) in (("flush", True), ("interior", False))
        for _ in range(10_000):
            start = place(rng, half, forced or "", 0.005, 0.0005)
            if (
                np.linalg.norm(start - goal) >= 0.085
                and overlap(relative, goal - start, MARK * 2) == 0
            ):
                break
        else:
            raise RuntimeError("Нет подходящей дальней позиции")
    return dict(
        id=uid,
        seed=seed,
        task=CELL["task_instruction"],
        source="sim",
        yaw=yaw,
        start=[round(float(x), 12) for x in start],
        goal=[round(float(x), 12) for x in goal],
        target=target,
        group=group,
        figure_edge=forced,
    )


def sequence(suite):
    base, count = SPLITS[suite]
    return [generate(base + i, f"square_{suite}-{i:06d}", *design(suite, i)) for i in range(count)]
