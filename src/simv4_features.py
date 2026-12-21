"""Кодирование измеренной по RGB позы двух объектов. Все положения в метрах и радианах."""

from __future__ import annotations
import numpy as np

# Центр плечевой оси в мировой системе координат стола, из SO101 USD.
PIVOT = np.array([0.0230745, 0.0207909])


def polar(xy):
    delta = np.asarray(xy) - PIVOT
    return np.linalg.norm(delta, axis=-1), np.arctan2(delta[..., 1], delta[..., 0])


def spatial(xy, angle, goal):
    """Две локальные системы координат. Симметрию захвата разрешаем по направлению от основания."""
    r, b = polar(xy)
    g, c = polar(goal)
    a = (np.asarray(angle) - b + np.pi / 2) % np.pi - np.pi / 2
    # Для квадрата эквивалентны четыре диагонали.
    d = (np.pi / 4 - c + np.pi / 4) % (np.pi / 2) - np.pi / 4
    return np.stack([np.stack([r, b, a], -1), np.stack([g, c, d], -1)], -2)


def observed_features(loc):
    """Полярные признаки с необязательной поправкой захвата, оценённой до передачи команды."""
    f = spatial(loc["xy"], loc["angle"], loc["goal"])
    return np.asarray(loc.get("aim_features", f), dtype=np.float64)
