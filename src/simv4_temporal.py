"""Согласование перекрывающихся 50-командных прогнозов SmolVLA. Только прошлые и текущий прогнозы."""

from __future__ import annotations
from collections import deque
import numpy as np
from src.simv4_horizon import HORIZON, STRIDE

COUNT = HORIZON // STRIDE
assert COUNT == 5


class Mixture:
    """Строка с индексом t берётся из горизонтов t, t-10, ..., t-40.

    growth > 0 повышает вес свежих прогнозов. Хвост за следующими 10 тактами
    не исполняется. Его оставляем из прогноза на текущем такте.
    """

    def __init__(self, windows=COUNT, growth=0.0):
        if not 1 <= windows <= COUNT or int(windows) != windows or not -8 <= growth <= 8:
            raise ValueError("Параметры смешивания")
        self.windows = int(windows)
        self.growth = float(growth)
        self.reset()

    def reset(self):
        self.ring = deque(maxlen=self.windows)
        self.index = 0

    def apply(self, index, raw):
        if index == 0:
            self.reset()
        if index != self.index:
            raise ValueError("Нарушен порядок прогнозов")
        x = np.asarray(raw, dtype=np.float64)
        if x.shape != (HORIZON, 6) or not np.isfinite(x).all():
            raise ValueError("Неверный размер прогноза")
        self.ring.appendleft(x.copy())
        self.index += STRIDE
        if len(self.ring) == 1:
            return x.copy()
        ticks = np.array([h[i * STRIDE : (i + 1) * STRIDE] for i, h in enumerate(self.ring)])
        weights = np.exp(-self.growth * np.arange(len(ticks), dtype=np.float64))
        y = x.copy()
        y[:STRIDE] = np.average(ticks, axis=0, weights=weights)
        return y


def blend(outputs, windows, growth):
    mixer = Mixture(windows, growth)
    return np.stack([mixer.apply(i * STRIDE, x) for i, x in enumerate(outputs)])
