"""Будущий номер такта известен до исполнения. Значения уставок и результат физики не используются."""

from __future__ import annotations
import numpy as np
from src.simv4_horizon import XT, DURATIONS, ENDS, HORIZON, STRIDE


def clocks(kind):
    """45×50 кодов. Восемь фаз и два признака локального времени."""
    if kind not in ("phase", "blend"):
        raise ValueError("Код такта")
    ticks = np.minimum(XT[:, None] + np.arange(HORIZON)[None], int(ENDS[-1]) - 1)
    stage = np.searchsorted(ENDS, ticks, side="right")
    local = (ticks - ENDS[stage] + DURATIONS[stage] + 1) / DURATIONS[stage]
    indicator = np.eye(8, dtype=float)[stage]
    if kind == "blend":
        previous = np.concatenate([np.zeros((1, 8)), np.eye(8)], axis=0)[stage]
        indicator = (1 - local[..., None]) * previous + local[..., None] * indicator
    return np.concatenate(
        [indicator, local[..., None], (local * local)[..., None]], axis=-1
    ).astype("f")


def reference(x, tick, kind, gain):
    """Проверочная CPU-версия входа noise. Первая шестёрка всегда нулевая."""
    if tick not in XT or np.asarray(x).shape != (32,) or not np.isfinite(x).all():
        raise ValueError("Нужен текущий такт и состояние из 32 каналов")
    result = np.zeros((HORIZON, 32), dtype="f")
    result[:, 6:22] = x[6:22]
    result[:, 22:] = clocks(kind)[tick // STRIDE]
    result[:, 6:] *= gain
    return result
