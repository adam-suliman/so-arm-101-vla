"""Общие параметры RTC для двух изолированных сред запуска slots-4."""

import numpy as np

OVERLAP = 8
MAX_PREFIX = 4


def validate_prefix(prefix, delay):
    if type(delay) is not int:
        raise ValueError("Длина префикса RTC должна быть целой")
    if prefix is None and delay == 0:
        return
    values = np.asarray(prefix, dtype=float)
    if not (
        1 <= delay <= MAX_PREFIX and values.shape == (OVERLAP, 6) and np.isfinite(values).all()
    ):
        raise ValueError("Неверный префикс RTC")
