"""Коррекция освещения по нейтральным пальцам захвата SO-101. Только q и RGB."""

from __future__ import annotations

import cv2
import numpy as np

# Мода яркости неподвижной части захвата в трёх исходных обзорных кадрах.
REFERENCE = 155.0
BLACK = 0.055 * 255.0
_TILE = 8
_X0 = 384


def _patches(image):
    """Яркость и внутриблочная дисперсия. Верхний и нижний палец в правой части."""
    region = image[:, _X0:].astype(np.float32)
    dims = (region.shape[1] // _TILE, region.shape[0] // _TILE)
    avg = cv2.resize(region, dims, interpolation=cv2.INTER_AREA)
    mean_sq = cv2.resize(region[:, :, 1] ** 2, dims, interpolation=cv2.INTER_AREA)
    return avg, np.maximum(0.0, mean_sq - avg[:, :, 1] ** 2)


def _flat_field(frames):
    """Оценивает освещение по светлой малотекстурной части, общей нескольким обзорам."""
    samples, variances = map(np.stack, zip(*(_patches(im) for _, im in frames)))
    means = samples.mean(axis=0)
    temporal = np.ptp(samples[:, :, :, 1], axis=0)
    scatter = np.sqrt(variances.mean(axis=0))
    h, w = means.shape[:2]
    xx, yy = np.meshgrid(
        _X0 + (np.arange(w) + 0.5) * _TILE - 0.5, (np.arange(h) + 0.5) * _TILE - 0.5
    )
    keep = (
        (means[:, :, 1] > 96)
        & (means[:, :, 1] < 224)
        & (np.ptp(means, axis=2) < 30)
        & (scatter < 6.5)
        & (temporal < 4.5)
        & ((yy < 186) | (yy > 284))
    )
    if keep.sum() < 96 or np.ptp(xx[keep]) < 60 or np.ptp(yy[keep]) < 190:
        return None
    # Учитываем небольшие изменения наклона пальца и окклюзии при смещении камеры.
    # Локальная интенсивность на каждой плоской заплатке дана в относительных линейных единицах.
    x, y = xx[keep] / 319.5 - 1.0, yy[keep] / 239.5 - 1.0
    a = np.column_stack((np.ones_like(x), x, y))
    target = ((means[keep].astype(np.float64) + BLACK) / (REFERENCE + BLACK)) ** 2.4
    w = np.ones_like(x)
    for _ in range(5):
        coef = np.linalg.lstsq(a * w[:, None], target * w[:, None], rcond=None)[0]
        residual = np.max(np.abs(target - a @ coef), axis=1)
        # Робастное согласование трёх каналов. Яркое пятно в фоне не задаёт баланс.
        scale = max(0.004, 2.5 * float(np.median(residual)))
        w = 1.0 / np.sqrt(1.0 + (residual / scale) ** 2)
    trusted = w > 0.65
    if np.count_nonzero(trusted) < 96 or np.median(residual) > 0.04:
        return None
    noise = float(np.median(scatter[keep][trusted]))
    # Для неизменённой камеры пиксели остаются исходными, включая перекрытия пальцами.
    if noise < 0.12 and np.max(np.abs(coef - [[1.0] * 3, [0.0] * 3, [0.0] * 3])) < 0.004:
        return None
    x = np.arange(640, dtype=np.float32) / 319.5 - 1.0
    y = np.arange(480, dtype=np.float32) / 239.5 - 1.0
    c = coef.astype(np.float32)
    lighting = c[0] + x[None, :, None] * c[1] + y[:, None, None] * c[2]
    if lighting.min() < 0.30 or lighting.max() > 3.0:
        return None
    gain = np.power(lighting, np.float32(-1.0 / 2.4))
    return gain, noise * float(gain[240, 320, 1])


def _enhance(image, gain, noise):
    # Точное отношение степенных частей sRGB, общая гладкая оценка для серии.
    z = image.astype(np.float32)
    z += BLACK
    z *= gain
    z -= BLACK
    np.clip(z, 0.0, 255.0, out=z)
    np.rint(z, out=z)
    rgb = z.astype(np.uint8)
    del z
    if noise > 0.35:
        rgb = cv2.bilateralFilter(rgb, 5, max(4.0, 4.5 * noise), 1.6)
    # Ограничиваем локальное усиление контраста светлыми нейтральными областями.
    # Близкие по цвету пиксели усредняются только со светлыми соседями, без примеси фона.
    r, g, b = cv2.split(rgb)
    spread = cv2.subtract(cv2.max(r, cv2.max(g, b)), cv2.min(r, cv2.min(g, b)))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    select = (spread < max(9.0, noise * 4.5)) & (gray >= 132) & (gray <= 177)
    area = select.astype(np.float32)
    count = cv2.boxFilter(area, -1, (9, 9), normalize=False)
    lum = cv2.boxFilter(gray * area, -1, (9, 9), normalize=False)
    select &= count >= 12
    bright = lum[select] / count[select]
    result = np.clip(np.rint(REFERENCE + 1.65 * (bright - REFERENCE)), 126.0, 183.0).astype(
        np.uint8
    )
    rgb[select] = result[:, None]
    return rgb


def apply(frames):
    """Список пар (измеренные суставы в рад, RGB uint8[480,640,3]). Исходные массивы неизменны."""
    batch = list(frames)
    for q, rgb in batch:
        if np.shape(q) != (6,) or not np.isfinite(q).all():
            raise ValueError("Expected six finite joint angles")
        if rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8:
            raise ValueError("Expected uint8 RGB[480,640,3]")
    if not batch:
        return []
    state = _flat_field(batch)
    if state is None:
        return [(q, im.copy()) for q, im in batch]
    return [(q, _enhance(im, *state)) for q, im in batch]
