"""Подтверждение RGB-кандидата повторным запуском того же YOLO26s.

Все преобразования применяются только ко входу детектора. Вектор позы,
ракурс для VLA и кадр цели вычисляются в исходной системе камеры.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np

from src import simv4_rgb as rgb
from src import simv4_multiface as multi
from src import simv4_yolo as yolo
from src import simv4_yolo_torch as backend
from src.simv4_wrist import _project

CONF = 0.25
# Раcкурс (0 лучший, 1 следующий), угол направления головы на RGB по часовой
# стрелке от оси x, максимальная сторона в пикселях, коэффициент экспозиции.
DEFAULT = (
    ("up", 0, -90.0, 192.0, 1.15),
    ("left", 0, 180.0, 210.0, 1.35),
    ("another", 1, -90.0, 230.0, 1.40),
    ("native", 0, None, 172.0, 1.00),
    ("right", 0, 0.0, 234.0, 1.25),
    ("across", 1, 180.0, 170.0, 1.00),
)


@dataclass
class View:
    index: int
    center: np.ndarray
    outline: np.ndarray
    angle: float
    background: tuple


@dataclass
class Proposal:
    name: str
    source: View
    affine: np.ndarray
    roi: np.ndarray
    gain: float

    def image(self, frames):
        rgb_image = frames[self.source.index][1]
        result = cv2.warpAffine(
            rgb_image,
            self.affine,
            (640, 480),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=self.source.background,
        )
        if self.gain != 1.0:
            result = cv2.convertScaleAbs(result, alpha=self.gain)
        return result

    def register(self, box):
        """Обратное отображение вершинами, затем обрамление и отсечение по исходному кадру."""
        x0, y0, x1, y1 = box
        corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)
        poly = apply(corners, cv2.invertAffineTransform(self.affine))
        rect = np.r_[poly.min(axis=0), poly.max(axis=0)]
        return np.clip(rect, 0.0, [640.0, 480.0, 640.0, 480.0]), poly

    def matches(self, box):
        x0, y0, x1, y1 = box
        u, v = apply(self.source.center, self.affine)
        return bool(x0 <= u <= x1 and y0 <= v <= y1 and yolo.iou(self.roi, box) >= 0.15)


def apply(points, affine):
    return np.asarray(points) @ affine[:, :2].T + affine[:, 2]


def view(obs, camera, image, table):
    code = table["lookup"][rgb.indices(image)]
    xy = rgb.region(code)
    if xy is None:
        return None
    u, v = xy.T
    weight = (code[v, u].astype(np.float64) - 127.5) / 126.5
    warm, cool = weight.clip(min=0.0), (-weight).clip(min=0.0)
    center = _project(np.r_[obs["origin"], 0.0], camera)
    if min(warm.sum(), cool.sum()) > 1.0:
        direction = np.average(xy, axis=0, weights=warm) - np.average(xy, axis=0, weights=cool)
    else:
        direction = np.zeros(2)
    if np.linalg.norm(direction) < 3:
        _, _, vectors = np.linalg.svd(xy - xy.mean(0), full_matrices=False)
        direction = vectors[0]
    angle = math.degrees(math.atan2(direction[1], direction[0]))
    outline = cv2.convexHull(xy).reshape(-1, 2).astype(np.float64)
    lo, hi = outline.min(0).astype(int), outline.max(0).astype(int) + 1
    x, y = np.maximum(0, lo - 24)
    a, b = np.minimum([640, 480], hi + 24)
    context = image[y:b:3, x:a:3]
    background = context[code[y:b:3, x:a:3] == 0]
    floor = int(np.median(background)) if len(background) else 64
    return View(int(obs["frame"]), center, outline, angle, (floor,) * 3)


def transform(item, variant):
    name, _, target, width, gain = variant
    degrees = 0.0 if target is None else item.angle - target
    origin = tuple(map(float, item.center))
    matrix = cv2.getRotationMatrix2D(origin, degrees, 1.0)
    size = np.ptp(apply(item.outline, matrix), axis=0).max()
    scale = float(np.clip(width / max(1.0, size), 0.65, 3.25))
    matrix = cv2.getRotationMatrix2D(origin, degrees, scale)
    matrix[:, 2] += np.array([319.5, 239.5]) - item.center
    outline = apply(item.outline, matrix)
    area = np.r_[outline.min(0), outline.max(0)]
    return Proposal(name, item, matrix, area, gain)


def prepare(model, frames, wrist, variants=DEFAULT):
    """Извлекает ракурсы без запуска Torch и без чтения меток сцены."""
    table = rgb.load()
    observations, white = rgb.measurements(model, frames, wrist, table)
    if not observations:
        return []
    try:
        best = multi.solve(observations, multi.DEFAULT)["frame"]
    except ValueError as err:
        if str(err) == "rabbit_missing":
            return []
        raise
    ranked = sorted(
        observations,
        key=lambda o: (o["frame"] == best, o["priority"] / (1.0 + 35.0 * o["fraction"])),
        reverse=True,
    )
    sources = []
    for obs in ranked:
        k = obs["frame"]
        candidate = view(obs, white[k][1], frames[k][1], table)
        if candidate is not None:
            sources.append(candidate)
        if len(sources) > max(v[1] for v in variants):
            break
    if not sources:
        return []
    return [transform(sources[min(variant[1], len(sources) - 1)], variant) for variant in variants]


def review(frames, proposals, confidence=CONF, *, device="cuda", batch=3, audit=None):
    """Проверяет каждую гипотезу настоящим YOLO и возвращает первую принятую рамку.

    При передаче списка audit прогоняются все дополнительные группы для сравнения.
    В рабочем режиме после первого совпадения оставшиеся вызовы не нужны.
    """
    if batch not in (1, 2, 3):
        raise ValueError("Retry batch must be 1, 2 or 3")
    first = None
    any_box = False
    for start in range(0, len(proposals), batch):
        group = proposals[start : start + batch]
        raw = backend.predict_batch([p.image(frames) for p in group], device=device)
        for j, proposal in enumerate(group):
            predictions = yolo.decode(raw[j : j + 1], confidence)
            any_box |= bool(predictions)
            accepted = next((box for box in predictions if proposal.matches(box["xyxy"])), None)
            if audit is not None:
                audit.append(
                    dict(
                        name=proposal.name,
                        frame=proposal.source.index,
                        peak=float(raw[j, 4].max()),
                        matched=accepted is not None,
                        score=accepted["score"] if accepted is not None else None,
                    )
                )
            if accepted is not None and first is None:
                first = (proposal, accepted, start + j + 1)
                if audit is None:
                    return first, any_box
    return first, any_box


def retry(
    model,
    frames,
    wrist,
    confidence=CONF,
    *,
    device="cuda",
    batch=3,
    previous="yolo_missing",
    variants=DEFAULT,
    audit=None,
):
    proposals = prepare(model, frames, wrist, variants)
    if not proposals:
        raise ValueError(previous)
    found, any_box = review(frames, proposals, confidence, device=device, batch=batch, audit=audit)
    if found is None:
        raise ValueError("yolo_unmatched" if any_box else previous)
    p, box, attempted = found
    original, poly = p.register(box["xyxy"])
    # Окончательное подтверждение и расчёт позы всегда на исходных q и RGB.
    item = dict(score=box["score"], xyxy=original.tolist())
    result = yolo.associate(model, frames, wrist, [(p.source.index, [item])], confidence=confidence)
    result.update(
        yolo_retry=True,
        yolo_initial_error=previous,
        yolo_variant=p.name,
        yolo_attempted=len(frames) + attempted,
        yolo_retry_box=box["xyxy"],
        yolo_retry_poly=poly.tolist(),
        yolo_retry_affine=p.affine.tolist(),
    )
    return result


def estimate(model, frames, wrist, confidence=CONF, *, device="cuda", batch=3):
    """Сначала обычный YOLO26s. Повторно обрабатываются только пропуски детектора."""
    try:
        result = backend.estimate(model, frames, wrist, confidence, device=device, batch=batch)
    except ValueError as error:
        if str(error) not in ("yolo_missing", "yolo_unmatched"):
            raise
        return retry(
            model, frames, wrist, confidence, device=device, batch=batch, previous=str(error)
        )
    result["yolo_retry"] = False
    return result
