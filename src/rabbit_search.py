"""План покрытия и переключение с поиска на SmolVLA. Здесь нет команд приводам."""

from dataclasses import dataclass
from math import ceil, dist, isfinite


def raster(mat_mm, footprint_mm, overlap):
    """Центры зон в мм от ближнего правого угла, x от робота, y влево."""
    if not 0 <= overlap < 1 or footprint_mm is None:
        raise ValueError("Задайте перекрытие [0,1) и измеренный охват ROI")

    def axis(length, view):
        if not all(isfinite(v) and v > 0 for v in (length, view)):
            raise ValueError("Размеры должны быть положительными")
        if view >= length:
            return [length / 2]
        intervals = ceil((length - view) / (view * (1 - overlap)))
        return [view / 2 + i * (length - view) / intervals for i in range(intervals + 1)]

    rows = axis(mat_mm[0], footprint_mm[0])
    columns = axis(mat_mm[1], footprint_mm[1])
    return [
        (x, y) for i, x in enumerate(rows) for y in (columns if i % 2 == 0 else reversed(columns))
    ]


@dataclass(frozen=True)
class Detection:
    label: str
    confidence: float
    xyxy: tuple[float, float, float, float]


class Search:
    """События в мс одного монотонного таймера. HANDOFF и STOP терминальны."""

    def __init__(self, config, stations, start_ms):
        self.cfg = config["gate"]
        self.label = config["detector"]["class_name"]
        self.stations = tuple(stations)
        if not self.stations or not isfinite(start_ms):
            raise ValueError("Нужны точки маршрута и начальное время")
        if not 1 <= self.cfg["min_frames"] <= self.cfg["max_station_frames"]:
            raise ValueError("Неверная длина подтверждения")
        w, h = self.cfg["image_size"]
        left, top, right, bottom = self.cfg["roi_xyxy"]
        if not (0 <= left < right <= w and 0 <= top < bottom <= h):
            raise ValueError("ROI вне изображения")
        self.index = 0
        self.deadline = start_ms + self.cfg["timeout_ms"]
        self.now = start_ms
        self.last_frame = None
        self.last_state = None
        self.phase = "MOVE"
        self.reason = ""
        self.handoff_frame_ms = None
        self.history = []

    def tick(self, now):
        if self.phase in ("HANDOFF", "STOP"):
            return self.phase
        if not isfinite(now) or now < self.now or now >= self.deadline:
            self.phase, self.reason = "STOP", "clock_or_timeout"
        elif self.phase == "VERIFY" and now - self.arrival_ms >= self.cfg["station_timeout_ms"]:
            self.phase, self.reason = "STOP", "station_timeout"
        self.now = now
        return self.phase

    def settled(self, station_index, now):
        """Внешний контроллер подтвердил остановку именно в этой позе."""
        if self.tick(now) != "MOVE" or station_index != self.index:
            raise ValueError("Неожиданное подтверждение позы")
        self.phase = "VERIFY"
        self.arrival_ms = now
        self.at_station = 0
        self.history.clear()

    def _candidate(self, detections):
        cfg = self.cfg
        hits = [
            d
            for d in detections
            if d.label == self.label and cfg["min_confidence"] <= d.confidence <= 1
        ]
        if len(hits) != 1:
            return None
        w, h = cfg["image_size"]
        x1, y1, x2, y2 = hits[0].xyxy
        b = cfg["border_px"]
        if not (b <= x1 < x2 <= w - b and b <= y1 < y2 <= h - b):
            return None
        area = (x2 - x1) * (y2 - y1) / (w * h)
        lo, hi = cfg["area_fraction"]
        x, y = (x1 + x2) / 2, (y1 + y2) / 2
        left, top, right, bottom = cfg["roi_xyxy"]
        if lo <= area <= hi and left <= x <= right and top <= y <= bottom:
            return x, y
        return None

    def observe(self, now, frame_ms, state_ms, detections, *, image_size, pose_ok):
        """Результат YOLO в координатах оригинала (W,H) и время измерения позы."""
        if self.tick(now) != "VERIFY":
            return self.phase
        cfg = self.cfg
        if tuple(image_size) != tuple(cfg["image_size"]):
            self.phase, self.reason = "STOP", "camera_mismatch"
            return self.phase
        if not pose_ok:
            self.phase, self.reason = "STOP", "pose_invalid"
            return self.phase
        if not (
            isfinite(frame_ms)
            and isfinite(state_ms)
            and self.arrival_ms < frame_ms <= now
            and self.arrival_ms <= state_ms <= now
            and now - min(frame_ms, state_ms) <= cfg["max_age_ms"]
            and abs(state_ms - frame_ms) <= cfg["max_state_skew_ms"]
            and (self.last_state is None or state_ms > self.last_state)
            and (self.last_frame is None or frame_ms > self.last_frame)
        ):
            self.history.clear()
            return self.phase
        if self.last_frame is not None and frame_ms - self.last_frame > cfg["max_gap_ms"]:
            self.history.clear()
        self.last_frame = frame_ms
        self.last_state = state_ms
        self.at_station += 1
        center = self._candidate(detections)
        if center is None:
            self.history.clear()
        else:
            if any(dist(center, old) > cfg["max_drift_px"] for old in self.history):
                self.history.clear()
            self.history.append(center)
        if len(self.history) >= cfg["min_frames"]:
            self.phase = "HANDOFF"
            self.handoff_frame_ms = frame_ms
        elif self.at_station >= cfg["max_station_frames"]:
            if self.index + 1 == len(self.stations):
                self.phase, self.reason = "STOP", "not_found"
            else:
                self.index += 1
                self.phase = "MOVE"
        return self.phase
