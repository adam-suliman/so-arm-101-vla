"""Воспроизводимые изменения оптики запястной камеры. Только симуляция.

Один экземпляр PerturbedRenderer на эпизод и на поток. Входы политики —
исходные измеренные суставы и возвращённый RGB. Номинальная калибровка
наблюдателя при изменении фактической камеры остаётся прежней.
"""

from __future__ import annotations

from collections import OrderedDict
from copy import copy
from dataclasses import asdict, dataclass
import math
import operator
import numpy as np

SCHEMA = "simv4-appearance-1"
MODES = ("clean", "light", "noise", "translate", "rotate", "camera", "combined")
# Нормы векторов задаются на весь эпизод, не на каждую координату.
RANGES = {
    "mild": dict(
        mm=(0.25, 0.8),
        deg=(0.10, 0.30),
        ev=(0.10, 0.20),
        wb=(0.015, 0.035),
        gradient=(0.02, 0.04),
        read=(0.00035, 0.00070),
        shot=(0.00004, 0.00010),
    ),
    "strong": dict(
        mm=(1.5, 3.0),
        deg=(0.6, 1.2),
        ev=(0.45, 0.75),
        wb=(0.06, 0.12),
        gradient=(0.08, 0.16),
        read=(0.001, 0.002),
        shot=(0.00035, 0.00085),
    ),
}


def _index(value):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("Expected an integer, not boolean")
    i = operator.index(value)
    if not 0 <= i < 2**63:
        raise ValueError("Expected an unsigned 63-bit index")
    return i


def _rng(seed, stream, frame=0):
    # Разделяем потоки параметров, номера кадров и целые числа длиннее 32 бит.
    key = [seed & 0xFFFFFFFF, seed >> 32, stream, frame & 0xFFFFFFFF, frame >> 32]
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(key)))


def _direction(rng, radius):
    z = rng.uniform(-1.0, 1.0)
    theta = rng.uniform(-math.pi, math.pi)
    r = math.sqrt(1.0 - z * z)
    return (radius * r * math.cos(theta), radius * r * math.sin(theta), radius * z)


@dataclass(frozen=True, slots=True)
class Appearance:
    schema: str
    seed: int
    level: str
    mode: str
    translation_mm: tuple[float, float, float]
    rotvec_deg: tuple[float, float, float]
    exposure_ev: float
    balance: float
    gradient_xy: tuple[float, float]
    read_std: float
    shot_slope: float

    def as_dict(self):
        data = asdict(self)
        for key in ("translation_mm", "rotvec_deg", "gradient_xy"):
            data[key] = list(data[key])
        return data

    @classmethod
    def from_dict(cls, data):
        if data.get("schema") != SCHEMA:
            raise ValueError("Unknown appearance schema")
        fields = dict(data)
        for key in ("translation_mm", "rotvec_deg", "gradient_xy"):
            fields[key] = tuple(fields[key])
        return cls(**fields)

    def __post_init__(self):
        if self.schema != SCHEMA or self.level not in RANGES or self.mode not in MODES:
            raise ValueError("Invalid scene parameters")
        _index(self.seed)
        for vec, n in ((self.translation_mm, 3), (self.rotvec_deg, 3), (self.gradient_xy, 2)):
            if not isinstance(vec, tuple) or len(vec) != n or not all(map(math.isfinite, vec)):
                raise ValueError("Invalid camera or gradient vector")
        params = (self.exposure_ev, self.balance, self.read_std, self.shot_slope)
        if not all(map(math.isfinite, params)) or self.read_std < 0 or self.shot_slope < 0:
            raise ValueError("Invalid photometric coefficients")
        if (
            abs(self.balance) >= 1
            or sum(map(abs, self.gradient_xy)) >= 1
            or abs(self.exposure_ev) > 8
        ):
            raise ValueError("Invalid photometric gain")
        axes = (
            self.mode in ("translate", "camera", "combined"),
            self.mode in ("rotate", "camera", "combined"),
        )
        light = self.mode in ("light", "combined")
        noise = self.mode in ("noise", "combined")
        effects = (
            any(self.translation_mm),
            any(self.rotvec_deg),
            bool(self.exposure_ev or self.balance or any(self.gradient_xy)),
            bool(self.read_std or self.shot_slope),
        )
        if effects != (*axes, light, noise):
            raise ValueError("Parameters and mode disagree")


def sample(seed, level="mild", mode="combined"):
    """Одинаковый seed совмещает направления и шум между парными вариантами."""
    seed = _index(seed)
    if level not in RANGES or mode not in MODES:
        raise ValueError(f"Expected level from {tuple(RANGES)} and mode from {MODES}")
    bounds = RANGES[level]
    rng = _rng(seed, 0)
    d = {k: float(rng.uniform(*values)) for k, values in bounds.items()}
    xyz = _direction(rng, d["mm"])
    tilt = _direction(rng, d["deg"])
    ev = d["ev"] * (1 if rng.uniform() > 0.5 else -1)
    wb = d["wb"] * (1 if rng.uniform() > 0.5 else -1)
    theta = rng.uniform(-math.pi, math.pi)
    x, y = math.cos(theta), math.sin(theta)
    t = d["gradient"] / (abs(x) + abs(y))
    off = (0.0, 0.0, 0.0)
    light, noise = mode in ("light", "combined"), mode in ("noise", "combined")
    return Appearance(
        SCHEMA,
        seed,
        level,
        mode,
        xyz if mode in ("translate", "camera", "combined") else off,
        tilt if mode in ("rotate", "camera", "combined") else off,
        ev if light else 0.0,
        wb if light else 0.0,
        (t * x, t * y) if light else (0.0, 0.0),
        d["read"] if noise else 0.0,
        d["shot"] if noise else 0.0,
    )


def _camera_delta(p):
    """SE(3) из локальной системы камеры OpenCV, x вправо, y вниз, z вперёд."""
    d = np.eye(4)
    d[:3, 3] = np.asarray(p.translation_mm, dtype=np.float64) / 1000.0
    axis = np.asarray(p.rotvec_deg, dtype=np.float64)
    a = math.hypot(*p.rotvec_deg)
    if a:
        x, y, z = axis / a
        k = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
        angle = math.radians(a)
        d[:3, :3] += math.sin(angle) * k + (1.0 - math.cos(angle)) * (k @ k)
    return d


def _fork(base, p, cache_views):
    # Геометрия и все материалы доступны только для чтения. Перезаписываемые
    # буферы и указатели DLL должны принадлежать копии независимо от режима.
    local = copy(base)
    local._mesh_scratch = np.empty_like(base._mesh_scratch)
    local._scratch = tuple(s.ctypes.data for s in local._mesh_scratch)
    local._backgrounds = OrderedDict()
    local._fixed_gripper = None
    local._cache_views = _index(cache_views)
    if local._cache_views > 128:
        raise ValueError("At most 128 cached views")
    local._offset = base._offset.copy()
    if any(p.translation_mm) or any(p.rotvec_deg):
        local._offset = local._offset @ _camera_delta(p)
    return local


def _to_linear(x):
    y = x / 255.0
    return y / 12.92 if y <= 0.04045 else ((y + 0.055) / 1.055) ** 2.4


# Вход и выход 8-битные. Интервал с шагом 1/65535 достаточно мелок даже
# для теней. Целочисленная адресация избегает возведения миллионов значений
# в дробную степень с разной точностью на разных сборках NumPy.
_DECODE = np.array([_to_linear(i) for i in range(256)], np.float32)
_EDGES = np.array([_to_linear(i + 0.5) * 65535 for i in range(255)])
_ENCODE = np.searchsorted(_EDGES, np.arange(65536)).astype(np.uint8)


class Photometry:
    """Принимает RGB без геометрии, масок, глубины и состояния симулятора."""

    def __init__(self, params):
        p = self.params = params
        self.light = p.mode in ("light", "combined")
        self.noise = p.mode in ("noise", "combined")
        if self.light:
            x, y = p.gradient_xy
            cols = np.arange(640, dtype=np.float32) / np.float32(319.5) - np.float32(1.0)
            rows = np.arange(480, dtype=np.float32) / np.float32(239.5) - np.float32(1.0)
            self.ramp = (np.float32(1.0) + np.float32(x) * cols + np.float32(y) * rows[:, None])[
                :, :, None
            ]
            self.channels = np.array(
                [1.0 + p.balance, 1.0, 1.0 - p.balance], dtype=np.float32
            ) * np.float32(2.0**p.exposure_ev)
        self.read_var = np.float32(p.read_std**2)
        self.shot = np.float32(p.shot_slope)

    def __call__(self, rgb, frame_id):
        if rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8:
            raise ValueError("Expected uint8 RGB frame 640x480")
        index = _index(frame_id)
        if not self.light and not self.noise:
            return rgb
        if self.noise:
            rng = _rng(self.params.seed, 1, index)
        # Тайл уменьшает пиковый объём временных массивов в процессе симулятора.
        out = np.empty_like(rgb)
        for i in range(0, 480, 48):
            sl = slice(i, i + 48)
            linear = _DECODE[rgb[sl]]
            if self.light:
                linear *= self.channels
                linear *= self.ramp[sl]
            if self.noise:
                sigma = linear * self.shot + self.read_var
                np.sqrt(sigma, out=sigma)
                sigma *= rng.standard_normal(linear.shape, dtype=np.float32)
                linear += sigma
            np.clip(linear, 0.0, 1.0, out=linear)
            linear *= np.float32(65535.0)
            np.rint(linear, out=linear)
            out[sl] = _ENCODE[linear.astype(np.uint16)]
        return out


class PerturbedRenderer:
    """Воспроизводимый вариант только для запястья, один экземпляр на эпизод.

    Автоматическая нумерация 0, 1, ... учитывает успешно полученные кадры.
    Явный frame_id задаёт произвольный доступ без движения счётчика.
    Индекс соответствует физическому получению, а не вызову модели. В частности,
    кадры уже снятые в обзоре 3/6/9, не нужно генерировать ещё раз.
    """

    def __init__(self, base_renderer, params, *, cache_views=0):
        if isinstance(params, dict):
            params = Appearance.from_dict(params)
        if not isinstance(params, Appearance):
            raise TypeError("Expected sample(...) or its saved dictionary")
        self.params = params
        self._renderer = _fork(base_renderer, params, cache_views)
        self._photometry = Photometry(params)
        self._next = 0

    @property
    def next_frame(self):
        return self._next

    def wrist(self, q_rad, pose_wxyz, goal_xy, *, frame_id=None):
        i = self._next if frame_id is None else _index(frame_id)
        image = self._renderer.wrist(q_rad, pose_wxyz, goal_xy)
        rgb = self._photometry(image, i)
        if frame_id is None:
            self._next += 1
        return rgb
