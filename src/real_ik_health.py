"""SO-101 / STS3215. Проверка регистров и обратной связи, без записи в шину."""

from collections import Counter
import json
import math
from numbers import Integral
from time import perf_counter

import numpy as np


class DriveFault(RuntimeError):
    """Новые команды запрещены. Состояние удержания контроллер не меняет."""


# Адреса и единицы: https://ftservo.github.io/ftservo-wiki/reference/parameter/memory-sts/
# Здесь границы формата регистра. Рабочие значения читаются для каждой оси.
FIELDS = {
    "limit_c": ("Max_Temperature_Limit", 1, 100),
    "unloading": ("Unloading_Condition", 0, 255),
    "min_dv": ("Min_Voltage_Limit", 0, 254),
    "max_dv": ("Max_Voltage_Limit", 1, 254),
    "current_raw": ("Protection_Current", 1, 2047),
    "overload_pct": ("Overload_Torque", 1, 100),
    "max_torque_raw": ("Max_Torque_Limit", 1, 1000),
    "position_min": ("Min_Position_Limit", 0, 4094),
    "position_max": ("Max_Position_Limit", 1, 4095),
    "offset": ("Homing_Offset", -2047, 2047),
}
MASK = (1 << 2) | (1 << 3) | (1 << 5)
BITS = {0: "питание", 1: "энкодер", 2: "перегрев", 3: "ток", 5: "перегрузка"}


def _one(bus, name, joint, normalize=False):
    # LeRobot проверяет результат обмена и отдельный байт ошибки. Ошибки серво
    # (RuntimeError) не попадают в повтор связи и не удаляются голосованием.
    return bus.read(name, joint, normalize=normalize, num_retry=1)


def register(bus, name, joint, lo, hi, anomalies):
    """Не усреднять биты и пределы. Совпадение 3 из 5 с последним подтверждением."""
    samples = []
    modes = Counter()
    for _ in range(5):
        try:
            v = _one(bus, name, joint)
        except ConnectionError as exc:
            samples.append(f"connection: {exc}")
            continue
        if isinstance(v, bool) or not isinstance(v, Integral) or not lo <= v <= hi:
            samples.append(repr(v))
            continue
        v = int(v)
        samples.append(v)
        modes[v] += 1
        if modes[v] >= 3 and samples[-2] == v:
            if len(samples) > 3:
                anomalies.append(dict(joint=joint, register=name, samples=samples, accepted=v))
            return v
    anomalies.append(dict(joint=joint, register=name, samples=samples, accepted=None))
    raise DriveFault(f"{joint} · нет согласия по {name}, чтения {samples}")


def verify_calibration(profile, calibration):
    if set(profile["joints"]) != set(calibration):
        raise DriveFault("Состав приводов STS не совпадает с калибровкой")
    for i, j in enumerate(profile["joints"]):
        c = calibration[j]
        if (c.range_min, c.range_max, c.homing_offset) != (
            profile["position_min"][i],
            profile["position_max"][i],
            profile["offset"][i],
        ):
            raise DriveFault(f"{j} · диапазон или ноль STS не совпадает с калибровкой")


def check_calibrated(bus, joints, calibration):
    """Проверка только калибровки, в том числе для ведущей руки без момента."""
    if tuple(bus.motors) != tuple(joints):
        raise DriveFault("Порядок приводов не совпадает с калибровкой")
    profile = dict(joints=list(joints))
    anomalies = []
    for field in ("position_min", "position_max", "offset"):
        name, lo, hi = FIELDS[field]
        profile[field] = [register(bus, name, j, lo, hi, anomalies) for j in joints]
    verify_calibration(profile, calibration)
    return anomalies


def read_profile(bus, joints, anomalies, calibration=None):
    profile = dict(joints=list(joints))
    for field, (name, lo, hi) in FIELDS.items():
        profile[field] = [register(bus, name, j, lo, hi, anomalies) for j in joints]
    for i, j in enumerate(joints):
        if profile["unloading"][i] & MASK != MASK:
            raise DriveFault(f"{j} · не подтверждена защита STS по температуре, току и перегрузке")
        if profile["min_dv"][i] >= profile["max_dv"][i]:
            raise DriveFault(f"{j} · неверные границы напряжения STS")
        if profile["position_min"][i] >= profile["position_max"][i]:
            raise DriveFault(f"{j} · неверные границы угла STS")
    if calibration is not None:
        verify_calibration(profile, calibration)
    # Регистр 36 хранит проценты, 60 — десятые доли процента выходного ШИМ.
    # Порог сравниваем сразу после подтверждения, не ждём таймер прошивки.
    profile["load_raw"] = [v * 10 for v in profile["overload_pct"]]
    return profile


def calibration_bounds(cal, joints):
    """Как в LeRobot с use_degrees=True. Захват нормализован в процентах."""
    span = [(cal[k].range_max - cal[k].range_min) * 180 / 4095 for k in joints[:5]]
    return np.array([[-v for v in span] + [0.0], span + [100.0]], dtype=float)


def _decode(name, value):
    # В LeRobot 0.6.2 у Present_Load знак уже декодирован. У Present_Current
    # в таблице кодировок его нет. Поддерживаем и уже декодированное значение.
    if name == "Present_Current" and isinstance(value, Integral) and 32768 <= value <= 65535:
        return -int(value & 0x7FFF)
    return value


def _number(value):
    return (
        not isinstance(value, (bool, np.bool_))
        and isinstance(value, (int, float, np.integer, np.floating))
        and math.isfinite(value)
    )


def _show(x):
    return float(x) if _number(x) else repr(x)


def _valid(name, x):
    return _number(x) and (
        name not in ("Present_Temperature", "Present_Voltage", "Present_Current", "Present_Load")
        or x == int(x)
    )


def _vector(bus, joints, name, normalize=False):
    d = bus.sync_read(name, normalize=normalize, num_retry=1)
    if set(d) != set(joints):
        raise DriveFault(f"{name} · неполный ответ STS")
    return [_decode(name, d[j]) for j in joints]


def _status(bus, joints):
    flags = _vector(bus, joints, "Status")
    for j, v in zip(joints, flags, strict=True):
        if not _valid("Status", v) or int(v) != v or not 0 <= v <= 255:
            raise DriveFault(f"{j} · неверный ответ Status={v}")
        if v:
            cause = ", ".join(text for bit, text in BITS.items() if int(v) & (1 << bit))
            raise DriveFault(f"Аварийный статус STS · {j} 0x{int(v):02X} {cause}")
    return flags


def describe(profile):
    rows = ["STS · привод       °C     В      Load   I(raw)  MaxTorque   энкодер"]
    for i, j in enumerate(profile["joints"]):
        rows.append(
            f"{j:<17} {profile['limit_c'][i]:3d}  "
            f"{profile['min_dv'][i] / 10:4.1f}–{profile['max_dv'][i] / 10:4.1f}  "
            f"{profile['load_raw'][i]:4d}  {profile['current_raw'][i]:5d}  "
            f"{profile['max_torque_raw'][i]:8d}  "
            f"{profile['position_min'][i]}–{profile['position_max'][i]}"
        )
    return "\n".join(rows)


class StsMonitor:
    """Снимок порогов живёт одно подключение. Ни одного метода записи в привод."""

    def __init__(self, bus, joints, calibration=None, log=None):
        self.bus = bus
        self.joints = tuple(joints)
        self.log = log
        self.previous = {}
        self.first = True
        self.torque = None
        self.retries = []
        self.fault = None
        self.calibration = calibration
        self.bounds = calibration_bounds(calibration, joints) if calibration else None
        try:
            _status(bus, self.joints)
            self.profile = read_profile(bus, self.joints, self.retries, calibration)
            _status(bus, self.joints)
        except Exception as exc:
            self.emit(dict(event="profile_failed", error=str(exc), config_recheck=self.retries))
            raise

    def emit(self, event):
        if self.log is not None:
            path = self.log.with_name("sensors.jsonl") if event.get("event") else self.log
            with path.open("a", encoding="utf8") as stream:
                stream.write(
                    json.dumps(
                        dict(t=perf_counter(), **event),
                        ensure_ascii=False,
                        allow_nan=False,
                        default=lambda n: n.item(),
                    )
                    + "\n"
                )

    def ready(self):
        if self.fault:
            raise DriveFault(f"Сеанс остановлен · {self.fault}")

    def _consistent_state(self):
        _status(self.bus, self.joints)
        if (
            self.torque is not None
            and _vector(self.bus, self.joints, "Torque_Enable") != self.torque
        ):
            raise DriveFault("Изменилось состояние удержания при перепроверке")
        if any(_vector(self.bus, self.joints, "Operating_Mode")):
            raise DriveFault("Изменился режим приводов при перепроверке")

    def _range(self, name, i, normalize=False):
        p = self.profile
        if name == "Present_Temperature":
            return 0, p["limit_c"][i], 5, 2
        if name == "Present_Voltage":
            return p["min_dv"][i], p["max_dv"][i] + 1, 7, 4
        if name == "Present_Load":
            end = p["load_raw"][i]
            return -end + 1, end, max(30, end * 0.25), max(30, end * 0.20)
        if name == "Present_Current":
            end = p["current_raw"][i]
            return -end + 1, end, max(10, end * 0.30), max(10, end * 0.25)
        raise ValueError(name)

    def _confirm(self, name, i, value, limits, normalize, event):
        j = self.joints[i]
        lo, hi, _, spread = limits
        row = dict(register=name, joint=j, initial=_show(value), samples=[], seconds=[])
        event.setdefault("checks", []).append(row)
        start = perf_counter()
        self._consistent_state()
        if name == "Present_Temperature":
            event.setdefault("recheck", {})[j] = row["samples"]
            event.setdefault("recheck_time", {})[j] = row["seconds"]

        def good(x):
            return _valid(name, x) and lo <= x < hi

        # Никаких движений между проверками. По крайней мере три согласованных
        # свежих чтения подряд. Два превышения подряд — подтверждённый отказ.
        last = value
        clean = []
        for _ in range(5):
            x = _decode(name, _one(self.bus, name, j, normalize))
            row["samples"].append(_show(x))
            row["seconds"].append(perf_counter() - start)
            if not good(x):
                clean.clear()
                if not good(last) and _valid(name, x) and _valid(name, last):
                    break
            else:
                clean = (clean + [float(x)])[-3:]
                if len(clean) == 3 and max(clean) - min(clean) <= spread:
                    self._consistent_state()
                    result = sorted(clean)[1]
                    row["accepted"] = result
                    return result
            last = x
        _status(self.bus, self.joints)
        detail = f" · диапазон [{lo}, {hi})" if math.isfinite(lo) else ""
        raise DriveFault(f"{j} · {name} · {row['initial']} → {row['samples']}{detail}")

    def _pose(self, name, raw, normalize, event, force=False):
        # Проверяем позу синхронно. Склейка осей из разных моментов недопустима.
        mode = name, normalize
        old_t, previous = self.previous.get(mode, (0.0, None))
        spread = np.array([1.2] * 5 + [3.0]) if normalize else np.full(6, 14.0)
        jump = np.array([4.0] * 5 + [8.0]) if normalize else np.full(6, 46.0)

        def valid(values):
            return all(_number(x) for x in values) and (
                normalize or all(x == int(x) and 0 <= x <= 4095 for x in values)
            )

        def in_range(values):
            if normalize:
                return np.all(values >= self.bounds[0] - 1e-8) and np.all(
                    values <= self.bounds[1] + 1e-8
                )
            return np.all(values >= self.profile["position_min"]) and np.all(
                values <= self.profile["position_max"]
            )

        value = np.asarray(raw) if valid(raw) else None
        if (
            force
            or value is None
            or previous is None
            or not in_range(value)
            or (perf_counter() - old_t <= 0.12 and np.any(abs(value - previous) >= jump))
        ):
            row = dict(
                register=name,
                normalized=normalize,
                initial=[_show(x) for x in raw],
                samples=[],
                reason="tracking" if force else "pose",
            )
            event.setdefault("checks", []).append(row)
            self._consistent_state()
            recent = []
            for _ in range(5):
                sample = _vector(self.bus, self.joints, name, normalize)
                row["samples"].append([_show(x) for x in sample])
                if not valid(sample):
                    recent.clear()
                    continue
                recent = (recent + [sample])[-3:]
                if len(recent) == 3 and np.all(np.ptp(recent, axis=0) <= spread):
                    value = np.asarray(sample, dtype=float)
                    self._consistent_state()
                    row["accepted"] = value.tolist()
                    break
            else:
                raise DriveFault(f"{name} · нет трёх согласованных поз")
        # Не обрезаем к краю. Реальную просадку проверяет геометрия контроллера.
        if name == "Goal_Position" and not in_range(value):
            raise DriveFault(f"Цель вне калибровки · {value.round(3)}")
        self.previous[mode] = (perf_counter(), value.copy())
        return value.astype(float)

    def _filter(self, name, raw, normalize, event):
        mode = name, normalize
        t = perf_counter()
        old_t, previous = self.previous.get(mode, (0.0, None))
        values = []
        for i, x in enumerate(raw):
            bounds = self._range(name, i, normalize)
            lo, hi, jump, _ = bounds
            unusual = not _valid(name, x) or not lo <= x < hi
            if previous is not None and not unusual:
                unusual = abs(x - previous[i]) >= jump
            if unusual:
                x = self._confirm(name, i, x, bounds, normalize, event)
            values.append(float(x))
        result = np.asarray(values)
        self.previous[mode] = (t, result.copy())
        return result

    def sample(self, name, normalize=False, *, recheck_pose=False):
        """Обычное чтение занимает один обмен. Дополнительные чтения только при аномалии."""
        self.ready()
        event = dict(event="sensor")
        try:
            raw = _vector(self.bus, self.joints, name, normalize)
            if name in ("Present_Position", "Goal_Position") and self.bounds is not None:
                return self._pose(name, raw, normalize, event, recheck_pose)
            if name in (
                "Present_Load",
                "Present_Current",
                "Present_Voltage",
                "Present_Temperature",
            ):
                return self._filter(name, raw, normalize, event)
            if not all(_number(x) for x in raw):
                raise DriveFault(f"Некорректное показание {name}")
            if name == "Status" and any(raw):
                raise DriveFault(f"Аварийный статус STS {raw}")
            return np.array(raw, float)
        except Exception as exc:
            self.fault = str(exc)
            event["error"] = self.fault
            raise
        finally:
            if "checks" in event or "error" in event:
                self.emit(event)

    def inspect(self, expect_torque=True):
        self.ready()
        event = dict(thermal_control="sts", recheck={}, recheck_time={})
        if self.first:
            event.update(thermal_profile=self.profile, config_recheck=self.retries)
            self.first = False
        try:
            event["status"] = _status(self.bus, self.joints)
            # Режим, потеря удержания и любые флаги привода не фильтруются.
            enabled = _vector(self.bus, self.joints, "Torque_Enable")
            if any(
                v not in (0, 1) or (expect_torque is not None and v != int(expect_torque))
                for v in enabled
            ):
                raise DriveFault(f"Изменилось состояние удержания приводов · {enabled}")
            self.torque = event["torque_enable"] = enabled
            if any(_vector(self.bus, self.joints, "Operating_Mode")):
                raise DriveFault("Нужен режим управления положением")
            readings = {}
            for name, key in (
                ("Present_Temperature", "temp"),
                ("Present_Voltage", "voltage_dv"),
                ("Present_Load", "load_raw"),
                ("Present_Current", "current_raw"),
            ):
                raw = (
                    [_one(self.bus, name, j) for j in self.joints]
                    if key == "temp"
                    else _vector(self.bus, self.joints, name)
                )
                event[key] = [_show(x) for x in raw]
                readings[key] = self._filter(name, raw, False, event)
            temp = readings["temp"]
            volts = readings["voltage_dv"] * 0.1
            event.update(checked_temp=temp.tolist(), volts=volts.tolist())
            self._consistent_state()
            return temp, volts
        except Exception as exc:
            self.fault = str(exc)
            event["error"] = self.fault
            raise
        finally:
            self.emit(event)
