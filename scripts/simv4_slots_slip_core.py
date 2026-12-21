"""Между контроллером и PhysX. Импульс зависит только от номера команды первой попытки."""

from __future__ import annotations

import hashlib
from pathlib import Path
import numpy as np

# Нумерация для оператора с единицы, после завершения первого обзора.
FIRST = 221
LAST = 255
RAMP = 12
OPEN = 1.15  # радианы, столько же использует path_for_retry при отходе.
STRIDE = 10
WIDTH = LAST - FIRST + 1


def need(ok, message):
    if not ok:
        raise ValueError(str(message))


def bits(a, b, what):
    """Различаем также знаки нуля, типы данных и порядок байтов."""
    a, b = np.asarray(a), np.asarray(b)
    need(a.shape == b.shape and a.dtype.str == b.dtype.str and a.tobytes() == b.tobytes(), what)


def step_digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).view(np.uint8)).hexdigest()


def ticks(values):
    x = np.asarray(values)
    need(
        x.ndim == 2
        and len(x)
        and x.shape[1] == 6
        and x.dtype == np.float32
        and np.isfinite(x).all(),
        "Требуются конечные команды float32 размера N × 6",
    )
    return x


def submit(command, tick):
    """Отдельная копия. tick равен числу уже отправленных тактов первой попытки."""
    out = ticks(command).copy()
    index = np.arange(1, len(out) + 1) + int(tick)
    use = (index >= FIRST) & (index <= LAST)
    if use.any():
        i = index[use]
        u = np.minimum(np.minimum(i - FIRST + 1, LAST - i + 1), RAMP) / RAMP
        w = u * u * (3.0 - 2.0 * u)
        q = out[use, 5].astype(np.float64)
        out[use, 5] = q + np.maximum(OPEN - q, 0.0) * w
    return out


class SlipEnvironment:
    """Получает обычные reset/step. Ответом всегда служат исходные измерения Sim."""

    def __init__(self, simulation, folder, scan):
        self.sim = simulation
        self.folder = Path(folder) / "actuator"
        self.scan = ticks(scan).copy()
        self.index = 0
        self.record = None

    def reset(self, *args, **kwargs):
        self.flush()
        value = self.sim.reset(*args, **kwargs)
        self.record = dict(
            initial=np.asarray(value).copy(), issued=[], applied=[], track=[], ends=[]
        )
        self.in_first = True
        self.first_ticks = 0
        self.time = 0
        return value

    def step(self, command):
        need(self.record is not None, "step до reset")
        issued = ticks(command).copy()
        if self.time == 0:
            bits(issued, self.scan, "Первая команда должна быть штатным обзором")
            applied = issued.copy()
        elif self.in_first and len(issued) == STRIDE:
            applied = submit(issued, self.first_ticks)
            self.first_ticks += STRIDE
        else:
            # retry, home или обратный обзор. Даже если в первой попытке ещё не было
            # импульса, после отхода он уже никогда не попадает во вторую попытку.
            self.in_first = False
            applied = issued.copy()
        self.record["issued"].append(issued)
        self.record["applied"].append(applied.copy())
        observed = self.sim.step(applied)
        self.record["track"].append(np.asarray(observed).copy())
        self.time += len(issued)
        self.record["ends"].append(self.time)
        return observed

    def flush(self):
        """Сохраняется каждый вызов, включая обзор, повтор, возврат и последнюю выдержку."""
        if self.record is None:
            return
        rec = self.record
        need(rec["ends"], "Пустой трек")
        self.folder.mkdir(exist_ok=True)
        filename = self.folder / f"{self.index:04d}.npz"
        with filename.open("xb") as f:
            np.savez(
                f,
                initial=rec["initial"],
                ends=np.array(rec["ends"], dtype=np.int64),
                issued=np.vstack(rec["issued"]),
                applied=np.vstack(rec["applied"]),
                track=np.vstack(rec["track"]),
            )
        self.index += 1
        self.record = None


def verify_commands(events, issued, applied, ends):
    """Скалярное независимое восстановление по размеченным событиям исходного runner."""
    issued, applied = ticks(issued), ticks(applied)
    need(len(events) and events[0]["name"] == "scan" and events[0]["begin"] == 0, "Порядок начала")
    need(events[-1]["name"] == "home", "Нет возврата")
    bits(ends, np.array([e["end"] for e in events], dtype=np.int64), "Границы пакетов")
    expected = issued.copy()
    first = int(events[0]["end"])
    cursor = scan = 0
    count = 0
    for e in events:
        a, b, kind = e["begin"], e["end"], e["name"]
        need(a == cursor and a < b <= len(issued), "Непоследовательный журнал")
        cursor = b
        if kind == "scan":
            scan += 1
        elif kind == "predict":
            need(b - a == STRIDE and scan in (1, 2), "Размер пакета предсказания")
            if scan == 1:
                need(a == first + count, "Первый перенос прерван")
                for j in range(a, b):
                    t = j - first + 1
                    if FIRST <= t <= LAST:
                        length = min(t - FIRST + 1, LAST + 1 - t, RAMP)
                        u = length / RAMP
                        q = float(issued[j, 5])
                        if q < OPEN:
                            expected[j, 5] = q + (OPEN - q) * (u * u * (3.0 - 2.0 * u))
                count += STRIDE
        else:
            need(kind in ("home", "retry") and b - a != STRIDE, "Неизвестная стадия")
    need(cursor == len(issued) and scan in (1, 2), "Не совпала длина эпизода")
    bits(issued[:, :5], applied[:, :5], "Изменена хотя бы одна из пяти осей")
    bits(applied, expected, "Команды не соответствуют единственному импульсу")
    changed = np.flatnonzero(issued[:, 5].view(np.uint32) != applied[:, 5].view(np.uint32))
    scheduled = count >= LAST
    need(count < FIRST or scheduled, "Импульс обрезан")
    if len(changed):
        need(
            scheduled and changed[0] >= first + FIRST - 1 and changed[-1] < first + LAST,
            "Постороннее вмешательство",
        )
    return dict(
        first=first,
        steps=count,
        scheduled=scheduled,
        changed=changed.tolist(),
        issued_sha=step_digest(issued),
        applied_sha=step_digest(applied),
    )


def recorded(folder, index, row):
    """Сверка двух независимых копий измерений на уровне каждого байта."""
    from src.simv4_manifest import digest

    base = folder / (row["id"] + ".npz")
    log = folder / "actuator" / f"{index:04d}.npz"
    need(digest(base) == row["track_sha"], base)
    with np.load(log, allow_pickle=False) as f, np.load(base, allow_pickle=False) as original:
        need(set(f.files) == {"initial", "track", "issued", "applied", "ends"}, log)
        initial, trace = f["initial"], f["track"]
        ends, issued, applied = f["ends"], f["issued"], f["applied"]
        bits(initial, original["initial"], "Изменено начальное состояние")
        bits(trace, original["track"], "Изменён измеренный трек")
        bits(issued, original["commands"], "Исходная команда контроллера не сохранена")
    need(initial.shape == (21,) and trace.shape == (len(issued), 21), "Геометрия журнала")
    need(np.isfinite(initial).all() and np.isfinite(trace).all(), "Неконечные данные датчиков")
    return initial, trace, issued, applied, ends
