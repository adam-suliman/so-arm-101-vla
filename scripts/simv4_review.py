"""Покадровое воспроизведение завершённой траектории SO-101 с двух камер. Только CPU."""

from __future__ import annotations
import argparse
import hashlib
import itertools
import json
import re
import sys
import time
from types import SimpleNamespace

from simv4_budget import ROOT, OUT

sys.path.insert(0, str(ROOT))
import numpy as np
from src.simv4_cases import HZ, SETUP, TABLE, vertices, fingerprint
from src.simv4_manifest import digest
from src.simv4_action import PHASES, scan_motion
from src.simv4_wrist import stations

PHASES_RU = dict(
    zip(
        PHASES,
        ("Подход", "Опускание", "Смыкание", "Подъём", "Перенос", "Квадрат", "Открытие", "Отход"),
        strict=True,
    )
)
PHASES_RU.update(
    scan="Обзор",
    scan_ready="Обзор",
    home="Возврат",
    reopen="Открытие",
    retry="Повтор",
    bridge="К исходной позе",
    to_scan="Повтор",
    back_from_scan="Возврат",
    settle="Покой",
    drop="Сброс",
    trajectory="Прогноз SmolVLA",
)
OUTCOME = {
    "full": "Целиком в квадрате",
    "partial": "Есть пересечение",
    "no_contact": "Нет захвата",
    "no_lift": "Недостаточный подъём",
    "no_search": "Цель не найдена",
    "miss": "Промах",
    "unstable": "Нет устойчивой укладки",
    "not_released": "Нет отпускания",
    "unreachable": "Вне досягаемости",
    "reset_unstable": "Нестабильный старт",
}
BG = "#0d1823"
CARD = "#172936"
LIGHT = "#f1f6fb"
SOFT = "#a4bcca"
TEAL = "#56e3c5"
GOLD = "#ffb96c"
RED = "#ff8f82"
GRID = "#39505e"
FONT = "Segoe UI"


def read(path):
    return json.loads(path.read_bytes())


def find_run(name, selector="0"):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
        raise ValueError("Укажите имя серии без пути")
    folder = OUT / name
    if not folder.resolve().is_relative_to(OUT.resolve()):
        raise ValueError("Путь вне каталога результатов")
    spec = read(folder / "run.json")
    cases = spec["cases"]
    if spec["hash"] != fingerprint(cases):
        raise ValueError("Повреждено назначение сцен")
    if str(selector).isdecimal():
        i = int(selector)
    else:
        i = next((j for j, c in enumerate(cases) if c["id"] == selector), -1)
    if not 0 <= i < len(cases):
        raise ValueError(f"Нужен порядковый номер от 0 до {len(cases) - 1} или id")
    uid = cases[i]["id"]
    if not re.fullmatch("[a-zA-Z0-9_-]+", uid):
        raise ValueError("Недопустимый идентификатор")
    with (folder / "episodes.jsonl").open(encoding="utf8") as lines:
        row = json.loads(next(itertools.islice(lines, i, i + 1), "null"))
    if not row or row["id"] != uid:
        raise ValueError("Неполный журнал")
    if not (folder / "result.json").is_file():
        raise ValueError("Расчёт ещё не закончен")
    return folder, i, cases[i], row, spec["args"]


def intervals(events, early=False):
    """Объединить граничащие такты одной фазы. Счётчик прогнозов сбрасывается при повторном поиске."""
    previous = 0
    result = []
    sensors = []
    observations = []
    block = 0
    for event in events:
        a, b = event["begin"], event["end"]
        if a != previous or not a < b:
            raise ValueError("Непоследовательный трек")
        name = event.get("phase", event.get("name"))
        if name == "scan":
            block = 0
            if "name" in event:
                _, obs = scan_motion(stations())
                base = result[-1][1] if result and result[-1][0] == "scan" else a
                if b - base not in (obs[2::3] if early else obs[-1:]):
                    raise ValueError("Неполный обзор")
                positions = base + obs
                observations.extend((positions[(positions > a) & (positions <= b)] - 1).tolist())
        if name == "predict":
            from src.simv4_horizon import ENDS, STRIDE

            if b - a != STRIDE or a == 0:
                raise ValueError("Неверный шаг политики")
            sensors.append(a - 1)
            name = PHASES[min(len(PHASES) - 1, np.searchsorted(ENDS, block, side="right"))]
            block += STRIDE
        if result and result[-1][0] == name:
            result[-1] = (name, result[-1][1], b)
        else:
            result.append((name, a, b))
        previous = b
    return result, observations, sensors


def read_record(name, selector="0"):
    folder, index, case, row, args = find_run(name, selector)
    fname = folder / (case["id"] + ".npz")
    if not fname.is_file():
        raise FileNotFoundError(f"Нет локального трека {fname.name}")
    expected = row.get("track_sha256", row.get("track_sha"))
    if expected is None and (folder / "tracks.json").is_file():
        hashes = read(folder / "tracks.json")
        if fingerprint(hashes) != read(folder / "audit.json")["tracks_sha256"]:
            raise ValueError("Индекс треков изменён")
        expected = hashes[fname.name]
    if expected and digest(fname) != expected:
        raise ValueError("Файл трека изменён")
    with np.load(fname, allow_pickle=False) as data:
        if "track" not in data:
            raise ValueError("Эта сцена не содержит трека движения")
        tr = data["track"]
        if tr.ndim != 2 or tr.shape[1] != 21 or len(tr) > 25000 or not np.isfinite(tr).all():
            raise ValueError("Неверный формат измерений")
        if "events" in row:
            events, observations, inputs = intervals(row["events"], early="captures" in row)
        elif "ends" in row:
            pre = len(data["scan_track"]) if "scan_track" in data else 0
            stages = [0, *row["ends"]]
            events = [("scan", 0, pre)] if pre else []
            events.extend(
                (p, a + pre, b + pre)
                for p, a, b in zip(PHASES, stages[:-1], stages[1:], strict=True)
            )
            if pre:
                tr = np.vstack([data["scan_track"], tr])
            observations, inputs = [], []
        else:
            raise ValueError("Нужен журнал работы key4, eye или 50-командного варианта")
        if "observations" in data:
            observations = (data["observations"].flatten() - 1).tolist()
    if not events or events[-1][2] != len(tr):
        raise ValueError("Продолжительность трека и журнала не совпадает")
    if any(not 0 <= x < len(tr) for x in observations + inputs):
        raise ValueError("Время снимка за пределами записи")
    if "captures" in row:
        expected = sorted(observations + inputs)
        if [c["row"] for c in row["captures"]] != expected:
            raise ValueError("Номера фактических снимков расходятся с обзором и прогнозами")
    xyz = vertices(tr[:, 6:13])
    z = (xyz[:, :, 2].min(1) - TABLE) * 1000
    xy = (xyz[:, :, :2].min(1) + xyz[:, :, :2].max(1)) * 500
    pair = (tr[:, 19:21].min(1) > 0.005) & (tr[:, 5] < 0.65)
    return SimpleNamespace(
        case=case,
        root=folder,
        index=index,
        row=row,
        filename=fname,
        args=args,
        sha=expected,
        measured=tr,
        goal=np.asarray(case["goal"]),
        n=len(tr),
        events=events,
        frames={v: i for i, v in enumerate(observations)},
        calls={v: i for i, v in enumerate(inputs)},
        height=z,
        centers=xy,
        both=pair,
        phase_ends=[x[2] for x in events],
    )


def resources():
    # This player never initializes a CUDA context or boots another instance of Kit.
    import os
    import psutil

    ram = psutil.virtual_memory().available // 2**20
    if ram < 1800:
        raise MemoryError(f"Для просмотра недостаточно свободной ОЗУ, сейчас {ram} МиБ")
    if os.name == "nt":
        import ctypes

        buf = (ctypes.c_ulonglong * 8)()
        buf[0] = ctypes.sizeof(buf)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(buf)):
            raise OSError("GlobalMemoryStatusEx")
        free = buf[4] // 2**20
        if free < 1700:
            raise MemoryError(f"Для просмотра недостаточно памяти, осталось {free} МиБ")


class Cameras:
    def __init__(self, record):
        from src.simv4_render import Renderer
        from so101_kinematics import SO101Kinematics

        self.record = record
        # When two noisy wrist reads share a tick the latest one is the policy input.
        self.capture = {v["row"]: i for i, v in enumerate(record.row.get("captures", []))}
        self.base = Renderer(SO101Kinematics(), SETUP, fast=True, cache_views=2)
        self.sensor = None
        if record.row.get("conditions"):
            from src.simv4_appearance import PerturbedRenderer

            self.sensor = PerturbedRenderer(self.base, record.row["conditions"], cache_views=0)

    def frames(self, tick, top=False):
        if not 0 <= tick < self.record.n:
            raise IndexError(tick)
        state = self.record.measured[tick]
        args = state[:6], state[6:13], self.record.goal
        left = (self.base.top if top else self.base.side)(*args)
        if self.sensor is None:
            right = self.base.wrist(*args)
        else:
            right = self.sensor.wrist(
                *args,
                frame_id=self.capture.get(tick, self.record.frames.get(tick, (1 << 40) + tick)),
            )
        return left, right

    def verify_captures(self):
        r = self.record
        captures = r.row["captures"]
        cursor = 0

        def take():
            nonlocal cursor
            if cursor >= len(captures):
                raise ValueError("Не хватает кадров в журнале")
            rec = captures[cursor]
            state = r.measured[rec["row"]]
            args = state[:6], state[6:13], r.goal
            img = (
                self.sensor.wrist(*args, frame_id=cursor) if self.sensor else self.base.wrist(*args)
            )
            if hashlib.sha256(img).hexdigest() != rec["rgb"]:
                raise ValueError(f"Изменился снимок {cursor}")
            cursor += 1
            return img

        for d in r.row["decisions"]:
            k = d["stations"]
            if k not in (3, 6, 9):
                raise ValueError("Неизвестное число станций")
            batch = hashlib.sha256()
            for _ in range(k):
                batch.update(take())
            if batch.hexdigest() != d["scan"]["rgb_sha256"]:
                raise ValueError("Изменился вход поиска")
            for block in d["blocks"]:
                if hashlib.sha256(take()).hexdigest() != block["rgb_sha256"]:
                    raise ValueError("Изменился вход прогноза")
        if cursor != len(captures):
            raise ValueError("Лишние изображения")
        return cursor

    def verify(self):
        """Сверить непосредственно переданные политике RGB, затем разрешить просмотр."""
        r = self.record
        if "captures" in r.row:
            return self.verify_captures()
        scans = []
        query = []
        for d in r.row.get("decisions", []):
            if "blocks" in d:
                scans.append((9, d["scan"]["rgb_sha256"]))
                query.extend(item["rgb_sha256"] for item in d["blocks"])
            elif "prediction" in d:
                pred = d["prediction"]
                scans.append((d.get("stations", 9), pred["rgb_sha256"]))
        if not scans and "prediction" in r.row:
            scans.append((9, r.row["prediction"]["rgb_sha256"]))
        if sum(k for k, _ in scans) != len(r.frames) or len(query) != len(r.calls):
            raise ValueError("Размер последовательности RGB не совпадает с запросами")
        iterator = iter(r.frames)
        for n, want in scans:
            stream = hashlib.sha256()
            for _ in range(n):
                stream.update(self.frames(next(iterator))[1])
            if stream.hexdigest() != want:
                raise ValueError("Кадры обзора изменились")
        for tick, want in zip(r.calls, query, strict=True):
            if hashlib.sha256(self.frames(tick)[1]).hexdigest() != want:
                raise ValueError("Кадр прогноза изменился")
        return len(r.frames) + len(r.calls)


def runs(mask):
    cuts = np.diff(np.r_[0, np.asarray(mask, dtype=np.int8), 0])
    return list(zip(np.flatnonzero(cuts == 1), np.flatnonzero(cuts == -1), strict=True))


def ru(value, places=1):
    return f"{value:.{places}f}".replace(".", ",")


def clock(index):
    v = index / HZ
    return f"{int(v // 60)}∶{v % 60:04.1f}".replace(".", ",")


class Review:
    def __init__(self, root, record, camera):
        import tkinter as tk

        self.root, self.r, self.cam = root, record, camera
        root.title("SO-101   /   Повтор движения")
        root.configure(bg=BG)
        root.resizable(False, False)
        self.w = max(
            780,
            min(1120, root.winfo_screenwidth() - 70, int((root.winfo_screenheight() - 338) * 2.68)),
        )
        self.image_size = (self.w // 2 - 24, round((self.w // 2 - 24) * 0.75))
        self.fps = HZ
        self.rate = 1.0
        self.playing = self.top = False
        self.after = None
        self.i = 0

        def frame():
            row = tk.Frame(root, bg=BG)
            row.pack(fill="x", padx=16)
            return row

        def text(container, label, size=14, color=SOFT, strong=False, align="left", **kw):
            t = tk.Label(
                container,
                text=label,
                fg=color,
                bg=BG,
                font=(FONT, -size, "bold" if strong else "normal"),
                highlightthickness=0,
                bd=0,
                **kw,
            )
            t.pack(side=align)
            return t

        def button(box, title, cmd, primary=False, w=0):
            b = tk.Button(
                box,
                text=title,
                command=cmd,
                bd=0,
                bg=TEAL if primary else CARD,
                fg=BG if primary else LIGHT,
                activebackground="#86f5de",
                activeforeground=BG,
                font=(FONT, -14, "bold"),
                takefocus=0,
                highlightthickness=0,
                cursor="hand2",
                padx=10,
                pady=7,
                relief="flat",
                width=w,
            )
            b.pack(side="left", padx=(0, 6))
            return b

        header = frame()
        header.pack_configure(pady=(13, 6))
        text(header, "SO-101   /   Повтор", 20, LIGHT, True)
        text(header, "     " + record.case["id"], 14)
        outcome = record.row["outcome"]
        home = record.row.get("returned")
        done = record.row.get("success", False) and home is not False
        text(
            header,
            OUTCOME.get(outcome, outcome)
            + (
                "    ·    в обзоре"
                if home
                else "    ·    возврат не подтверждён"
                if home is False
                else ""
            ),
            15,
            TEAL if done else GOLD,
            True,
            "right",
        )
        sub = frame()
        sub.pack_configure(pady=(3, 6))
        self.caption = text(sub, "Сбоку и сверху", 14, LIGHT, True)
        self.sensor_label = text(sub, "Запястье", 14, LIGHT, True, "right")
        grid = frame()
        self.left = tk.Label(grid, bg=CARD, bd=0)
        self.left.pack(side="left")
        self.right = tk.Label(grid, bg=CARD, bd=0)
        self.right.pack(side="right")
        stats = frame()
        stats.pack_configure(pady=(8, 5))
        self.state = text(stats, "", 16, TEAL, True)
        self.state2 = text(stats, "", 14, LIGHT, True, "right")
        self.c = tk.Canvas(
            frame(),
            bg=CARD,
            width=self.w - 32,
            height=119,
            highlightthickness=0,
            bd=0,
            cursor="hand2",
        )
        self.c.pack()
        self.c.bind("<Button-1>", self.seek)
        self.c.bind("<B1-Motion>", self.seek)
        self.plot()
        controls = frame()
        controls.pack_configure(pady=(10, 5))
        self.playbtn = button(controls, "Пуск", self.toggle, True, 7)
        button(controls, "|‹", lambda: self.jump(0), w=2)
        button(controls, "‹ Фаза", lambda: self.step(-1))
        button(controls, "Фаза ›", lambda: self.step(1))
        self.mode = button(controls, "Вид сверху", self.switch, w=11)
        self.ratebtn = button(controls, "×1", self.speed, w=5)
        self.timer = text(controls, "", 15, LIGHT, True, "right")
        bottom = frame()
        bottom.pack_configure(pady=(2, 12))
        small = 12 if self.w < 940 else 13
        text(
            bottom,
            "Пробел  ·  воспроизведение      ←  →  ·  по кадру      Нажмите на график для перехода",
            small,
        )
        text(bottom, "Трек PhysX, 30 Гц   ·   реконструкция RGB", small, SOFT, False, "right")
        root.bind("<space>", self.toggle)
        root.bind("<Left>", lambda _: self.jump(self.i - 1))
        root.bind("<Right>", lambda _: self.jump(self.i + 1))
        root.bind("<Home>", lambda _: self.jump(0))
        root.bind("<End>", lambda _: self.jump(self.r.n - 1))
        root.protocol("WM_DELETE_WINDOW", self.stop)
        self.display(0)

    def px(self, tick):
        return self.x0 + (self.x1 - self.x0) * tick / max(self.r.n - 1, 1)

    def plot(self):
        c = self.c
        r = self.r
        self.x0 = 17
        self.x1 = self.w - 49
        self.maxh = max(40.0, (np.ceil(float(r.height.max()) / 20)) * 20)

        def y(z):
            return 84.0 - np.clip(z, 0, self.maxh) * 53.0 / self.maxh

        c.create_text(
            self.x0,
            15,
            text="Высота нижней точки, мм",
            font=(FONT, -13, "bold"),
            fill=TEAL,
            anchor="w",
        )
        c.create_text(
            self.x1, 15, text="20 мм  ·  порог подъёма", font=(FONT, -12), fill=SOFT, anchor="e"
        )
        mid = (self.x0 + self.x1) * 0.5
        c.create_text(mid - 10, 15, text="━  Два контакта", font=(FONT, -12), fill=GOLD, anchor="e")
        c.create_text(
            mid + 10, 15, text="•  Кадры модели", font=(FONT, -12), fill=LIGHT, anchor="w"
        )
        for stage, a, b in r.events:
            if a > 0:
                c.create_line(self.px(a), 29, self.px(a), 85, fill=GRID, dash=(2, 4))
        c.create_line(self.x0, y(20.0), self.x1, y(20.0), fill=GOLD, dash=(5, 5))
        c.create_line(self.x0, 85, self.x1, 85, fill=GRID)
        line = np.stack((self.px(np.arange(r.n)), y(r.height)), axis=1)
        if r.n >= 2:
            c.create_line(*line.flatten(), fill=TEAL, width=2)
        for a, b in runs(r.both):
            c.create_rectangle(self.px(a), 88, self.px(min(b, r.n - 1)), 94, fill=GOLD, outline="")
        for at in r.frames:
            c.create_oval(self.px(at) - 2, 103, self.px(at) + 2, 107, fill=LIGHT, outline="")
        for at in r.calls:
            c.create_line(self.px(at), 101, self.px(at), 109, fill=LIGHT, width=1)
        self.marker = c.create_line(0, 26, 0, 96, width=2, fill=LIGHT)

    def display(self, i):
        from PIL import Image, ImageTk

        self.i = int(min(max(i, 0), self.r.n - 1))
        r = self.r
        a, b = self.cam.frames(self.i, self.top)
        for image, widget in ((a, self.left), (b, self.right)):
            im = Image.fromarray(image)
            im.thumbnail(self.image_size, Image.Resampling.BILINEAR)
            if im.size != self.image_size:
                pad = Image.new("RGB", self.image_size, CARD)
                pad.paste(im, ((pad.width - im.width) // 2, (pad.height - im.height) // 2))
                im = pad
            widget.snapshot = ImageTk.PhotoImage(im, master=self.root)
            widget.config(image=widget.snapshot)
        self.caption.config(text="Сверху" if self.top else "Сбоку и сверху")
        title = "Камера запястья"
        if self.i in r.frames:
            title += "   ·   снимок " + str(r.frames[self.i] + 1)
        if self.i in r.calls:
            title += "   ·   прогноз " + str(r.calls[self.i] + 1)
        self.sensor_label.config(text=title, fg=TEAL if "·" in title else LIGHT)
        k = int(np.searchsorted(r.phase_ends, self.i, side="right"))
        phase = r.events[k][0]
        x = self.px(self.i)
        self.c.coords(self.marker, x, 25, x, 96)
        self.timer.config(text=f"{clock(self.i)}   /   {clock(r.n)}    ·    {self.i + 1} из {r.n}")
        self.state.config(
            text=PHASES_RU.get(phase, phase) + "    ·    " + ru(r.height[self.i]) + " мм"
        )
        q = r.measured[self.i]
        distance = float(np.linalg.norm(r.centers[self.i] - r.goal * 1000.0))
        self.state2.config(
            text=f"До центра {ru(distance)} мм     ·     Захват {ru(np.rad2deg(q[5]))}°"
            f"     ·     Пальцы {ru(q[19], 2)} / {ru(q[20], 2)} Н",
            fg=GOLD if r.both[self.i] else LIGHT,
        )

    def jump(self, i):
        self.pause()
        self.display(i)

    def seek(self, event):
        self.jump(round((event.x - self.x0) / (self.x1 - self.x0) * (self.r.n - 1)))

    def step(self, direction):
        begin = [s for _, s, _ in self.r.events]
        tick = (
            next((t for t in begin if t > self.i), self.r.n - 1)
            if direction > 0
            else next((t for t in begin[::-1] if t < self.i), 0)
        )
        self.jump(tick)

    def switch(self):
        self.top = not self.top
        self.mode.config(text="Вид сбоку" if self.top else "Вид сверху")
        self.jump(self.i)

    def speed(self):
        self.rate = {0.25: 0.5, 0.5: 1.0, 1.0: 2.0, 2.0: 0.25}[self.rate]
        self.ratebtn.config(text="×" + format(self.rate, "g").replace(".", ","))
        self.anchor()

    def pause(self):
        self.playing = False
        if self.after is not None:
            self.root.after_cancel(self.after)
            self.after = None
        self.playbtn.config(text="Пуск")

    def anchor(self):
        self.t0 = time.perf_counter()
        self.initial = self.i

    def tick(self):
        self.after = None
        if not self.playing:
            return
        i = self.initial + int((time.perf_counter() - self.t0) * HZ * self.rate)
        if i != self.i:
            self.display(i)
        if self.i == self.r.n - 1:
            self.pause()
            return
        delay = (
            (self.i + 1 - self.initial) / (HZ * self.rate) - time.perf_counter() + self.t0
        ) * 1000
        self.after = self.root.after(max(1, int(delay)), self.tick)

    def toggle(self, _=None):
        if self.playing:
            self.pause()
        else:
            if self.i == self.r.n - 1:
                self.display(0)
            self.playing = True
            self.playbtn.config(text="Пауза")
            self.anchor()
            self.tick()
        return "break"

    def stop(self):
        self.pause()
        self.cam = None
        self.root.review = None
        self.root.destroy()


def open_review(name, selector="0", *, parent=None, verify_only=False):
    resources()
    record = read_record(name, selector)
    cam = Cameras(record)
    frames = cam.verify()
    print("VERIFIED", record.case["id"], record.n, "ticks", frames, "RGB", flush=True)
    if verify_only:
        return
    import tkinter as tk

    window = tk.Tk() if parent is None else tk.Toplevel(parent)
    p = Review(window, record, cam)
    window.review = p
    if parent is None:
        window.mainloop()
    return p


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("selector", nargs="?", default="0")
    parser.add_argument("--verify-only", action="store_true")
    o = parser.parse_args()
    open_review(o.name, o.selector, verify_only=o.verify_only)
