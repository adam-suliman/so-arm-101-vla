"""Расстановка для одного переноса в Isaac PhysX. Не открывает камеру и устройства ввода-вывода."""

from __future__ import annotations
from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
from queue import Queue, Empty
import secrets
import subprocess
import sys
import threading
from types import SimpleNamespace

from simv4_budget import ROOT, OUT

sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.spatial import ConvexHull
from src.simv4_cases import CELL, EXP, cases, requested_cases, vertices, reset_pose

MID = np.array(CELL["mat_center_xy_m"]) * 1000
HALF = np.array(CELL["mat_size_xy_m"]) * 500
ZONE = np.array(CELL["goal_size_xy_m"]) * 500
SCALE = 1.20
CENTER = np.array([282.0, 209.0])
BG = "#0e1b26"
SURFACE = "#172a38"
ACCENT = "#54dec2"
TEXT = "#f6f7f5"
MUTED = "#aac4d0"
ORANGE = "#ffb669"
MESH = "#1a303c"
SLOTS = "YOLO + SmolVLA · 50 команд"
TUNED = "YOLO + SmolVLA · slots-4"
LATENT = "SmolVLA · 546 команд"
CLEAR = "Коврик с отступом от плеча"
MODES = {
    **({SLOTS: ("--slots",)} if (EXP / "slots-choice.json").is_file() else {}),
    "Обзор до подтверждения": ("--online",),
    "Все девять ракурсов": (),
    "Самокалибровка камеры": ("--adaptive",),
    "Проверка перезахвата": ("--online", "--loss-phase", "transfer"),
}
if SLOTS in MODES and (EXP / "slots-extended-choice.json").is_file():
    MODES = {
        TUNED: ("--slots-tuned",),
        **(
            {LATENT: ("--latent",)}
            if (EXP.parent / "rabbit-sim-v4-latent/choice.json").is_file()
            else {}
        ),
        **MODES,
    }
if (EXP.parent / "rabbit-sim-v4-clearance/selection.json").is_file() and (
    OUT / "tempo-clearance-wide-pilot-angles/checked.json"
).is_file():
    MODES[CLEAR] = ("--clearance",)
if SLOTS in MODES and (EXP.parent / "rabbit-sim-v4-slots-live/choice.json").is_file():
    MODES["YOLO · быстрый обзор 3/6/9"] = ("--slots-live",)
if SLOTS in MODES and (EXP / "memmarks-protocol.json").is_file():
    MODES["50 команд по ориентирам"] = ("--slots-points",)
if (EXP / "eye-choice.json").is_file():
    MODES["Обучаемые ориентиры"] = ("--eye",)
if (EXP / "horizon-choice.json").is_file():
    MODES["Прогноз каждые 10 тактов"] = ("--horizon",)
if (EXP / "temporal-choice.json").is_file():
    MODES["Согласование прогнозов"] = ("--temporal",)


def offset(mode):
    if mode == CLEAR:
        from simv4_clearance_physics import LAYOUTS

        return np.asarray(LAYOUTS["shifted"]) * 1000.0
    return np.zeros(2)


def pixel(world):
    return CENTER - SCALE * np.asarray(world)[..., ::-1]


def world(point):
    return ((CENTER - np.asarray(point)) / SCALE)[..., ::-1]


@dataclass(frozen=True)
class Scene:
    x: float = 215.0
    y: float = 95.0
    yaw: float = -60.0
    tx: float = 220.0
    ty: float = -130.0
    begin: int = 9021

    def vector(self):
        return list(map(float, (self.x, self.y, self.yaw, self.tx, self.ty)))

    def checked(self):
        return requested_cases(
            SimpleNamespace(scene=self.vector(), count=1, begin=self.begin, split="demo")
        )[0]

    def shell(self):
        item = dict(yaw=np.deg2rad(self.yaw), start=[0.0, 0.0])
        xy = vertices(reset_pose(item))[0, :, :2] * 1000
        return xy[ConvexHull(xy).vertices]

    def clamp(self):
        outline = self.shell()
        xy = np.clip(
            [self.x, self.y],
            MID - HALF - outline.min(0) + 0.001,
            MID + HALF - outline.max(0) - 0.001,
        )
        goal = np.clip([self.tx, self.ty], MID - HALF + ZONE, MID + HALF - ZONE)
        return Scene(
            *np.round(xy, 4),
            float(np.clip(self.yaw, -180.0, 180.0)),
            *np.round(goal, 4),
            self.begin,
        )

    @classmethod
    def sample(cls, i):
        r = cases("demo_anywhere", 1, i)[0]
        return cls(
            *(1000 * np.array(r["start"])), np.rad2deg(r["yaw"]), *(1000 * np.array(r["goal"])), i
        ).clamp()

    def options(self, mode, video=True):
        self.checked()
        coords = self.vector()
        if mode == CLEAR:
            dx, dy = offset(mode)
            coords = (np.asarray(coords) + [dx, dy, 0.0, dx, dy]).round(8).tolist()
        return [
            *MODES[mode],
            "--scene",
            *map(str, coords),
            "--begin",
            str(self.begin),
            *(["--video", "--speed", "2", "--fps", "24"] if video else []),
        ]


def launch(options, q):
    try:
        with subprocess.Popen(
            [
                sys.executable,
                "-B",
                "-u",
                "-X",
                "utf8",
                str(ROOT / "scripts/simv4_demo.py"),
                *options,
            ],
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            text=True,
            encoding="utf8",
            errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ) as p:
            for line in p.stdout:
                q.put(("line", line.rstrip()))
        q.put(("done", p.returncode))
    except Exception as e:
        q.put(("line", str(e)))
        q.put(("done", -1))


def resolved(text, parent):
    try:
        path = Path(text).resolve()
    except (OSError, ValueError):
        return
    if path.is_relative_to(parent.resolve()):
        return path


class Panel:
    def __init__(self, root):
        import tkinter as tk
        from tkinter import ttk

        self.w = root
        self.w.title("SO-101   /   Поиск и перенос зайца")
        self.w.configure(bg=BG)
        self.w.resizable(False, False)
        self.scene = Scene()
        self.q = Queue()
        self.busy = False
        self.mode = tk.StringVar(value=next(iter(MODES)))
        self.video = tk.BooleanVar(value=True)
        self.folder = self.movie = None
        self.history = []
        self.edit = []

        def label(box, text, sz=10, color=TEXT, bold=False, **kw):
            return tk.Label(
                box,
                text=text,
                font=("Segoe UI", -sz, "bold" if bold else "normal"),
                anchor="w",
                justify="left",
                bg=box.cget("bg"),
                fg=color,
                bd=0,
                **kw,
            )

        def button(box, text, func, primary=False):
            btn = tk.Button(
                box,
                text=text,
                command=func,
                bg=ACCENT if primary else "#244254",
                fg=BG if primary else TEXT,
                activebackground="#8fefdc",
                activeforeground=BG,
                disabledforeground="#738a94",
                font=("Segoe UI", -15, "bold"),
                cursor="hand2",
                bd=0,
                padx=15,
                pady=9,
                relief="flat",
                highlightthickness=0,
            )
            self.edit.append(btn)
            return btn

        bar = tk.Frame(root, bg=BG)
        bar.pack(fill="x", padx=22, pady=(16, 13))
        label(bar, "SO-101    /    Поиск и перенос", 24, TEXT, True).pack(side="left")
        self.gallery_button = button(bar, "Галерея эпизодов", self.browse)
        self.gallery_button.pack(side="right")
        label(bar, "ISAAC PHYSX     •     СИМУЛЯЦИЯ", 13, ACCENT, True).pack(side="right", padx=18)
        row = tk.Frame(root, bg=BG)
        row.pack(padx=22, fill="x")
        left = tk.Frame(row, bg=SURFACE)
        left.pack(side="left", fill="both")
        self.cv = tk.Canvas(
            left, width=564, height=439, bg=SURFACE, highlightthickness=0, cursor="crosshair"
        )
        self.cv.pack()
        label(
            left,
            "Левая кнопка — заяц      •      Правая — квадрат      •      Колесо — поворот",
            14,
            MUTED,
        ).pack(padx=14, pady=(1, 12))
        self.cv.bind("<ButtonPress-1>", lambda e: self.point(e, "rabbit"))
        self.cv.bind("<B1-Motion>", lambda e: self.point(e, "rabbit"))
        self.cv.bind("<ButtonPress-3>", lambda e: self.point(e, "goal"))
        self.cv.bind("<B3-Motion>", lambda e: self.point(e, "goal"))
        self.cv.bind("<MouseWheel>", lambda e: self.rotate(5 if e.delta > 0 else -5))
        right = tk.Frame(row, bg=SURFACE, width=336, height=474)
        right.pack(side="left", fill="both", padx=(14, 0))
        right.pack_propagate(False)
        card = tk.Frame(right, bg=SURFACE)
        card.pack(padx=19, fill="both")
        label(card, "ПОЗИЦИИ НА КОВРИКЕ, ММ", 13, MUTED, True).pack(anchor="w", pady=(16, 7))
        self.values = []
        for title, color in [("Заяц", ORANGE), ("Цель", TEXT)]:
            strip = tk.Frame(card, bg=SURFACE)
            strip.pack(fill="x", pady=1)
            label(strip, title, 16, color, True).pack(side="left")
            val = label(strip, "", 16, TEXT)
            val.pack(side="right")
            self.values.append(val)
        self.az = label(card, "Угол", 14, MUTED)
        self.az.pack(anchor="w", pady=(10, 0))
        self.scale = tk.Scale(
            card,
            from_=-180,
            to=180,
            resolution=0.1,
            orient="horizontal",
            showvalue=0,
            bg=SURFACE,
            troughcolor="#0a141c",
            activebackground=ACCENT,
            highlightthickness=0,
            sliderlength=19,
            bd=0,
            width=14,
            command=self.set_angle,
        )
        self.scale.set(self.scene.yaw)
        self.scale.pack(fill="x", pady=(4, 9))
        self.edit.append(self.scale)
        button(card, "Случайная расстановка", self.randomize).pack(fill="x", pady=(0, 11))
        label(card, "РЕЖИМ SMOLVLA", 13, MUTED, True).pack(anchor="w", pady=(0, 4))
        self.combo = ttk.Combobox(
            card,
            textvariable=self.mode,
            values=list(MODES),
            state="readonly",
            font=("Segoe UI", -15),
            width=28,
        )
        self.combo.pack(fill="x")
        self.combo.bind("<<ComboboxSelected>>", lambda e: self.changed())
        check = tk.Checkbutton(
            card,
            variable=self.video,
            text="Видео с двух камер, ×2",
            font=("Segoe UI", -15),
            bg=SURFACE,
            fg=TEXT,
            activebackground=SURFACE,
            activeforeground=TEXT,
            selectcolor=BG,
            highlightthickness=0,
            bd=0,
            command=self.changed,
        )
        check.pack(anchor="w", pady=11)
        self.edit.append(check)
        self.go = button(card, "Запустить перенос", self.start, True)
        self.go.pack(fill="x", pady=(0, 9))
        button(card, "Скопировать команду", self.copy).pack(fill="x")
        footer = tk.Frame(root, bg=BG)
        footer.pack(fill="x", padx=22, pady=(16, 20))
        self.status = label(footer, "", 15, TEXT, wraplength=485)
        self.status.pack(side="left", anchor="w", fill="y")
        self.open = button(footer, "Открыть видео", lambda: self.show(self.movie))
        self.open.pack(side="right")
        self.logs = button(footer, "Журнал", lambda: self.show(self.folder))
        self.logs.pack(side="right", padx=9)
        self.review = button(footer, "Повтор", self.watch)
        self.review.pack(side="right")
        self.edit.remove(self.open)
        self.edit.remove(self.logs)
        self.edit.remove(self.review)
        self.w.protocol("WM_DELETE_WINDOW", self.close)
        self.gallery_window = None
        self.changed()

    def draw(self):
        c = self.cv
        c.delete("all")
        s = self.scene

        def caption(at, text, color, size=13):
            c.create_text(*at, text=text, fill=color, font=("Segoe UI", -size))

        a, b = pixel(MID + HALF), pixel(MID - HALF)
        delta = offset(self.mode.get())
        c.create_rectangle(*a, *b, fill="#081218", outline="#48606c", width=1)
        for y in range(-200, 211, 50):
            relative = y - delta[1]
            if abs(relative - MID[1]) > HALF[1]:
                continue
            c.create_line(*pixel([60, relative]), *pixel([360, relative]), fill=MESH)
            caption((pixel([60, relative])[0], 403), str(y), MUTED, 12)
        for x in range(100, 351, 50):
            relative = x - delta[0]
            c.create_line(*pixel([relative, -210]), *pixel([relative, 210]), fill=MESH)
            caption((15, pixel([relative, 0])[1]), str(x), MUTED, 12)
        caption((282, 14), "Дальний край     ·     X ↑", MUTED)
        caption((282, 426), "← Y                         Основание руки", MUTED)
        center = np.array([s.tx, s.ty])
        c.create_rectangle(
            *pixel(center + ZONE), *pixel(center - ZONE), fill="#f2f4f0", outline="#f2f4f0"
        )
        x, y = pixel(center)
        c.create_line(x - 7, y, x + 7, y, fill="#346255", width=2)
        c.create_line(x, y - 7, x, y + 7, fill="#346255", width=2)
        rabbit = np.array([s.x, s.y])
        poly = pixel(s.shell() + rabbit)
        c.create_polygon(*poly.flatten(), fill=ORANGE, outline="#ffe2b9", width=2)
        x, y = pixel(rabbit)
        c.create_oval(x - 3, y - 3, x + 3, y + 3, fill="#6c3f22", outline="")
        for val, (u, v) in zip(self.values, [rabbit + delta, center + delta]):
            val.config(text=f"X   {u:5.1f}        Y   {v:6.1f}".replace(".", ","))
        self.az.config(text=f"Поворот зайца    {s.yaw:.1f}°".replace(".", ","))

    def change_pose(self, scene):
        if self.busy:
            return
        self.scene = scene.clamp()
        self.scale.set(self.scene.yaw)
        self.changed()

    def changed(self):
        if self.busy:
            return
        self.folder = self.movie = None
        self.review.config(state="disabled")
        self.open.config(state="disabled")
        self.logs.config(state="disabled")
        self.draw()
        msg = "Готово к запуску. Белый квадрат 80 × 80 мм."
        if MODES[self.mode.get()] in (("--slots",), ("--slots-tuned",), ("--slots-points",)):
            msg = "Обзор с 9 позиций. Новый прогноз каждые 10 тактов. При пустом захвате рука попробует ещё раз."
        if self.mode.get() == "Проверка перезахвата":
            msg = "При первом переносе пальцы намеренно раскроются."
        if self.mode.get() == LATENT:
            msg = "9 снимков и углы. SmolVLA выдаст сразу весь перенос с возвратом. Без коррекции и повтора."
        if MODES[self.mode.get()] == ("--slots-live",):
            msg = "Камера проверит положение пальцев. Обзор закончится после 3, 6 или 9 ракурсов."
        if self.mode.get() == CLEAR:
            msg = "Коврик сдвинут на 20 и 20,79 мм по X и Y. Расстановка на коврике сохранена, координаты пересчитаны."
        self.status.config(text=msg, fg=MUTED)

    def point(self, event, item):
        if self.busy:
            return
        x, y = world([event.x, event.y])
        s = self.scene
        self.change_pose(replace(s, x=x, y=y) if item == "rabbit" else replace(s, tx=x, ty=y))

    def set_angle(self, value):
        if not self.busy and abs(float(value) - self.scene.yaw) > 0.00001:
            self.change_pose(replace(self.scene, yaw=float(value)))

    def rotate(self, offset):
        self.change_pose(replace(self.scene, yaw=((self.scene.yaw + offset + 180) % 360) - 180))

    def randomize(self):
        self.change_pose(Scene.sample(secrets.randbelow(1_000_000)))

    def copy(self):
        command = [".\\rabbit-sim.cmd", *self.scene.options(self.mode.get(), self.video.get())]
        self.w.clipboard_clear()
        self.w.clipboard_append(" ".join(command))
        self.status.config(
            text="Команда скопирована. Координаты и номер сцены сохранены.", fg=ACCENT
        )

    def start(self):
        if self.busy:
            return
        if self.gallery_window and self.gallery_window.winfo_exists():
            self.gallery_window.gallery.close()
        win = getattr(self, "review_window", None)
        if win and win.winfo_exists():
            win.review.stop()
        opts = self.scene.options(self.mode.get(), self.video.get())
        self.busy = True
        self.history = []
        self.folder = self.movie = None
        self.status.config(text="Проверяю свободную память и загружаю симулятор…", fg=TEXT)
        for w in self.edit + [self.open, self.logs, self.combo, self.review]:
            w.config(state="disabled")
        self.go.config(text="Идёт расчёт…")
        threading.Thread(target=launch, args=(opts, self.q), daemon=True).start()
        self.w.after(150, self.poll)

    def line(self, t):
        self.history.append(t)
        if t.startswith("Журнал "):
            path = resolved(t[len("Журнал ") :], OUT)
            if path and path.name == "episodes.jsonl":
                self.folder = path.parent
        if t.startswith("Два ракурса ") or t.startswith("Видеозапись "):
            file = t.split(" ", 2)[-1] if t.startswith("Два") else t.partition(" ")[2]
            path = resolved(file, OUT.parent / "rabbit-sim-v4-video")
            if path and path.name == "replay.mp4":
                self.movie = path
        for prefix, note in (
            ("CPU_READY", "Поиск и расчёт движения в PhysX…"),
            ("HORIZON ", "Движение рассчитано. Проверяю результат…"),
            ("SmolVLA ", "Загружаю SmolVLA и симулятор…"),
            ("RENDER ", "Собираю запись с двух камер…"),
            ("SLOTS_LIVE ", "Движение рассчитано. Проверяю запись…"),
            ("LATENT ", "Проверяю единый прогноз SmolVLA…"),
            ("VERIFIED", "Сверка команд завершена."),
            ("ADAPTIVE ", "Проверяю позы и снимки…"),
            ("ONLINE ", "Проверяю позы и снимки…"),
            ("VIDEO ", "Сохраняю видео…"),
        ):
            if t.startswith(prefix):
                self.status.config(text=note, fg=MUTED)

    def poll(self):
        try:
            while True:
                event, data = self.q.get_nowait()
                if event == "done":
                    self.finish(data)
                    return
                self.line(data)
        except Empty:
            self.w.after(150, self.poll)

    def finish(self, code):
        self.busy = False
        for widget in self.edit:
            widget.config(state="normal")
        self.combo.config(state="readonly")
        self.go.config(text="Запустить перенос")
        if self.folder and self.folder.exists():
            self.logs.config(state="normal")
        if self.movie and self.movie.exists():
            self.open.config(state="normal")
        if code == 0 and self.folder and (self.folder / "result.json").is_file():
            info = json.loads((self.folder / "result.json").read_bytes())
            with (self.folder / "episodes.jsonl").open(encoding="utf8") as f:
                row = json.loads(next(f))
            from simv4_review import OUTCOME

            if row.get("events"):
                self.review.config(state="normal")
            title = OUTCOME.get(row.get("outcome"), "Перенос не удался")
            home = (
                "возврат выполнен"
                if row.get("returned", info.get("returned"))
                else "возврат не подтверждён"
            )
            success = bool(row.get("success") and row.get("returned", info.get("returned")))
            mm = row.get("distance_mm")
            detail = f" До центра {mm:.1f} мм.".replace(".", ",", 1) if mm is not None else ""
            self.status.config(text=f"{title}, {home}." + detail, fg=ACCENT if success else ORANGE)
        else:
            msg = self.history[-1] if self.history else "Процесс завершился с ошибкой."
            if self.folder and self.folder.is_dir():
                with (self.folder / "panel.log").open("a", encoding="utf8") as f:
                    f.write("\n".join(self.history) + "\n")
            self.status.config(text=msg[-130:], fg=ORANGE)

    def browse(self):
        if self.busy:
            return
        if self.gallery_window and self.gallery_window.winfo_exists():
            self.gallery_window.deiconify()
            self.gallery_window.lift()
            return
        import tkinter as tk
        from simv4_gallery import Gallery

        panel = tk.Toplevel(self.w)
        try:
            panel.gallery = Gallery(panel)
            self.gallery_window = panel
        except Exception as exc:
            panel.destroy()
            self.status.config(text="Не удалось открыть галерею. " + str(exc)[-106:], fg=ORANGE)

    def watch(self):
        if self.busy or not self.folder:
            return
        if self.folder.name.startswith("tempo-clearance-"):
            from simv4_clearance_video import open_review
        else:
            from simv4_review import open_review
        win = getattr(self, "review_window", None)
        if win and win.winfo_exists():
            win.review.stop()
        try:
            self.review_window = open_review(self.folder.name, parent=self.w).root
        except Exception as exc:
            self.status.config(text="Повтор не открыт. " + str(exc)[-125:], fg=ORANGE)

    def show(self, path):
        if path and path.exists():
            os.startfile(str(path))

    def close(self):
        if self.busy:
            self.status.config(text="Пока выполняется расчёт, окно можно свернуть.", fg=MUTED)
        else:
            self.w.destroy()


def main():
    import tkinter as tk

    root = tk.Tk()
    Panel(root)
    root.mainloop()


if __name__ == "__main__":
    main()
