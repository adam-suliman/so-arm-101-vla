"""Офлайн-галерея завершённых физических треков SO-101. Без Kit, GPU и подключения к руке."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
import os
import re
import sys
import time

from simv4_budget import OUT, ROOT

sys.path.insert(0, str(ROOT))
sys.path.append(str(ROOT / ".cache/simv4-extra"))

from src.simv4_cases import CELL, HZ, fingerprint, vertices
import numpy as np

# Только семейства, которые умеет воспроизводить simv4_review.
FAMILIES = {
    "SmolVLA · один прогноз": {
        "tempo-latent-test": "546 команд · контроль",
        "tempo-latent-dev-eye1": "546 команд · разработка 1",
        "tempo-latent-dev-eye2": "546 команд · разработка 2",
    },
    "YOLO + SmolVLA · 50 команд": {
        "tempo-slots-final-field": "Весь коврик",
        "tempo-slots-final-edge": "У кромки",
    },
    "Дообучение у кромки": {
        f"tempo-slots-{i}-extended-{key}": f"slots-{i} · {title}"
        for key, title in (("test", "Общий тест"), ("known", "Ранние промахи"))
        for i in (1, 2, 3, 4, 5, 6)
    },
    "Расстояние до плеча": {
        **{
            "tempo-clearance-wide-" + kind + "-" + profile: label + suffix
            for kind, suffix in (("test", ""), ("pilot", " · проба"))
            for profile, label in (
                ("original", "Исходное положение"),
                ("shifted", "Со сдвигом"),
                ("angles", "Сдвиг и новый обзор"),
            )
        },
        **{
            "tempo-clearance-" + kind + "-" + profile: label + suffix
            for kind, suffix in (("test", " · 128"), ("pilot", " · 8"))
            for profile, label in (("original", "Исходное положение"), ("shifted", "Со сдвигом"))
        },
    },
    "50 команд, ранний обзор": {
        "tempo-slots-live-field": "Весь коврик",
        "tempo-slots-live-drop": "Свободное падение",
        "tempo-slots-live-shifted": "Изменённая камера",
    },
    "Ранний обзор": {
        "live-final-regular": "Весь коврик",
        "live-final-edge": "У кромки",
        "live-final-transfer": "Потеря при переносе",
        "live-final-lift": "Потеря при подъёме",
        "live-final-late": "Поздняя потеря",
        "live-final-lower": "Потеря при опускании",
        "live-final-release": "Перед раскрытием",
    },
    "Самокалибровка": {
        "ad-final-field": "Весь коврик",
        "ad-final-flush": "У кромки",
        "ad-final-drop": "Свободное падение",
        "ad-final-shifted": "Изменённая камера",
        "ad-final-loss": "Изменённая камера и потеря",
    },
    "Положение цели": {"square-edge": "Квадрат у границ", "square-near": "Рядом с квадратом"},
    "Девять ракурсов": {
        "final-loop": "Полный цикл",
        "final-slip": "Потеря и перезахват",
        "final-sides": "Разные стороны опоры",
        "tumble4control": "Свободное падение",
    },
    "Без возврата": {
        "final-anywhere": "Весь коврик",
        "final-random": "Случайная цель",
        "final-fixed": "Фиксированная цель",
        "final-near": "Близкий старт",
        "final-edge": "На границах",
        "final-flush": "У кромки",
    },
    **{
        family: {prefix + "-field": "Весь коврик", prefix + "-edge": "У кромки"}
        for family, prefix in (
            ("Каждые 10 тактов", "horizon-final"),
            ("Усреднение прогнозов", "tempo-final"),
            ("Время и ориентиры", "tempo-slots-points"),
            ("Обучаемое зрение", "eye-final"),
        )
    },
    "50 команд, границы и падения": {
        "tempo-slots-space-field": "Весь коврик",
        "tempo-slots-space-flush": "Вплотную к кромке",
        "tempo-slots-space-sides": "Четыре разные опоры",
        "tempo-slots-space-drop": "Сброс перед обзором",
        "tempo-slots-space-edge": "Цель на границе",
        "tempo-slots-space-near": "Заяц около цели",
        "tempo-slots-slip-test": "Принудительный срыв при переносе",
        "tempo-slots-slip-test-six": "Принудительный срыв с YOLO",
    },
    "Пилотные серии": {
        "square-pilot": "Положение цели",
        "adpilot": "Самокалибровка",
        "tempo-pilot": "Усреднение",
        "tempo-slots-1-extended-pilot": "Крайние положения",
        "tempo-slots-pilot": "Код времени",
        "tempo-slots-points-pilot": "Время и ориентиры",
    },
}
DEMOS = re.compile(
    r"(?:demo-(?:eye-|horizon-)?|tempo-(?:latent-|clearance-|slots-(?:(?:space|live)-)?)?demo-)\d{8}-\d{6}-[a-f0-9]{4,8}"
)
IDENT = re.compile(r"[a-zA-Z0-9_-]{1,140}")
MAX_RECORD = 3 * 2**20
MAX_CASES = 10_000
BG, CARD, MAT = "#0d1823", "#172936", "#0b1720"
LIGHT, MUTED, LINE = "#f1f6fb", "#aec4d1", "#35505d"
TEAL, GOLD, RED = "#56e3c5", "#ffbf70", "#ff9088"
ACTIVE, FAINT = "#29485b", "#54717e"
FONT = "Segoe UI"
FILTERS = {"all": "Все", "full": "Целиком", "partial": "Частично", "miss": "Неудачи"}
COLORS = {"full": TEAL, "partial": GOLD, "miss": RED}
REASONS = {
    "full": "Целиком",
    "partial": "Частично",
    "no_contact": "Нет захвата",
    "no_lift": "Нет подъёма",
    "no_search": "Не найдено",
    "miss": "Мимо цели",
    "unstable": "Неустойчиво",
    "not_released": "Не отпущен",
    "unreachable": "Недосягаемо",
    "reset_unstable": "Сбой старта",
    "reset_outside": "Вне коврика",
}
MID = np.array(CELL["mat_center_xy_m"]) * 1000
HALF = np.array(CELL["mat_size_xy_m"]) * 500
MARK = np.array(CELL["goal_size_xy_m"]) * 500


@dataclass(frozen=True)
class Series:
    name: str
    family: str
    title: str
    size: int

    @property
    def label(self):
        return f"{self.name}   ·   {self.title}"


@dataclass
class Entry:
    index: int
    uid: str
    pose: tuple
    goal: tuple
    final: tuple | None
    outcome: str
    status: str
    home: bool | None
    scans: int
    seconds: float | None
    availability: str
    start: tuple = ()
    mid: tuple = tuple(MID)

    @property
    def ready(self):
        return self.availability == "ok"

    @property
    def reason(self):
        if self.home is False and self.outcome in ("partial", "full"):
            return "Без возврата"
        return REASONS.get(self.outcome, "Сбой" if self.status == "miss" else FILTERS[self.status])


def small(path, limit):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > limit:
        raise ValueError(f"Недоступен {path.name}")
    return path.read_bytes()


def discover(root=OUT):
    """Только краткие итоги и наличие журналов, без открытия архивов и чтения треков."""
    if not root.is_dir():
        return []
    demos = sorted((p.name for p in root.iterdir() if DEMOS.fullmatch(p.name)), reverse=True)
    catalog = [*FAMILIES.items(), ("Свои запуски", {k: "Демонстрация" for k in demos})]
    result = []
    base = root.resolve()
    for family, names in catalog:
        for name, title in names.items():
            d = root / name
            try:
                if not d.is_dir() or d.resolve() != base / name:
                    continue
                report = json.loads(small(d / "result.json", 512 * 1024))
                n = report.get("n")
                if type(n) is not int or not 1 <= n <= MAX_CASES:
                    continue
                if all(
                    (d / k).is_file() and not (d / k).is_symlink() and (d / k).stat().st_size
                    for k in ("run.json", "episodes.jsonl")
                ):
                    result.append(Series(name, family, title, n))
            except (OSError, ValueError, AttributeError):
                continue
    return result


def xy(value, scale=1.0):
    a = np.asarray(value, dtype=float)
    if a.shape != (2,) or not np.isfinite(a).all() or np.abs(a * scale).max() > 5000:
        raise ValueError("Некорректные координаты в журнале")
    return tuple((a * scale).tolist())


def make_entry(i, case, row, tracks):
    uid = case["id"]
    if not IDENT.fullmatch(uid) or row["id"] != uid:
        raise ValueError(f"Неверный идентификатор на позиции {i}")
    initial = np.asarray(row["initial"], dtype=float)
    if (
        initial.shape != (21,)
        or not np.isfinite(initial).all()
        or not 0.98 < np.linalg.norm(initial[9:13]) < 1.02
    ):
        raise ValueError(f"Неизвестная начальная поза № {i}")
    goal = xy(case["goal"], 1000)
    final = xy(np.add(goal, xy(row["offset_mm"]))) if "offset_mm" in row else None
    success, full, home = row["success"], row["full"], row.get("returned")
    if (
        type(success) is not bool
        or type(full) is not bool
        or (home is not None and type(home) is not bool)
    ):
        raise ValueError(f"Неизвестный результат № {i}")
    done = success and home is not False
    if (
        full
        and not success
        or row.get("completed", done) != done
        or row.get("completed_full", row.get("strict", full and done)) != (full and done)
    ):
        raise ValueError(f"Несогласованные исходы № {i}")
    status = "miss" if not done else "full" if full else "partial"
    events = row.get("events", ())
    ends = row.get("ends", ())
    if events:
        dense = (
            isinstance(events, list)
            and row.get("prediction")
            and [v.get("name") for v in events] == ["scan", "trajectory"]
            and events[0]["end"] == 201
            and events[1]["end"] == 747
            and row.get("scans") == 1
        )
        if not isinstance(events, list) or not (row.get("decisions") or dense):
            raise ValueError(f"Неизвестный формат фаз № {i}")
        last = 0
        for ev in events:
            if ev["begin"] != last or not ev["end"] > last or not ("phase" in ev or "name" in ev):
                raise ValueError(f"Непоследовательные фазы № {i}")
            last = ev["end"]
        if row.get("total_steps", last) != last:
            raise ValueError(f"Неверная длина № {i}")
        ticks = last
    elif ends:
        if (
            len(ends) != 8
            or not row.get("prediction")
            or not all(b > a for a, b in zip([0, *ends], ends))
        ):
            raise ValueError(f"Неизвестный формат движения № {i}")
        ticks = ends[-1] + row.get("search_steps", 0)
    else:
        ticks = 0
    if type(ticks) is not int or not 0 <= ticks <= 25000:
        raise ValueError(f"Неверное число тактов № {i}")
    scans = row.get("scans", len(row.get("decisions", ())) or int("prediction" in row))
    if type(scans) is not int or scans < 0:
        raise ValueError(f"Неверное число обзоров № {i}")
    availability = "empty" if not ticks else "ok" if uid + ".npz" in tracks else "missing"
    return Entry(
        i,
        uid,
        tuple(initial[6:13]),
        goal,
        final,
        row["outcome"],
        status,
        home,
        scans,
        ticks / HZ if ticks else None,
        availability,
    )


def load_steps(info, root=OUT):
    """Чтение построчно. После каждого блока отдаём управление Tk для обработки событий."""
    d = root / info.name
    if not IDENT.fullmatch(info.name) or d.resolve() != root.resolve() / info.name:
        raise ValueError("Неизвестное имя серии")
    result = json.loads(small(d / "result.json", 512 * 1024))
    spec_bytes = small(d / "run.json", 10 * 2**20)
    spec = json.loads(spec_bytes)
    cases = spec["cases"]
    expected_cell = CELL
    if info.name.startswith("tempo-clearance-"):
        from simv4_clearance_physics import cell_for

        expected_cell = cell_for(spec["args"]["layout"])
    if (
        spec["args"]["run"] != info.name
        or not 1 <= len(cases) == result["n"] == info.size <= MAX_CASES
        or spec.get("hz") != HZ
        or spec["hash"] != fingerprint(cases)
        or any(
            spec["cell"].get(k) != expected_cell[k]
            for k in ("mat_center_xy_m", "mat_size_xy_m", "goal_size_xy_m")
        )
    ):
        raise ValueError("Не совпадают число сцен, геометрия или контрольная сумма")
    if "spec" in result and result["spec"] != hashlib.sha256(spec_bytes).hexdigest():
        raise ValueError("Изменён run.json")
    if len({case["id"] for case in cases}) != info.size:
        raise ValueError("Есть повторяющиеся идентификаторы")
    if (d / "episodes.jsonl").is_symlink():
        raise ValueError("Ссылка вместо журнала")
    with os.scandir(d) as files:
        tracks = {
            f.name
            for f in files
            if f.name.endswith(".npz")
            and f.is_file(follow_symlinks=False)
            and f.stat(follow_symlinks=False).st_size > 0
        }
    expected = result.get("rows_sha256", result.get("logs_sha256", result.get("rows")))
    sha, rows, counts = hashlib.sha256(), [], Counter()
    with (d / "episodes.jsonl").open("rb") as stream:
        for i, case in enumerate(cases):
            line = stream.readline(MAX_RECORD + 1)
            if not line or len(line) > MAX_RECORD:
                raise ValueError(f"Оборван или слишком велик журнал № {i}")
            sha.update(line)
            record = json.loads(line)
            item = make_entry(i, case, record, tracks)
            item.mid = xy(expected_cell["mat_center_xy_m"], 1000)
            rows.append(item)
            counts.update(
                success=int(record["success"]),
                full=int(record["full"]),
                returned=int(item.home is True),
                completed=int(item.status != "miss"),
                completed_full=int(item.status == "full"),
                full_cycle=int(item.status == "full"),
                retry=int(item.scans > 1),
                retried=int(item.scans > 1),
                reobserved=int(item.scans > 1),
            )
            del record
            if i % 8 == 7 or len(line) > 160 * 1024:
                yield i + 1
        if stream.read(1):
            raise ValueError("В журнале есть лишние записи")
    if expected and sha.hexdigest() != expected:
        raise ValueError("Не совпадает контрольная сумма журнала")
    if not any(r.seconds is not None for r in rows) and all(
        r.outcome not in ("reset_unstable", "reset_outside", "no_search") for r in rows
    ):
        raise ValueError("Нет совместимых фаз движения")
    if any(k in result and counts[k] != result[k] for k in counts) or result.get(
        "outcomes"
    ) != dict(Counter(r.outcome for r in rows)):
        raise ValueError("Итоги расходятся с отдельными эпизодами")
    # Центр измеренной проекции после стабилизации, включая падение и вращение.
    for lo in range(0, len(rows), 256):
        block = rows[lo : lo + 256]
        points = vertices([r.pose for r in block])[:, :, :2]
        centers = (points.min(1) + points.max(1)) * 500
        for item, point in zip(block, centers, strict=True):
            item.start = xy(point)
    return rows


def load(info, root=OUT):
    it = load_steps(info, root)
    while True:
        try:
            next(it)
        except StopIteration as end:
            return end.value


def summary(rows):
    c = Counter(r.status for r in rows)
    c.update(
        all=len(rows),
        retry=sum(r.scans > 1 for r in rows),
        ready=sum(r.ready for r in rows),
        missing=sum(r.availability == "missing" for r in rows),
        empty=sum(r.availability == "empty" for r in rows),
    )
    return c


def select(rows, status="all", retry=False, ready=False):
    return [
        r
        for r in rows
        if (status == "all" or r.status == status)
        and (not retry or r.scans > 1)
        and (not ready or r.ready)
    ]


@dataclass(frozen=True)
class Map:
    """Вид на коврик со стороны основания, как в редакторе расстановки."""

    width: float
    height: float
    mid: tuple = tuple(MID)

    @property
    def scale(self):
        return max(0.01, min((self.width - 78) / (2 * HALF[1]), (self.height - 62) / (2 * HALF[0])))

    def at(self, world_mm):
        x, y = world_mm
        return (
            self.width / 2 + 8 - (y - self.mid[1]) * self.scale,
            self.height / 2 - 10 - (x - self.mid[0]) * self.scale,
        )

    def hit(self, entries, point, key="start", offset=0):
        x, y = point
        close = sorted((math.dist(self.at(getattr(r, key)), (x, y)), r.index) for r in entries)
        if not close or close[0][0] > 14:
            return None
        cluster = [i for s, i in close if s <= close[0][0] + 3]
        return cluster[offset % len(cluster)]


def mm(point):
    return " / ".join(f"{v:.1f}".replace(".", ",") for v in point)


def open_player(name, index, parent):
    if name.startswith("tempo-clearance-"):
        from simv4_clearance_video import open_review
    else:
        from simv4_review import open_review
    return open_review(name, str(index), parent=parent)


class Gallery:
    def __init__(self, root, *, folder=OUT, opener=open_player):
        import tkinter as tk
        from tkinter import ttk

        self.root, self.folder, self.opener = root, folder, opener
        self.player = self.work = self.after = None
        self.rows, self.shown, self.current = [], [], None
        self.series = None
        self.filter = "all"
        self.map_key = "start"
        self.tap = None
        self.preferred = None
        self.busy = False
        self.retry = tk.BooleanVar(master=root)
        self.local = tk.BooleanVar(master=root)
        self.number = tk.StringVar(master=root)
        root.title("SO-101   /   Галерея движения")
        root.configure(bg=BG)
        root.minsize(810, 560)
        w = max(810, min(root.winfo_screenwidth() - 60, 1150))
        h = max(560, min(root.winfo_screenheight() - 90, 810))
        root.geometry(f"{w}x{h}")
        root.protocol("WM_DELETE_WINDOW", self.close)

        style = ttk.Style(root)
        if "clam" in style.theme_names():
            style.theme_use("clam")
        style.configure(
            "G.TCombobox",
            padding=5,
            foreground=LIGHT,
            arrowcolor=TEAL,
            background=CARD,
            bordercolor=LINE,
            darkcolor=LINE,
            lightcolor=LINE,
            fieldbackground=CARD,
        )
        style.map(
            "G.TCombobox",
            fieldbackground=[("readonly", CARD)],
            foreground=[("readonly", LIGHT)],
            selectforeground=[("readonly", LIGHT)],
            selectbackground=[("readonly", CARD)],
        )
        root.option_add("*TCombobox*Listbox.font", (FONT, -15))
        root.option_add("*TCombobox*Listbox.background", CARD)
        root.option_add("*TCombobox*Listbox.foreground", LIGHT)
        root.option_add("*TCombobox*Listbox.selectBackground", ACTIVE)
        style.configure(
            "G.Treeview",
            rowheight=26,
            background=MAT,
            fieldbackground=MAT,
            foreground=LIGHT,
            font=(FONT, -14),
            borderwidth=0,
            bordercolor=MAT,
            lightcolor=MAT,
            darkcolor=MAT,
        )
        style.map("G.Treeview", background=[("selected", ACTIVE)], foreground=[("selected", LIGHT)])
        style.configure(
            "G.Treeview.Heading",
            background=CARD,
            foreground=MUTED,
            relief="flat",
            font=(FONT, -12, "bold"),
            padding=(0, 4),
        )
        style.map("G.Treeview.Heading", background=[("active", CARD)])
        style.configure(
            "G.Vertical.TScrollbar",
            background=LINE,
            troughcolor=MAT,
            arrowcolor=MUTED,
            bordercolor=MAT,
            darkcolor=MAT,
            lightcolor=MAT,
        )

        def box(where, bg=BG):
            return tk.Frame(where, bg=bg, bd=0, highlightthickness=0)

        def label(where, text="", size=14, fg=MUTED, bold=False, **kw):
            return tk.Label(
                where,
                text=text,
                font=(FONT, -size, "bold" if bold else "normal"),
                fg=fg,
                bg=where.cget("bg"),
                anchor="w",
                bd=0,
                padx=0,
                pady=0,
                **kw,
            )

        def button(where, title, cmd, size=14, pad=8, **kw):
            return tk.Button(
                where,
                text=title,
                font=(FONT, -size, "bold"),
                command=cmd,
                fg=LIGHT,
                disabledforeground=FAINT,
                bg=LINE,
                relief="flat",
                activeforeground=BG,
                activebackground=TEAL,
                cursor="hand2",
                highlightthickness=0,
                bd=0,
                padx=pad,
                pady=5,
                **kw,
            )

        body = self.body = box(root)
        body.pack(fill="both", expand=True, padx=15, pady=10)
        body.columnconfigure(0, weight=1)
        body.rowconfigure(3, weight=1)

        header = box(body)
        header.grid(row=0, column=0, sticky="ew", pady=(0, 9))
        label(header, "SO-101    /    Галерея движения", 23, LIGHT, True).pack(side="left")
        button(header, "Обновить", self.refresh, 13, 12).pack(side="right")
        label(header, "PHYSX    •    ЗАПИСИ    /    30 Гц", 12, TEAL, True).pack(
            side="right", padx=18
        )

        controls = box(body)
        controls.grid(row=1, column=0, sticky="ew")
        controls.columnconfigure(1, weight=2)
        controls.columnconfigure(3, weight=4)
        label(controls, "Режим", 14, MUTED, True).grid(row=0, column=0, padx=(0, 8))
        label(controls, "Серия", 14, MUTED, True).grid(row=0, column=2, padx=(18, 8))
        self.mode = ttk.Combobox(
            controls, style="G.TCombobox", state="readonly", font=(FONT, -15), width=14
        )
        self.run = ttk.Combobox(
            controls, style="G.TCombobox", state="readonly", font=(FONT, -15), width=30
        )
        self.mode.grid(row=0, column=1, sticky="ew")
        self.run.grid(row=0, column=3, sticky="ew")
        self.mode.bind("<<ComboboxSelected>>", lambda _: self.family())
        self.run.bind("<<ComboboxSelected>>", lambda _: self.choose())

        totals = box(body)
        totals.grid(row=2, column=0, sticky="ew", pady=(8, 9))
        self.score = label(totals, "", 16, LIGHT, True)
        self.score.pack(side="left")
        self.tracks = label(totals, "", 14)
        self.tracks.pack(side="right")

        content = box(body)
        content.grid(row=3, column=0, sticky="nsew")
        content.rowconfigure(0, weight=1)
        content.columnconfigure(0, weight=11, uniform="grid")
        content.columnconfigure(1, weight=10, uniform="grid")
        left = box(content, CARD)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 5))
        head = box(left, CARD)
        head.pack(fill="x", padx=11, pady=(10, 2))
        label(head, "Коврик   ·   X / Y, мм", 15, LIGHT, True).pack(side="left")
        self.switches = {}
        for k, title in (("goal", "Цели"), ("start", "Старты")):
            view = button(head, title, lambda key=k: self.switch(key), 13, 12)
            view.pack(side="right", padx=(3, 0))
            self.switches[k] = view
        self.canvas = tk.Canvas(
            left, bg=CARD, bd=0, width=1, height=1, highlightthickness=0, cursor="crosshair"
        )
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda _: self.draw())
        self.canvas.bind("<Button-1>", self.click)
        self.canvas.bind("<MouseWheel>", lambda e: self.move(1 if e.delta < 0 else -1))
        self.canvas.bind("<Motion>", self.hover)
        self.canvas.bind("<Leave>", lambda _: self.legend.configure(text=self.legend_text))
        self.legend_text = "Контур зайца     □  Цель     +  Итоговый центр"
        self.legend = label(left, self.legend_text, 13, MUTED)
        self.legend.pack(pady=(0, 10))
        self.switch("start")

        right = box(content, CARD)
        right.grid(row=0, column=1, sticky="nsew", padx=(5, 0))
        strip = box(right, CARD)
        strip.pack(fill="x", padx=9, pady=(10, 1))
        self.buttons = {}
        for i, (k, title) in enumerate(FILTERS.items()):
            strip.columnconfigure(i, weight=8 if i == 0 else 11, uniform="filters")
            b = button(strip, title, lambda key=k: self.apply(key), 13, 1, width=1)
            b.grid(row=0, column=i, padx=(0, 3 if i < 3 else 0), sticky="ew")
            self.buttons[k] = b
        strip.bind("<Configure>", self.fit_buttons)

        checks = box(right, CARD)
        checks.pack(fill="x", padx=8, pady=3)

        def check(title, var):
            c = tk.Checkbutton(
                checks,
                text=title,
                variable=var,
                command=self.apply,
                bg=CARD,
                fg=LIGHT,
                activebackground=CARD,
                activeforeground=TEAL,
                selectcolor=MAT,
                font=(FONT, -13),
                highlightthickness=0,
                borderwidth=0,
                cursor="hand2",
            )
            c.pack(side="left", padx=(0, 8))
            return c

        self.retry_check = check("Был повтор", self.retry)
        self.local_check = check("Есть трек", self.local)
        self.visible = label(checks, "", 13)
        self.visible.pack(side="right")

        grid = box(right, MAT)
        grid.pack(fill="both", expand=True, padx=9)
        cols = ("pos", "outcome", "scans", "time", "track")
        self.tree = ttk.Treeview(
            grid, columns=cols, show="headings", selectmode="browse", height=3, style="G.Treeview"
        )
        for k, title, width in zip(
            cols, ("№", "Результат", "Обзор", "Сек.", "Трек"), (36, 104, 45, 46, 42), strict=True
        ):
            align = "w" if k == "outcome" else "center"
            self.tree.heading(k, text=title, anchor=align)
            self.tree.column(k, minwidth=width, width=width, stretch=True, anchor=align)
        for key, color in COLORS.items():
            self.tree.tag_configure(key, foreground=color)
        self.tree.tag_configure("absent", foreground=MUTED)
        bar = ttk.Scrollbar(
            grid, orient="vertical", command=self.tree.yview, style="G.Vertical.TScrollbar"
        )
        self.tree.configure(yscrollcommand=bar.set)
        bar.pack(side="right", fill="y")
        self.tree.pack(fill="both", expand=True)
        self.tree.bind("<<TreeviewSelect>>", self.tree_pick)
        self.tree.bind("<Double-1>", self.double)
        self.tree.bind("<Return>", lambda _: self.watch())
        self.tree.bind("<Left>", lambda _: self.move(-1))
        self.tree.bind("<Right>", lambda _: self.move(1))

        nav = box(right, CARD)
        nav.pack(fill="x", padx=9, pady=8)
        self.range_label = label(nav, "№ с нуля", 13)
        self.range_label.pack(side="left", padx=(0, 6))
        self.input = tk.Entry(
            nav,
            textvariable=self.number,
            width=6,
            justify="center",
            font=(FONT, -15),
            bg=MAT,
            fg=LIGHT,
            insertbackground=LIGHT,
            relief="flat",
            bd=5,
        )
        self.input.pack(side="left")
        self.input.bind("<Return>", lambda _: self.jump())
        self.input.bind("<FocusIn>", lambda _: self.input.select_range(0, "end"))
        button(nav, "Найти", self.jump, 13).pack(side="left", padx=5)
        button(nav, "›", lambda: self.move(1), 16, 12).pack(side="right")
        button(nav, "‹", lambda: self.move(-1), 16, 12).pack(side="right", padx=3)

        bottom = box(body, CARD)
        bottom.grid(row=4, column=0, sticky="ew", pady=(10, 6))
        self.watch_button = button(bottom, "Смотреть повтор", self.watch, 15, 15)
        self.watch_button.configure(
            bg=TEAL, fg=BG, pady=11, state="disabled", disabledforeground=MUTED
        )
        self.watch_button.pack(side="right", padx=13)
        self.details = label(bottom, "", 16, LIGHT, True)
        self.details.pack(anchor="w", padx=13, pady=(9, 3))
        self.coords = label(bottom, "", 14)
        self.coords.pack(anchor="w", padx=13, pady=(0, 9))
        self.hint = label(body, "", 13)
        self.hint.grid(row=5, column=0, sticky="ew")
        self.refresh()

    def fit_buttons(self, event):
        for b in self.buttons.values():
            b.configure(font=(FONT, -12 if event.width < 398 else -13, "bold"))

    def message(self, text, color=MUTED):
        self.hint.configure(text=text[:105], fg=color)

    def cancel(self):
        if self.after is not None:
            self.root.after_cancel(self.after)
            self.after = None
        if self.work is not None:
            self.work.close()
            self.work = None

    def refresh(self):
        if self.busy:
            return
        previous = self.series.name if self.series else ""
        self.cancel()
        self.catalog = discover(self.folder)
        families = list(dict.fromkeys(g.family for g in self.catalog))
        self.mode.configure(values=families)
        if not self.catalog:
            self.series = None
            self.mode.set("")
            self.run.configure(values=())
            self.run.set("")
            self.reset()
            self.score.configure(text="Нет завершённых серий", fg=GOLD)
            self.message("Проверьте папку outputs/rabbit-sim-v4 и нажмите «Обновить».")
            return
        first = next((s for s in self.catalog if s.name == previous), self.catalog[0])
        self.mode.current(families.index(first.family))
        self.family(first.name)

    def family(self, name=None):
        self.options = [g for g in self.catalog if g.family == self.mode.get()]
        if not self.options:
            return
        if not name and self.series:
            name = next((s.name for s in self.options if s.title == self.series.title), None)
        self.run.configure(values=[g.label for g in self.options])
        self.run.current(next((i for i, g in enumerate(self.options) if g.name == name), 0))
        self.choose()

    def reset(self):
        self.rows = []
        self.filter = "all"
        self.retry.set(False)
        self.local.set(False)
        self.tracks.configure(text="")
        self.range_label.configure(text="№ с нуля")
        self.retry_check.configure(text="Был повтор")
        for k, b in self.buttons.items():
            b.configure(text=FILTERS[k], state="disabled")
        self.apply()

    def choose(self):
        index = self.run.current()
        if index < 0:
            return
        self.cancel()
        self.series = self.options[index]
        if self.current:
            self.preferred = self.current.uid
        self.reset()
        self.work = load_steps(self.series, self.folder)
        self.score.configure(text="Проверяю журнал…", fg=LIGHT)
        self.message("Читаю координаты и итоги. Файлы движения пока не открываются.")
        self.after = self.root.after(1, self.read_chunk)

    def read_chunk(self):
        self.after = None
        deadline = time.perf_counter() + 0.018
        try:
            while True:
                current = next(self.work)
                if time.perf_counter() >= deadline:
                    self.score.configure(text=f"Проверено {current} из {self.series.size}")
                    self.after = self.root.after(1, self.read_chunk)
                    return
        except StopIteration as end:
            self.work = None
            self.rows = end.value
        except (
            OSError,
            KeyError,
            TypeError,
            IndexError,
            AttributeError,
            ValueError,
            OverflowError,
            RuntimeError,
        ) as exc:
            self.work = None
            self.score.configure(text="Серия недоступна", fg=RED)
            self.message(f"Журнал не прошёл проверку. {exc}", RED)
            return
        c = summary(self.rows)
        n = c["all"]
        done = c["full"] + c["partial"]
        pct = f"{100 * done / n:.1f}".replace(".", ",")
        home = any(r.home is not None for r in self.rows)
        title = "Укладка с возвратом" if home else "Укладка без оценки возврата"
        self.score.configure(text=f"{title}     {done} / {n}     ·     {pct} %", fg=LIGHT)
        coverage = f"Треки   {c['ready']} / {n}"
        if c["missing"]:
            coverage += f"   ·   нет в архиве {c['missing']}"
        if c["empty"]:
            coverage += f"   ·   без движения {c['empty']}"
        self.tracks.configure(text=coverage, fg=TEAL if n == c["ready"] else GOLD)
        for k, b in self.buttons.items():
            b.configure(text=f"{FILTERS[k]} {c[k]}", state="normal")
        self.retry_check.configure(text=f"Был повтор ({c['retry']})")
        self.range_label.configure(text=f"№ 0–{n - 1}")
        # Парные серии с одинаковыми сценами открываем на том же идентификаторе.
        match = next((row.index for row in self.rows if row.uid == self.preferred), None)
        self.preferred = None
        self.apply(focus=match)

    def apply(self, status=None, focus=None):
        if status is not None:
            self.filter = status
        for key, b in self.buttons.items():
            color = COLORS.get(key, LIGHT)
            on = self.filter == key
            b.configure(bg=color if on else MAT, fg=BG if on else color)
        if focus is None and self.current is not None:
            focus = self.current.index
        self.tap = None
        self.shown = select(self.rows, self.filter, self.retry.get(), self.local.get())
        self.visible.configure(text=f"Видно {len(self.shown)}")
        self.current = None
        self.tree.delete(*self.tree.get_children())
        self.lookup = {}
        for j, r in enumerate(self.shown):
            self.lookup[r.index] = j
            sec = f"{r.seconds:.1f}".replace(".", ",") if r.seconds is not None else "—"
            track = {"ok": "Есть", "missing": "Нет", "empty": "—"}[r.availability]
            self.tree.insert(
                "",
                "end",
                iid=str(r.index),
                values=(r.index, r.reason, f"{r.scans}×", sec, track),
                tags=(r.status if r.ready else "absent",),
            )
        self.draw()
        if self.shown:
            if focus not in self.lookup:
                focus = next((r.index for r in self.shown if r.ready), self.shown[0].index)
            self.pick(focus)
        else:
            self.details.configure(
                text="Нет записей с такими фильтрами" if self.rows else "", fg=MUTED
            )
            self.coords.configure(text="")
            self.number.set("")
            self.watch_button.configure(state="disabled", bg=LINE)
            if self.rows:
                self.message("Выберите «Все» или снимите отметки «Был повтор» и «Есть трек».")

    def tree_pick(self, _):
        sel = self.tree.selection()
        if sel and int(sel[0]) in self.lookup:
            self.pick(int(sel[0]))

    def double(self, event):
        item = self.tree.identify_row(event.y)
        if item:
            self.pick(int(item))
            self.watch()

    def pick(self, index):
        if index not in self.lookup:
            return
        r = self.rows[index]
        self.current = r
        if self.tree.selection() != (str(index),):
            self.tree.selection_set(str(index))
        self.tree.focus(str(index))
        self.tree.see(str(index))
        self.number.set(str(index))
        home = "возврат не оценён" if r.home is None else "вернулся" if r.home else "нет возврата"
        tail = "" if r.reason == "Без возврата" else "   ·   " + home
        retry = "   ·   повтор" if r.scans > 1 else ""
        self.details.configure(
            text=f"№ {index}    {r.uid}   ·   {r.reason}{tail}{retry}", fg=COLORS[r.status]
        )
        error = (
            ""
            if r.final is None
            else f"     До центра  {math.dist(r.final, r.goal):.1f}".replace(".", ",")
        )
        self.coords.configure(text=f"Старт  {mm(r.start)}     Цель  {mm(r.goal)}{error}   мм")
        self.watch_button.configure(
            state="normal" if r.ready and not self.busy else "disabled",
            bg=TEAL if r.ready and not self.busy else LINE,
        )
        if r.ready:
            self.message(
                "Клик по карте или номер выбирает запись. Двойной щелчок по строке или Enter откроет повтор."
            )
        elif r.availability == "missing":
            self.message(
                "Трека нет в этой копии архива. Строка сохранена в статистике. Отметьте «Есть трек» для просмотра.",
                GOLD,
            )
        else:
            self.message(
                "Эпизод завершился без записанного движения. Итог учтён в статистике.", GOLD
            )
        self.highlight()

    def jump(self):
        raw = self.number.get().strip()
        if not re.fullmatch("[0-9]{1,6}", raw) or not 0 <= int(raw) < len(self.rows):
            self.message(
                f"Введите номер от 0 до {len(self.rows) - 1}."
                if self.rows
                else "Сначала выберите серию.",
                GOLD,
            )
            return
        index = int(raw)
        if index not in self.lookup:
            self.retry.set(False)
            self.local.set(False)
            self.apply("all", index)
        else:
            self.pick(index)
        self.tree.focus_set()

    def move(self, delta):
        if self.current:
            pos = max(0, min(len(self.shown) - 1, self.lookup[self.current.index] + delta))
            self.pick(self.shown[pos].index)
        return "break"

    def switch(self, key):
        self.map_key = key
        self.tap = None
        for k, b in self.switches.items():
            b.configure(bg=TEAL if key == k else MAT, fg=BG if key == k else LIGHT)
        self.draw()

    def click(self, event):
        point = event.x, event.y
        prev = self.tap
        repeat = prev[1] + 1 if prev and math.dist(point, prev[0]) < 3 else 0
        self.tap = point, repeat
        index = self.projection.hit(self.shown, point, self.map_key, repeat)
        if index is not None:
            self.pick(index)
            self.tree.focus_set()
        elif self.shown:
            self.message(
                "Нажмите на ближайшую отметку. Повторный клик перебирает совпадающие точки."
            )

    def hover(self, event):
        index = self.projection.hit(self.shown, (event.x, event.y), self.map_key)
        if index is None:
            self.legend.configure(text=self.legend_text)
        else:
            r = self.rows[index]
            tail = "" if r.ready else "   ·   нет трека"
            self.legend.configure(
                text=f"№ {index}    {r.reason}   ·   {mm(getattr(r, self.map_key))} мм{tail}"
            )

    def draw(self):
        c = self.canvas
        c.delete("all")
        p = self.projection = Map(
            c.winfo_width(), c.winfo_height(), self.rows[0].mid if self.rows else tuple(MID)
        )
        if p.width < 100 or p.height < 100:
            return
        x0, y0 = p.at(np.asarray(p.mid) + HALF)
        x1, y1 = p.at(np.asarray(p.mid) - HALF)
        c.create_rectangle(x0, y0, x1, y1, fill=MAT, outline=FAINT)
        for y in (200, 150, 100, 50, 0, -50, -100, -150):
            if abs(y - p.mid[1]) > HALF[1] - 16:
                continue
            xwin = p.at((0, y))[0]
            c.create_line(xwin, y0 + 1, xwin, y1 - 1, fill=LINE if y == 0 else "#1c313d")
            if y % 100 == 0:
                c.create_text(xwin, y1 + 12, text=str(y), font=(FONT, -11), fill=MUTED)
        for x in (100, 150, 200, 250, 300, 350):
            ywin = p.at((x, 0))[1]
            c.create_line(x0 + 1, ywin, x1 - 1, ywin, fill="#1c313d")
            if x % 100 == 0:
                c.create_text(x0 - 6, ywin, text=str(x), font=(FONT, -11), fill=MUTED, anchor="e")
        c.create_text(x0 - 13, y0 + 5, text="X", font=(FONT, -12, "bold"), fill=MUTED)
        c.create_text(x1, y1 + 12, text="Y", font=(FONT, -12, "bold"), fill=MUTED)
        c.create_text(
            p.at((0, 20.7909))[0],
            y1 + 30,
            text="▲  Основание",
            font=(FONT, -12, "bold"),
            fill=MUTED,
        )
        for status in COLORS:
            for r in self.shown:
                if r.status != status:
                    continue
                x, y = p.at(getattr(r, self.map_key))
                color = COLORS[status]
                fill = color if r.ready else MAT
                if status == "miss":
                    c.create_line(x - 4, y - 4, x + 4, y + 4, fill=color, width=2)
                    c.create_line(x + 4, y - 4, x - 4, y + 4, fill=color, width=2)
                elif status == "partial":
                    c.create_polygon(
                        x, y - 4, x + 4, y, x, y + 4, x - 4, y, fill=fill, outline=color
                    )
                else:
                    c.create_oval(x - 2.5, y - 2.5, x + 2.5, y + 2.5, fill=fill, outline=color)
        self.highlight()

    def highlight(self):
        from scipy.spatial import ConvexHull

        c, p, r = self.canvas, self.projection, self.current
        c.delete("selected")
        if not r or p.width < 100 or p.height < 100:
            return
        tag = "selected"
        a, b = p.at(r.start), p.at(r.goal)
        goal = np.asarray(r.goal)
        c.create_rectangle(
            *p.at(goal + MARK),
            *p.at(goal - MARK),
            outline=LIGHT,
            width=2,
            fill=LIGHT,
            stipple="gray12",
            tags=tag,
        )
        if math.dist(a, b) > 8:
            c.create_line(*a, *b, dash=(4, 4), width=2, fill=LIGHT, arrow="last", tags=tag)
        shell = vertices(np.asarray(r.pose))[0, :, :2] * 1000
        polygon = [v for j in ConvexHull(shell).vertices for v in p.at(shell[j])]
        c.create_polygon(*polygon, fill=GOLD, stipple="gray25", outline=GOLD, width=2, tags=tag)
        for (x, y), clr in ((b, LIGHT), (a, GOLD)):
            c.create_oval(x - 4, y - 4, x + 4, y + 4, fill=clr, outline=MAT, width=2, tags=tag)
        x, y = p.at(getattr(r, self.map_key))
        c.create_oval(x - 8, y - 8, x + 8, y + 8, outline=LIGHT, width=2, tags=tag)
        if r.final is not None:
            x, y = p.at(r.final)
            for width, color in ((5, MAT), (2, COLORS[r.status])):
                c.create_line(x - 6, y, x + 6, y, width=width, fill=color, tags=tag)
                c.create_line(x, y - 6, x, y + 6, width=width, fill=color, tags=tag)

    def close_player(self):
        if self.player is not None and self.player.root.winfo_exists():
            self.player.stop()
        self.player = None

    def watch(self):
        if self.busy or not self.current or not self.current.ready:
            return
        self.busy = True
        self.watch_button.configure(text="Проверка…", state="disabled", bg=LINE)
        self.message("Проверяю трек и кадры запястной камеры…")
        self.root.update_idletasks()
        try:
            self.close_player()
            self.player = self.opener(self.series.name, self.current.index, self.root)
            self.message(
                "Повтор открыт в отдельном окне. Пробел запускает и останавливает движение."
            )
        except Exception as exc:
            self.message(f"Повтор не открыт. {exc}", RED)
        finally:
            self.busy = False
            self.watch_button.configure(text="Смотреть повтор", state="normal", bg=TEAL)

    def close(self):
        self.cancel()
        self.close_player()
        self.root.destroy()


def main():
    import tkinter as tk

    root = tk.Tk()
    root.gallery = Gallery(root)
    root.mainloop()


if __name__ == "__main__":
    main()
