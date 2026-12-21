"""Recompute the README figures from public observations. Only Python 3.12 is needed."""

from __future__ import annotations

import argparse
import csv
from decimal import Decimal, ROUND_HALF_UP
from hashlib import sha256
from html import escape
from itertools import groupby
import json
from math import isfinite
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "evidence"
MEDIA = ROOT / "media"
INK = "#122c40"
MUTED = "#415e73"
TEAL = "#087c74"
BLUE = "#305fad"
AMBER = "#b85c15"
PROFILES = (
    ("astra-max", "Astra · Max"),
    ("astra-light", "Astra · Low"),
    ("sol-light", "Sol · Low"),
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def table(name):
    with (DATA / (name + ".csv")).open("r", encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def sim_count(rows):
    require(
        rows and len({(r["tag"], r["mode"]) for r in rows}) == len(rows),
        "Duplicate or missing trial",
    )
    for r in rows:
        require(
            {r["first"], r["full"]} <= {"True", "False"}
            and int(r["attempts"]) >= 1
            and isfinite(float(r["margin_mm"])),
            "Invalid simulation result",
        )
    return dict(
        total=len(rows),
        first=sum(r["first"] == "True" for r in rows),
        full=sum(r["full"] == "True" for r in rows),
    )


def stats():
    main = table("isaac")
    stress = table("stress")
    real = table("real")
    demo = json.loads((DATA / "episode.json").read_bytes())
    require(
        len({r["layout"] for r in main}) == 4 and len({r["id"] for r in stress}) == 2,
        "Unexpected layout count",
    )
    by_profile = {}
    for key, _ in PROFILES:
        rows = [
            r for r in main if r["station"] == "nv" and r["arm"] == "lesson" and r["profile"] == key
        ]
        require(
            len({(r["layout"], r["mode"]) for r in rows}) == len(rows) == 8, "Unpaired comparison"
        )
        elapsed = [Decimal(r["latency_s"]) for r in rows]
        costs = [Decimal(r["usd"]) for r in rows]
        require(
            all(v.is_finite() and v > 0 for v in elapsed + costs), "Invalid time or API estimate"
        )
        by_profile[key] = dict(
            **sim_count(rows), median_wait=median(elapsed), mean_api=sum(costs) / len(costs)
        )
    states = ("released", "stopped", "operator_stop")
    counts = {kind: sum(r["status"] == kind for r in real) for kind in states}
    require(
        len({r["episode"] for r in real}) == len(real) == sum(counts.values()),
        "Unexpected real logs",
    )
    trial = next(r for r in real if r["episode"] == demo["episode"])
    outcome = demo["outcome"]
    require(
        trial["model"] == demo["model"]
        and trial["status"] == outcome["result"]
        and trial["center"] == outcome["placement"]["center"]
        and trial["overlap"] == outcome["placement"]["overlap"]
        and trial["view"] == str(outcome["view"]),
        "Video and outcome disagree",
    )
    clip = demo["video"]
    require(
        abs(sum(s["count"] for s in clip["segments"]) - 30 * clip["duration"]) < 0.01,
        "Video duration",
    )
    for n, row in enumerate(demo["steps"]):
        for k, expected in enumerate(row["frames"]):
            path = DATA / "frames" / f"{2 * n + 1:03}-{k}.jpg"
            require(sha256(path.read_bytes()).hexdigest() == expected, "Changed camera frame")
    return dict(
        isaac=sim_count(main),
        native=sim_count([r for r in main if r["station"] == "nv"]),
        stress=sim_count(stress),
        real=counts,
        profiles=by_profile,
        total_usd=sum(Decimal(r["usd"]) for r in main),
        demo_wait_s=sum(Decimal(str(s["wait_s"])) for s in demo["steps"]),
    )


def fmt(number, places=2):
    unit = Decimal(1).scaleb(-places)
    return str(Decimal(str(number)).quantize(unit, rounding=ROUND_HALF_UP)).replace(".", ",")


class Figure:
    """Static SVG, no scripts, network assets or web fonts."""

    def __init__(self, height, title, note):
        self.elements = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="{height}" viewBox="0 0 1200 {height}" role="img" aria-labelledby="title desc">',
            f'<title id="title">{escape(title)}</title><desc id="desc">{escape(note)}</desc>',
            '<style>text{font-family:Arial,"DejaVu Sans",sans-serif;font-variant-numeric:tabular-nums}</style>',
            f'<rect width="1200" height="{height}" rx="24" fill="#f2f6f9"/>',
        ]
        self.text(48, 57, title, 30, weight=700)
        self.text(48, 89, note, 19, MUTED)

    def text(self, x, y, label, size=19, color=INK, anchor="start", weight=400):
        self.elements.append(
            f'<text x="{x:g}" y="{y:g}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{color}">{escape(label)}</text>'
        )

    def bar(self, x, y, width, height, fill, r=0):
        self.elements.append(
            f'<rect x="{x:g}" y="{y:g}" width="{width:.2f}" height="{height:g}" rx="{r:g}" fill="{fill}"/>'
        )

    def path(self, d, stroke, w=1, dash=""):
        dotted = f' stroke-dasharray="{dash}"' if dash else ""
        self.elements.append(
            f'<path d="{d}" fill="none" stroke="{stroke}" stroke-width="{w}" stroke-linecap="round" stroke-linejoin="round"{dotted}/>'
        )

    def render(self):
        return "\n".join([*self.elements, "</svg>", ""])


def profiles_chart(rows):
    chart = Figure(
        402,
        "Время ожидания модели и стоимость эпизода",
        "Isaac Sim · NVlabs CAP со сводкой навыка · 4 раскладки × 2 режима обратной связи на профиль",
    )
    first = {v["first"] for v in rows.values()}
    full = {v["full"] for v in rows.values()}
    require(len(first) == len(full) == 1, "Update the conclusion about identical success counts")
    chart.text(48, 144, "Профиль", 20, weight=700)
    chart.text(310, 144, "Медиана ожидания, с", 20, TEAL, weight=700)
    chart.text(739, 144, "Средняя стоимость по API, $", 20, BLUE, weight=700)
    for i, (profile, label) in enumerate(PROFILES):
        row = rows[profile]
        y = 192 + 58 * i
        chart.text(48, y + 6, label, 22, weight=700)
        for x, key, cap, color, precision in [
            (310, "median_wait", 30, TEAL, 2),
            (739, "mean_api", 0.4, BLUE, 3),
        ]:
            value = row[key]
            require(0 < float(value) <= cap, "Outside chart bounds")
            chart.bar(x, y - 10, 276, 20, "#dbe5ed", 10)
            chart.bar(x, y - 10, 276 * float(value) / cap, 20, color, 10)
            chart.text(x + 294, y + 7, fmt(value, precision), 21, weight=700)
    chart.path("M48 345H1150", "#c9d8e2")
    chart.text(
        48,
        378,
        f"У всех трёх профилей {first.pop()} из 8 полных попаданий с первой попытки и {full.pop()} из 8 к концу эпизода.",
        20,
        MUTED,
    )
    return chart.render()


def jaw_data():
    rows = table("gripper")
    require([int(r["index"]) for r in rows] == list(range(1960)), "Missing command")
    for r in rows:
        for key in ("t_measured_s", "t_command_s", "opening_pct", "command_pct"):
            r[key] = float(r[key])
            require(isfinite(r[key]), "Nonfinite observation")
        require(
            0 <= r["opening_pct"] <= 50 and 0 <= r["command_pct"] <= 50, "Unexpected jaw opening"
        )
    for key in ("t_measured_s", "t_command_s"):
        require(
            all(a[key] < b[key] for a, b in zip(rows, rows[1:], strict=False)),
            "Non-monotonic telemetry",
        )
    return rows


def jaw_chart(rows):
    phase_group = {
        "align": "Подход",
        "pregrasp": "Подход",
        "descend": "Подход",
        "close": "Захват",
        "lift": "Подъём",
        "transfer": "Перенос",
        "lower": "Вниз",
        "release": "Выпуск",
        "retreat": "Отвод",
    }
    chart = Figure(
        470,
        "Как менялось раскрытие захвата",
        "SO-101 · 1 960 команд · время отсчитано от начала подхода к фигурке",
    )
    chart.path("M790 52h36", TEAL, 5)
    chart.text(836, 59, "Измерение", 19, weight=700)
    chart.path("M984 52h36", AMBER, 4, "8 6")
    chart.text(1030, 59, "Команда", 19, weight=700)
    width = 1050
    duration = rows[-1]["t_command_s"]

    def x(t):
        return 92 + t / duration * width

    def y(v):
        return 362 - 4.2 * v

    for idx, (phase, group) in enumerate(groupby(rows, key=lambda r: phase_group[r["phase"]])):
        values = list(group)
        left = x(values[0]["t_measured_s"]) if idx else 92
        right = x(values[-1]["t_command_s"])
        chart.bar(left, 124, right - left, 238, "#e2edf2" if idx % 2 else "#fff")
        chart.text((left + right) / 2, 149, phase, 17, MUTED, "middle", 700)
    for v in range(0, 51, 10):
        chart.path(f"M92 {y(v):g}h{width}", "#c7d7e0", 1)
        chart.text(78, y(v) + 6, f"{v} %", 17, MUTED, "end")
    for sec in range(0, 31, 5):
        chart.text(x(sec), 392, f"{sec} с", 17, MUTED, "middle")
    chart.text(1144, 392, fmt(duration, 1) + " с", 17, MUTED, "end")
    for time, value, color, w, dash in [
        ("t_measured_s", "opening_pct", TEAL, 4.5, ""),
        ("t_command_s", "command_pct", AMBER, 3.2, "8 6"),
    ]:
        data = "M" + " ".join(f"{x(r[time]):.2f},{y(r[value]):.2f}" for r in rows)
        chart.path(data, color, w, dash)
    carry = [r for r in rows if r["phase"] == "transfer"]
    actual = fmt(median(r["opening_pct"] for r in carry), 1)
    target = fmt(median(r["command_pct"] for r in carry), 1)
    chart.text(
        48,
        440,
        f"Медиана раскрытия при переносе составила {actual} % при команде {target} %. Пальцы разжались над квадратом.",
        19,
        MUTED,
    )
    return chart.render()


def render(check):
    values = stats()
    rows = jaw_data()
    values["effective_hz"] = (len(rows) - 1) / (rows[-1]["t_command_s"] - rows[0]["t_command_s"])
    figures = {"profiles.svg": profiles_chart(values["profiles"]), "gripper.svg": jaw_chart(rows)}
    for name, svg in figures.items():
        path = MEDIA / name
        if check:
            require(path.read_bytes() == svg.encode(), "Rebuild " + name)
        else:
            path.write_text(svg, encoding="utf8", newline="\n")
    return values


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--check", action="store_true", help="Compare with committed figures without writing"
    )
    print(json.dumps(render(p.parse_args().check), default=str, indent=2))
