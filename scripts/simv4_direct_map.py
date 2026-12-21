"""Карта расположений из проверенного отчёта. Команды робота, RGB и веса моделей не нужны."""

from __future__ import annotations

from functools import lru_cache
from io import BytesIO
import math
import os
from pathlib import Path
import statistics

from simv4_chunk_train import ROOT, OUT, read, sha, require
from simv4_chunk_extra import memory_check

EXP = ROOT / "experiments/rabbit-sim-v4"
BG = "#0e171e"
PANEL = "#16232e"
LINE = "#364854"
DIM = "#8096a3"
WHITE = "#f1f5f7"
SUB = "#b9ccd5"
AQUA = "#54e0bb"
GOLD = "#ffcc76"
CORAL = "#ff897f"


def format_num(value, decimals=1):
    return f"{value:.{decimals}f}".replace(".", ",")


def validated():
    report = read(EXP / "direct-policy128-audit.json")
    require(report["selection_sha256"] == sha(EXP / "direct-choice.json"), "Другая версия отчёта")
    require(report["split"] == "test" and report["total"]["n"] == 128, "Не независимая проверка")
    directory = OUT / report["name"]
    require(
        sha(directory / "run.json") == report["run_sha256"]
        and sha(directory / "episodes.jsonl") == report["log_sha256"],
        "Изменились логи",
    )
    source = read(EXP / "direct-case-list.json")["splits"]["test"]
    require(source["case_sha256"] == report["cases_digest"], "Неверные входы")
    records = []
    for start, row in zip(source["cases"], report["episodes"], strict=True):
        require(start["id"] == row["id"] and start["seed"] == row["seed"], "Нарушен порядок")
        records.append(
            dict(
                placement=start["start"],
                yaw=start["yaw"],
                offset=row["offset_mm"],
                id=row["id"],
                release=row["timing"]["free_open_at"] is not None,
                outcome=row["outcome"],
            )
        )
    return records, report["total"], report["wilson95"]["success"]


def render(records, total, interval):
    from PIL import Image, ImageDraw, ImageFont

    scale = 2
    image = Image.new("RGB", (1600 * scale, 980 * scale), BG)
    draw = ImageDraw.Draw(image)

    def coords(a):
        return tuple(round(x * scale) for x in a)

    @lru_cache(None)
    def font(size, bold):
        name = "seguisb.ttf" if bold else "segoeui.ttf"
        return ImageFont.truetype(
            str(Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / name), size * scale
        )

    def note(x, y, text, size=20, colour=WHITE, bold=False, align="lm", limit=None):
        while limit and draw.textlength(text, font=font(size, bold)) > scale * limit and size > 14:
            size -= 1
        draw.text(coords((x, y)), text, font=font(size, bold), fill=colour, anchor=align)

    def line(a, b, fill, width=1):
        draw.line(coords((*a, *b)), fill=fill, width=scale * width)

    def mark(x, y, outcome, r=5):
        outline = BG
        bounds = coords((x - r, y - r, x + r, y + r))
        if outcome == "full":
            draw.ellipse(bounds, fill=AQUA, outline=outline, width=scale)
        elif outcome == "partial":
            draw.rounded_rectangle(bounds, fill=GOLD, radius=scale, outline=outline, width=scale)
        else:
            t = 1.65 * r
            draw.polygon(
                [coords((x, y - t)), coords((x + t, y)), coords((x, y + t)), coords((x - t, y))],
                fill=CORAL,
                outline=outline,
                width=scale,
            )

    number = total["n"]
    rate = 100 * total["success"] / number
    partial = total["success"] - total["full"]
    released = [r for r in records if r["release"]]
    distances = [math.hypot(*r["offset"]) for r in released]
    note(42, 36, "SO-101    /    SmolVLA    /    PhysX", 23, AQUA, True)
    note(42, 87, "Перенос фигурки на белый квадрат", 39, WHITE, True)
    note(
        43,
        132,
        f"{number} независимых стартов с видимой фигуркой  ·  Один кадр с запястья и шесть суставов на каждом запросе",
        21,
        SUB,
        limit=1120,
    )
    note(1558, 60, format_num(rate) + " %", 54, AQUA, True, "rm")
    note(1558, 119, f"{total['success']} из {number} с пересечением", 24, WHITE, True, "rm")
    for x in (36, 810):
        draw.rounded_rectangle(coords((x, 166, x + 754, 823)), radius=18 * scale, fill=PANEL)
    note(68, 200, "Где начинался эпизод", 26, WHITE, True)
    note(759, 201, "Коврик 30 × 42 см", 19, SUB, False, "rm")
    note(842, 200, "Где оказалась фигурка", 26, WHITE, True)
    note(1531, 201, "Квадрат 8 × 8 см", 19, SUB, False, "rm")

    # Вид от основания. Ось X направлена вверх, положительная Y влево.
    def mat(x, y):
        return (413 - 1.52 * y, 786 - 1.52 * x)

    draw.rectangle(
        coords((*mat(360, 210), *mat(60, -210))), fill="#080f14", outline=LINE, width=2 * scale
    )
    for mm in range(-150, 151, 50):
        line(mat(60, mm), mat(360, mm), "#192832")
    for mm in range(100, 351, 50):
        line(mat(mm, 210), mat(mm, -210), "#192832")
    curve = []
    for radius, angles in ((253, range(-9, 37)), (186, range(36, -10, -1))):
        for a in angles:
            curve.append(
                mat(5 + radius * math.cos(math.radians(a)), 20 + radius * math.sin(math.radians(a)))
            )
    draw.polygon([coords(v) for v in curve], fill="#1c3c42", outline="#487479", width=scale)
    draw.rectangle(
        coords((*mat(260, -90), *mat(180, -170))), fill="#e5edf2", outline=WHITE, width=scale
    )
    note(611, 452, "Цель", 22, "#283945", True, "mm")
    line((413, 710), (413, 735), DIM, 2)
    draw.polygon([coords(a) for a in ((405, 719), (413, 708), (421, 719))], fill=DIM)
    note(413, 761, "Со стороны основания SO-101", 19, SUB, False, "mm")
    note(413, 795, "Проверен только отмеченный сектор", 18, SUB, False, "mm")
    for row in sorted(
        records,
        key=lambda r: 0 if r["outcome"] == "full" else 1 if r["outcome"] == "partial" else 2,
    ):
        x, y = mat(*(1000 * v for v in row["placement"]))
        mark(x, y, row["outcome"], 5)
    # Для точного сопоставления смещений ориентировка та же, что и на схеме коврика.
    largest = max([abs(x) for r in released for x in r["offset"]] + [40.0])
    zoom = 236 / max(40.0, largest + 1.0)

    def target(x, y):
        return (1187 - y * zoom, 488 - x * zoom)

    draw.rectangle(
        coords((*target(40, 40), *target(-40, -40))), fill="#243947", outline=WHITE, width=scale * 2
    )
    for mm in (-30, -20, -10, 0, 10, 20, 30):
        c = DIM if mm == 0 else LINE
        line(target(-40, mm), target(40, mm), c)
        line(target(mm, -40), target(mm, 40), c)
    for mm in (10, 20, 30):
        r = mm * zoom
        draw.ellipse(coords((1187 - r, 488 - r, 1187 + r, 488 + r)), outline="#49606c", width=scale)
    for row in sorted(
        released,
        key=lambda r: 0 if r["outcome"] == "full" else 1 if r["outcome"] == "partial" else 2,
    ):
        mark(*target(*row["offset"]), row["outcome"], 5.5)
    med = format_num(statistics.median(distances)) if distances else "—"
    note(
        1187, 761, f"Центры после отпускания  ·  {len(released)} из {number}", 19, SUB, False, "mm"
    )
    note(1187, 795, f"Медиана смещения {med} мм  ·  Шаг сетки 10 мм", 18, SUB, False, "mm")
    for x, k, label in (
        (55, "full", f"Целиком в квадрате  {total['full']}"),
        (442, "partial", f"Частично  {partial}"),
        (729, "failure", f"Без укладки  {number - total['success']}"),
    ):
        mark(x, 868, k, 7)
        note(x + 22, 868, label, 23, WHITE, True)
    note(
        1558,
        868,
        "95% интервал Уилсона  " + format_num(interval[0]) + "–" + format_num(interval[1]) + "%",
        21,
        SUB,
        False,
        "rm",
    )
    line((43, 906), (1557, 906), LINE)
    note(
        43,
        940,
        "Маркер показывает центр фигурки. Исход учитывает весь контур, подтверждённый подъём и отпускание, а также последнюю секунду покоя.",
        20,
        SUB,
        limit=1505,
    )
    return image.resize((1600, 980), Image.Resampling.LANCZOS)


def main():
    memory_check(2400)
    records, totals, interval = validated()
    drawing = render(records, totals, interval)
    path = EXP / "direct-coverage.png"
    content = BytesIO()
    drawing.save(content, format="PNG")
    data = content.getvalue()
    if path.exists():
        require(path.read_bytes() == data, "Уже существует иная карта")
    else:
        with path.open("xb") as f:
            f.write(data)
    print("MAP", path, sha(path), memory_check(2400), flush=True)


if __name__ == "__main__":
    main()
