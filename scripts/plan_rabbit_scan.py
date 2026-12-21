"""Расчёт покрытия коврика в миллиметрах и схема SVG. Углы суставов не вычисляются."""

import argparse
from html import escape
import json
from pathlib import Path

from src.rabbit_search import raster


def diagram(mat, footprint, stations, target, report):
    # Взгляд сверху. От ближнего правого угла +x вверх и +y влево.
    scale = min(700 / mat[1], 500 / mat[0])

    def xy(x, y):
        return 60 + (mat[1] - y) * scale, 594 - x * scale

    def rect(cx, cy, dx, dy, attrs):
        u, v = xy(cx + dx / 2, cy + dy / 2)
        return f'<rect x="{u:g}" y="{v:g}" width="{dy * scale:g}" height="{dx * scale:g}" {attrs}/>'

    points = [xy(*p) for p in stations]
    line = " ".join(f"{u:g},{v:g}" for u, v in points)
    items = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 820 696" font-family="Segoe UI, sans-serif">',
        '<rect width="820" height="696" fill="#fcfaf6"/>',
        '<text x="60" y="40" font-weight="600" font-size="23" fill="#133544">Обход коврика · расчётный пример</text>',
        f'<text x="60" y="68" font-size="16" fill="#355866">{escape(report)}</text>',
        rect(mat[0] / 2, mat[1] / 2, *mat, 'fill="white" stroke="#203946" stroke-width="2"'),
        rect(*target, 'fill="#ffefd4" stroke="#ce792b" stroke-width="2" stroke-dasharray="6 4"'),
    ]
    for x, y in stations:
        items.append(rect(x, y, *footprint, 'fill="#108d8c" fill-opacity=".09" stroke="#79b6b5"'))
    items.append(f'<polyline points="{line}" fill="none" stroke="#184558" stroke-width="2"/>')
    for i, (u, v) in enumerate(points, 1):
        color = "#117270" if i == 1 else "#184558"
        items.append(f'<circle cx="{u:g}" cy="{v:g}" r="14" fill="{color}"/>')
        items.append(
            f'<text x="{u:g}" y="{v + 5:g}" text-anchor="middle" fill="white" font-size="14">{i}</text>'
        )
    items += [
        '<text x="60" y="627" font-size="16" fill="#117270">Прямоугольники — зоны подтверждения</text>',
        '<text x="760" y="627" text-anchor="end" font-size="16" fill="#9b4e12">Пунктир — цель в модели сцены</text>',
        '<text x="60" y="662" font-size="15" fill="#355866">Робот со стороны нижней кромки. Начало справа внизу, x ↑, y ←. Достижимость не проверена.</text>',
        "</svg>",
    ]
    return "\n".join(items) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--footprint-mm",
        type=float,
        nargs=2,
        metavar=("DX", "DY"),
        help="Консервативный охват центрального ROI на коврике",
    )
    parser.add_argument("--svg", type=Path)
    args = parser.parse_args()
    cfg = json.loads(Path("configs/rabbit_search.json").read_text(encoding="utf-8"))
    scan = cfg["scan"]
    scene = json.loads(Path(scan["mat_reference"]).read_text(encoding="utf-8"))
    mat = [1000 * x for x in scene["mat_size_xy_m"]]
    footprint = args.footprint_mm or scan["measured_roi_footprint_mm"]
    if not footprint:
        parser.error("Охват ROI ещё не измерен. Для расчёта примера задайте --footprint-mm DX DY.")
    if any(not 1 <= x <= 2000 for x in footprint):
        parser.error("Для схемы укажите размеры зоны от 1 до 2000 мм.")
    points = raster(mat, footprint, scan["overlap"])
    fps = cfg["policy"]["control_hz"]
    seconds = cfg["gate"]["timeout_ms"] / 1000
    dwell = cfg["gate"]["max_station_frames"] / fps
    report = (
        f"Коврик {mat[0]:g} × {mat[1]:g} мм    ·    ROI {footprint[0]:g} × {footprint[1]:g} мм"
        f"    ·    Перекрытие ≥ {scan['overlap']:.0%}    ·    Точек {len(points)}"
    )
    print(report)
    print(
        f"Бюджет на переезд и стабилизацию при {fps} кадр/с, без накладных расходов"
        f" — в среднем {seconds / len(points) - dwell:.3f} с на точку"
    )
    print("x, y (мм)", [(round(x, 2), round(y, 2)) for x, y in points])
    if args.svg:
        center = [
            d / 2 + (g - c) * 1000
            for d, g, c in zip(
                mat, scene["goal_center_xy_m"], scene["mat_center_xy_m"], strict=True
            )
        ]
        target = center + [1000 * x for x in scene["goal_size_xy_m"]]
        args.svg.write_text(diagram(mat, footprint, points, target, report), encoding="utf-8")


if __name__ == "__main__":
    main()
