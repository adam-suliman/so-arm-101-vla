"""Сравнение высоты почти закрытого захвата и плавности движения в воспроизведении LeIsaac."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(".cache/ultralytics/mpl").resolve()))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def read(path):
    return json.loads(path.read_bytes())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("replay", type=Path)
    args = p.parse_args()
    exp = Path("experiments/rabbit-vla-audit-v1")
    doc = read(exp / "audit.json")
    results = read(exp / "replay.json")
    ink, gray, color, orange = "#142D42", "#465F70", "#00786F", "#C45421"
    plt.rcParams.update(
        {
            "font.family": "Segoe UI",
            "text.color": ink,
            "axes.labelcolor": gray,
            "axes.titlecolor": ink,
            "font.size": 11,
        }
    )
    fig = plt.figure(figsize=(13, 6.6), dpi=150, facecolor="white")

    def label(x, y, t, sz=11, c=ink, b=False):
        fig.text(x, y, t, fontsize=sz, color=c, weight="bold" if b else "normal", va="center")

    label(0.05, 0.938, "LEISAAC     /     SO-101     /     SMOLVLA 7 500", 11, color, True)
    label(0.05, 0.855, "Высота захвата и рывки при движении", 24, ink, True)
    label(0.05, 0.75, "Высота кончиков пальцев, мм", 15, ink, True)
    label(0.05, 0.697, "В момент первой команды закрыть захват до 5% или меньше", 10.5, gray)
    label(0.514, 0.75, "Угол локтя, °", 15, ink, True)
    label(0.514, 0.697, "Эпизод 02. Повтор одних и тех же команд в LeIsaac", 10.5, gray)
    ax = fig.add_axes([0.078, 0.235, 0.385, 0.39])
    bx = fig.add_axes([0.545, 0.235, 0.405, 0.39])
    for a in [ax, bx]:
        a.spines[:].set_visible(False)
        a.tick_params(axis="both", length=0, colors=gray, pad=7)
        a.grid(axis="y", color="#dae4e9")
        a.set_axisbelow(True)
    h = [x["raw_close"]["height_mm"] for x in doc["sim"]]
    med = doc["real_stats"]["height_mm"]["median"]
    ax.set_xlim(-0.6, 3.58)
    ax.set_ylim(0, 65)
    ax.set_yticks([0, 15, 30, 45, 60])
    ax.bar([1, 2, 3], h, color=orange, width=0.47, zorder=2)
    ax.bar([0], med, color=color, width=0.47, zorder=2)
    ax.axhline(med, color=color, linestyle="--", alpha=0.8, zorder=1)
    for i, t in enumerate([med, *h]):
        ax.text(
            i,
            t + 2,
            f"{t:.1f}".replace(".", ","),
            ha="center",
            weight="bold",
            color=color if i == 0 else ink,
            fontsize=13,
        )
    ax.set_xticks([0, 1, 2, 3], ["Реальные\nпозы", "Эпизод 01", "Эпизод 02", "Эпизод 03"])
    for k, clr, desc in [
        ("original", orange, "Без фильтра"),
        ("arm_ema_030", color, "Со сглаживанием"),
    ]:
        trace = read(args.replay / ("episode-02-" + k + ".json"))
        t = np.arange(len(trace)) / 30
        bx.plot(t, [q["q_deg"][2] for q in trace], color=clr, lw=1.7, label=desc)
    bx.set_xticks(range(5))
    bx.set_xlim(0, 4)
    bx.set_yticks([-15, -10, -5, 0, 5])
    bx.set_ylim(-16, 6)
    bx.set_xlabel("Секунды от передачи управления", labelpad=7)
    bx.legend(loc="upper right", ncol=1, frameon=False, fontsize=10)

    def rms(mode):
        return np.mean([item["arm_rms_d2_deg"] for item in results if item["mode"] == mode])

    change = 100 * (1 - rms("arm_ema_030") / rms("original"))
    label(0.05, 0.085, "Медиана по 29 реальным демонстрациям.", 11, color, True)
    label(0.05, 0.04, "Для всех поз высота рассчитана по одной модели руки.", 10.5, gray)
    label(
        0.514,
        0.085,
        f"Резкость движений снизилась на {change:.0f}% в трёх повторах.",
        11,
        color,
        True,
    )
    label(0.514, 0.04, "Сглаживание пяти суставов не привело к подъёму фигурки.", 10.5, gray)
    fig.savefig(exp / "diagnostics.png")
    plt.close(fig)
    pair = doc["camera"]
    rw, sw = pair["real"][0], pair["sim"][0]
    real = np.asarray(Image.open(Path("datasets/rabbit-search-v1/images") / rw["file"]))
    sim = np.memmap(
        Path("outputs/sim/vla-cu96h0fx") / sw["episode"] / "wrist.rgb", mode="r", dtype=np.uint8
    ).reshape(-1, 480, 640, 3)[0]
    fig = plt.figure(figsize=(13, 6.9), dpi=140, facecolor="white")
    label(0.037, 0.932, "Где виден неподвижный палец", 22, ink, True)
    for left, img, name, item in [
        (0.037, real, "Реальная камера", rw),
        (0.515, sim, "LeIsaac", sw),
    ]:
        label(
            left,
            0.842,
            name + "    /    раскрытие " + f"{item['opening']:.1f}%".replace(".", ","),
            13,
            ink,
            True,
        )
        ax = fig.add_axes([left, 0.155, 0.448, 0.634])
        ax.imshow(img)
        ax.set_axis_off()
        x, y = item["pixel"]
        ax.scatter([x], [y], s=300, facecolors="none", edgecolors="#FFB651", linewidths=2)
        ax.annotate(
            f"({x}, {y})",
            xy=(x - 9, y),
            xytext=(x - 165, y),
            color="white",
            fontsize=12,
            weight="bold",
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=.4", fc=ink, ec="none"),
            arrowprops=dict(arrowstyle="-", lw=2, color="#FFB651"),
        )
    label(
        0.037,
        0.092,
        "Оба кадра 640 × 480. Координаты даны в пикселях от левого верхнего угла.",
        11,
        gray,
    )
    label(
        0.037,
        0.047,
        "По медианам 10 реальных кадров и 3 стартов LeIsaac смещение составляет 35 пикселей вправо и 40 вниз.",
        11,
        color,
        True,
    )
    fig.savefig(exp / "camera.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
