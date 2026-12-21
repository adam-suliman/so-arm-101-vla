"""График F1 по несглаженным детекциям при изменении порога."""

import csv
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(".cache/ultralytics/mpl").resolve()))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import ticker
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
import numpy as np

EXP = Path("experiments/rabbit-yolo-v1/nms")
INK = "#142d3d"
TEAL = "#007b76"
MUTED = "#4b6272"
PURPLE = "#7463b8"
ORANGE = "#b65314"


def number(x, n=2):
    return f"{x:.{n}f}".replace(".", ",")


def pct(x):
    return number(100 * x, 1) + "%"


def main():
    test = json.loads((EXP / "test.json").read_bytes())
    var = test["variant"]
    val = next(x for x in json.loads((EXP / "validation.json").read_bytes()) if x["variant"] == var)
    cfg = json.loads(Path("configs/rabbit_yolo_nms.json").read_bytes())
    s = test["iou50"]
    t = s["confidence"]
    assert val["threshold"] == t

    plt.rcParams.update(
        {
            "font.family": "Segoe UI"
            if Path("C:/Windows/Fonts/segoeui.ttf").exists()
            else "DejaVu Sans",
            "text.color": INK,
            "axes.labelcolor": MUTED,
            "axes.titlecolor": INK,
            "font.size": 12,
        }
    )
    fig = plt.figure(figsize=(13, 7), dpi=150, facecolor="#ffffff")

    def label(x, y, txt, size=12, col=INK, bold=False, ha="left"):
        fig.text(
            x,
            y,
            txt,
            fontsize=size,
            color=col,
            weight="bold" if bold else "normal",
            ha=ha,
            va="center",
        )

    label(
        0.058,
        0.935,
        "YOLO26s    /    FLORA RABBIT    /    "
        + ("RGB + CLAHE" if var == "clahe" else "RGB")
        + "    /    640 × 640    /    NMS",
        11,
        TEAL,
        True,
    )
    label(0.058, 0.86, "F1 в зависимости от порога уверенности", 24, INK, True)
    label(
        0.058,
        0.796,
        "Успешная детекция требует IoU ≥ 0,50. Каждая лишняя рамка считается ложной.",
        12,
        MUTED,
    )
    ax = fig.add_axes([0.085, 0.171, 0.583, 0.492])
    ax.spines[:].set_visible(False)
    ax.grid(axis="y", color="#d6e1e6", lw=0.9)
    ax.set_axisbelow(True)
    ax.set_xlim(0, 1.001)
    ax.set_ylim(0, 1.045)
    ax.set_yticks(np.arange(0, 1.001, 0.2))
    ax.yaxis.set_major_formatter(ticker.PercentFormatter(1, decimals=0))
    ax.set_xticks(np.arange(0, 1.001, 0.1))
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: number(x, 1)))
    ax.tick_params(axis="both", length=0, pad=8, colors=MUTED, labelsize=10.5)
    ax.set_xlabel("Минимальная уверенность детектора", labelpad=12)
    ax.text(-0.06, 1.035, "F1", transform=ax.transAxes, fontsize=11, color=MUTED, weight="bold")
    for split, clr, title, style in [
        ("test", TEAL, "Тест", "-"),
        ("val", PURPLE, "Валидация", "--"),
    ]:
        points = list(csv.DictReader((EXP / f"{var}-{split}.csv").open()))
        x, y = zip(*[(float(r["confidence"]), float(r["f1"])) for r in points])
        ax.plot(
            x,
            y,
            color=clr,
            lw=3.1 if split == "test" else 1.9,
            ls=style,
            label=title,
            clip_on=False,
        )
    ax.axvline(t, linewidth=1.3, color=INK, ls=":", ymax=s["f1"] / 1.045)
    ax.scatter([t], [s["f1"]], edgecolor="white", color=TEAL, lw=2, s=110, zorder=5)
    ax.text(
        t,
        0.46,
        f"Порог {number(t)}",
        fontsize=11,
        color="white",
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=.37", fc=INK, ec="none"),
    )
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(-0.02, 1.07),
        ncol=2,
        frameon=False,
        fontsize=11,
        handlelength=2.6,
    )
    ax.axhline(cfg["min_f1"], lw=1.2, linestyle=(0, (5, 4)), color=ORANGE, zorder=0.9)
    ax.text(0.48, 0.91, "Цель 95%", color=ORANGE, ha="center", va="top", fontsize=10)
    panel = FancyBboxPatch(
        (0.705, 0.125),
        0.251,
        0.626,
        boxstyle="round,pad=.009,rounding_size=.017",
        transform=fig.transFigure,
        fc="#f0f6f6",
        ec="none",
        zorder=-1,
    )
    fig.add_artist(panel)
    label(0.721, 0.698, "F1 на тесте", 13, INK, True)
    label(0.721, 0.605, pct(s["f1"]), 34, TEAL if test["passed"] else ORANGE, True)
    for y, txt, n in [
        (0.51, "Точность", pct(s["precision"])),
        (0.452, "Полнота", pct(s["recall"])),
        (0.338, "Верные рамки", s["tp"]),
        (0.281, "Ложные рамки", s["fp"]),
        (0.224, "Пропуски", s["fn"]),
    ]:
        label(0.721, y, txt, 11.8, MUTED)
        label(0.938, y, str(n), 12, INK, True, "right")
    fig.add_artist(
        Line2D([0.721, 0.937], [0.397, 0.397], color="#cbdcdd", lw=1, transform=fig.transFigure)
    )
    label(0.721, 0.16, f"{test['images']} кадров из {test['episodes']} эпизодов", 10, MUTED)
    label(
        0.058,
        0.04,
        f"Порог выбран на {val['images']} кадрах валидации. Тест повторили после изменения режима инференса на {test['positives']} кадрах с зайцем и {test['images'] - test['positives']} без него.",
        10,
        MUTED,
    )
    fig.savefig(EXP.parent / "F1_curve.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
