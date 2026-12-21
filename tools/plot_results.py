"""Построить рисунок README по проверенной таблице. Дополнительно нужен matplotlib."""

from check_results import ROOT, read_results, compare
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt


LABELS = {
    "field": "Весь коврик",
    "flush": "Фигурка у кромки",
    "near": "Фигурка у цели",
    "edge": "Квадрат у кромки",
    "right": "Дальний угол",
    "sides": "Разные позы фигурки",
}

INK, MUTED = "#142E40", "#54687A"
BASE, TUNED = "#8196A8", "#00776A"


def main():
    rows, report = read_results()
    fig = plt.figure(figsize=(12, 5.2), dpi=170, facecolor="#FAFCFC")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 1200), ylim=(520, 0))
    ax.set_axis_off()

    def label(x, y, text, size=12, color=INK, align="left", bold=False):
        ax.text(
            x,
            y,
            text,
            va="center",
            ha=align,
            color=color,
            fontsize=size,
            fontweight="bold" if bold else "normal",
        )

    def position(count):
        return 318 + (count - 100) * 19.5

    label(36, 43, "Полная укладка с возвратом", 19, bold=True)
    label(36, 83, "В каждой группе обе модели прошли одни и те же 128 сцен.", 12, MUTED)
    for x, name, color in [(940, "slots-1", MUTED), (1038, "slots-4", TUNED), (1140, "Δ", INK)]:
        label(x, 133, name, 12, color, "center", True)
    label(36, 133, "Условие старта", 12, MUTED, bold=True)
    for tick in (100, 108, 116, 124, 128):
        x = position(tick)
        label(x, 133, str(tick), 11, MUTED, "center")
        ax.plot([x, x], [157, 489], color="#DBE4E7", lw=0.8)

    for i, (name, title) in enumerate(LABELS.items()):
        group = report["groups"][name]
        compare([r for r in rows if r["stratum"] == name], group)
        a, b = group["baseline"]["full"], group["candidate"]["full"]
        y = 185 + 55 * i
        label(36, y, title, 12.5)
        ax.plot([position(a), position(b)], [y, y], color="#B3C7CE", lw=3.5, zorder=2)
        ax.scatter(position(a), y, s=122, c=BASE, edgecolors="none", zorder=3)
        ax.scatter(
            position(b),
            y,
            s=64 if a == b else 115,
            c=TUNED,
            edgecolors="#FAFCFC",
            linewidths=1.1,
            zorder=4,
        )
        label(940, y, str(a), 13, MUTED, "center")
        label(1038, y, str(b), 13, TUNED, "center", True)
        delta = f"{b - a:+d}".replace("-", "−") if a != b else "0"
        label(1140, y, delta, 12, "#9A511D" if a > b else INK, "center")
    ax.plot([36, 1164], [157, 157], color="#CBD8DE", lw=0.8)
    fig.savefig(ROOT / "docs/media/placement.png", metadata={"Software": "matplotlib"})
    plt.close(fig)


if __name__ == "__main__":
    main()
