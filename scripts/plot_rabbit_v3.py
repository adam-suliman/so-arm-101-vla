"""Сводка двух локальных запусков. Использует только сохранённые логи и оценки."""

from pathlib import Path
import json
import os
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments/rabbit-real-v3"
OUT = ROOT / "outputs/rabbit-real-v3"
os.environ["MPLCONFIGDIR"] = str(ROOT / ".cache/mpl-rabbit-v3")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter


def read(path):
    return json.loads(path.read_bytes())


def stats(name):
    run = read(EXP / f"{name}.json")
    assert run["finished"] and run["step"] == run["steps"]
    # Для возобновлённых экспериментов оставляем последнюю запись блока.
    rows = {
        r["step"]: r for r in map(json.loads, (OUT / name / "train.jsonl").read_text().splitlines())
    }
    assert sorted(rows) == list(range(100, run["steps"] + 1, 100))
    data = [rows[k] for k in sorted(rows)]
    ms = mean(r["ms"] for r in data)
    return dict(
        steps=run["step"],
        training_sec=run["seconds"],
        compute_ms_per_step=ms,
        examples_per_sec=8000 / ms,
        including_checkpoints_examples_per_sec=run["steps"] * 8 / run["seconds"],
        gpu_mean_blocks=mean(r["gpu_mean"] for r in data),
        gpu_mean_with_saves=run["perf"]["gpu_mean"],
        temperature_max=run["perf"]["temp_max"],
        watts=run["perf"]["watts_mean"],
        peak_reserved_mib=run["perf"]["reserved_mib"],
        loss_first500=mean(r["loss"] for r in data[:5]),
        loss_last500=mean(r["loss"] for r in data[-5:]),
    ), data


def summary():
    selection = read(EXP / "selection.json")
    names = ["baseline", "extended"]
    perf = {}
    curves = {}
    metrics = {}
    for name in names:
        perf[name], curves[name] = stats(name)
    for name in ["previous", *names]:
        row = read(EXP / f"test-{name}.json")
        metrics[name] = {}
        for h in ["1", "10", "30"]:
            d = row["overall"][h]
            mae = [axis["mae"] for axis in d["per_axis"].values()]
            metrics[name][h] = {
                "all": d["normalized_mae"],
                "motion": d["moving_normalized_mae"],
                "hold_motion": d["moving_hold_normalized_mae"],
                "arm_deg": mean(mae[:5]),
                "gripper_pp": mae[5],
            }
    doc = dict(performance=perf, selection=selection, test_metrics=metrics)
    (EXP / "summary.json").write_text(
        json.dumps(doc, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return doc, curves


def plot():
    results, curves = summary()
    select = results["selection"]
    names = ["baseline", "extended"]
    labels = ["10 000 шагов", "22 000 шагов"]
    colors = ["#1467a2", "#d26322"]
    muted = "#586b7e"
    ink = "#142c41"
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": ink,
            "axes.labelcolor": muted,
            "xtick.color": muted,
            "ytick.color": muted,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.9), dpi=150)
    fig.subplots_adjust(left=0.075, right=0.965, top=0.818, bottom=0.126, wspace=0.23, hspace=0.50)
    fig.text(0.075, 0.932, "SmolVLA   /   SO-101", fontsize=22, weight="bold")
    fig.text(
        0.075,
        0.883,
        "85 демонстраций для обучения   ·   20 для выбора шага   ·   19 для проверки",
        fontsize=11,
        color=muted,
    )
    ax1, ax2, ax3, ax4 = axes.flat
    for ax, title in zip(
        axes.flat,
        [
            "Ошибка обучения за каждые 100 шагов",
            "Выбор по MAE движения на валидации",
            "Скорость обучения, примеров/с",
            "MAE движения на тесте",
        ],
    ):
        ax.set_title(title, loc="left", pad=12, fontsize=12, color=ink, weight="bold")
        ax.spines[["right", "left", "top"]].set_visible(False)
        ax.spines["bottom"].set_color("#d2dee9")
        ax.tick_params(axis="both", length=0, pad=6)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dce5ec", linewidth=0.8)
        if ax != ax4:
            ax.set_xlim(0, 22400)
            ax.set_xticks([0, 5000, 10000, 15000, 20000, 22000], ["0", "5", "10", "15", "20", "22"])
            ax.set_xlabel("Тысяч шагов", labelpad=5)
    for name, label, color in zip(names, labels, colors):
        data = curves[name]
        steps = [r["step"] for r in data]
        ax1.plot(steps, [r["loss"] for r in data], lw=1.5, color=color, label=label)
        val = read(EXP / f"{name}-validation.json")
        ax2.plot([r["step"] for r in val], [r["moving"] for r in val], lw=1.8, color=color)
        best = select["candidates"][name]
        ax2.scatter(
            [best["step"]],
            [best["score"]],
            s=65,
            c=color,
            edgecolor="white",
            linewidth=1.2,
            zorder=4,
        )
        ax3.plot(steps, [8000 / r["ms"] for r in data], lw=1.4, color=color)
    ax2.axhline(select["previous"]["score"], ls="--", color=muted, linewidth=1.1)
    ax2.set_yticks([0.25, 0.28, 0.31, 0.34, 0.37, 0.40])
    ax3.set_ylim(bottom=0)
    fig.legend(
        *ax1.get_legend_handles_labels(),
        loc="upper right",
        bbox_to_anchor=(0.972, 0.981),
        ncol=2,
        frameon=False,
        fontsize=11,
    )
    previous = results["test_metrics"]["previous"]["30"]["motion"]
    nums = [previous] + [results["test_metrics"][k]["30"]["motion"] for k in names]
    ax4.bar(
        [
            "Предыдущая\n7 500",
            "Baseline\n" + f"{select['candidates']['baseline']['step']:,}".replace(",", " "),
            "Extended\n" + f"{select['candidates']['extended']['step']:,}".replace(",", " "),
        ],
        nums,
        width=0.58,
        color=["#7e91a5", *colors],
    )
    ax4.set_ylim(0, max(nums) * 1.24)
    for i, num in enumerate(nums):
        ax4.text(
            i,
            num + max(nums) * 0.03,
            f"{num:.4f}".replace(".", ","),
            ha="center",
            weight="bold",
            fontsize=11,
        )
    for ax in [ax1, ax2, ax4]:
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:.2f}".replace(".", ",")))
    fig.text(
        0.075,
        0.035,
        "MAE в единицах стандартного отклонения команд за 30 кадров. Меньше — лучше. Точки отмечают выбранные шаги, пунктир — прежнюю модель.",
        color=muted,
        fontsize=9,
    )
    fig.savefig(EXP / "comparison.png", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot()
