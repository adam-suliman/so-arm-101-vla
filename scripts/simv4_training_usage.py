"""Сводка замеров nvidia-smi и шагов SmolVLA по всему запуску, в том числе запуску библиотек и валидациям."""

from pathlib import Path
import re
import argparse
import json
import csv
import statistics as stat
from datetime import datetime
import math
import sys
from simv4_budget import ROOT, OUT

sys.path.insert(0, str(ROOT))
from src.simv4_manifest import digest
from src.simv4_cases import save


def read(p):
    return json.loads(p.read_bytes())


def series(xs):
    assert len(xs) and all(math.isfinite(x) for x in xs)
    return dict(
        mean=round(stat.mean(xs), 3), median=round(stat.median(xs), 3), min=min(xs), max=max(xs)
    )


def parse(path):
    with path.open("r", encoding="ascii") as f:
        rows = list(csv.reader(f))
    times = [datetime.strptime(x[0].strip(), "%Y/%m/%d %H:%M:%S.%f") for x in rows]
    delta = [(b - a).total_seconds() for a, b in zip(times, times[1:])]
    assert len(rows) >= 2 and min(delta) > 0
    values = {
        k: [float(x[j + 1]) for x in rows]
        for j, k in enumerate(("gpu_pct", "board_w", "graphics_mhz", "gpu_c", "free_vram_mib"))
    }
    assert all(0 <= x <= 100 for x in values["gpu_pct"])
    return dict(
        first_local=times[0].isoformat(),
        last_local=times[-1].isoformat(),
        samples=len(times),
        interval_s=series(delta),
        duration_s=round(sum(delta), 3),
        measured={k: series(a) for k, a in values.items()},
        at_least_95_pct=round(100 * sum(x >= 95 for x in values["gpu_pct"]) / len(times), 2),
        note="Whole device, all processes, all samples. Includes loading, validation and checkpoint writes.",
    )


def report(name):
    if not re.fullmatch(r"[a-z0-9_-]+", name):
        raise ValueError(name)
    d = OUT / name
    samples = OUT / (name + "-gpu.csv")
    data = read(d / "info.json")
    result = read(d / "result.json")
    log = read(d / "progress.json")
    metrics = parse(samples)
    assert result["weights_sha256"] == digest(d / "best.safetensors")
    assert "args" in data and data["args"]["run"] == name
    args = data["args"]
    assert log[-1]["step"] == args["steps"] and result["step"] == log[-1]["best"]
    steps = series([x["ms"] for x in log if x["step"] > 1])
    throughput = args["batch"] * args["steps"] / result["train_s"]
    files = [
        d / "info.json",
        d / "result.json",
        d / "progress.json",
        samples,
        Path(__file__).resolve(),
    ]
    out = dict(
        telemetry=metrics,
        run=name,
        training=args,
        device=data["device"],
        trainable=data["trainable"],
        duration_s=result["total_s"],
        train_s=result["train_s"],
        step_ms=steps,
        throughput_windows_s=round(throughput, 2),
        active_windows_s=round(args["batch"] * 1000 / steps["median"], 2),
        reserved_torch_mib=max(x["reserved"] for x in log),
        private_peak_mib=max(x["private"] for x in log),
        minimum_sampled_mib={
            k: min(x["available"][k] for x in log) for k in ("ram", "vram", "commit")
        },
        files={p.relative_to(ROOT).as_posix(): digest(p) for p in files},
    )
    save(d / "usage.json", out)
    print(
        json.dumps(
            {k: v for k, v in out.items() if k not in ("files", "training")}, ensure_ascii=False
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    if not __debug__:
        p.error("Включите assert")
    report(p.parse_args().name)
