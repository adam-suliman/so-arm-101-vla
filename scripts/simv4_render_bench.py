"""Скорость CPU-проекции при повторении ракурсов и при непрерывном движении."""

from pathlib import Path
import argparse
import json
import os
import platform
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.append(str(ROOT / ".cache/simv4-extra"))
os.environ.setdefault("PXR_WORK_THREAD_LIMIT", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

from so101_kinematics import SO101Kinematics
from src.simv4_render import Renderer
from src.simv4_cases import SETUP, cases, reset_pose
from src.simv4_wrist import stations


def digest(path):
    import hashlib

    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def stats(sample):
    return dict(
        n=len(sample),
        min_ms=min(sample),
        median_ms=float(np.median(sample)),
        p95_ms=float(np.quantile(sample, 0.95)),
        max_ms=max(sample),
    )


def bench(model, fast, count):
    out = ROOT / "outputs/rabbit-sim-v4-render"
    cache = ROOT / ".cache/simv4-render"
    render = Renderer(model, SETUP, fast=fast)
    looks = stations()
    summary = dict(
        version=1,
        fast=fast,
        python=platform.python_version(),
        numpy=np.__version__,
        platform=platform.platform(),
        sha256={
            "library": digest(cache / ("raster_fast.dll" if fast else "raster.dll")),
            "scene": digest(cache / "scene.npz"),
            "renderer": digest(ROOT / "src/simv4_render.py"),
        },
        input="vision",
        count=count,
        stations_rad=looks.tolist(),
        cache_views=render._cache_views,
    )
    trajectory = []
    sequence = cases("vision", count)
    scan_ms = []
    scan_total = []
    for i, item in enumerate(sequence):
        pose = reset_pose(item)
        pose[2] -= 0.001
        start = perf_counter()
        for q in looks:
            t = perf_counter()
            render.wrist(q, pose, item["goal"])
            elapsed = (perf_counter() - t) * 1000
            if i:
                scan_ms.append(elapsed)
        total = (perf_counter() - start) * 1000
        if i:
            scan_total.append(total)
        else:
            summary["first_scan_ms"] = total
        u = (i + 0.5) / count * (len(looks) - 1)
        idx = int(u)
        q = looks[idx] + (looks[idx + 1] - looks[idx]) * (u - idx)
        q[-1] += 0.38 * np.sin(0.62 * i)
        trajectory.append((q, pose, item["goal"]))
    summary["station"] = stats(scan_ms)
    summary["full_scan"] = stats(scan_total)
    for name in ("wrist", "side", "top"):
        call = getattr(render, name)
        samples = []
        for args in trajectory:
            t = perf_counter()
            call(*args)
            samples.append((perf_counter() - t) * 1000)
        summary["moving_" + name] = stats(samples)
    try:
        import psutil

        m = psutil.Process().memory_info()
        summary["rss_MiB"] = m.rss / 2**20
        summary["peak_rss_MiB"] = m.peak_wset / 2**20
    except (ImportError, AttributeError):
        pass
    out.mkdir(parents=True, exist_ok=True)
    folder = out / ("bench-fast.json" if fast else "bench.json")
    folder.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf8")
    print({k: v for k, v in summary.items() if k not in ("sha256", "stations_rad")}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--fast", action="store_true")
    args = parser.parse_args()
    if args.count < 3:
        parser.error("Use --count >= 3")
    bench(SO101Kinematics(), args.fast, args.count)
