"""Формирование RGB-признаков. Разрешены только новые train и vision."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/rabbit-sim-v4-rgb"
EXP = ROOT / "experiments/rabbit-sim-v4-rgb"
MEASURED = ROOT / "outputs/rabbit-sim-v4/scan01/vision-000000.npz"
sys.path.insert(0, str(ROOT))
sys.path.append(str(ROOT / ".cache/simv4-extra"))
for name in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "PXR_WORK_THREAD_LIMIT",
    "TBB_NUM_THREADS",
):
    os.environ[name] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import psutil
from src.benchmark_sources import matches_kinematics

PROCESS = psutil.Process()


def guard():
    size = PROCESS.memory_info()
    private = getattr(size, "private", size.rss) // 2**20
    peak = getattr(size, "peak_pagefile", size.rss) // 2**20
    free = psutil.virtual_memory().available // 2**20
    commit = 9999
    if os.name == "nt":
        import ctypes

        # MEMORYSTATUSEX, первые два DWORD, далее семь ULONGLONG.
        data = (ctypes.c_ulonglong * 8)(64)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(data)):
            raise OSError("GlobalMemoryStatusEx failed")
        commit = int(data[4]) // 2**20
    if private > 217 or peak > 242 or free < 1800 or commit < 1150:
        raise RuntimeError(
            f"Commit {private} (peak {peak}) MiB, system RAM {free}, commit {commit} MiB"
        )
    return (private, peak, free, commit)


def setup():
    print("BUDGET", guard(), flush=True)
    if hasattr(PROCESS, "cpu_affinity"):
        allowed = PROCESS.cpu_affinity()
        load = psutil.cpu_percent(0.1, percpu=True)
        PROCESS.cpu_affinity(sorted(allowed, key=load.__getitem__)[:2])
    OUT.mkdir(parents=True, exist_ok=True)
    EXP.mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    setup()

import cv2
import numpy as np

from src.simv4_rgb import indices, _camera, _target, wrap, stations
from src.simv4_cases import SETUP, save, fingerprint, cases, reset_pose, labels
from src.simv4_render import Renderer, LABELS
from so101_kinematics import SO101Kinematics

cv2.setNumThreads(1)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Calibration:
    """Только фиксированные преобразования звеньев. Копий сетки сцены здесь нет."""

    forward = SO101Kinematics.forward

    def __init__(self, path=OUT / "joints.json"):
        source = [ROOT / "scripts/so101_kinematics.py", ROOT / "sim/so101_pick_place.usda"]
        stamp = [sha(p) for p in source]
        if not path.exists():
            live = SO101Kinematics()
            data = dict(
                base=live.base.tolist(),
                sha256=stamp,
                links=[
                    [a, b, before.tolist(), after.tolist(), axis.tolist()]
                    for a, b, before, after, axis in live.links
                ],
            )
            save(path, data)
        data = json.loads(path.read_bytes())
        if not matches_kinematics(stamp, data["sha256"]) or len(data["links"]) != 6:
            raise ValueError("Калибровка не совпала с описанием робота")
        self.base = np.array(data["base"], dtype=float)
        self.links = [
            (a, b, np.array(before), np.array(after), np.array(axis))
            for a, b, before, after, axis in data["links"]
        ]
        if "live" in locals():
            for q in stations():
                calculated = self.forward(q)
                for name, reference in live.forward(q).items():
                    np.testing.assert_array_equal(calculated[name], reference)


def scan():
    # Из общей калибровочной записи берём только постоянные суставные положения.
    with np.load(MEASURED, allow_pickle=False) as data:
        values = data["q"]
    if values.shape != (9, 6) or np.max(abs(values - stations())) > np.deg2rad(5):
        raise ValueError("Изменилась траектория обзора")
    return values


def jitter(base, seed, amplitude):
    if not amplitude:
        return base
    rng = np.random.default_rng(seed + 81000000)
    return base + np.deg2rad(
        rng.normal(size=base.shape) * [0.6, 0.8, 0.8, 0.5, 0.6, 0.2] * amplitude
    )


def truth(case):
    pose = reset_pose(case)
    pose[2] -= 0.001
    center, angle = labels(pose)
    phi = angle[0]
    if np.cos(phi - case["yaw"]) < 0:
        phi = wrap(phi + np.pi)
    return pose, np.r_[center[0] * 1000, phi, case["yaw"], np.asarray(case["goal"]) * 1000]


def fit_color(model, renderer, examples, q, args):
    """Контролируемая оценка P(класс|цвет) и P(голова|цвет, объект).

    Семантические классы растеризатора доступны только при обучении. Пространство
    разделено пополам по наблюдаемой длинной оси объекта из обучающих меток.
    """
    from scipy.ndimage import gaussian_filter

    counts = np.zeros((4, 65536), np.float32)
    stationary = np.zeros((480, 640), np.float32)
    frames = 0
    for i, case in enumerate(examples):
        pose, y = truth(case)
        for k, joints in enumerate(q):
            rgb, semantic, _ = renderer.debug(joints, pose, case["goal"])
            step = 3
            row, col = divmod((i + k) % 9, 3)
            pix = semantic[row::step, col::step]
            idx = indices(rgb[row::step, col::step]).astype(np.int32)
            label = np.zeros_like(pix)
            label[pix == LABELS["goal"]] = 3
            v, u = np.nonzero(pix == LABELS["rabbit"])
            if len(u):
                from src.simv4_wrist import _back

                camera = _camera(model, joints, SETUP["wrist"])
                xy = _back(np.c_[u * step + col, v * step + row], camera, 0.0)
                head = ((xy - y[:2]) @ [-np.sin(y[2]), np.cos(y[2])]) > 0
                label[v, u] = 1 + head
            # Доля перекрытия роботизированной кистью оценивается по всем позам.
            stationary += (semantic == LABELS["link"]) | (semantic == LABELS["motor"])
            frames += 1
            code = label.astype(np.int32) * 65536 + idx
            counts += np.bincount(code.ravel(), minlength=4 * 65536).reshape(4, -1)
        if not (i + 1) % 16:
            print("COLOR", i + 1, len(examples), guard(), flush=True)
    probs = gaussian_filter(
        counts.reshape(4, 64, 32, 32), (0, 0.9, 0.7, 0.6), mode="nearest"
    ).reshape(4, -1)
    p_bg, p_body, p_head, p_goal = probs
    positive = p_body + p_head
    obj = positive > 0.7 * (p_bg + p_goal) + 0.035
    goal = p_goal > 0.13 * (p_bg + positive) + 0.5
    lookup = np.zeros(65536, np.uint8)
    lookup[obj] = np.rint(1 + 253 * p_head[obj] / positive[obj]).astype(np.uint8)
    lookup[goal] = 255
    # Свободный обзор. Для определения обрезанных боковых видов используется
    # расстояние до границ изображения и постоянной маски пальцев.
    free = (stationary < 0.9 * frames).astype(np.uint8)
    free[[0, -1], :] = free[:, [0, -1]] = 0
    clearance = (
        cv2.distanceTransform(free, cv2.DIST_L2, cv2.DIST_MASK_3).clip(max=255).astype(np.uint8)
    )
    output = OUT / (args.name + ".npz")
    np.savez_compressed(output, lookup=lookup, clearance=clearance)
    hit = counts[1] + counts[2]
    summary = dict(
        n=len(examples),
        samples=int(counts.sum()),
        examples_hash=fingerprint(examples),
        begin=args.begin,
        foreground_recall=float(hit[obj].sum() / hit.sum()),
        foreground_precision=float(hit[obj].sum() / counts[:, obj].sum()),
        target_recall=float(counts[3, goal].sum() / counts[3].sum()),
        colors=int(obj.sum()),
        dst=output.name,
        sha256=sha(output),
        q=q.tolist(),
    )
    save(output.with_suffix(".json"), summary)
    print("COLOR_FIT", {k: v for k, v in summary.items() if k != "q"}, flush=True)


def collect(model, renderer, examples, base, args):
    from src.simv4_rgb import measurements

    started = perf_counter()
    color = OUT / (args.color + ".npz")
    with np.load(color, allow_pickle=False) as z:
        table = {k: z[k] for k in z.files}
    n = len(examples)
    payload = dict(
        ref=np.zeros((n, 6), float),
        views=np.full((n, 9, 6), np.nan, np.float32),
        target=np.full((n, 4), np.nan, np.float32),
        timings=np.zeros((n, 2), np.float32),
    )
    ref, views, target, timings = [payload[k] for k in ("ref", "views", "target", "timings")]
    output = OUT / (args.name + ".npz")
    progress = output.with_suffix(".progress.npz")
    stamp = fingerprint(
        dict(
            args=vars(args),
            q=base.tolist(),
            data=fingerprint(examples),
            color=sha(color),
            source=sha(ROOT / "src/simv4_rgb.py"),
        )
    )
    resume = 0
    if progress.exists():
        with np.load(progress, allow_pickle=False) as z:
            if str(z["stamp"]) != stamp:
                raise ValueError("Параметры предыдущего прогона отличаются. Выберите другое имя.")
            resume = len(z["ref"])
            payload["x"] = np.full((n, 9, z["x"].shape[2]), np.nan, np.float32)
            for name, array in payload.items():
                array[:resume] = z[name]
            print("RESUME", resume, guard(), flush=True)

    def checkpoint(count):
        temp = output.with_suffix(".writing.npz")
        np.savez(temp, stamp=stamp, **{name: array[:count] for name, array in payload.items()})
        temp.replace(progress)

    for i, case in enumerate(examples):
        if i < resume:
            continue
        pose, ref[i] = truth(case)
        if i == resume or i % args.group == 0:
            q = jitter(base, examples[i - i % args.group]["seed"], args.jitter)
        t = perf_counter()
        images = [(s, renderer.wrist(s, pose, case["goal"])) for s in q]
        timings[i, 0] = (perf_counter() - t) * 1000.0
        t = perf_counter()
        observations, gray = measurements(model, images, SETUP["wrist"], table)
        for obs in observations:
            k = obs["frame"]
            if "x" not in payload:
                payload["x"] = np.full((n, 9, len(obs["features"])), np.nan, np.float32)
            payload["x"][i, k] = obs["features"]
            views[i, k] = [
                *obs["origin"],
                obs["phi"],
                obs["priority"],
                obs["clear"],
                obs["fraction"],
            ]
        if args.goal:
            try:
                goal_xy, index, area = _target(gray)
                target[i] = [*goal_xy, index, area]
            except ValueError:
                pass
        timings[i, 1] = (perf_counter() - t) * 1000.0
        del images, observations, gray
        if "x" in payload and not (i + 1) % 128:
            checkpoint(i + 1)
        if i < 2 or not (i + 1) % 8:
            try:
                status = guard()
            except RuntimeError:
                if "x" in payload:
                    checkpoint(i + 1)
                raise
            if i < 2 or not (i + 1) % 64:
                print("MEASURE", i + 1, n, round(perf_counter() - started, 1), status, flush=True)
    if "x" not in payload:
        raise ValueError("Пустая выборка")
    checkpoint(n)
    progress.replace(output)
    valid = np.isfinite(views[:, :, 0])
    distance = np.linalg.norm(ref[:, :2] - [23.0745, 20.7909], axis=1)
    goal_errors = np.linalg.norm(target[:, :2] - ref[:, 4:], axis=1)
    summary = dict(
        n=n,
        observations=int(valid.sum()),
        n_missing=int((~valid.any(axis=1)).sum()),
        n_clipped=int((~(views[:, :, 4] > 1).any(axis=1)).sum()),
        n_base=int((distance < 113).sum()),
        n_tip=int((distance > 310).sum()),
        n_goal=int(np.isfinite(goal_errors).sum()),
        goal_q=np.nanpercentile(goal_errors, [50, 95, 99, 100]).tolist()
        if np.any(np.isfinite(goal_errors))
        else None,
        mean_ms=timings.mean(axis=0).tolist(),
        seconds=perf_counter() - started,
        split=args.split,
        begin=args.begin,
        cases_sha256=fingerprint(examples),
        q=base.tolist(),
        jitter=args.jitter,
        group=args.group,
        color_sha256=sha(color),
        data_sha256=sha(output),
    )
    save(output.with_suffix(".json"), summary)
    print("COLLECTED", {k: v for k, v in summary.items() if k != "q"}, flush=True)


def main():
    if sys.argv[1:] == ["calibrate"]:
        Calibration()
        print("CALIBRATED", guard(), flush=True)
        return
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["color", "collect"])
    ap.add_argument("--name", required=True)
    ap.add_argument("--split", choices=["train", "vision"], default="train")
    ap.add_argument("--begin", type=int, required=True)
    ap.add_argument("--count", type=int, required=True)
    ap.add_argument("--jitter", type=float, default=0.0)
    ap.add_argument("--group", type=int, default=64)
    ap.add_argument("--color", default="color")
    ap.add_argument("--goal", action="store_true")
    args = ap.parse_args()
    if args.begin < {"train": 100000, "vision": 10000}[args.split]:
        ap.error("Выборка зарезервирована")
    if args.mode == "color" and args.split != "train":
        ap.error("Классификатор обучается только на train")
    if not 1 <= args.count <= 4096 or args.group <= 0:
        ap.error("Ожидается 1..4096 примеров")
    if not all(
        name.replace("-", "").replace("_", "").isalnum() for name in (args.name, args.color)
    ):
        ap.error("Недопустимое имя")
    examples = cases(args.split, args.count, args.begin)
    if not (OUT / "joints.json").exists():
        ap.error("Сначала выполните simv4_rgb_data.py calibrate")
    model = Calibration()
    renderer = Renderer(model, SETUP, cache_views=9, fast=True)
    print("RENDER", guard(), flush=True)
    (fit_color if args.mode == "color" else collect)(model, renderer, examples, scan(), args)


if __name__ == "__main__":
    main()
