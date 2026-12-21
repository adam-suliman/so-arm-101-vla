"""Диагностика старой серии RTX v3. Только чтение и stdout, без Kit/torch/моделей управления."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "outputs/sim/vla-ir9vav0j"
JOINTS = ROOT / "outputs/rabbit-sim-v4-rgb/joints.json"
FRAME = 480 * 640 * 3
sys.path[:0] = [str(ROOT), str(ROOT / ".cache/simv4-extra")]
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ.update(CUDA_VISIBLE_DEVICES="-1", OPENCV_OPENCL_RUNTIME="disabled")
# Сравнивать исходную маску и RTX при любой конфигурации вызывающего процесса.
os.environ.pop("SIMV4_RTX_WHITE", None)


def guard():
    import psutil

    memory = psutil.Process().memory_info()
    peak = (
        max(getattr(memory, "peak_pagefile", 0), getattr(memory, "peak_wset", 0), memory.rss)
        // 2**20
    )
    available = psutil.virtual_memory().available // 2**20
    if os.name == "nt":
        data = (ctypes.c_ulonglong * 8)(64)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(data)):
            raise OSError("GlobalMemoryStatusEx")
        available = int(data[4]) // 2**20
    if peak >= 248 or available <= 2800:
        raise RuntimeError(f"Reserve insufficient, peak={peak}, system commit={available} MiB")
    return dict(peak_mib=peak, commit_mib=available)


def read(path):
    return json.loads(path.read_bytes())


def frames_at(path, trajectory, ids, signed):
    import numpy as np

    if path.stat().st_size != FRAME * len(trajectory):
        raise ValueError("Размер wrist.rgb не соответствует траектории")
    with path.open("rb") as stream:
        for i in ids:
            stream.seek(int(i) * FRAME)
            buf = stream.read(FRAME)
            row = trajectory[i]
            if int(row["frame"]) != i or len(buf) != FRAME:
                raise ValueError("Порядок кадров")
            digest = row.get("yolo_rgb_sha256")
            if signed and not digest or digest and digest != hashlib.sha256(buf).hexdigest():
                raise ValueError(f"SHA RGB не совпадает, frame={i}")
            yield np.asarray(row["q_rad"], float), np.frombuffer(buf, np.uint8).reshape(480, 640, 3)


def scan_ids(trajectory, h):
    # Движение после передачи управления не используется при измерении позы фигурки.
    import numpy as np

    kept = [h]
    for i in range(h - 1, -1, -1):
        if not trajectory[i].get("yolo_rgb_sha256"):
            continue
        q = np.asarray(trajectory[i]["q_rad"])
        if np.linalg.norm(q - trajectory[kept[-1]]["q_rad"]) > np.deg2rad(2.0):
            kept.append(i)
    kept.reverse()
    return [kept[i] for i in np.linspace(0, len(kept) - 1, min(9, len(kept))).round().astype(int)]


def object_eval(obs, xy, yaw):
    import numpy as np
    from src import simv4_rgb as rgb, simv4_multiface as multi

    result = {}
    for name, solve, weights in [
        ("rgb", rgb.solve, rgb.load()),
        ("multi", multi.solve, multi.DEFAULT),
    ]:
        try:
            value = solve(obs, weights)
        except ValueError as exc:
            result[name] = {"error": str(exc)}
            continue
        delta = 1000 * (np.asarray(value["xy"]) - xy)
        phi = np.rad2deg(value["yaw"] - yaw)
        result[name] = dict(
            mm=round(float(np.linalg.norm(delta)), 3),
            xy_mm=delta.round(2).tolist(),
            reset_yaw_delta_mod180_deg=round(float(abs((phi + 90.0) % 180.0 - 90.0)), 2),
            side=value.get("side"),
            views=value["views"],
            inliers=value["inliers"],
        )
    return result


def target_eval(white, goal):
    import numpy as np
    from src.simv4_rgb import load
    from src.simv4_wrist import _warp, _target

    valid = (load()["clearance"] > 1).astype(np.uint8)
    support = np.zeros((421, 301), bool)
    recovered = np.zeros_like(support)
    for mask, camera in white:
        support |= _warp(valid, camera).astype(bool)
        recovered |= _warp(mask, camera).astype(bool)
    # Проекция фиксированной цели нужна только оценщику, детектор получает маски.
    x, y = np.rint(np.asarray(goal) * 1000 - [60.0, -210.0]).astype(int)
    box = np.s_[y - 40 : y + 41, x - 40 : x + 41]
    out = dict(fov_pixels=int(support[box].sum()), white_pixels=int(recovered[box].sum()))
    try:
        found, idx, area = _target(white)
    except ValueError as exc:
        return dict(out, error=str(exc))
    return dict(
        out,
        mm=round(float(np.linalg.norm(found - np.asarray(goal) * 1000)), 3),
        xy_mm=(found - np.asarray(goal) * 1000).round(3).tolist(),
        score=round(float(area), 1),
        view=idx,
    )


def light_mask(im, clear):
    """Диагностический контроль насыщенности по тёмной и белой частям квадрата."""
    import cv2
    import numpy as np

    r, g, b = cv2.split(im)
    lo = cv2.min(cv2.min(r, g), b)
    hi = cv2.max(cv2.max(r, g), b)
    from src.simv4_rgb import rtx_goal_mask

    reference = ((lo >= 112) & (hi - lo < 25) & (clear > 1)).astype(np.uint8)
    actual = rtx_goal_mask(im, clear)
    np.testing.assert_array_equal(actual, reference)
    return actual


def episode(model, setup, goal, n):
    import numpy as np
    from src import simv4_rgb as rgb

    directory = ARCHIVE / f"episode-{n:02d}"
    meta = read(directory / "result.json")
    trajectory = [json.loads(x) for x in (directory / "trajectory.jsonl").read_bytes().splitlines()]
    h = int(meta["handoff"])
    if len(trajectory) != meta["frames"] or not 0 <= h < len(trajectory):
        raise ValueError("Нет контрольного кадра передачи")
    xy = np.asarray(trajectory[h]["center_m"][:2])
    yaw = float(meta["reset"][2])
    scan = scan_ids(trajectory, h)
    # У следующей партии другая цель измерения. Квадрат остаётся на месте до конца эпизода.
    late = np.linspace(h, len(trajectory) - 1, 9).round().astype(int).tolist()
    frames = list(frames_at(directory / "wrist.rgb", trajectory, scan, True))
    obj, white = rgb.measurements(model, frames, setup["wrist"], rgb.load())
    single = [o for o in obj if o["frame"] == len(scan) - 1]
    result = dict(
        id=n,
        scan=scan,
        handoff=h,
        object_handoff=object_eval(single, xy, yaw),
        object_search=object_eval(obj, xy, yaw),
        target_search=target_eval(white, goal),
    )
    table = rgb.load()
    result["light_search"] = target_eval(
        [
            (light_mask(im, table["clearance"]), cam)
            for (_, im), (_, cam) in zip(frames, white, strict=True)
        ],
        goal,
    )
    del frames, obj, single, white
    guard()
    # Здесь отрабатывает только детектор цели, после handoff фигурка может двигаться.
    extra = []
    alt = []
    for q, im in frames_at(directory / "wrist.rgb", trajectory, late, False):
        camera = rgb._camera(model, q, setup["wrist"])
        code = table["lookup"][rgb.indices(im)]
        extra.append((((code == 255) & (table["clearance"] > 1)).astype(np.uint8), camera))
        alt.append((light_mask(im, table["clearance"]), camera))
    result["target_late"] = target_eval(extra, goal)
    result["light_late"] = target_eval(alt, goal)
    return result


def stats(rows):
    import numpy as np

    def dist(group):
        hits = [x["mm"] for x in group if "mm" in x]
        report = dict(n=len(group), found=len(hits), under5mm=sum(d < 5 for d in hits))
        if hits:
            report["p50_p90_max_mm"] = np.percentile(hits, [50, 90, 100]).round(3).tolist()
            report["median_xy_mm"] = (
                np.median([x["xy_mm"] for x in group if "mm" in x], axis=0).round(3).tolist()
            )
        angles = [
            x["reset_yaw_delta_mod180_deg"] for x in group if "reset_yaw_delta_mod180_deg" in x
        ]
        if angles:
            report["approx_p50_p90_deg"] = np.percentile(angles, [50, 90]).round(2).tolist()
        return report

    output = {}
    for stage in ("object_handoff", "object_search"):
        output[stage] = {name: dist([r[stage][name] for r in rows]) for name in ("rgb", "multi")}
        output[stage]["support_side"] = [r[stage]["multi"].get("side") for r in rows]
    for stage in ("target_search", "target_late", "light_search", "light_late"):
        possible = [r[stage] for r in rows if r[stage]["fov_pixels"] >= 1300]
        output[stage] = dict(
            all=dist([r[stage] for r in rows]),
            coverage_ge1300=dist(possible),
            median_fov_px=float(np.median([r[stage]["fov_pixels"] for r in rows])),
            median_white_px=float(np.median([r[stage]["white_pixels"] for r in rows])),
        )
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=20, choices=range(1, 21))
    parser.add_argument("--details", action="store_true")
    parser.add_argument(
        "--json", action="store_true", help="Только JSON в stdout для сохранения в файл"
    )
    args = parser.parse_args()
    print("RESERVE", guard(), file=sys.stderr, flush=True)
    if not JOINTS.is_file():
        raise FileNotFoundError("Нужно существующее описание звеньев без загрузки USD")
    from simv4_rgb_data import Calibration
    from src.simv4_cases import CELL, SETUP

    model = Calibration(JOINTS)
    setup = read(ARCHIVE / "run.json")["setup"]
    if setup["wrist"] != SETUP["wrist"]:
        raise ValueError("Историческая камера имеет другую калибровку")
    result = []
    for i in range(1, args.count + 1):
        guard()
        row = episode(model, setup, CELL["goal_center_xy_m"], i)
        result.append(row)
        if args.details and not args.json:
            print(json.dumps(row, ensure_ascii=False))
    if {"torch", "isaaclab", "pxr", "omni"} & sys.modules.keys():
        raise RuntimeError("Тяжёлый импорт в диагностике")
    files = [
        ARCHIVE / "run.json",
        JOINTS,
        Path(__file__),
        ROOT / "src/simv4_rgb.py",
        ROOT / "src/simv4_multiface.py",
        ROOT / "src/simv4_wrist.py",
        ROOT / "experiments/rabbit-sim-v4-rgb/weights.npz",
        ROOT / "experiments/rabbit-sim-v4-multiface/weights.npz",
    ]
    report = dict(
        schema="simv4-archive-v1",
        archive=ARCHIVE.relative_to(ROOT).as_posix(),
        n=len(result),
        light=setup["light_intensity"],
        current_light=SETUP["light_intensity"],
        goal_xy_m=CELL["goal_center_xy_m"],
        memory=guard(),
        **stats(result),
    )
    if args.json:
        report["sha256"] = {
            p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in files
        }
        if args.details:
            report["episodes"] = result
        print(json.dumps(report, ensure_ascii=True, allow_nan=False, indent=2))
    else:
        print("ARCHIVE_RTX", json.dumps(report, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
