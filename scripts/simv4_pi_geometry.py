"""Независимый расчёт наблюдаемых координат по одной wrist RGB и измеренным углам.

Скрипту нужны SciPy и pxr. Вызовов обратной кинематики, физики и драйвера нет.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

os.environ.update(
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    CUDA_VISIBLE_DEVICES="",
    PXR_WORK_THREAD_LIMIT="2",
)
import numpy as np
import psutil

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/rabbit-sim-v4-pi"
sys.path.insert(0, str(ROOT))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def source(path):
    if path:
        with np.load(path, allow_pickle=False) as data:
            for uid, q, rgb in zip(data["uid"], data["q_rad"], data["rgb"], strict=True):
                yield str(uid), q, rgb
    else:
        folder = OUT / "sim-key"
        for record in json.loads((folder / "manifest.json").read_bytes())["samples"]:
            p = folder / record["file"]
            if digest(p) != record["sha256"]:
                raise ValueError("Вход изменился")
            with np.load(p, allow_pickle=False) as data:
                yield record["uid"], data["q_rad"], data["rgb"]


def estimate(model, q, rgb, wrist):
    from src.rabbit_placement import estimate as locate

    if (
        q.shape != (6,)
        or not np.isfinite(q).all()
        or rgb.shape != (480, 640, 3)
        or rgb.dtype != np.uint8
    ):
        raise ValueError("Неверная поза или изображение")
    try:
        obs = locate(model, q, rgb, [0, 0, 640, 480], wrist, 0.720)
    except ValueError as err:
        if str(err) not in ("unreliable_pose", "color_missing", "invalid_ray"):
            raise
        return np.zeros(3, dtype=float), str(err)
    return np.asarray([*obs["xy"], obs["angle"]]), "ok"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if bool(args.input) != bool(args.output):
        parser.error("Для внешней серии нужны --input и --output")
    if psutil.virtual_memory().available < 3_000_000_000:
        raise MemoryError("Недостаточно RAM для USD")
    from so101_kinematics import SO101Kinematics

    model = SO101Kinematics()
    config_path = OUT / "sim-key" / "manifest.json"
    wrist = json.loads(config_path.read_bytes())["config"]["wrist"]
    dest = args.output or OUT / "spatial" / "observations.npz"
    if dest == args.input or not dest.resolve().is_relative_to(OUT):
        raise ValueError("Вывод должен быть внутри эксперимента")
    dest.parent.mkdir(parents=True, exist_ok=True)
    uids, poses, statuses, timings, hashes = [], [], [], [], []
    for uid, q, rgb in source(args.input):
        start = time.perf_counter()
        pose, status = estimate(model, q, rgb, wrist)
        timings.append(time.perf_counter() - start)
        uids.append(uid)
        hashes.append(hashlib.sha256(rgb.tobytes()).hexdigest())
        poses.append(pose)
        statuses.append(status)
    np.savez(
        dest,
        uid=np.array(uids),
        raw=np.array(poses),
        status=np.array(statuses),
        rgb_sha256=np.array(hashes),
        seconds=np.array(timings),
    )
    report = dict(
        method="RGB_color_centroids_full_frame_camera_projection",
        source_sha256=digest(args.input or config_path),
        wrist=wrist,
        calibrated_table_z_m=0.72,
        frames=len(uids),
        n_ok=statuses.count("ok"),
        failures=[
            dict(index=i, uid=uid, reason=status)
            for i, (uid, status) in enumerate(zip(uids, statuses))
            if status != "ok"
        ],
        output_sha256=digest(dest),
        median_frame_ms=1000 * np.median(timings),
        peak_rss_mib=psutil.Process().memory_info().peak_wset / 2**20,
    )
    report["sha256"] = {
        p.relative_to(ROOT).as_posix(): digest(p)
        for p in [
            Path(__file__).resolve(),
            ROOT / "scripts/so101_kinematics.py",
            ROOT / "src/rabbit_placement.py",
            ROOT / "sim/so101_pick_place.usda",
        ]
    }
    dest.with_suffix(".json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf8"
    )
    print(
        "MEASURED",
        report["n_ok"],
        "/",
        len(uids),
        round(report["median_frame_ms"], 2),
        "ms",
        round(report["peak_rss_mib"], 1),
        "MiB",
    )


if __name__ == "__main__":
    main()
