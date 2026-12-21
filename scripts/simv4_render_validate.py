"""Сверка CPU-проекции с историческими RGB, без подключения к Isaac и железу."""

from __future__ import annotations
from pathlib import Path
import argparse
import json
import math
import os
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.append(str(ROOT / ".cache/simv4-extra"))
os.environ.setdefault("PXR_WORK_THREAD_LIMIT", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import minimize_scalar
from PIL import Image
from so101_kinematics import SO101Kinematics
from src.simv4_render import LABELS, Renderer, rotation_wxyz
from src.rabbit_placement import estimate

RUN = ROOT / "outputs/sim/vla-ir9vav0j"
OUT = ROOT / "outputs/rabbit-sim-v4-render"
REST = rotation_wxyz(
    [0.7827087640762329, -0.5628934502601624, -0.19045279920101166, -0.18505577743053436]
)
SETUP = json.loads((ROOT / "configs/sim_rabbit_vla_smooth.json").read_bytes())
CELL = json.loads((ROOT / "configs/sim_workcell.json").read_bytes())
GOAL, TABLE = CELL["goal_center_xy_m"], CELL["table_surface_z_m"]


def pose_for_center(hull, center, yaw):
    """Centered *collision AABB*, exactly the center convention used in so101_vla_task.py."""
    rot = Rotation.from_euler("z", yaw).as_matrix() @ REST
    points = hull @ rot.T
    translation = np.asarray(center) - (points.min(0) + points.max(0)) * 0.5
    quat = np.roll(Rotation.from_matrix(rot).as_quat(), 1)
    return np.r_[translation, quat]


def _iou(a, b):
    return float(np.count_nonzero(a & b) / max(np.count_nonzero(a | b), 1))


def _chroma(img):
    x = img.astype(np.int16)
    return ((x[..., 0] - x[..., 2] > 14) & (x[..., 0] > 54) & (x[..., 1] - x[..., 2] > 10)) | (
        (x[..., 2] - x[..., 0] > 10) & (x[..., 2] > 37)
    )


def reference(i):
    d = RUN / f"episode-{i:02d}"
    r = json.loads((d / "result.json").read_bytes())
    h = r["handoff"]
    obs = json.loads((d / "trajectory.jsonl").read_bytes().splitlines()[h])
    wrist = np.memmap(d / "wrist.rgb", mode="r", dtype="u1").reshape(-1, 480, 640, 3)
    if len(wrist) != r["frames"]:
        raise ValueError(d)
    import hashlib

    if hashlib.sha256(wrist[h]).hexdigest() != obs["yolo_rgb_sha256"]:
        raise ValueError("camera hash mismatch")
    return r, obs, wrist[h].copy()


def match(renderer, i, fit, reference_only=False, prefix=""):
    r, obs, wrist = reference(i)
    q = np.array(obs["q_rad"])
    center = np.array(r["initial"])
    frame = r["handoff"]
    box = max(obs["boxes"], key=lambda b: b[4])
    if reference_only:
        return dict(
            episode=i,
            frame=frame,
            q_rad=q.tolist(),
            center_m=center.tolist(),
            bbox=box,
            reset=r["reset"],
        )
    x0, y0 = np.maximum(0, np.array(box[:2], int) - 10)
    x1, y1 = np.minimum([640, 480], np.array(box[2:4], int) + 10)
    crop = np.s_[y0:y1, x0:x1]
    target = wrist[crop].astype(np.float32)

    def loss(yaw):
        pose = pose_for_center(renderer.hull, center, yaw)
        pic = renderer.wrist(q, pose, GOAL)
        return float(np.mean(np.abs(pic[crop] - target)))

    nominal = r["reset"][2]
    initial_loss = loss(nominal)
    if fit:
        # Исторический trace сохраняет центр после оседания, но не кватернион.
        # Меняем только недоступный угол, для диагностики, не для обучения или зачёта.
        fitted = minimize_scalar(
            loss,
            method="bounded",
            bounds=(nominal - 0.35, nominal + 0.35),
            options={"xatol": 0.0008, "maxiter": 18},
        )
        nominal = float(fitted.x)
    pose = pose_for_center(renderer.hull, center, nominal)
    img, labels, depth = renderer.debug(q, pose, GOAL)
    est = None
    try:
        est = estimate(renderer.model, q, img, box, SETUP["wrist"], TABLE)
    except ValueError:
        pass
    pix = {}
    diff = np.abs(img.astype(np.float32) - wrist)
    for name, v in LABELS.items():
        m = labels == v
        if not np.any(m):
            continue
        pix[name] = dict(
            count=int(m.sum()),
            mae=float(diff[m].mean()),
            orig=wrist[m].mean(0).tolist(),
            rendered=img[m].mean(0).tolist(),
        )
    result = dict(
        episode=i,
        frame=frame,
        q_rad=q.tolist(),
        center_m=center.tolist(),
        pose_wxyz=pose.tolist(),
        bbox=box,
        reset_yaw=r["reset"][2],
        recovered_yaw=nominal,
        yaw_fitted=fit,
        overall_mae=float(diff.mean()),
        crop_mae=float(diff[crop].mean()),
        crop_mae_before_yaw=initial_loss,
        chroma_iou=_iou(_chroma(wrist[crop]), _chroma(img[crop])),
        anchor_iou=_iou(
            (wrist[..., 1] > 142) & (wrist[..., 1] < 170),
            (labels == LABELS["link"]) | (labels == LABELS["goal"]),
        ),
        pixel_metrics=pix,
        reference_estimate=r["correction"]["estimate"],
        cpu_estimate=est,
    )
    if est:
        result.update(
            center_error_mm=float(1000 * np.linalg.norm(np.subtract(est["xy"], center[:2]))),
            center_vs_rtx_mm=float(
                1000 * np.linalg.norm(np.subtract(est["xy"], r["correction"]["estimate"]["xy"]))
            ),
        )
    Image.fromarray(img).save(OUT / f"{prefix}cpu{i}.png")
    Image.fromarray(np.column_stack([wrist, img])).resize((960, 360)).save(
        OUT / f"{prefix}pair{i}.png"
    )
    if i in (1, 2, 12):
        Image.fromarray(renderer.side(q, pose, GOAL)).save(OUT / f"{prefix}cpu-side{i}.png")
        Image.fromarray(renderer.top(q, pose, GOAL)).save(OUT / f"{prefix}cpu-top{i}.png")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, nargs="+", default=list(range(1, 21)))
    parser.add_argument("--fit-yaw", action="store_true")
    parser.add_argument("--reference-only", action="store_true")
    parser.add_argument("--bench", type=int, default=60)
    parser.add_argument("--fast", action="store_true", help="Use compiled AVX2 variant")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    renderer = None if args.reference_only else Renderer(SO101Kinematics(), SETUP, fast=args.fast)
    rows = []
    prefix = ("fast-" if args.fast else "") + ("" if args.fit_yaw else "nominal-")
    for i in args.episodes:
        row = match(renderer, i, args.fit_yaw, args.reference_only, prefix)
        rows.append(row)
        if renderer is not None:
            print(
                i,
                *(
                    f"{row.get(k, math.nan):.3f}"
                    for k in (
                        "crop_mae_before_yaw",
                        "crop_mae",
                        "chroma_iou",
                        "anchor_iou",
                        "center_vs_rtx_mm",
                    )
                ),
                flush=True,
            )
    report = dict(source=RUN.relative_to(ROOT).as_posix(), episodes=rows, fast=args.fast)
    if args.bench and renderer is not None:
        for view in ("wrist", "side", "top"):
            call = getattr(renderer, view)
            ms = []
            for i in range(args.bench + 3):
                r = rows[i % len(rows)]
                t = perf_counter()
                call(r["q_rad"], r["pose_wxyz"], GOAL)
                ms.append((perf_counter() - t) * 1000)
            report[f"{view}_ms"] = dict(
                n=args.bench, median=float(np.median(ms[3:])), p95=float(np.quantile(ms[3:], 0.95))
            )
            print(view, report[f"{view}_ms"], flush=True)
    filename = (
        "reference.json"
        if args.reference_only
        else "validation.json"
        if args.fit_yaw
        else "nominal.json"
    )
    if args.fast:
        filename = "fast-" + filename
    (OUT / filename).write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main()
