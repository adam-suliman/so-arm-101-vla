"""Дополнительная проверка геометрии по старым обзорным кадрам vision с записанным кватернионом."""

from pathlib import Path
from hashlib import sha256
import json
import os
import sys
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.append(str(ROOT / ".cache/simv4-extra"))
os.environ.setdefault("PXR_WORK_THREAD_LIMIT", "2")
from so101_kinematics import SO101Kinematics
from src.simv4_render import Renderer
from simv4_render_validate import SETUP, OUT, _chroma, _iou

SOURCE = ROOT.parent / "nvidia-aspire/runs/isaac-batch/start-vision"
N = 96


def masks(rgb):
    # Измеряем на проекции полотна. Лицо и костюм дают только часть силуэта.
    # Один фиксированный набор порогов для исходного RTX и CPU.
    mat = rgb[110:402, 145:353]
    goal = (mat.min(2) > 130) & (np.ptp(mat, axis=2) < 12)
    return dict(goal=goal, chroma=_chroma(mat))


def compare(renderer, i):
    name = f"vision-{i:04d}"
    d = SOURCE / "sample" / name
    r = json.loads((d / "episode.json").read_bytes())
    if r["episode_id"] != name or r["camera"]["camera_view"] != "top" or r["source"] != "sim":
        raise ValueError(name)
    orig = np.asarray(Image.open(d / "initial.png").convert("RGB"))
    if orig.shape != (512, 512, 3) or sha256(orig).hexdigest() != r["initial_rgb_sha256"]:
        raise ValueError((name, "sha256 or resolution"))
    rgb = renderer.top(r["initial_joints_rad"], r["object_initial_pose"], r["goal_xy_m"])
    a, b = masks(orig), masks(rgb)
    row = dict(
        id=name,
        seed=r["seed"],
        raw_sha256=r["initial_rgb_sha256"],
        mae=float(np.abs(orig.astype(np.float32) - rgb).mean()),
    )
    for k in ("goal", "chroma"):
        if not a[k].any() or not b[k].any():
            raise ValueError((name, "empty mask", k))
        row[k + "_iou"] = _iou(a[k], b[k])
        row[k + "_center_error_px"] = float(
            np.linalg.norm(np.argwhere(a[k]).mean(0) - np.argwhere(b[k]).mean(0))
        )
    return row


if __name__ == "__main__":
    renderer = Renderer(SO101Kinematics(), SETUP, fast=True, cache_views=0)
    rows = [compare(renderer, i) for i in range(N)]
    stats = {}
    for k in ("mae", "goal_iou", "goal_center_error_px", "chroma_iou", "chroma_center_error_px"):
        a = np.array([r[k] for r in rows])
        stats[k] = dict(
            n=len(a),
            min=float(a.min()),
            median=float(np.median(a)),
            p95=float(np.quantile(a, 0.95)),
            max=float(a.max()),
        )
    report = dict(
        source=SOURCE.relative_to(ROOT.parent).as_posix(),
        camera="top",
        resolution=[512, 512],
        split="vision",
        cases=N,
        orientation_fitted=False,
        metrics=stats,
        episodes=rows,
    )
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "top-validation.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf8"
    )
    print(json.dumps(stats, indent=2))
