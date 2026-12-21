"""Демонстрации для обучения SmolVLA ключевым позам. Метки из офлайн-учителя."""

import sys
import argparse
import time
import hashlib
import numpy as np
from simv4_budget import ROOT, OUT, check

sys.path.insert(0, str(ROOT))
from src.simv4_cases import SETUP, CELL, cases, save, reset_pose, labels, fingerprint
from src.simv4_wrist import _project, _camera
from src.simv4_render import Renderer
from src.simv4_features import spatial
from simv4_teacher import anchors
from so101_kinematics import SO101Kinematics


def nearest(point, z, cams):
    uv = np.stack([_project(np.r_[np.array(point) * 1000, z], cam) for cam in cams])
    return np.argmin(((uv - [188.0, 234.0]) ** 2 * [1.35, 1.0]).sum(1))


def build(name, records, profile, folder, shard=32):
    import cv2

    cv2.setNumThreads(1)
    model = SO101Kinematics()
    render = Renderer(model, SETUP)
    qs = np.load(OUT / "scan01/vision-000000.npz")["q"]
    cams = [_camera(model, q, SETUP["wrist"]) for q in qs]
    pose = np.stack([reset_pose(c) for c in records])
    pose[:, 2] -= 0.001
    xy, a = labels(pose)
    goal = np.asarray([c["goal"] for c in records])
    x = spatial(xy, a, goal)
    y, valid = anchors(x, **profile)
    print(
        "RANGE",
        name,
        len(records),
        int(valid.sum()),
        np.rad2deg(y).min((0, 1)).round(2),
        np.rad2deg(y).max((0, 1)).round(2),
        flush=True,
    )
    assert np.isfinite(x).all() and np.isfinite(y).all()
    folder.mkdir(exist_ok=True, parents=True)
    save(
        folder / (name + "-scenes.json"),
        dict(
            name=name,
            source="sim",
            cases=records,
            sha256=fingerprint(records),
            profile=profile,
            render="CPU USD wrist, 640x480 RGB to 320x240 INTER_AREA",
            cameras=qs.tolist(),
            teacher="simv4_teacher.anchors",
            hz=30,
            joint_contract="USD radians absolute; gripper radians",
            pose_adjustment_z_m=-0.001,
        ),
    )
    t = time.perf_counter()
    hashes = []
    for n0 in range(0, len(records), shard):
        n1 = min(n0 + shard, len(records))
        dest = folder / f"{name}-{n0 // shard:05d}.npz"
        if not dest.exists():
            rgb = np.empty((n1 - n0, 2, 240, 320, 3), np.uint8)
            q = np.empty((n1 - n0, 2, 6), np.float32)
            for i in range(n0, n1):
                ids = nearest(xy[i], 18.0, cams), nearest(goal[i], 0.6, cams)
                for role, j in enumerate(ids):
                    im = render.wrist(qs[j], pose[i], goal[i])
                    rgb[i - n0, role] = cv2.resize(im, (320, 240), interpolation=cv2.INTER_AREA)
                    q[i - n0, role] = qs[j]
            temp = dest.with_suffix(".tmp")
            with temp.open("wb") as f:
                np.savez(
                    f,
                    rgb=rgb,
                    q=q,
                    features=x[n0:n1].astype("f"),
                    keys=y[n0:n1].astype("f"),
                    seed=np.array([c["seed"] for c in records[n0:n1]]),
                    valid=valid[n0:n1],
                )
            temp.replace(dest)
        with dest.open("rb") as f:
            hashes.append(dict(name=dest.name, sha256=hashlib.file_digest(f, "sha256").hexdigest()))
        if n0 % (8 * shard) == 0:
            print("SHARD", name, n1, round(time.perf_counter() - t, 2), flush=True)
    return dict(count=len(records), valid=int(valid.sum()), hashes=hashes)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", default="keyset1")
    p.add_argument("--count", type=int, default=6144)
    p.add_argument("--validation", type=int, default=384)
    args = p.parse_args()
    check(1600, 0, 6000)
    out = OUT / args.run
    if out.exists():
        raise FileExistsError(out)
    spec = {}
    split = dict(val=cases("vision", args.validation, begin=1000), train=cases("train", args.count))
    assert not {c["seed"] for c in split["train"]} & {c["seed"] for c in split["val"]}
    datasets = {k: build(k, rows, spec, out) for k, rows in split.items()}
    save(
        out / "index.json",
        dict(schema=1, sets=datasets, profile=spec, task=CELL["task_instruction"]),
    )


if __name__ == "__main__":
    main()
