"""Обучающие RGB и разметка четырёх опорных точек. Только синтетические тренировочные сцены."""

from pathlib import Path
import json
import time
import sys
import argparse
import os
from simv4_budget import ROOT, OUT, check, free

sys.path.insert(0, str(ROOT))
os.environ.setdefault("PXR_WORK_THREAD_LIMIT", "2")


def generate(a):
    initial = check(2450, 0, 6200, commit=3310)
    import cv2
    import numpy as np
    from src.simv4_cases import (
        cases,
        reset_pose,
        vertices,
        labels,
        save,
        SETUP,
        CELL,
        fingerprint,
        TABLE,
    )
    from src.simv4_render import Renderer, LABELS
    from src.simv4_wrist import _camera, _project
    from src.simv4_manifest import digest
    from so101_kinematics import SO101Kinematics
    import psutil

    cv2.setNumThreads(1)
    proc = psutil.Process()
    model = SO101Kinematics()
    renderer = Renderer(model, SETUP, fast=True, cache_views=10)
    with np.load(OUT / "scan01/vision-000000.npz") as fp:
        nominal = fp["q"].astype(float)
    d = OUT / a.run
    d.mkdir(exist_ok=True)
    source = d / "meta.json"
    recipe = dict(
        version=1,
        args=dict(run=a.run, train=a.train, val=a.val, seed=a.seed),
        views=nominal.tolist(),
        script=digest(Path(__file__).resolve()),
        source="sim",
        size=[160, 120],
        scale=4,
        description="9 handheld views, 3 rabbit points at 17 mm and a target point at table height.",
    )
    if source.exists():
        assert json.loads(source.read_bytes()) == recipe
    else:
        save(source, recipe)
    datasets = {}
    for split, n, start in [("val", a.val, 300000), ("train", a.train, 200000)]:
        assert n % 32 == 0
        # Обычные, у самой кромки, и объекты, частично перекрывающие цель.
        data = (
            cases("train_anywhere", n * 3 // 4, start)
            + cases("train_flush", n // 8, start)
            + cases("train", n // 8, start)
        )
        for k, item in enumerate(data[-n // 8 :]):
            rng = np.random.default_rng(item["seed"])
            for _ in range(100):
                b = np.asarray(item["start"]) + rng.uniform(-0.06, 0.06, 2)
                if np.all(
                    abs(b - np.array(CELL["mat_center_xy_m"]))
                    < np.array(CELL["mat_size_xy_m"]) / 2 - 0.04
                ):
                    item["goal"] = b.tolist()
                    break
        np.random.default_rng(a.seed + start).shuffle(data)
        save(d / (split + "-scenes.json"), dict(cases=data, sha256=fingerprint(data)))
        init = time.perf_counter()
        files = []
        corners = np.array([[-40, -40], [-40, 40], [40, 40], [40, -40]], float)
        for s in range(0, n, 32):
            fname = d / (split + f"-{s // 32:04}.npz")
            if fname.exists() and not a.resume:
                raise FileExistsError(fname)
            if not fname.exists():
                if s % 128 == 0 and free().get("commit", 1e5) < 1670:
                    raise RuntimeError(
                        "Пауза перед следующим блоком по запасу commit. --resume продолжит."
                    )
                rng = np.random.default_rng(s + start + a.seed)
                sigma = 0.0 if s % 160 == 0 else rng.uniform(0.06, 0.4)
                q = nominal + np.deg2rad(sigma * rng.normal(size=(9, 6)))
                cams = [_camera(model, x, SETUP["wrist"]) for x in q]
                rgb = np.empty((32, 9, 120, 160, 3), np.uint8)
                point = np.empty((32, 9, 4, 2), np.float32)
                seg = np.empty((32, 9, 30, 40, 2), np.uint8)
                quality = np.empty((32, 9, 2), np.float32)
                world = np.empty((32, 4, 2), np.float32)
                for j, c in enumerate(data[s : s + 32]):
                    pose = reset_pose(c)
                    pose[2] -= 0.001
                    h = (vertices(pose)[0] - [0.0, 0.0, TABLE]) * 1000
                    center, angle = labels(pose)
                    xy = center[0] * 1000
                    goal = np.asarray(c["goal"]) * 1000
                    ang = angle[0]
                    if np.cos(ang - c["yaw"]) < 0:
                        ang += np.pi
                    vec = 22 * np.array([-np.sin(ang), np.cos(ang)])
                    world[j] = np.stack([xy, xy + vec, xy - vec, goal])
                    marks = np.column_stack([world[j], [17.0, 17.0, 17.0, 0.0]])
                    box = np.column_stack([goal + corners, np.zeros(4)])
                    for t, (camera, joints) in enumerate(zip(cams, q, strict=True)):
                        img, m, _ = renderer.debug(joints, pose, c["goal"])
                        rgb[j, t] = cv2.resize(img, (160, 120), interpolation=cv2.INTER_AREA)
                        uv = _project(marks, camera)
                        point[j, t] = (uv + 0.5) * 0.25 - 0.5
                        for role, (pts, code) in enumerate(
                            ((h, LABELS["rabbit"]), (box, LABELS["goal"]))
                        ):
                            poly = cv2.convexHull(_project(pts, camera).astype("f"))
                            denom = max(100.0, cv2.contourArea(poly))
                            mask = cv2.inRange(m, code, code)
                            seg[j, t, :, :, role] = cv2.resize(
                                mask, (40, 30), interpolation=cv2.INTER_AREA
                            )
                            quality[j, t, role] = min(1.0, cv2.countNonZero(mask) / denom)
                assert np.isfinite(point).all()
                tmp = fname.with_suffix(".tmp")
                with tmp.open("xb") as handle:
                    np.savez(
                        handle,
                        rgb=rgb,
                        q=q.astype("f"),
                        point=point,
                        seg=seg,
                        quality=quality,
                        world=world,
                        seed=np.array([r["seed"] for r in data[s : s + 32]]),
                    )
                tmp.replace(fname)
            files.append([fname.name, digest(fname)])
            if s % 512 == 0:
                print(
                    split,
                    s + 32,
                    round(time.perf_counter() - init, 2),
                    proc.memory_info().private // 2**20,
                    free(),
                    flush=True,
                )
        datasets[split] = dict(n=n, files=files, scene_hash=fingerprint(data))
    save(d / "index.json", dict(sets=datasets, initial=initial, recipe=recipe))
    print("DONE", d, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", default="marks1")
    p.add_argument("--train", type=int, default=8192)
    p.add_argument("--val", type=int, default=512)
    p.add_argument("--seed", type=int, default=804211)
    p.add_argument("--resume", action="store_true")
    generate(p.parse_args())
