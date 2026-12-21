"""Учебные опорные позы вблизи плеча. Снимки независимого подтверждения не используются."""

import json
import os
import argparse
import sys
from pathlib import Path
import numpy as np
from simv4_budget import ROOT, OUT, check

sys.path.insert(0, str(ROOT))
os.environ.setdefault("PXR_WORK_THREAD_LIMIT", "2")
from src.simv4_cases import save, EXP, CELL, SETUP, fingerprint, labels
from src.simv4_manifest import digest
from src.simv4_features import spatial
from src.simv4_intent import encode


def read(p):
    return json.loads(p.read_bytes())


def build(a):
    check(2310, 0, 1024, commit=2350)
    import cv2

    cv2.setNumThreads(1)
    from so101_kinematics import SO101Kinematics
    from src.simv4_render import Renderer
    from simv4_data import nearest
    from src.simv4_wrist import _camera

    profile = read(EXP / "inner_train.json")
    poses = OUT / "inner_train/train_poses.npz"
    out = OUT / a.data
    out.mkdir(exist_ok=False)
    model = SO101Kinematics()
    renderer = Renderer(model, SETUP, fast=True)
    with np.load(OUT / "scan01/vision-000000.npz") as z:
        qs = z["q"]
    cams = [_camera(model, j, SETUP["wrist"]) for j in qs]
    rows = []
    with np.load(poses) as z:
        motion = z["pose_wxyz"]
        goals = z["goal_xy"]
        seed = z["seed"]
        features = z["f"]
        keys = z["keys"]
        modes = z["mode"]
    assert len(seed) == len(set(seed.tolist())) and sorted(seed.tolist()) == sorted(
        profile["fit_seeds"]
    )
    assert not set(seed) & set(profile["confirm"]["seeds"])
    xy, angles = labels(motion)
    assert np.allclose(features, spatial(xy, angles, goals), atol=1e-6)
    data = []
    for i, s in enumerate(seed):
        candidates = nearest(xy[i], 18.0, cams), nearest(goals[i], 0.6, cams)
        img = []
        states = []
        for cam in candidates:
            rgb = renderer.wrist(qs[cam], motion[i], goals[i])
            img.append(cv2.resize(rgb, (320, 240), interpolation=cv2.INTER_AREA))
            states.append(qs[cam])
        data.append((img, states))
        rows.append(
            dict(
                id="inner-" + str(s),
                seed=int(s),
                source="sim",
                start=xy[i].tolist(),
                goal=goals[i].tolist(),
                pose_wxyz=motion[i].tolist(),
                mode=int(modes[i]),
                task=CELL["task_instruction"],
            )
        )
    rgb, q = map(np.asarray, zip(*data))
    file = out / "train-00000.npz"
    np.savez(
        file,
        rgb=rgb,
        q=q.astype("f"),
        features=features.astype("f"),
        keys=keys.astype("f"),
        seed=seed,
        valid=np.ones(len(seed), dtype=bool),
    )
    save(
        out / "train-scenes.json", dict(cases=rows, sha256=fingerprint(rows), source=digest(poses))
    )
    save(
        out / "index.json",
        dict(
            sets=dict(
                train=dict(count=len(rows), hashes=[dict(name=file.name, sha256=digest(file))])
            ),
            profile_sha256=digest(EXP / "inner_train.json"),
            cmd=sys.argv[1:],
        ),
    )
    print("EXTRA", len(rows), np.bincount(modes), rgb.shape)


def pack(a):
    check(2800, 0, 1024, commit=2510)
    from simv4_inner_train import inner_anchors
    from safetensors import safe_open
    from safetensors.numpy import save_file

    d = OUT / a.run
    d.mkdir(exist_ok=False)
    profile = read(EXP / "inner_train.json")
    assert profile["enabled"]
    used = set()
    spec = dict(
        schema="simv4-key-4",
        parent=a.base,
        sets={},
        task=CELL["task_instruction"],
        profile=digest(EXP / "inner_train.json"),
        cmd=sys.argv[1:],
        sources={
            p.name: digest(p)
            for p in [
                Path(__file__),
                ROOT / "src/simv4_inner.py",
                ROOT / "scripts/simv4_inner_train.py",
                ROOT / "src/simv4_intent.py",
                ROOT / "scripts/simv4_teacher.py",
            ]
        },
    )
    for split in ("val", "train"):
        rows = []
        lists = []
        parents = []
        for folder in [a.base, a.data] if split == "train" else [a.base]:
            path = OUT / folder / (split + ".safetensors")
            parents.append([folder, digest(path)])
            with safe_open(str(path), framework="numpy") as f:
                x = {k: f.get_tensor(k) for k in f.keys()}
                source = f.metadata()["source"]
            meta = read(OUT / folder / (split + "-scenes.json"))
            assert np.array_equal(x["seed"], [c["seed"] for c in meta["cases"]])
            assert not set(x["seed"]) & used
            used.update(x["seed"])
            lists.append(x)
            rows.extend(meta["cases"])
        raw = {k: np.concatenate([x[k] for x in lists]) for k in lists[0].keys()}
        del lists
        f = raw["x"].astype(float).reshape(-1, 2, 3)
        y, mode = inner_anchors(f, profile)
        assert mode.shape == (len(rows),)
        assert np.isfinite(y).all()
        old = raw["y"].reshape(-1, 8, 6)
        np.testing.assert_allclose(old[mode == 0], y[mode == 0], atol=3.0e-6)
        if split == "train":
            assert np.array_equal(mode[-56:], [r["mode"] for r in rows[-56:]])
        raw["x"] = encode(f, mode, profile).astype("f").reshape(-1, 3)
        raw["y"] = y.reshape(-1, 4, 6).astype("f")
        dest = d / (split + ".safetensors")
        save_file(raw, str(dest), metadata=dict(source=source, schema=spec["schema"]))
        save(
            d / (split + "-scenes.json"),
            dict(name=split, source="sim", cases=rows, sha256=fingerprint(rows)),
        )
        spec["sets"][split] = dict(
            count=len(rows),
            sha256=digest(dest),
            parents=parents,
            scenes_sha256=fingerprint(rows),
            modes=np.bincount(mode, minlength=3).tolist(),
        )
        print(split, len(rows), spec["sets"][split]["modes"])
    assert not used & set(profile["confirm"]["seeds"])
    save(d / "index.json", spec)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--data", default="keyinner")
    ap.add_argument("--run", default="keyset4")
    ap.add_argument("--base", default="keyset3")
    a = ap.parse_args()
    if a.build:
        build(a)
    else:
        pack(a)
