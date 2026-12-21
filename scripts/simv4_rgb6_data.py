"""Новая обучающая синтетика, позы опоры выводятся из устойчивости плоских граней."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.append(str(ROOT / ".cache/simv4-extra"))
for name in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "TBB_NUM_THREADS",
    "PXR_WORK_THREAD_LIMIT",
):
    os.environ[name] = "1"
os.environ.update(CUDA_VISIBLE_DEVICES="-1", SIMV4_RTX_WHITE="0")

from simv4_rgb_data import Calibration, guard, PROCESS, Renderer, SETUP, sha, save, fingerprint
from simv4_multiface_data import place
from src.simv4_cases import EXP, CELL, hull
from src import simv4_rgb as rgb
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
import numpy as np
import psutil

OUT = ROOT / "outputs/rabbit-sim-v4-rgb6"
CAL = ROOT / "outputs/rabbit-sim-v4-rgb/joints.json"
SEEDS = {"train": 76_000_000, "dev": 77_000_000}
BLOCK = 64


def budget(start=False):
    used, peak, ram, commit = guard()
    if commit < (2100 if start else 1960) or ram < 2400:
        raise RuntimeError(f"Недостаточный резерв памяти RAM {ram}, commit {commit} МиБ")
    return dict(private=used, peak=peak, ram=ram, commit=commit)


def start():
    print("BUDGET", budget(True), flush=True)
    usage = psutil.cpu_percent(0.1, percpu=True)
    PROCESS.cpu_affinity([min(PROCESS.cpu_affinity(), key=usage.__getitem__)])
    if not CAL.is_file():
        raise FileNotFoundError(CAL)


def directory(name):
    if not re.fullmatch("[a-zA-Z0-9_-]+", name):
        raise ValueError("Нужно простое имя эксперимента")
    return OUT / name


def supports():
    # Только при синтезе. В USD центр масс находится в начале координат тела.
    xyz = hull()
    shape = ConvexHull(xyz)
    old = json.loads((EXP / "supports.json").read_bytes())["templates"]
    known = np.asarray([k["normal"] for k in old])
    found = []
    for facet, plane in zip(shape.simplices, shape.equations, strict=True):
        n = -plane[:3]
        p = (xyz @ n).min() * n
        a, b, c = xyz[facet]
        uv = np.linalg.lstsq(np.stack([b - a, c - a], axis=1), p - a, rcond=None)[0]
        height = np.ptp(xyz @ n)
        if min(uv[0], uv[1], 1.0 - uv.sum()) < 0 or height > 0.041:
            continue
        nearest = int(np.argmax(known @ n))
        label = old[nearest]["group"] if known[nearest] @ n >= np.cos(np.deg2rad(5.0)) else 3
        found.append(
            dict(
                normal=n.tolist(), facet=sorted(facet.tolist()), height_m=float(height), group=label
            )
        )
    found.sort(key=lambda x: (x["group"], x["normal"][0]))
    if len(found) != 6 or [f["group"] for f in found] != [0, 1, 2, 3, 3, 3]:
        raise ValueError("Изменены геометрия или прежняя классификация")
    for i, s in enumerate(found):
        s["group"] = i
    return found


def synth(seed, normal):
    rng = np.random.default_rng(seed)
    n = np.asarray(normal)
    x = np.cross([0.0, 0.0, 1.0], n)
    x /= np.linalg.norm(x)
    # Небольшое отклонение от идеальной грани при оседании в физике.
    tilt = rng.normal(0.0, 0.50, 2)
    basis = Rotation.from_rotvec(np.deg2rad(np.r_[tilt, 0.0])).as_matrix() @ np.stack(
        [x, np.cross(n, x), n]
    )
    mat, half = np.array(CELL["mat_center_xy_m"]), np.asarray(CELL["mat_size_xy_m"]) / 2
    yaw = rng.uniform(-np.pi, np.pi)
    xy = mat + rng.uniform(-1, 1, 2) * (half - 0.038)
    for _ in range(10000):
        goal = mat + rng.uniform(-1, 1, 2) * (half - 0.040)
        if np.linalg.norm(xy - goal) >= 0.085:
            break
    else:
        raise ValueError("Нет свободного положения цели")
    item = dict(start=xy, yaw=yaw, goal=goal)
    pose, ref = place(item, basis)
    return pose, goal, ref


def plan(split, per):
    if not 64 <= per <= 4096 or per % 32:
        raise ValueError("Число сцен на опору от 64 до 4096, кратно 32")
    first, n = SEEDS[split], 6 * per
    used = set()
    for file in (ROOT / "outputs/rabbit-sim-v4").glob("*/train-scenes.json"):
        used.update(map(int, re.findall(rb'"seed"\s*:\s*(\d+)', file.read_bytes())))
    if used.intersection(range(first, first + n)):
        raise ValueError("Повтор обучающих seed")
    files = [
        Path(__file__),
        ROOT / "scripts/simv4_multiface_data.py",
        ROOT / "scripts/simv4_rgb_data.py",
        ROOT / "src/simv4_rgb.py",
        ROOT / "src/simv4_cases.py",
        ROOT / "src/simv4_render.py",
        CAL,
        ROOT / ".cache/simv4-render/scene.npz",
        ROOT / ".cache/simv4-render/raster_fast.dll",
        EXP / "supports.json",
        EXP / "hull.json",
        ROOT / "sim/workcell.usda",
        ROOT / "configs/sim_rabbit_vla_smooth.json",
        rgb.DEFAULT,
    ]
    return dict(
        split=split,
        per=per,
        n=n,
        first=first,
        last=first + n - 1,
        templates=supports(),
        block=BLOCK,
        tilt_sigma_deg=0.50,
        camera_sigma_deg=[0.6, 1.2, 1.5, 1.2, 0.65, 0.2],
        numpy=np.__version__,
        files={p.relative_to(ROOT).as_posix(): sha(p) for p in files},
    )


def collect(name, split, per):
    spec = plan(split, per)
    stamp = fingerprint(spec)
    dest = directory(name) / split
    dest.mkdir(parents=True, exist_ok=True)
    meta = dest / "plan.json"
    if not meta.exists():
        save(meta, spec)
    if json.loads(meta.read_bytes()) != spec:
        raise ValueError("Изменились параметры сбора")
    model = Calibration(CAL)
    render = Renderer(model, SETUP, fast=True, cache_views=9)
    table = rgb.load()
    paths, wall, t0 = {}, 0.0, perf_counter()
    n = spec["n"]
    print("START", split, n, stamp, budget(), flush=True)
    for left in range(0, n, BLOCK):
        block = dest / f"{left:06}.npz"
        if not block.exists():
            begin = perf_counter()
            payload = dict(
                x=np.full((BLOCK, 9, 60), np.nan, np.float32),
                v=np.full((BLOCK, 9, 6), np.nan, np.float32),
                ref=np.zeros((BLOCK, 6)),
                groups=np.arange(left, left + BLOCK) % 6,
            )
            rng = np.random.default_rng(spec["first"] + left + 500_000)
            q = rgb.stations() + np.deg2rad(rng.standard_normal((9, 6)) * spec["camera_sigma_deg"])
            for j, group in enumerate(payload["groups"]):
                if j % 8 == 0:
                    budget()
                pose, goal, payload["ref"][j] = synth(
                    spec["first"] + left + j, spec["templates"][group]["normal"]
                )
                frames = [(u, render.wrist(u, pose, goal)) for u in q]
                obs, white = rgb.measurements(model, frames, SETUP["wrist"], table)
                if obs:
                    idx = [o["frame"] for o in obs]
                    payload["x"][j, idx], payload["v"][j, idx] = rgb.pack(obs)
                del frames, obs, white
            tmp = block.with_suffix(".partial.npz")
            np.savez(
                tmp, stamp=stamp, first=spec["first"] + left, wall=perf_counter() - begin, **payload
            )
            tmp.replace(block)
        with np.load(block, allow_pickle=False) as disk:
            if str(disk["stamp"]) != stamp or int(disk["first"]) != spec["first"] + left:
                raise ValueError("Не совпадают метки блока")
            wall += float(disk["wall"])
        paths[block.name] = sha(block)
        done = left + BLOCK
        if done == BLOCK or done % 256 == 0 or done == n:
            print(
                "BLOCK",
                done,
                n,
                round(wall, 2),
                "ETA",
                round((n - done) * wall / done, 1),
                budget(),
                flush=True,
            )
    report = dict(**spec, sha256=stamp, blocks=paths, wall=wall, cmd=sys.argv[1:])
    if not (dest / "index.json").exists():
        save(dest / "index.json", report)
    print("COLLECTED", split, n, round(perf_counter() - t0, 2), budget(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", default="first")
    p.add_argument("--per", type=int, default=1024)
    p.add_argument("--split", choices=SEEDS, default="train")
    a = p.parse_args()
    start()
    collect(a.name, a.split, a.per)
