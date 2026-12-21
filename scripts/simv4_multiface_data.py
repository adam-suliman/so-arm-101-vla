"""Сбор данных для нескольких положений покоя фигурки. Только train и vision."""

from __future__ import annotations

from simv4_rgb_data import (
    ROOT,
    Calibration,
    guard,
    PROCESS,
    scan,
    jitter,
    sha,
    cases,
    labels,
    Renderer,
    SETUP,
    save,
    fingerprint,
)
from src.simv4_cases import REST_WXYZ, TABLE, hull
from src import simv4_rgb
from scipy.spatial.transform import Rotation
import argparse
import json
from time import perf_counter
import psutil
import numpy as np


OUT = ROOT / "outputs/rabbit-sim-v4-multiface"
EXP = ROOT / "experiments/rabbit-sim-v4-multiface"
LOGS = ROOT / "outputs/rabbit-sim-v4"
RGB = ROOT / "outputs/rabbit-sim-v4-rgb"


def check(start=False):
    m = guard()
    if m[0] >= 181 or m[1] >= 198 or (start and m[3] < 1550):
        raise RuntimeError(f"Недостаточный резерв {m}")
    return m


def setup():
    print("BUDGET", check(True), flush=True)
    if hasattr(PROCESS, "cpu_affinity"):
        load = psutil.cpu_percent(0.1, percpu=True)
        PROCESS.cpu_affinity(sorted(PROCESS.cpu_affinity(), key=load.__getitem__)[:2])
    OUT.mkdir(parents=True, exist_ok=True)
    EXP.mkdir(parents=True, exist_ok=True)


def row_at(run, idx):
    with (LOGS / run / "episodes.jsonl").open(encoding="utf8") as f:
        for k, line in enumerate(f):
            if k == idx:
                return json.loads(line)
    raise ValueError("Нет указанной записи")


def initial_templates():
    # В данных наблюдаются три разновидности бокового положения. Последние две
    # отличаются наклоном всего на несколько градусов и относятся к одной группе.
    shapes = [("rest", REST_WXYZ, 0)]
    for k, group in ((1, 1), (18, 2)):
        r = row_at("feedback1", k)
        with np.load(LOGS / "feedback1" / (r["id"] + ".npz"), allow_pickle=False) as d:
            q = d["track"][r["eval_from"] - 1, 9:13]
        shapes.append(("feedback1/" + r["id"], q, group))
    extra = row_at("key2base", 88)
    shapes.append(("key2base/" + extra["id"], extra["after"][9:13], 2))
    result = []
    for name, q, group in shapes:
        # Убираем мировой азимут. Сохраняется только ориентация на опоре.
        rot = Rotation.from_quat(np.roll(q, -1)).as_matrix()
        n = rot[2]
        x = np.cross([0.0, 0.0, 1.0], n)
        x /= np.linalg.norm(x)
        basis = np.stack([x, np.cross(n, x), n])
        result.append(dict(source=name, group=group, basis=basis.tolist()))
    return result


def place(example, basis):
    yaw = example["yaw"]
    c, s = np.cos(yaw), np.sin(yaw)
    r = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ basis
    verts = hull() @ r.T
    offset = (verts.min(axis=0)[:2] + verts.max(axis=0)[:2]) * 0.5
    pose = np.r_[
        example["start"] - offset,
        TABLE - verts[:, 2].min(),
        np.roll(Rotation.from_matrix(r).as_quat(), 1),
    ]
    center, axis = labels(pose)
    theta = axis[0]
    if np.cos(theta - yaw) < 0:
        theta = simv4_rgb.wrap(theta + np.pi)
    return pose, np.r_[1000 * center[0], theta, yaw, 1000 * np.asarray(example["goal"])]


def collect(params):
    templates = initial_templates()
    for k, t in enumerate(templates):
        print("TEMPLATE", k, t["source"], np.round(t["basis"][2], 4), flush=True)
    count = params.count
    model = Calibration()
    render = Renderer(model, SETUP, fast=True, cache_views=9)
    table = simv4_rgb.load()
    base = scan()
    seq = cases(params.split, count, params.begin)
    path = OUT / (params.name + ".npz")
    partial = path.with_suffix(".partial.npz")
    payload = dict(
        x=np.full((count, 9, 60), np.nan, np.float32),
        views=np.full((count, 9, 6), np.nan, np.float32),
        ref=np.zeros((count, 6)),
        ids=np.zeros(count, np.int32),
        groups=np.zeros(count, np.int32),
        target=np.full((count, 3), np.nan),
    )
    stamp = fingerprint(
        dict(
            args=vars(params),
            templates=templates,
            seeds=fingerprint(seq),
            rgb=sha(simv4_rgb.DEFAULT),
            data=sha(ROOT / "src/simv4_rgb.py"),
        )
    )
    start = 0
    if partial.exists():
        with np.load(partial, allow_pickle=False) as z:
            if str(z["stamp"]) != stamp:
                raise ValueError("Несовместимый частичный результат")
            start = len(z["ref"])
            for name in payload:
                payload[name][:start] = z[name]
        print("RESUMED", start, check(), flush=True)

    def store(count_done):
        tmp = partial.with_suffix(".writing.npz")
        np.savez(tmp, stamp=stamp, **{k: v[:count_done] for k, v in payload.items()})
        tmp.replace(partial)

    t0 = perf_counter()
    for i in range(start, count):
        case = seq[i]
        idx = params.sides[i % len(params.sides)]
        t = templates[idx]
        payload["ids"][i] = idx
        payload["groups"][i] = t["group"]
        pose, payload["ref"][i] = place(case, np.asarray(t["basis"]))
        if i == start or i % params.batch == 0:
            q = jitter(base, seq[i - i % params.batch]["seed"], params.jitter)
        frames = [(s, render.wrist(s, pose, case["goal"])) for s in q]
        obs, gray = simv4_rgb.measurements(model, frames, SETUP["wrist"], table)
        if obs:
            loc = [o["frame"] for o in obs]
            features, views = simv4_rgb.pack(obs)
            payload["x"][i, loc] = features
            payload["views"][i, loc] = views
        if params.split == "vision":
            try:
                xy, frame, _ = simv4_rgb._target(gray)
                payload["target"][i] = [*xy, frame]
            except ValueError:
                pass
        del frames, obs, gray
        if (i + 1) % 8 == 0:
            try:
                memory = check()
            except RuntimeError:
                store(i + 1)
                raise
            if (i + 1) % 128 == 0:
                store(i + 1)
                print("COLLECT", i + 1, count, round(perf_counter() - t0, 1), memory, flush=True)
    store(count)
    partial.replace(path)
    valid = np.isfinite(payload["views"][:, :, 0])
    report = dict(
        args=vars(params),
        split=params.split,
        begin=params.begin,
        n=count,
        templates=templates,
        sha256=sha(path),
        rgb_sha256=sha(simv4_rgb.DEFAULT),
        examples_sha256=fingerprint(seq),
        detected=int(valid.any(axis=1).sum()),
        seconds_since_resume=perf_counter() - t0,
    )
    save(path.with_suffix(".json"), report)
    print("DONE", params.name, report["detected"], check(), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--name", required=True)
    ap.add_argument("--split", choices=("train", "vision"), default="train")
    ap.add_argument("--sides", type=int, nargs="+", required=True)
    ap.add_argument("--begin", type=int, required=True)
    ap.add_argument("--count", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--jitter", type=float, default=0.5)
    args = ap.parse_args()
    if args.begin < {"train": 105000, "vision": 20000}[args.split] or not 1 <= args.count <= 3072:
        ap.error("Выберите свободную часть обучающей или отладочной выборки")
    if args.batch < 1 or not args.name.replace("-", "").isalnum() or min(args.sides) < 0:
        ap.error("Неверные параметры")
    setup()
    collect(args)


if __name__ == "__main__":
    main()
