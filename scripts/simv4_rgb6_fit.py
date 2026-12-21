"""Обучение RGB6 только на синтетической train с фиксированным бюджетом."""

from __future__ import annotations

from simv4_rgb6_data import (
    ROOT,
    start,
    budget,
    sha,
    save,
    directory,
    plan,
    fingerprint,
    BLOCK,
    SEEDS,
    multi,
    rgb,
)
from simv4_multiface_fit import fit_gate, fit_side
from src.simv4_rgb6 import validate
import argparse
import json
import os
from pathlib import Path
import platform
from threading import Thread, Event
from time import perf_counter
import cv2
import numpy as np
import scipy


def blocks(name, split):
    folder = directory(name) / split
    idx = json.loads((folder / "index.json").read_bytes())
    expected = plan(split, idx["per"])
    stamp = fingerprint(expected)
    if idx["sha256"] != stamp or not all(idx[k] == v for k, v in expected.items()):
        raise ValueError("Несовместимый план синтетической выборки")
    for left in range(0, idx["n"], BLOCK):
        budget()
        f = folder / f"{left:06}.npz"
        if sha(f) != idx["blocks"][f.name]:
            raise ValueError("Изменились примеры " + str(f))
        with np.load(f, allow_pickle=False) as z:
            first, groups = int(z["first"]), z["groups"]
            if first != SEEDS[split] + left or str(z["stamp"]) != stamp:
                raise ValueError("Недопустимая последовательность примеров")
            np.testing.assert_array_equal(groups, np.arange(left, left + BLOCK) % 6)
            yield first, z["x"], z["v"], z["ref"], groups


def training(name):
    pieces = []
    for _, x, v, y, g in blocks(name, "train"):
        ok = np.isfinite(v[:, :, 0])
        ids = np.nonzero(ok)[0]
        pieces.append((x[ok], v[ok], y[ids], g[ids]))
    return tuple(np.concatenate(items) for items in zip(*pieces))


def versions():
    return dict(
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        opencv=cv2.__version__,
    )


def protect(stop):
    # Внутри оптимизатора несколько секунд могут не запрашиваться системные показатели.
    while not stop.wait(0.25):
        try:
            budget()
        except RuntimeError as ex:
            print("STOP", str(ex), flush=True)
            os._exit(2)


def fit(data, name, *, seed=766126, width=96, gate_epochs=80, epochs=120):
    d = directory(name)
    d.mkdir(exist_ok=True, parents=True)
    f = d / "weights.npz"
    if f.exists() or f.with_suffix(".json").exists():
        raise FileExistsError("Занятое имя модели " + name)
    t = perf_counter()
    x, v, y, g = training(data)
    views = np.bincount(g).tolist()
    print("TRAIN", views, budget(), flush=True)
    rng = np.random.default_rng(seed)
    with np.load(multi.DEFAULT, allow_pickle=False) as z:
        bundle = {k: z[k] for k in z.files if k.startswith(("side1_", "side2_", "base_sha256"))}
    if str(bundle["base_sha256"]) != sha(rgb.DEFAULT):
        raise ValueError("Несогласованная базовая модель")
    gate = fit_gate(x, v, g, rng, epochs=gate_epochs, width=width)
    bundle.update({"gate_" + k: t for k, t in gate.items()})
    for side in range(3, 6):
        budget()
        use = g == side
        params = fit_side(x[use], v[use], y[use], rng, epochs=epochs, width=width)
        bundle.update({f"side{side}_" + k: t for k, t in params.items()})
    files = [
        Path(__file__),
        ROOT / "scripts/simv4_multiface_fit.py",
        ROOT / "scripts/simv4_rgb_fit.py",
        ROOT / "scripts/simv4_rgb6_data.py",
        ROOT / "src/simv4_rgb.py",
        ROOT / "src/simv4_rgb6.py",
        ROOT / "src/simv4_multiface.py",
        multi.DEFAULT,
        rgb.DEFAULT,
        directory(data) / "train/index.json",
    ]
    budget()
    tmp = d / "weights.partial.npz"
    np.savez_compressed(tmp, **bundle)
    tmp.replace(f)
    report = dict(
        schema="rgb6-1",
        data=data,
        name=name,
        sha256=sha(f),
        bytes=f.stat().st_size,
        params=dict(seed=seed, width=width, epochs=epochs, gate_epochs=gate_epochs),
        train_views=views,
        frozen=[0, 1, 2],
        trained=[3, 4, 5],
        versions=versions(),
        files={p.relative_to(ROOT).as_posix(): sha(p) for p in files},
        seconds=perf_counter() - t,
        budget=budget(),
    )
    save(f.with_suffix(".json"), report)
    print("FIT", validate(f), report["bytes"], round(report["seconds"], 2), budget(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="first")
    p.add_argument("--name", default="first")
    a = p.parse_args()
    start()
    stop = Event()
    Thread(target=protect, args=(stop,), daemon=True).start()
    try:
        fit(a.data, a.name)
    finally:
        stop.set()
