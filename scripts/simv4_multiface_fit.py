"""Обучение классификатора стороны и нескольких малых регрессоров, только CPU."""

from __future__ import annotations

from simv4_multiface_data import OUT, RGB, sha, check, setup, save, simv4_rgb
from simv4_rgb_fit import normalize, initialize, adam_step, backward, metrics
import argparse
import json
import numpy as np
from time import perf_counter


def read(path):
    data = json.loads(path.with_suffix(".json").read_bytes())
    if data["split"] != "train" or data["begin"] < 100000:
        raise ValueError("Обучение допускает только новые сцены train")
    if sha(path) != data.get("sha256", data.get("data_sha256")):
        raise ValueError("Данные изменились со времени сбора")
    with np.load(path, allow_pickle=False) as z:
        view = z["views"]
        valid = np.isfinite(view[:, :, 0])
        ids, _ = np.nonzero(valid)
        label = z["groups"][ids] if "groups" in z else np.zeros(len(ids), int)
        return z["x"][valid], view[valid], z["ref"][ids], label


def fit_gate(x, v, label, rng, epochs, width):
    n = int(label.max()) + 1
    selected = v[:, 3] > 175.0
    raw = x[selected]
    m, std = raw.mean(axis=0), raw.std(axis=0).clip(min=1.0e-4)
    x = np.clip((raw - m) / std, -6.0, 6.0)
    del raw
    area, free, clipped = v[selected, 3], v[selected, 4], v[selected, 5]
    label = label[selected]
    target = np.eye(n, dtype=np.float32)[label]
    w = np.clip(area / np.percentile(area, 70), 0.2, 1.0) ** 2
    w = (w * np.where(free > 1, 1.0, 0.6) / (1.0 + 25.0 * clipped)).astype(np.float32)[:, None]
    target = target * 0.995 + 0.005 / n
    p = initialize(rng, x.shape[1], width)
    p["w3"] = (rng.normal(size=(width // 2, n)) / np.sqrt(width // 2)).astype(np.float32)
    p["b3"] = np.zeros(n, np.float32)
    a = {k: np.zeros_like(t) for k, t in p.items()}
    b = {k: np.zeros_like(t) for k, t in p.items()}
    step = 0
    for epoch in range(epochs):
        order = rng.permutation(len(x))
        rate = 0.003 * (0.08 + 0.92 * (0.5 + 0.5 * np.cos(np.pi * epoch / epochs)))
        for start in range(0, len(x), 192):
            ids = order[start : start + 192]
            batch = x[ids]
            h = np.tanh(batch @ p["w1"] + p["b1"])
            k = np.tanh(h @ p["w2"] + p["b2"])
            y = k @ p["w3"] + p["b3"]
            prob = np.exp(y - y.max(axis=1, keepdims=True))
            prob /= prob.sum(axis=1, keepdims=True)
            e = (prob - target[ids]) * w[ids] / len(ids)
            e2 = (e @ p["w3"].T) * (1.0 - k * k)
            e1 = (e2 @ p["w2"].T) * (1.0 - h * h)
            grad = dict(
                w3=k.T @ e, b3=e.sum(0), w2=h.T @ e2, b2=e2.sum(0), w1=batch.T @ e1, b1=e1.sum(0)
            )
            step += 1
            adam_step(p, grad, a, b, step, rate)
        if (epoch + 1) % 20 == 0:
            print("GATE", epoch + 1, check(), flush=True)
    return dict(mean=m, std=std, **p)


def fit_side(x, v, y, rng, epochs, width):
    xx, target, w, model = normalize(x, v, y)
    p = initialize(rng, xx.shape[1], width)
    a = {k: np.zeros_like(t) for k, t in p.items()}
    b = {k: np.zeros_like(t) for k, t in p.items()}
    step = 0
    for epoch in range(epochs):
        order = rng.permutation(len(xx))
        rate = 0.003 * (0.04 + 0.96 * (0.5 + 0.5 * np.cos(np.pi * epoch / epochs)))
        for start in range(0, len(xx), 192):
            ids = order[start : start + 192]
            grad = backward(xx[ids], target[ids], w[ids], p, epoch < epochs // 5)
            step += 1
            adam_step(p, grad, a, b, step, rate)
    model.update(p)
    print("SIDE", len(xx), metrics(x, v, y, model), check(), flush=True)
    return model


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--name", default="modelA")
    ap.add_argument("--data", default="sideTrain")
    ap.add_argument("--seed", type=int, default=14112)
    ap.add_argument("--width", type=int, default=96)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--gate-epochs", type=int, default=80)
    args = ap.parse_args()
    if not all(s.replace("-", "").isalnum() for s in (args.name, args.data)):
        ap.error("Некорректное имя")
    setup()
    started = perf_counter()
    paths = [RGB / "trainA.npz", OUT / (args.data + ".npz")]
    x, v, y, label = [np.concatenate(parts) for parts in zip(*(read(p) for p in paths))]
    print("SHAPES", x.shape, np.bincount(label), check(), flush=True)
    rng = np.random.default_rng(args.seed)
    gate = fit_gate(x, v, label, rng, args.gate_epochs, 64)
    bundle = {"gate_" + k: t for k, t in gate.items()}
    bundle["base_sha256"] = sha(simv4_rgb.DEFAULT)
    for g in range(1, int(label.max()) + 1):
        i = label == g
        side = fit_side(x[i], v[i], y[i], rng, args.epochs, args.width)
        bundle.update({f"side{g}_" + k: t for k, t in side.items()})
    path = OUT / (args.name + ".npz")
    np.savez_compressed(path, **bundle)
    report = dict(
        args=vars(args),
        sha256=sha(path),
        base_sha256=bundle["base_sha256"],
        sources={p.name: sha(p) for p in paths},
        train_views=np.bincount(label).tolist(),
        bytes=path.stat().st_size,
        seconds=perf_counter() - started,
    )
    save(path.with_suffix(".json"), report)
    print("TRAINED", report, check(), flush=True)


if __name__ == "__main__":
    main()
