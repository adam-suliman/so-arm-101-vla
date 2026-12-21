"""Малый регрессор позы по маскам. Обучается в NumPy без PyTorch и GPU."""

from __future__ import annotations

from simv4_rgb_data import guard, setup, OUT, save, sha
import argparse
import json
import numpy as np
from time import perf_counter
from src.simv4_rgb import wrap, hypotheses


def training_data(names, color):
    sessions = []
    all_x, all_v, all_y = [], [], []
    ids = set()
    for name in names:
        path = OUT / (name + ".npz")
        report = json.loads(path.with_suffix(".json").read_bytes())
        if report["split"] != "train" or report["begin"] < 100000:
            raise ValueError("Разрешены только новые train-примеры")
        if report["data_sha256"] != sha(path) or report["color_sha256"] != sha(color):
            raise ValueError("Несовместимые обучающие данные")
        unique = set(range(report["begin"], report["begin"] + report["n"]))
        if ids & unique:
            raise ValueError("Повторяющиеся примеры")
        ids |= unique
        sessions.append(
            dict(name=name, sha256=report["data_sha256"], n=report["n"], begin=report["begin"])
        )
        with np.load(path, allow_pickle=False) as z:
            present = np.isfinite(z["views"][:, :, 0])
            all_x.append(z["x"][present])
            all_v.append(z["views"][present])
            all_y.append(z["ref"][np.nonzero(present)[0]])
    return np.vstack(all_x), np.vstack(all_v), np.vstack(all_y), sessions


def normalize(x, v, y):
    # Прямое обучение линейной части параллакса. Никакой высоты объекта не задано.
    phi = v[:, 2]
    c, s = np.cos(phi), np.sin(phi)
    delta = y[:, :2] - v[:, :2]
    target = np.column_stack(
        [c * delta[:, 0] + s * delta[:, 1], c * delta[:, 1] - s * delta[:, 0], wrap(y[:, 2] - phi)]
    )
    priority = np.percentile(v[:, 3], 80)
    clean = (v[:, 4] > 1) & (v[:, 3] > 0.55 * priority)
    design = np.column_stack([x[:, :2], np.ones(len(x), np.float32)])
    affine = np.linalg.lstsq(design[clean], target[clean, :2], rcond=None)[0].astype(np.float32)
    target[:, :2] -= design @ affine
    scale = np.asarray([2.0, 2.0, 0.12], np.float32)
    eligible = v[:, 3] > 0.23 * priority
    target = (target[eligible] / scale).astype(np.float32)
    part = x[eligible]
    mean, std = part.mean(axis=0), part.std(axis=0).clip(min=1.0e-4)
    weight = (0.15 + 0.85 * np.clip(v[eligible, 3] / priority, 0.0, 1.0))[:, None]
    table = dict(
        affine=affine,
        mean=mean,
        std=std,
        scale=scale,
        minimum_priority=np.float32(0.24 * priority),
        yaw_offset=np.float32(np.median(wrap(y[:, 3] - y[:, 2]))),
    )
    return np.clip((part - mean) / std, -6.0, 6.0), target, weight, table


def initialize(rng, inputs, width):
    p = {}
    for i, (a, b) in enumerate(((inputs, width), (width, width // 2), (width // 2, 6)), 1):
        p["w" + str(i)] = (rng.normal(size=(a, b)) * np.sqrt(2.0 / (a + b))).astype(np.float32)
        p["b" + str(i)] = np.zeros(b, np.float32)
    return p


def backward(x, y, w, p, warmup):
    h = np.tanh(x @ p["w1"] + p["b1"])
    k = np.tanh(h @ p["w2"] + p["b2"])
    pred = k @ p["w3"] + p["b3"]
    d = pred[:, :3] - y
    z = pred[:, 3:]
    # Сначала устойчивая регрессия, затем отрицательный log-likelihood
    # распределения Стьюдента с тремя степенями свободы и обучаемым масштабом.
    if warmup:
        g = d / np.sqrt(0.04 + d * d)
        log_grad = 0.01 * z
    else:
        r = z.clip(-3.0, 4.0)
        g = 4.0 * d / (3.0 * np.exp(2 * r) + d * d)
        log_grad = (1.0 - d * g) * (z == r) + 2.0 * (z - r)
    e = np.hstack([g, log_grad]) * (w / len(x))
    e2 = (e @ p["w3"].T) * (1.0 - k * k)
    e1 = (e2 @ p["w2"].T) * (1.0 - h * h)
    return dict(
        w3=k.T @ e, b3=e.sum(axis=0), w2=h.T @ e2, b2=e2.sum(axis=0), w1=x.T @ e1, b1=e1.sum(axis=0)
    )


def adam_step(params, grad, a, b, step, lr):
    factor = lr * np.sqrt(1.0 - 0.999**step) / (1.0 - 0.9**step)
    for name, p in params.items():
        a[name] *= 0.9
        a[name] += 0.1 * grad[name]
        b[name] *= 0.999
        b[name] += 0.001 * grad[name] ** 2
        p -= factor * a[name] / (np.sqrt(b[name]) + 1.0e-8)


def metrics(x, v, y, model):
    valid = (v[:, 4] > 1) & (v[:, 3] > model["minimum_priority"] * 2.3)
    pos, sigma = hypotheses(x[valid], v[valid], model)
    delta = pos - y[valid, :3]
    e = np.c_[np.linalg.norm(delta[:, :2], axis=1), np.abs(np.rad2deg(wrap(delta[:, 2])))]
    return np.percentile(e, [50, 95], axis=0).round(3).tolist()


def fit(args):
    rng = np.random.default_rng(args.seed)
    color = OUT / (args.color + ".npz")
    t0 = perf_counter()
    x, v, y, sessions = training_data(args.data, color)
    norm, target, weights, model = normalize(x, v, y)
    params = initialize(rng, x.shape[1], args.width)
    a = {k: np.zeros_like(p) for k, p in params.items()}
    b = {k: np.zeros_like(p) for k, p in params.items()}
    with np.load(color, allow_pickle=False) as z:
        model.update({k: z[k] for k in z.files})
    model.update(params)
    print("FIT", len(x), len(norm), model["minimum_priority"], model["affine"], guard(), flush=True)
    step = 0
    for epoch in range(args.epochs):
        lr = args.lr * (0.04 + 0.96 * 0.5 * (1.0 + np.cos(np.pi * epoch / args.epochs)))
        order = rng.permutation(len(norm))
        for begin in range(0, len(norm), args.batch):
            idx = order[begin : begin + args.batch]
            step += 1
            grad = backward(norm[idx], target[idx], weights[idx], params, epoch < args.warmup)
            adam_step(params, grad, a, b, step, lr)
        if (epoch + 1) % 20 == 0 or epoch in (0, args.epochs - 1):
            print(
                "EPOCH",
                epoch + 1,
                metrics(x, v, y, model),
                round(perf_counter() - t0, 2),
                guard(),
                flush=True,
            )
    path = OUT / (args.name + ".npz")
    np.savez_compressed(path, **model)
    report = dict(
        args=vars(args),
        training=sessions,
        color_sha256=sha(color),
        numpy=np.__version__,
        source_sha256=sha(__file__),
        views=len(x),
        used=len(norm),
        weights_sha256=sha(path),
        trainable=sum(x.size for x in params.values()),
        seconds=perf_counter() - t0,
        final_train_single_view=metrics(x, v, y, model),
    )
    save(path.with_suffix(".json"), report)
    print("FIT_DONE", report, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--name", required=True)
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--color", default="color")
    ap.add_argument("--seed", type=int, default=7213)
    ap.add_argument("--width", type=int, default=96)
    ap.add_argument("--batch", type=int, default=192)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--warmup", type=int, default=24)
    ap.add_argument("--lr", type=float, default=0.003)
    args = ap.parse_args()
    if not all(
        k.replace("-", "").replace("_", "").isalnum() for k in [args.name, args.color, *args.data]
    ):
        ap.error("Недопустимое имя")
    if not 16 <= args.width <= 256 or not 16 <= args.batch <= 512:
        ap.error("Недопустимый размер сети")
    setup()
    fit(args)


if __name__ == "__main__":
    main()
