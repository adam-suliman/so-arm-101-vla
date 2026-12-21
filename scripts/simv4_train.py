"""Адаптация эксперта SmolVLA на симуляционных демонстрациях. Никаких устройств управления."""

import sys
from pathlib import Path
from simv4_budget import ROOT, OUT, check, free
import time
import math
import argparse
import json
import hashlib
import platform
import importlib.metadata as md


def data(s, folder, split, small=False):
    from safetensors import safe_open
    from safetensors.torch import load_file
    import torch

    path = folder / (split + ".safetensors")
    with safe_open(str(path), framework="pt") as h:
        assert h.metadata()["source"] == s.BASE_SPEC["sha256"]
    raw = load_file(str(path))
    if small:
        count = 512 if split == "train" else 128
        raw = {k: v[: count // 2 if k == "seed" else count] for k, v in raw.items()}
    seeds = set(raw.pop("seed").tolist())
    n = len(raw["x"])
    assert len(seeds) * 2 == n and raw["y"].shape == (n, 4, 6)
    a = [raw[k].cuda() for k in ("visual", "q", "x")]
    a[0] = a[0].bfloat16()
    a.append((torch.arange(n, device="cuda") % 2).float() * 2 - 1)
    a.append(raw["y"].cuda())
    return a, seeds


def prepare(m, train):
    import torch

    x = train[-1].flatten(0, 1)
    m.mean.copy_(x.mean(0))
    m.std.copy_(x.std(0).clamp(min=0.02))
    assert torch.isfinite(m.std).all()


def run(args, d, initial):
    import simv4_smol as s
    import torch
    import numpy as np
    import psutil
    from safetensors.torch import save_file, load_file
    from src.simv4_cases import save
    from src.simv4_action import LIMITS

    s.resource_setup(args.budget)
    torch.set_num_threads(2)
    process = psutil.Process()
    src = OUT / args.dataset
    ds = json.loads((src / "index.json").read_bytes())
    assert args.inner == (ds.get("schema") == "simv4-key-4"), "Неверная кодировка режима захвата"
    spec = dict(
        id=args.run,
        cmd=sys.argv[1:],
        config=vars(args),
        seed=s.SEED,
        checkpoint=s.BASE_SPEC,
        source=hashlib.file_digest((src / "index.json").open("rb"), "sha256").hexdigest(),
        gpu=torch.cuda.get_device_name(0),
        initial=initial,
        platform=platform.platform(),
        python=sys.version,
        cuda=torch.version.cuda,
        versions={
            k: md.version(k) for k in ["torch", "transformers", "safetensors", "numpy", "lerobot"]
        },
        uncached_camera="RGB 640x480 wrist, resize via 320x240 into 512x512 with padding, quadrants 2x2",
        train="Keyframe regression, frozen vision and language, 2 roles, 4x6 each, 30 Hz cubic",
        files={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [
                Path(__file__),
                ROOT / "scripts/simv4_smol.py",
                ROOT / "scripts/simv4_teacher.py",
                ROOT / "scripts/simv4_cache.py",
                ROOT / "src/simv4_features.py",
                ROOT / "src/simv4_action.py",
            ]
        },
    )
    save(d / "info.json", spec)
    policy = s.base_policy().cuda()
    m = s.KeyPolicy(policy, args.depth)
    train, training = data(s, src, "train", args.pilot)
    valid, validation = data(s, src, "val", args.pilot)
    assert not training & validation
    prepare(m, train)
    if args.resume:
        m.restore(load_file(str(OUT / args.resume / "best.safetensors")))
    groups = m.optim_groups()
    rates = [torch.tensor(0.0, device="cuda") for _ in groups]
    for g, lr in zip(groups, rates):
        g["lr"] = lr
    opt = torch.optim.AdamW(
        groups, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.001, fused=True, capturable=True
    )
    params = [p for n, p in m.trainable]
    spec.update(
        params=sum(p.numel() for p in params),
        learned={n: list(t.shape) for n, t in m.trainable},
        all_params=sum(p.numel() for p in policy.parameters()),
        training=len(training),
        validation=len(validation),
        mean=m.mean.tolist(),
        std=m.std.tolist(),
        precision="BF16 autocast, final linear FP32, AdamW FP32",
    )
    save(d / "info.json", spec)
    print("PARAMS", spec["params"], spec["all_params"], flush=True)
    b = args.batch
    idx = torch.arange(b, device="cuda")
    lr_schedule = torch.tensor(
        [
            [
                args.lr
                * gr["scale"]
                * min((i + 1) / args.warmup, 1.0)
                * (
                    0.025
                    + 0.975
                    * (
                        1
                        + math.cos(
                            math.pi * max(0, i - args.warmup) / max(args.steps - args.warmup, 1)
                        )
                    )
                    / 2
                )
                for gr in groups
            ]
            for i in range(args.steps)
        ],
        device="cuda",
        dtype=torch.float32,
    )
    table = torch.randint(len(train[0]), (args.steps, b), device="cuda")
    if args.inner:
        # Случайные примеры бокового захвата составляют лишь около 1% токенов.
        # Добавить два таких примера на пакет с равной вероятностью обеих сторон.
        angle = train[2][:, 2]
        for j, sel in enumerate([angle < -1.8, angle > 1.8]):
            ids = torch.nonzero(sel, as_tuple=False).flatten()
            assert len(ids) > 0
            table[:, j] = ids[torch.randint(len(ids), (args.steps,), device="cuda")]
    history = torch.zeros(args.steps, 2, device="cuda")
    buf = {}

    def body():
        opt.zero_grad(set_to_none=True)
        inputs = [v[idx] for v in train]
        y = m(*inputs[:-1])
        diff = y - (inputs[-1] - m.mean) / m.std
        loss = diff.square().mean()
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(params, 1.0, foreach=True)
        opt.step()
        buf["out"] = torch.stack([loss.detach(), gnorm.detach()])

    def evaluate():
        with torch.no_grad():
            pred = []
            for start in range(0, len(valid[0]), b):
                pred.append(m(*(v[start : start + b] for v in valid[:-1])) * m.std + m.mean)
            raw = torch.cat(pred)
            err = torch.rad2deg((raw - valid[-1]).abs()).float().cpu().numpy()
            if not np.isfinite(err).all():
                raise FloatingPointError("nonfinite validation")
            return dict(
                mae_deg=round(float(err.mean()), 6),
                per_joint_deg=err.mean((0, 1)).round(5).tolist(),
                scene_p50_p90_p99_max=np.percentile(err.reshape(-1, 48).max(1), [50, 90, 99, 100])
                .round(4)
                .tolist(),
                p95_deg=round(float(np.percentile(err, 95)), 5),
                out_of_range=int(
                    ((raw.cpu().numpy() < LIMITS[:, 0]) | (raw.cpu().numpy() > LIMITS[:, 1]))
                    .any((1, 2))
                    .sum()
                ),
            )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(5):
            body()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    print("WARM", buf["out"].tolist(), torch.cuda.max_memory_reserved() / 2**20, flush=True)
    graph = None
    if not args.eager:
        opt.zero_grad(set_to_none=True)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            body()
    for state in opt.state.values():
        for v in state.values():
            v.zero_()
    anchor = params[0].detach().clone()
    best = float("inf")
    step0 = 0
    torch.cuda.synchronize()
    t0 = tick = time.perf_counter()
    log = []
    for i in range(args.steps):
        idx.copy_(table[i])
        for j, lr in enumerate(rates):
            lr.copy_(lr_schedule[i, j])
        if graph is None:
            body()
        else:
            graph.replay()
        history[i].copy_(buf["out"])
        if i == 0 or (i + 1) % args.interval == 0 or i == args.steps - 1:
            torch.cuda.synchronize()
            at = time.perf_counter()
            stats = history[step0 : i + 1].cpu().numpy()
            assert np.isfinite(stats).all() and opt.state[params[0]]["step"].item() == i + 1
            if i > 1 and torch.equal(anchor, params[0]):
                raise ValueError("optimizer did not update")
            quality = evaluate()
            score = quality["mae_deg"] + 0.15 * quality["p95_deg"]
            if score < best:
                best = score
                beststep = i + 1
                tmp = d / "best.partial"
                save_file(
                    m.fitted(),
                    str(tmp),
                    metadata={
                        "source": s.BASE_SPEC["sha256"],
                        "step": str(i + 1),
                        "depth": str(args.depth),
                        "config": args.run,
                    },
                )
                tmp.replace(d / "best.safetensors")
            memory = process.memory_info()
            av = free()
            rec = dict(
                step=i + 1,
                loss=round(float(stats[:, 0].mean()), 8),
                grad=round(float(stats[:, 1].mean()), 5),
                step_ms=round(1000 * (at - tick) / (i + 1 - step0), 3),
                wall_s=round(at - t0, 2),
                lr=rates[0].item(),
                best=beststep,
                peak_vram=int(torch.cuda.max_memory_allocated() / 2**20),
                reserved=int(torch.cuda.max_memory_reserved() / 2**20),
                rss=int(getattr(memory, "peak_wset", memory.rss) / 2**20),
                free=av,
                **quality,
            )
            log.append(rec)
            print("STEP", rec, flush=True)
            save(d / "progress.json", log)
            if av["vram"] < 1000 or av["ram"] < 1300 or av.get("commit", 9999) < 630:
                raise RuntimeError("Device memory headroom too low, best checkpoint preserved")
            step0 = i + 1
            tick = time.perf_counter()
    with torch.no_grad():
        m.restore(load_file(str(d / "best.safetensors")))
        quality = evaluate()
        assert (
            abs(quality["mae_deg"] - next(v["mae_deg"] for v in log if v["step"] == beststep))
            < 0.001
        )
        sample = [z[:2] for z in valid[:-1]]
        for i in range(3):
            _ = m(*sample)
        torch.cuda.synchronize()
        times = []
        for i in range(12):
            t = time.perf_counter()
            result = (m(*sample) * m.std + m.mean).cpu().numpy()
            times.append((time.perf_counter() - t) * 1000)
    np.save(d / "val-example.npy", result)
    summary = dict(
        best=beststep,
        train_wall_s=time.perf_counter() - t0,
        validation=quality,
        inference_cached_p50_p95_ms=np.percentile(times, [50, 95]).tolist(),
        reload="ok",
        weights_sha256=hashlib.sha256((d / "best.safetensors").read_bytes()).hexdigest(),
    )
    save(d / "result.json", summary)
    print("TRAINED", summary, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    p.add_argument("--dataset", default="keyset1")
    p.add_argument("--resume", default="")
    p.add_argument("--depth", default=2, type=int)
    p.add_argument("--lr", default=0.0006, type=float)
    p.add_argument("--steps", default=4000, type=int)
    p.add_argument("--warmup", default=160, type=int)
    p.add_argument("--batch", default=32, type=int)
    p.add_argument("--interval", default=200, type=int)
    p.add_argument("--budget", default=3250, type=int)
    p.add_argument("--eager", action="store_true")
    p.add_argument("--pilot", action="store_true")
    p.add_argument(
        "--inner", action="store_true", help="Два дополнительных варианта бокового захвата"
    )
    args = p.parse_args()
    initial = check(5500, args.budget + 1350, 2048, commit=5080)
    d = OUT / args.run
    d.mkdir(parents=True, exist_ok=False)
    run(args, d, initial)


if __name__ == "__main__":
    main()
