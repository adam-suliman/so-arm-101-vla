"""Обучение SmolVLA с двумя типами зрительных токенов без передачи позы объекта в state."""

import argparse
import math
from pathlib import Path
import re
import sys
import time
from simv4_budget import check, free, ROOT, OUT

sys.path.insert(0, str(ROOT))
from src.simv4_cases import save
from src.simv4_manifest import digest


def inputs(where, split, args):
    from safetensors.torch import load_file
    from simv4_eye import read

    d = OUT / where
    path = d / (split + ".safetensors")
    meta = read(d / "index.json")["sets"][split]
    assert digest(path) == meta["sha256"]
    z = load_file(str(path))
    n = meta["n"]
    assert z["y"].shape == (n, 2, 4, 6)
    seeds = set(z["seed"].tolist())
    assert len(seeds) == n
    values = [z[k].flatten(0, 1).cuda() for k in ("visual", "q", "features", "y")]
    return values, seeds


def engine(d, args, initial):
    import simv4_eye as eye
    import torch
    import numpy as np
    from safetensors.torch import save_file, load_file
    from src.simv4_action import LIMITS
    import psutil

    start = time.perf_counter()
    eye.s.resource_setup(args.budget)
    torch.set_num_threads(2)
    dataset = OUT / args.dataset
    meta = eye.read(dataset / "index.json")
    assert meta["source"] == eye.s.BASE_SPEC["sha256"]
    for path, sha in meta["files"].items():
        assert digest(ROOT / path) == sha, path
    sources = dict(meta["files"])
    for p in (Path(__file__).resolve(), dataset / "index.json"):
        sources[p.relative_to(ROOT).as_posix()] = digest(p)
    train, seen = inputs(args.dataset, "train", args)
    val, held = inputs(args.dataset, "val", args)
    assert not seen & held
    policy = eye.s.base_policy().cuda()
    model = eye.EyePolicy(policy, args.depth)
    model.eval()
    encoded = eye.angles_encode(train[3], train[2][:, -1])
    model.mean.copy_(encoded.mean((0, 1)))
    model.std.copy_(encoded.std((0, 1)).clamp_min(0.03))
    if args.resume:
        path = OUT / args.resume / "best.safetensors"
        assert digest(path) == eye.read(path.parent / "result.json")["weights_sha256"]
        sources[path.relative_to(ROOT).as_posix()] = digest(path)
        model.restore(load_file(str(path)))
    target = (encoded - model.mean) / model.std
    groups = [dict(params=[], scale=f) for f in (1.0, 0.08, 2.2)]
    params = []
    for k, p in model.trainable:
        group = 2 if k.startswith("bank.") else int("lm_expert" in k)
        groups[group]["params"].append(p)
        params.append(p)
    assert all(g["params"] for g in groups)
    cfg = dict(
        config=vars(args),
        cmd=sys.argv[1:],
        initial=initial,
        source=eye.s.BASE_SPEC["sha256"],
        sources=sources,
        device=torch.cuda.get_device_name(0),
        seed=eye.s.SEED,
        learned=[k for k, _ in model.trainable],
        n_parameters=sum(v.numel() for v in params),
        n_train=len(seen),
        n_val=len(held),
        definition="9 wrist views with q, learned heatmaps, "
        "learned view projection, pooled VLM features and visual queries. 6-joint state only. "
        "Weight selection according to joint MAE + 0.15*p95 in held-out validation scenes.",
    )
    save(d / "info.json", cfg)
    b = args.batch
    indices = torch.arange(b, device="cuda")
    table = torch.randint(len(train[0]), (args.steps, b), device="cuda")
    rates = [torch.zeros((), device="cuda") for _ in groups]
    for g, v in zip(groups, rates):
        g["lr"] = v
    schedule = torch.tensor(
        [
            [
                args.lr
                * group["scale"]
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
                for group in groups
            ]
            for i in range(args.steps)
        ],
        device="cuda",
        dtype=torch.float32,
    )
    opt = torch.optim.AdamW(
        groups, betas=(0.9, 0.95), eps=1.0e-8, weight_decay=0.0005, fused=True, capturable=True
    )
    records = torch.zeros(args.steps, 2, device="cuda")
    buf = {}

    def body():
        opt.zero_grad(set_to_none=True)
        output = model(*(x[indices] for x in train[:3]))
        loss = (output - target[indices]).square().mean()
        loss.backward()
        clip = torch.nn.utils.clip_grad_norm_(params, 1.0, foreach=True)
        opt.step()
        buf["loss"] = torch.stack([loss.detach(), clip.detach()])

    @torch.no_grad()
    def quality(data, mode="normal"):
        pred = []
        for i in range(0, len(data[0]), b):
            vis, q, vec = [z[i : i + b] for z in data[:3]]
            if mode == "images":
                vis = vis.roll(2, 0)
            if mode == "joints":
                q = q.roll(2, 0)
            if mode == "maps":
                vec = vec.roll(2, 0)
            value = model.decode(model(vis, q, vec), vec)
            pred.append(value)
        key = torch.cat(pred)
        delta = key - data[3]
        period = (math.tau / (3.0 + data[2][:, -1]))[:, None]
        delta[:, :, 4] = (delta[:, :, 4] + period / 2).remainder(period) - period / 2
        e = torch.rad2deg(delta.abs()).float().cpu().numpy()
        angles = key.cpu().numpy()
        assert np.isfinite(e).all()
        return dict(
            mae_deg=round(float(e.mean()), 6),
            p95_deg=round(float(np.percentile(e, 95)), 5),
            per_joint=[round(float(v), 5) for v in e.mean((0, 1))],
            out_of_range=int(((angles < LIMITS[:, 0]) | (angles > LIMITS[:, 1])).any((1, 2)).sum()),
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    init = params[0].detach().clone()
    with torch.cuda.stream(stream):
        for _ in range(4):
            body()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    opt.zero_grad(set_to_none=True)
    trainer = torch.cuda.CUDAGraph()
    with torch.cuda.graph(trainer, stream=stream):
        body()
    for optstate in opt.state.values():
        for item in optstate.values():
            item.zero_()
    assert torch.equal(init, params[0])
    print("WARM", cfg["n_parameters"], buf["loss"].tolist(), free(), flush=True)
    torch.cuda.synchronize()
    start_train = tick = time.perf_counter()
    log = []
    step0 = 0
    best = math.inf
    process = psutil.Process()
    for i in range(args.steps):
        indices.copy_(table[i])
        for j, x in enumerate(rates):
            x.copy_(schedule[i, j])
        trainer.replay()
        records[i].copy_(buf["loss"])
        if i == 0 or (i + 1) % args.interval == 0 or i == args.steps - 1:
            torch.cuda.synchronize()
            now = time.perf_counter()
            result = quality(val)
            sample = records[step0 : i + 1].cpu().numpy()
            assert np.isfinite(sample).all() and opt.state[params[0]]["step"].item() == i + 1
            if i > 3:
                assert not torch.equal(init, params[0])
            metric = result["mae_deg"] + 0.15 * result["p95_deg"]
            if metric < best:
                dest = d / "best.partial"
                save_file(
                    model.fitted(),
                    str(dest),
                    metadata={"source": cfg["source"], "step": str(i + 1)},
                )
                dest.replace(d / "best.safetensors")
                best = metric
                beststep = i + 1
            headroom = free()
            info = dict(
                step=i + 1,
                train_loss=round(float(sample[:, 0].mean()), 7),
                grad=round(float(sample[:, 1].mean()), 4),
                step_ms=round(1000 * (now - tick) / (i + 1 - step0), 3),
                s=round(now - start_train, 2),
                best=beststep,
                peak_vram=torch.cuda.max_memory_reserved() // 2**20,
                peak_private=process.memory_info().peak_pagefile // 2**20,
                free=headroom,
                **result,
            )
            log.append(info)
            print("STEP", info, flush=True)
            save(d / "progress.json", log)
            if (
                headroom["vram"] < 1200
                or headroom["ram"] < 1600
                or headroom.get("commit", 9999) < 1450
            ):
                raise MemoryError(headroom)
            step0 = i + 1
            tick = time.perf_counter()
    train_wall = time.perf_counter() - start_train
    model.restore(load_file(str(d / "best.safetensors")))
    evaluation = quality(val)
    assert (
        abs(evaluation["mae_deg"] - next(r["mae_deg"] for r in log if r["step"] == beststep))
        < 1.0e-4
    )
    ablate = {k: quality(val, k) for k in ("images", "joints", "maps")}
    result = dict(
        step=beststep,
        validation=evaluation,
        shuffled=ablate,
        weights_sha256=digest(d / "best.safetensors"),
        train_s=train_wall,
        total_s=time.perf_counter() - start,
        reload="ok",
    )
    save(d / "result.json", result)
    print("SAVED", args.run, result, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", default="eye-data")
    p.add_argument("--run", required=True)
    p.add_argument("--steps", type=int, default=7200)
    p.add_argument("--warmup", type=int, default=180)
    p.add_argument("--interval", type=int, default=600)
    p.add_argument("--lr", type=float, default=0.00051)
    p.add_argument("--batch", type=int, default=32, choices=(8, 16, 32, 64))
    p.add_argument("--depth", type=int, default=2, choices=(1, 2, 3))
    p.add_argument("--budget", type=int, default=2690)
    p.add_argument("--resume", default="")
    a = p.parse_args()
    if not all(re.fullmatch("[A-Za-z0-9_-]+", v) for v in (a.run, a.dataset, a.resume or "new")):
        p.error("Нужно простое имя")
    if not 0 < a.warmup <= a.steps or a.interval < 1:
        p.error("Интервалы")
    before = check(5850, a.budget + 1540, 1300, commit=5840)
    dest = OUT / a.run
    dest.mkdir(exist_ok=False)
    engine(dest, a, before)
