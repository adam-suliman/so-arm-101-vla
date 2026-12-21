"""Distil visual representations, then fine-tune the SmolVLA expert through a dense 546-step joint loss."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import re
import sys
import time
import numpy as np

from simv4_budget import ROOT, OUT, check, free

sys.path.insert(0, str(ROOT))
from src.simv4_manifest import digest
from src.simv4_cases import EXP, save

HERE = Path(__file__).resolve()


def labels(xy, ang, goal):
    """Offline teacher. These quantities are never sent by the simulator."""
    from src.simv4_features import spatial
    from src.simv4_inner import inner_mode, load_profile
    from src.simv4_intent import encode

    raw = spatial(xy, ang, goal)
    mode = inner_mode(raw)
    target = encode(raw, mode, load_profile())
    idx = (target[:, :, 2] > 0).astype("int64")
    idx[:, 0] = np.where(mode > 0, mode + 1, idx[:, 0])
    return target.astype("f"), idx, raw


def from_heatmap(source):
    """Teacher supervision for a train scene using only a predicted visual token as proxy."""
    xy = source[:, 0, :2] * 0.20 + np.array([0.21, 0])
    goal = source[:, 1, :2] * 0.20 + np.array([0.21, 0])
    angle = 0.5 * np.arctan2(-source[:, 0, 3], -source[:, 0, 2])
    return labels(xy, angle, goal)


def synthetic(n, seed, emphasis=True):
    rng = np.random.default_rng(seed)
    xy = rng.uniform([0.068, -0.202], [0.352, 0.202], (n, 2))
    if emphasis:
        m = n // 5
        xy[:m] = rng.uniform([0.071, -0.05], [0.115, 0.096], (m, 2))
    goal = rng.uniform([0.1, -0.17], [0.32, 0.17], (n, 2))
    ang = rng.uniform(-np.pi, np.pi, n)
    a = (xy - [0.21, 0]) / 0.2
    b = (goal - [0.21, 0]) / 0.2
    x = np.stack(
        [
            np.column_stack((a, -np.cos(2 * ang), -np.sin(2 * ang), -np.ones(n))),
            np.column_stack((b, np.zeros((n, 2)), np.ones(n))),
        ],
        1,
    )
    f, ids, _ = labels(xy, ang, goal)
    return x.astype("f"), f, ids


def to_gpu(p, f, idx):
    import torch
    from simv4_smol import tokens_for

    a = torch.as_tensor(p.reshape(-1, 5), device="cuda", dtype=torch.float32)
    target = tokens_for(
        torch.as_tensor(f.reshape(-1, 3), device="cuda", dtype=torch.float32), a[:, 4]
    )
    return a, target, torch.as_tensor(idx.reshape(-1), device="cuda", dtype=torch.long)


def training_set(part, align):
    """Scene-paired features from the frozen encoders. Read no test images."""
    import torch
    import simv4_eye as eye
    from safetensors.torch import load_file
    from simv4_inner_train import inner_anchors

    loc = OUT / "eye-data"
    path = loc / (part + ".safetensors")
    files = eye.read(loc / "index.json")
    assert digest(path) == files["sets"][part]["sha256"]
    batch = load_file(str(path))
    p = batch["features"].numpy().copy()
    m = OUT / "marks1"
    world = []
    ids = []
    for name, sha in eye.read(m / "index.json")["sets"][part]["files"]:
        assert digest(m / name) == sha
        with np.load(m / name, allow_pickle=False) as z:
            world.extend(z["world"].astype(float))
            ids.extend(z["seed"])
    assert np.array_equal(ids, batch["seed"].numpy())
    points = np.stack(world)
    axis = points[:, 1] - points[:, 2]
    theta = np.arctan2(-axis[:, 0], axis[:, 1])
    g, idx, raw = labels(points[:, 0] * 0.001, theta, points[:, 3] * 0.001)
    actual, branch = inner_anchors(raw)
    # Some images have no good localization. Keep them in eval and avoid invalid optimizer targets.
    gobs, iobs, fobs = from_heatmap(p)
    qobs, obs_branch = inner_anchors(fobs)
    bad = (~np.isfinite(qobs).all((1, 2))) | (batch["scores"].amin(-1).numpy() < 0.16)
    good = np.repeat(~bad[:, None], 2, axis=1)
    if align:
        y = qobs.reshape(-1, 2, 4, 6)
        g, idx = gobs, iobs
        y[~good] = actual.reshape(-1, 2, 4, 6)[~good]
    else:
        y = actual.reshape(-1, 2, 4, 6)
    a, z, i = to_gpu(p, g, idx)
    y = torch.as_tensor(y.reshape(-1, 4, 6), dtype=torch.float32, device="cuda")
    ids = torch.as_tensor(good.reshape(-1), device="cuda")
    if part == "train" and align:
        ids = ids & y.isfinite().all((1, 2))
    else:
        ids = torch.ones_like(ids)
    assert y[ids].isfinite().all()
    return tuple(
        v[ids].contiguous()
        for v in (batch["visual"].flatten(0, 1).cuda(), batch["q"].flatten(0, 1).cuda(), a, y, z, i)
    ), set(batch["seed"].tolist())


def files(args):
    paths = [
        HERE,
        HERE.with_name("simv4_fused_model.py"),
        HERE.with_name("simv4_smol.py"),
        HERE.with_name("simv4_eye.py"),
        HERE.with_name("simv4_marks_net.py"),
        HERE.with_name("simv4_teacher.py"),
        HERE.with_name("simv4_inner_train.py"),
        ROOT / "src/simv4_features.py",
        ROOT / "src/simv4_inner.py",
        ROOT / "src/simv4_intent.py",
        EXP / "local7.json",
        EXP / "inner_train.json",
        OUT / "marksselect/choice.json",
        OUT / "marksnet2/best.safetensors",
        OUT / "marksnet2/mapping.npz",
        OUT / "latent-basis/readout.npz",
        OUT / "marks1/index.json",
        OUT / "eye-data/index.json",
        OUT / "key4/best.safetensors",
    ]
    if args.router:
        paths.append(OUT / args.router / "best.safetensors")
    if args.resume:
        paths.append(OUT / args.resume / "best.safetensors")
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in paths}


def optimize(model, groups, args, count, fn, quality, where, serialize, restore):
    import torch
    from safetensors.torch import save_file, load_file

    params = [v for g in groups for v in g["params"]]
    rates = [torch.zeros((), device="cuda") for _ in groups]
    for g, v in zip(groups, rates):
        g["lr"] = v
    sched = torch.tensor(
        [
            [
                args.lr
                * g["scale"]
                * min((i + 1) / args.warmup, 1.0)
                * (
                    0.02
                    + 0.98
                    * (
                        1
                        + math.cos(
                            math.pi * max(0, i - args.warmup) / max(args.steps - args.warmup, 1)
                        )
                    )
                    / 2
                )
                for g in groups
            ]
            for i in range(args.steps)
        ],
        device="cuda",
        dtype=torch.float32,
    )
    opt = torch.optim.AdamW(
        groups, betas=(0.9, 0.98), eps=1.0e-8, weight_decay=0.0002, fused=True, capturable=True
    )
    buf = {}

    def body():
        opt.zero_grad(set_to_none=True)
        ids = torch.randint(count, (args.batch,), device="cuda")
        loss = fn(ids)
        loss.backward()
        clip = torch.nn.utils.clip_grad_norm_(params, 2.0, foreach=True)
        opt.step()
        buf["current"] = torch.stack([loss.detach(), clip.detach()])

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    w = params[0].detach().clone()
    with torch.cuda.stream(stream):
        for _ in range(4):
            body()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    opt.zero_grad(set_to_none=True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        body()
    for optstate in opt.state.values():
        for value in optstate.values():
            value.zero_()
    assert torch.equal(w, params[0])
    print(
        "WARM",
        len(params),
        sum(t.numel() for t in params),
        buf["current"].tolist(),
        free(),
        flush=True,
    )
    records = torch.empty(args.steps, 2, device="cuda")
    begin = tick = time.perf_counter()
    last = 0
    best = math.inf
    log = []
    for i in range(args.steps):
        for j, v in enumerate(rates):
            v.copy_(sched[i, j])
        graph.replay()
        records[i].copy_(buf["current"])
        if i == 0 or (i + 1) % args.interval == 0 or i + 1 == args.steps:
            torch.cuda.synchronize()
            now = time.perf_counter()
            cfg = quality()
            errors = records[last : i + 1].cpu().numpy()
            assert np.isfinite(errors).all() and opt.state[params[0]]["step"].item() == i + 1
            if i >= 10:
                assert not torch.equal(w, params[0])
            if cfg["score"] < best:
                f = where / "best.partial"
                save_file(
                    serialize(),
                    str(f),
                    metadata={"step": str(i + 1), "name": args.run, "schema": "fused-1"},
                )
                f.replace(where / "best.safetensors")
                best = cfg["score"]
                at = i + 1
            budget = free()
            item = dict(
                step=i + 1,
                best=at,
                ms=round(1000 * (now - tick) / (i + 1 - last), 3),
                s=round(now - begin, 3),
                loss=round(float(errors[:, 0].mean()), 8),
                grad=round(float(errors[:, 1].mean()), 5),
                memory=torch.cuda.max_memory_reserved() // 2**20,
                available=budget,
                **cfg,
            )
            print("STEP", item, flush=True)
            log.append(item)
            save(where / "progress.json", log)
            last = i + 1
            tick = time.perf_counter()
            if budget["vram"] < 1190 or budget["ram"] < 1670 or budget.get("commit", 8000) < 1510:
                raise MemoryError(budget)
    train_s = time.perf_counter() - begin
    restore(load_file(str(where / "best.safetensors")))
    val = quality()
    assert abs(val["score"] - best) < 1.0e-4, (val, best)
    return dict(
        step=at,
        validation=val,
        weights_sha256=digest(where / "best.safetensors"),
        train_s=train_s,
        reload=True,
    )


def teach(args, where, initial):
    start = time.perf_counter()
    import simv4_fused_model as m
    import torch
    from safetensors.torch import load_file
    from torch.nn import functional as F

    torch.set_num_threads(2)
    m.eye.s.resource_setup(args.budget)
    torch.manual_seed(args.seed)
    source = m.eye.s.BASE_SPEC["sha256"]
    meta = dict(
        schema="fused-1",
        config=vars(args),
        depth=2,
        source=source,
        initial=initial,
        sources=files(args),
        gpu=torch.cuda.get_device_name(0),
        type="encoder" if args.distill else "full",
    )
    if args.distill:
        net = m.Router().cuda()
        if args.resume:
            net.load_state_dict(load_file(str(OUT / args.resume / "best.safetensors")))
        train = to_gpu(*synthetic(args.synthetic, args.seed))
        val = to_gpu(*synthetic(8192, args.seed + 117))
        shapes = [tuple(z.shape) for z in train]
        print("DISTILL", shapes, free(), flush=True)
        weights = torch.ones(24, device="cuda")
        weights[:3] = 4.0

        def update(index):
            x, y, g = (r[index] for r in train)
            z, logits = net(x, g)
            return ((z - y).square() * weights).mean() + args.balance * F.cross_entropy(logits, g)

        @torch.no_grad()
        def quality():
            x, y, g = val
            pred, logit = net(x)
            labels = logit.argmax(1)
            forced = net(x, g)[0]
            e = (pred - y).abs()
            f = (forced - y).abs()
            wrong = g != labels
            return dict(
                score=round(float(f.mean() + 0.8 * wrong.float().mean() + e.mean() * 0.25), 8),
                forced=round(float(f.mean()), 7),
                mae=round(float(e.mean()), 7),
                p95=round(float(torch.quantile(e.flatten(), 0.95)), 7),
                mistakes=int(wrong.sum()),
                errors_by_mode=[int(((g == k) & wrong).sum()) for k in range(m.MODES)],
            )

        save(where / "info.json", meta)
        result = optimize(
            net,
            [dict(params=list(net.parameters()), scale=1.0)],
            args,
            len(train[0]),
            update,
            quality,
            where,
            lambda: {n: v.detach().cpu().contiguous() for n, v in net.state_dict().items()},
            net.load_state_dict,
        )
    else:
        train, ids = training_set("train", args.align)
        val, held = training_set("val", False)
        assert not ids.intersection(held)
        sensor = m.Router().cuda()
        sensor.load_state_dict(load_file(str(OUT / args.router / "best.safetensors")))
        policy = m.eye.s.base_policy().cuda()
        net = m.Motor(policy, sensor)
        if args.resume:
            base = OUT / args.resume / "best.safetensors"
            assert digest(base) == m.read(base.parent / "result.json")["weights_sha256"]
            net.restore(load_file(str(base)))
        else:
            f = OUT / "key4/best.safetensors"
            assert digest(f) == m.read(f.parent / "result.json")["weights_sha256"]
            current = net.fitted()
            ckpt = load_file(str(f))
            assert all(k in ckpt or k.startswith("sensor.") or k == "queries" for k in current)
            current.update(ckpt)
            net.restore(current)
            del current, ckpt
        net.eval()
        with np.load(OUT / "latent-basis/readout.npz", allow_pickle=False) as z:
            h = torch.tensor(z["weight"][:, :, :8], device="cuda")
        # The dense motor-command MSE is a small quadratic form of the eight latent residuals.
        cov = torch.einsum("btj,btk->bjk", h, h) / len(h[0])
        groups = [dict(params=[], scale=s) for s in (1.0, 0.08, args.sight_lr, 0.6)]
        for n, p in net.trainable:
            k = 2 if n.startswith("sensor.") else 3 if n == "queries" else int("lm_expert" in n)
            groups[k]["params"].append(p)
        assert all(g["params"] for g in groups)

        # Randomize by complete scenes, never by single role.
        def update(index):
            pos = (index[:, None] * 2 + torch.arange(2, device="cuda")).flatten()
            v, q, p, y, z, g = (r[pos] for r in train)
            pred, f, choices = net(v, q, p, g, True)
            residual = pred - (y - net.mean) / net.std
            flat = residual.reshape(-1, 8, 6).transpose(1, 2)
            projected = (flat.unsqueeze(-1) * cov[None]).sum(-2)
            dense = (flat * projected).sum(-1).mean()
            return (
                0.5 * dense
                + 0.5 * residual.square().mean()
                + args.penalty * (f - z).square().mean()
                + args.balance * F.cross_entropy(choices, g)
            )

        @torch.no_grad()
        def quality(mode="clean"):
            predictions = []
            gates = 0
            for i in range(0, len(val[0]), 64):
                v, q, p, y, _, labels = [k[i : i + 64] for k in val]
                if mode == "vlm":
                    v = v.roll(2, 0)
                if mode == "q":
                    q = q.roll(2, 0)
                if mode == "maps":
                    p = p.roll(2, 0)
                if mode == "both":
                    v, p = v.roll(2, 0), p.roll(2, 0)
                pr, _, raw = net(v, q, p, None, True)
                gates += int((raw.argmax(-1) != labels).sum())
                predictions.append(pr * net.std + net.mean)
            pred = torch.cat(predictions)
            e = torch.rad2deg(pred - val[3]).abs().cpu().numpy()
            # Forearm flips may be physically valid. Rank by robust loss and retain ordinary MAE in the log.
            mae = float(e.mean())
            trimmed = float(np.minimum(e, 3.0).mean())
            p95 = float(np.percentile(e, 95))
            return dict(
                score=round(trimmed + 0.15 * p95, 7),
                mae=round(mae, 6),
                trimmed=round(trimmed, 6),
                p95=round(p95, 6),
                gates=gates,
                by_axis=e.mean((0, 1)).round(5).tolist(),
            )

        meta.update(
            training_scenes=len(ids),
            training_roles=len(train[0]),
            val_scenes=len(held),
            n_trainable=sum(t.numel() for n, t in net.trainable),
            before=quality(),
        )
        assert len(train[0]) % 2 == 0
        print("BASELINE", meta["before"], free(), flush=True)
        save(where / "info.json", meta)
        result = optimize(
            net, groups, args, len(train[0]) // 2, update, quality, where, net.fitted, net.restore
        )
        result["shuffled"] = {k: quality(k) for k in ("vlm", "q", "maps", "both")}
    result["total_s"] = time.perf_counter() - start
    save(where / "result.json", result)
    print("RESULT", args.run, result, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    p.add_argument("--distill", action="store_true")
    p.add_argument("--router", default="")
    p.add_argument("--resume", default="")
    p.add_argument("--align", action="store_true")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--steps", type=int, default=4800)
    p.add_argument("--interval", type=int, default=400)
    p.add_argument("--warmup", type=int, default=160)
    p.add_argument("--lr", type=float, default=0.000075)
    p.add_argument("--sight-lr", type=float, default=0.35)
    p.add_argument("--balance", type=float, default=0.0025)
    p.add_argument("--penalty", type=float, default=0.08)
    p.add_argument("--budget", type=int, default=2980)
    p.add_argument("--seed", type=int, default=392614)
    p.add_argument("--synthetic", type=int, default=262144)
    a = p.parse_args()
    if a.distill == bool(a.router) or not __debug__:
        p.error("Choose distillation or a trained router")
    if not all(re.fullmatch(r"[a-z0-9-]+", k or "none") for k in (a.router, a.run, a.resume)):
        p.error("Invalid name")
    if not 0 < a.warmup <= a.steps or not 1 <= a.batch <= 4096:
        p.error("Settings")
    initial = check(
        6250 if a.distill else 7050,
        4250 if a.distill else 4450,
        1024,
        commit=5250 if a.distill else 6320,
    )
    d = OUT / a.run
    d.mkdir(exist_ok=False)
    teach(a, d, initial)


if __name__ == "__main__":
    main()
