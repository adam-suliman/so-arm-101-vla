"""Дообучение штатного поля скоростей SmolVLA на ключевых позах, только симуляция."""

import argparse
from pathlib import Path
import hashlib
import time
import json
from simv4_budget import ROOT, OUT, check, free
import sys
import math
import platform


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(unit, args, name):
    import torch
    from simv4_flow import obs_vec, pose_ref
    from safetensors import safe_open

    ds = OUT / args.dataset
    cache = OUT / args.cache
    meta = json.loads((cache / "cache.json").read_bytes())
    info = meta["sets"][name]
    assert meta["args"]["width"] == args.width
    assert info["shape"][1:] == [(args.width // 64) ** 2, 960]
    path = ds / (name + ".safetensors")
    with safe_open(str(path), framework="pt") as f:
        assert list(f.get_tensor("seed").numpy()) == info["seeds"]
        assert f.metadata()["source"] == meta["source"]
        obs, x, y = [f.get_tensor(k) for k in ("q", "x", "y")]
    amount = len(obs)
    if args.pilot:
        amount = min(amount, 512 if name == "train" else 128)
    obs, x, y = [v[:amount].cuda() for v in (obs, x, y)]
    img = cache / (name + ".bf16")
    assert digest(img) == info["sha256"]
    vision = (
        torch.from_file(str(img), shared=False, dtype=torch.bfloat16, size=math.prod(info["shape"]))
        .view(*info["shape"])[:amount]
        .cuda()
    )
    role = (torch.arange(amount, device="cuda") % 2).float() * 2 - 1
    state = obs_vec(obs, x, role, args.local)
    ref = pose_ref(x, args.local)
    yy = unit.normalize(y - ref, fit=name == "train")
    assert torch.isfinite(yy).all() and torch.isfinite(state).all()
    return dict(
        v=vision,
        state=state,
        target=yy,
        y=y,
        ref=ref,
        geo=x,
        q=obs,
        ids=info["seeds"][: amount // 2],
        label_hash=digest(path),
        image_hash=info["sha256"],
    )


def engine(args, d, initial):
    import simv4_flow as fl
    from lerobot.utils.constants import ACTION
    from src.simv4_cases import save
    import numpy as np
    import torch
    import psutil
    from safetensors.torch import load_file, save_file
    from importlib.metadata import version

    fl.s.resource_setup(args.budget)
    torch.set_num_threads(2)
    process = psutil.Process()
    t_start = time.perf_counter()
    net = fl.FlowUnit(fl.s.base_policy().cuda(), args)
    train = load(net, args, "train")
    val = load(net, args, "val")
    assert not set(train["ids"]) & set(val["ids"])
    assert len(val["v"]) % args.batch == 0
    if args.resume:
        net.restore(load_file(str(OUT / args.resume / "best.safetensors")))
    params = [v for k, v in net.learned]
    groups = [dict(params=[], scale=1.0), dict(params=[], scale=0.15)]
    for k, v in net.learned:
        groups[int("lm_expert" in k)]["params"].append(v)
    rates = []
    for g in groups:
        rates.append(torch.zeros((), device="cuda"))
        g["lr"] = rates[-1]
    b = args.batch
    t = args.steps
    cfg = dict(
        config=vars(args),
        cmd=sys.argv[1:],
        schema="simv4-flow-1",
        initial=initial,
        train_scenes=len(train["ids"]),
        val_scenes=len(val["ids"]),
        seed=fl.s.SEED,
        layers=[k for k, v in net.learned],
        params=sum(v.numel() for v in params),
        python=sys.version,
        platform=platform.platform(),
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0),
        source=fl.s.BASE_SPEC,
        versions={
            k: version(k) for k in ["torch", "lerobot", "transformers", "safetensors", "numpy"]
        },
        files={
            p.name: digest(p)
            for p in (
                Path(__file__),
                ROOT / "scripts/simv4_smol.py",
                ROOT / "scripts/simv4_flow.py",
                ROOT / "scripts/simv4_flow_cache.py",
            )
        },
        hashes={
            k: {z: v[z] for z in ["label_hash", "image_hash"]}
            for k, v in [("train", train), ("val", val)]
        },
    )
    save(d / "info.json", cfg)
    print("MODEL", cfg["params"], fl.s.BASE_SPEC["sha256"], free(), flush=True)
    opt = torch.optim.AdamW(
        groups, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0005, fused=True, capturable=True
    )
    order = torch.randint(len(train["v"]), (t, b), device="cuda")
    time_table = net.policy.model.sample_time(b * t, torch.device("cuda")).reshape(t, b)
    lr = torch.tensor(
        [
            [
                args.lr
                * g["scale"]
                * min((i + 1) / args.warmup, 1.0)
                * (
                    0.03
                    + 0.97
                    * (1 + math.cos(math.pi * max(0, i - args.warmup) / max(t - args.warmup, 1)))
                    / 2
                )
                for g in groups
            ]
            for i in range(t)
        ],
        device="cuda",
        dtype=torch.float32,
    )
    idx = torch.arange(b, device="cuda")
    noise = torch.randn(b, args.chunk, 32, device="cuda") * args.sigma
    moment = torch.full((b,), 0.675, device="cuda")
    rec = {}
    losses = torch.zeros(t, 2, device="cuda")
    anchor = params[-1].detach().clone()

    def train_body():
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = net.loss(
                train["v"][idx], train["state"][idx], train["target"][idx], noise, moment
            )
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(params, 1.0, foreach=True)
        opt.step()
        rec["train"] = torch.stack((loss.detach(), grad.detach()))

    @torch.no_grad()
    def val_body():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            rec["field"] = net.prepared(val["v"][idx], val["state"][idx], noise, moment)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(4):
            train_body()
        for _ in range(2):
            val_body()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    print(
        "WARM", rec["train"].tolist(), torch.cuda.max_memory_reserved() / 2**20, free(), flush=True
    )
    opt.zero_grad(set_to_none=True)
    g_train = torch.cuda.CUDAGraph()
    g_val = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_train, stream=stream):
        train_body()
    with torch.cuda.graph(g_val, stream=stream):
        val_body()
    for state in opt.state.values():
        for v in state.values():
            v.zero_()
    eval_ids = torch.arange(len(val["v"]), device="cuda")
    rng = torch.Generator(device="cuda").manual_seed(721)
    test_noise = (
        torch.randn((len(val["v"]), args.chunk, 32), device="cuda", generator=rng) * args.sigma
    )

    @torch.no_grad()
    def validate():
        outputs = []
        for j in range(0, len(val["v"]), b):
            idx.copy_(eval_ids[j : j + b])
            noise.copy_(test_noise[j : j + b])
            for k in range(args.denoise):
                moment.fill_(1.0 - k / args.denoise)
                g_val.replay()
                noise.add_(rec["field"], alpha=-1.0 / args.denoise)
            outputs.append(net.decode(noise, val["ref"][j : j + b]))
        pred = torch.cat(outputs)
        err = torch.rad2deg((pred - val["y"]).abs()).cpu().numpy()
        assert np.isfinite(err).all()
        metrics = dict(
            mae_deg=float(err.mean()),
            p95_deg=float(np.percentile(err, 95)),
            per_joint=err.mean((0, 1)).tolist(),
            max_deg=float(err.max()),
        )
        return metrics, pred

    @torch.no_grad()
    def compare_native(expected, batch_limit=4):
        # Сравнение с публичным API на исходных изображениях, включая resize и KV-cache.
        folder = json.loads((OUT / args.cache / "cache.json").read_bytes())["args"]["base"]
        size = min(batch_limit, b)
        with np.load(OUT / folder / "val-00000.npz") as z:
            images = z["rgb"].reshape(-1, 240, 320, 3)[:size]
        native = net.inputs(images, val["state"][:size])
        z = test_noise[:size].clone()
        net.policy.reset()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            actual = net.policy.predict_action_chunk(dict(native), noise=z)
            raw = net.decode(actual, val["ref"][:size])
            t = moment[:size].clone().fill_(0.625)
            target = val["target"][:size]
            orig = net.policy({**native, ACTION: target}, noise=z, time=t)[0]
            fast = net.loss(val["v"][:size], val["state"][:size], target, z, t)
        diff = torch.rad2deg((expected[:size] - raw).abs())
        result = dict(
            official_loss=float(orig),
            cached_loss=float(fast),
            official_cached_mae_deg=float(diff.mean()),
            official_cached_max_deg=float(diff.max()),
            official_mae_deg=float(torch.rad2deg((raw - val["y"][:size]).abs()).mean()),
        )
        assert all(math.isfinite(x) for x in result.values())
        print("NATIVE", result, flush=True)
        return result

    torch.cuda.synchronize()
    best = 1.0e9
    last = 0
    log = []
    begin = tick = time.perf_counter()
    for i in range(t):
        idx.copy_(order[i])
        noise.normal_(std=args.sigma)
        moment.copy_(time_table[i])
        for j, v in enumerate(rates):
            v.copy_(lr[i, j])
        g_train.replay()
        losses[i].copy_(rec["train"])
        if not (i == 0 or i + 1 == t or (i + 1) % args.interval == 0):
            continue
        torch.cuda.synchronize()
        at = time.perf_counter()
        assert opt.state[params[0]]["step"].item() == i + 1
        if i > 1:
            assert not torch.equal(anchor, params[-1])
        ll = losses[last : i + 1].cpu().numpy()
        assert np.isfinite(ll).all()
        metrics, pred = validate()
        if args.pilot and i == 0:
            compare_native(pred)
        score = metrics["mae_deg"] + 0.15 * metrics["p95_deg"]
        if score < best:
            best = score
            beststep = i + 1
            tmp = d / "best.partial"
            save_file(
                net.fitted(),
                str(tmp),
                metadata={
                    "source": fl.s.BASE_SPEC["sha256"],
                    "step": str(i + 1),
                    "contract": "flow",
                    "depth": str(args.depth),
                },
            )
            tmp.replace(d / "best.safetensors")
        av = free()
        rss = process.memory_info()
        r = dict(
            step=i + 1,
            step_ms=round(1000 * (at - tick) / (i + 1 - last), 3),
            wall_s=round(at - begin, 2),
            best=beststep,
            loss=float(ll[:, 0].mean()),
            grad=float(ll[:, 1].mean()),
            lr=float(rates[0]),
            peak_vram=int(torch.cuda.max_memory_allocated() / 2**20),
            reserved=int(torch.cuda.max_memory_reserved() / 2**20),
            rss=int(getattr(rss, "peak_wset", rss.rss) / 2**20),
            free=av,
            **metrics,
        )
        log.append(r)
        save(d / "progress.json", log)
        print("STEP", r, flush=True)
        if av["ram"] < 1300 or av["vram"] < 1050 or av.get("commit", 9999) < 660:
            raise RuntimeError("Остановлено до заполнения памяти. Сохранён лучший результат.")
        last = i + 1
        tick = time.perf_counter()
    net.restore(load_file(str(d / "best.safetensors")))
    result, pred = validate()
    assert abs(next(x["mae_deg"] for x in log if x["step"] == beststep) - result["mae_deg"]) < 0.001
    results = compare_native(pred)
    if args.pilot:
        folder = json.loads((OUT / args.cache / "cache.json").read_bytes())["args"]["base"]
        with np.load(OUT / folder / "val-00000.npz") as sample:
            images = sample["rgb"][0]
            q = sample["q"][0]
            f = sample["features"][0]
        with torch.no_grad():
            times = []
            for _ in range(4):
                now = time.perf_counter()
                net.predict(images, q, f)
                times.append(1000 * (time.perf_counter() - now))
            results["latency_ms"] = times[1:]
    report = dict(
        best=beststep,
        validation=result,
        native=results,
        train_wall_s=time.perf_counter() - begin,
        total_wall_s=time.perf_counter() - t_start,
        weights_sha256=digest(d / "best.safetensors"),
        reload="ok",
    )
    save(d / "result.json", report)
    print("TRAINED", report, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    p.add_argument("--dataset", default="keyset2")
    p.add_argument("--cache", default="native256")
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--resume", default="")
    p.add_argument("--denoise", type=int, default=10)
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--chunk", type=int, choices=[1, 4], default=4)
    p.add_argument("--sigma", type=float, default=1.0)
    p.add_argument("--local", action="store_true")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--budget", type=int, default=3350)
    p.add_argument("--steps", type=int, default=4096)
    p.add_argument("--interval", type=int, default=256)
    p.add_argument("--warmup", type=int, default=160)
    p.add_argument("--lr", type=float, default=0.00045)
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()
    initial = check(5900, args.budget + 1380, 2048, commit=5150 if args.pilot else 5660)
    d = OUT / args.run
    d.mkdir(parents=True, exist_ok=False)
    engine(args, d, initial)


if __name__ == "__main__":
    main()
