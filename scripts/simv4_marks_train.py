"""Обучение локализатора по контрольным точкам с оценкой точности по всем девяти камерам."""

from pathlib import Path
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import sys
import time
import math
from simv4_budget import ROOT, OUT, check, free

sys.path.insert(0, str(ROOT))
import numpy as np
from src.simv4_manifest import digest
from src.simv4_cases import save
from src.simv4_marks import decode, combine


def load(p):
    with np.load(p, allow_pickle=False) as z:
        inputs = {k: z[k] for k in ("rgb", "point", "quality", "seg")}
        return [x.reshape(-1, *x.shape[2:]) for x in inputs.values()], z["q"], z["world"]


def verify(root, info):
    known = set()
    for s in ("val", "train"):
        spec = info["sets"][s]
        for name, sha in spec["files"]:
            assert digest(root / name) == sha
            with np.load(root / name) as f:
                ids = f["seed"].tolist()
                assert not set(ids) & known
                known.update(ids)
    assert len(known) == sum(info["sets"][s]["n"] for s in ("val", "train"))


def measure(records, nominal, weights):
    u, c, q, w = map(np.vstack, zip(*records))
    pts = decode(u, q, nominal, weights)
    missed = []
    detected = []
    for i, (xy, prob, real) in enumerate(zip(pts, c, w, strict=True)):
        try:
            response = combine(xy, prob)
        except ValueError as e:
            missed.append((i, str(e)))
            continue
        rabbit = 1000.0 * np.asarray(response["xy"])
        square = 1000.0 * np.asarray(response["goal"])
        a = real[1] - real[2]
        direction = np.arctan2(-a[0], a[1])
        angle = abs(np.rad2deg((response["angle"] - direction + np.pi / 2.0) % np.pi - np.pi / 2.0))
        detected.append([np.linalg.norm(rabbit - real[0]), angle, np.linalg.norm(square - real[3])])
    result = dict(n=len(pts), miss=len(missed), examples=missed[:5])
    # Срывы детекции учитываются отдельно, а при выборе весов получают максимальный штраф.
    error = np.array(detected)
    if len(error):
        penalty = np.minimum(80.0, np.sum(error * [1.0, 0.65, 0.85], axis=1)).sum()
        result.update(
            {
                key: np.round(np.percentile(v, [50, 90, 95, 99, 100]), 4).tolist()
                for key, v in zip(("body_mm", "axis_deg", "goal_mm"), error.T)
            }
        )
    else:
        penalty = 0.0
    result["loss"] = float((penalty + 80.0 * len(missed)) / len(pts))
    return result


def train(args, d, initial):
    import torch
    import psutil
    from safetensors.torch import save_file, load_file
    from simv4_marks_net import MarkNet
    import shutil

    pid = psutil.Process()
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.allow_tf32 = True
    torch.cuda.set_per_process_memory_fraction(
        args.budget * 2**20 / torch.cuda.get_device_properties(0).total_memory
    )
    ds = OUT / args.data
    info = json.loads((ds / "index.json").read_bytes())
    spec = info["sets"]
    if not args.pilot:
        verify(ds, info)
    shutil.copyfile(ds / "mapping.npz", d / "mapping.npz")
    with np.load(ds / "mapping.npz") as f:
        nominal = f["nominal"]
        mapping = f["weights"]
    b = args.batch
    assert 288 % b == 0
    val_files = [ds / p for p, _ in spec["val"]["files"]]
    train_files = [ds / p for p, _ in spec["train"]["files"]]
    if args.pilot:
        train_files, val_files = train_files[:8], val_files[:2]
    start = time.perf_counter()
    net = MarkNet().to("cuda", memory_format=torch.channels_last)
    if args.resume:
        net.load_state_dict(load_file(str(OUT / args.resume / "best.safetensors")))
    params = list(net.parameters())
    cfg = dict(
        schema="simv4-heatmap-1",
        config=vars(args),
        cmd=sys.argv[1:],
        initial=initial,
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        count=sum(p.numel() for p in params),
        data=digest(ds / "index.json"),
        mapping=digest(d / "mapping.npz"),
        files={
            p.name: digest(p)
            for p in (
                Path(__file__),
                ROOT / "scripts/simv4_marks_net.py",
                ROOT / "src/simv4_marks.py",
                ROOT / "scripts/simv4_marks_data.py",
                ROOT / "scripts/simv4_marks_fit.py",
            )
        },
    )
    save(d / "info.json", cfg)
    rng = np.random.default_rng(args.seed)
    h = load(train_files[0])[0]
    x = [torch.as_tensor(z[:b], device="cuda") for z in h]
    lr = torch.zeros((), device="cuda")
    opt = torch.optim.AdamW(
        params, lr=lr, betas=(0.9, 0.96), weight_decay=0.0003, capturable=True, fused=True
    )
    capture = {}

    def body():
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, terms = net.loss(*x)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(params, 3.0, foreach=True)
        opt.step()
        capture["loss"] = torch.cat([loss.detach().reshape(1), grad.detach().reshape(1), terms])

    @torch.no_grad()
    def val():
        net.eval()
        results = []
        for f in val_files:
            data, q, w = load(f)
            pixels = torch.as_tensor(data[0], device="cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = [net.read(images) for images in pixels.split(b)]
            uv, conf = [torch.cat(z, 0).cpu().numpy() for z in zip(*pred)]
            results.append(
                (
                    uv.reshape(-1, 9, 4, 2),
                    conf.reshape(-1, 9, 4),
                    np.tile(q[None], (len(w), 1, 1)),
                    w,
                )
            )
        report = measure(results, nominal, mapping)
        net.train()
        return report

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(4):
            body()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    opt.zero_grad(set_to_none=True)
    with torch.cuda.graph(graph, stream=stream):
        body()
    for state in opt.state.values():
        for x0 in state.values():
            x0.zero_()
    print(
        "WARM",
        capture["loss"].tolist(),
        int(torch.cuda.max_memory_reserved() / 2**20),
        free(),
        flush=True,
    )
    steps = args.epochs * len(train_files) * (288 // b)
    ramp = min(168, steps // 8)
    rate = torch.tensor(
        [
            args.lr
            * min(1.0, (i + 1) / max(1, ramp))
            * (
                0.025
                + 0.975 * (1 + math.cos(math.pi * max(0.0, i - ramp) / max(1, steps - ramp))) * 0.5
            )
            for i in range(steps)
        ],
        device="cuda",
    )
    history = []
    step = previous = 0
    metrics = torch.zeros(steps, 5, device="cuda")
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        order = rng.permutation(len(train_files))
        now = time.perf_counter()
        with ThreadPoolExecutor(max_workers=1) as pool:
            task = pool.submit(load, train_files[order[0]])
            for k, key in enumerate(order):
                cpu = task.result()[0]
                if k + 1 < len(order):
                    task = pool.submit(load, train_files[order[k + 1]])
                buf = [torch.from_numpy(z).to("cuda", non_blocking=True) for z in cpu]
                for idx in torch.randperm(288, device="cuda").split(b):
                    for fi, z in zip(x, buf, strict=True):
                        fi.copy_(z[idx])
                    lr.copy_(rate[step])
                    graph.replay()
                    metrics[step].copy_(capture["loss"])
                    step += 1
                if k and k % 64 == 0:
                    torch.cuda.synchronize()
                    snapshot = free()
                    if snapshot["vram"] < 1180 or snapshot.get("commit", 9999) < 768:
                        raise RuntimeError("Резерв памяти исчерпан")
        torch.cuda.synchronize()
        perf = time.perf_counter() - now
        loss = metrics[previous:step].cpu().numpy()
        assert int(opt.state[params[0]]["step"]) == step and np.isfinite(loss).all()
        validation = val()
        if validation["loss"] < best:
            best = validation["loss"]
            best_ep = epoch
            tmp = d / "best.partial"
            save_file(
                {k: p.detach().cpu().contiguous() for k, p in net.state_dict().items()}, str(tmp)
            )
            tmp.replace(d / "best.safetensors")
        snapshot = free()
        row = dict(
            epoch=epoch,
            step=step,
            best=best_ep,
            loss=float(loss[:, 0].mean()),
            grad=float(loss[:, 1].mean()),
            terms=loss[:, 2:].mean(0).tolist(),
            lr=float(lr),
            validation=validation,
            wall_s=time.perf_counter() - start,
            step_ms=perf * 1e3 / (step - previous),
            views_s=(step - previous) * b / perf,
            free=snapshot,
            peak_vram=int(torch.cuda.max_memory_allocated() / 2**20),
            reserved=int(torch.cuda.max_memory_reserved() / 2**20),
            rss=pid.memory_info().peak_wset // 2**20,
            commit=pid.memory_info().peak_pagefile // 2**20,
        )
        history.append(row)
        print(
            "EPOCH",
            epoch,
            step,
            round(row["loss"], 5),
            round(row["step_ms"], 3),
            validation,
            snapshot,
            flush=True,
        )
        save(d / "progress.json", history)
        if snapshot["vram"] < 1150 or snapshot.get("commit", 9999) < 768:
            raise RuntimeError("Недостаточно памяти")
        previous = step
    assert step == steps
    net.load_state_dict(load_file(str(d / "best.safetensors")))
    final = val()
    assert abs(final["loss"] - best) < 0.01
    result = dict(
        epochs=args.epochs,
        best=best_ep,
        validation=final,
        weights_sha256=digest(d / "best.safetensors"),
        wall_s=time.perf_counter() - start,
        reload="ok",
    )
    save(d / "result.json", result)
    print("TRAINED", result, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    p.add_argument("--data", default="marks1")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch", type=int, default=96)
    p.add_argument("--budget", type=int, default=1680)
    p.add_argument("--seed", type=int, default=494124)
    p.add_argument("--lr", type=float, default=0.002)
    p.add_argument("--resume", default="")
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    initial = check(4600, a.budget + 1300, 512, commit=4110)
    d = OUT / a.run
    d.mkdir(exist_ok=False)
    train(a, d, initial)


if __name__ == "__main__":
    main()
