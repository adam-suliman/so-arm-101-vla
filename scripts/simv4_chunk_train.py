"""Парное дообучение SmolVLA real-v3 на блоках из 50 команд с одним RGB и шестью суставами."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time

from simv4_budget import ROOT, OUT, check, free

sys.path.insert(0, str(ROOT))
sys.path.append(str(ROOT / ".cache/simv4-extra"))
SETS = ("real-train", "sim-train", "real-val", "sim-val")
HORIZON = 50
DENOISE = 10


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def array_hash(a):
    return hashlib.sha256(a.tobytes(order="C")).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def metadata(args):
    task = read(ROOT / "configs/sim_workcell.json")["task_instruction"]
    out = {}
    for part in SETS:
        source, split = part.split("-")
        path = OUT / args.data / part / "index.json"
        item = read(path)
        require(item["source"] == source and item["split"] == split, part)
        require(item["units"] == "real-v3" and item["task"] == task and item["hz"] == 30, part)
        require(item["camera"] == "observation.images.wrist" and item["size"] == [320, 240], part)
        require(item["horizon"] == HORIZON and len(item["rows"]) == item["n"] > 0, part)
        require(sum(s[2] for s in item["shards"]) == item["n"], part)
        require(len(set(map(tuple, item["rows"]))) == item["n"], f"Repeated row in {part}")
        out[part] = dict(item, sha256=sha(path))
    for source in ("real", "sim"):
        train, val = [out[source + "-" + split] for split in ("train", "val")]
        require(
            not {uid for uid, _ in train["rows"]} & {uid for uid, _ in val["rows"]},
            f"Train/val episode overlap in {source}",
        )
        require(val["n"] >= args.val_count, f"Small {source} validation split")
    return out


def schedule(args, data):
    """Центральные B/2 индексов real общие. Внешние B/2 меняют только источник."""
    import numpy as np

    b = args.batch
    half = b // 2
    left = b // 4
    common = slice(left, left + half)
    extra = np.r_[0:left, left + half : b]
    real_n = data["real-train"]["n"]
    sim_n = data["sim-train"]["n"]
    shape = (args.steps, half)
    shared = np.random.default_rng(args.seed + 1).integers(real_n, size=shape, dtype=np.int64)
    second = np.random.default_rng(args.seed + 2)
    order = np.empty((args.steps, b), np.int64)
    order[:, common] = shared
    mix = args.source == "mixed"
    order[:, extra] = second.integers(sim_n if mix else real_n, size=shape, dtype=np.int64)
    if mix:
        order[:, extra] += real_n
    require(np.all((order >= real_n).sum(1) == (half if mix else 0)), "Unexpected mixing ratio")
    val = {}
    for name in ("real-val", "sim-val"):
        n = data[name]["n"]
        # Периодическая выборка на сериях одинаковой длины охватывала только
        # четыре фазы. Циклический сдвиг внутри эпизода сохраняет его квоту.
        midpoints = (np.arange(args.val_count) * 2 + 1) * n // (2 * args.val_count)
        episodes = {}
        for row, (uid, _) in enumerate(data[name]["rows"]):
            episodes.setdefault(uid, []).append(row)
        rng = np.random.default_rng(args.seed + 7)
        rotated = np.arange(n)
        for rows in episodes.values():
            rotated[rows] = np.roll(rows, rng.integers(len(rows)))
        val[name] = np.sort(rotated[midpoints])
        require(len(set(val[name])) == args.val_count, "Validation sampling repeated an index")
    plan = dict(
        seed=args.seed,
        batch=b,
        steps=args.steps,
        common_columns=list(range(left, left + half)),
        real_common_sha256=array_hash(shared),
        order_sha256=array_hash(order),
        real_draws=int(np.sum(order < real_n)),
        sim_draws=int(np.sum(order >= real_n)),
        validation={k: v.tolist() for k, v in val.items()},
        time_seed=args.seed + 3,
        noise_seed=args.seed + 4,
        validation_seed=args.seed + 5,
        validation_offset_seed=args.seed + 7,
    )
    return order, val, plan


def cache_index(args, data):
    folder = OUT / args.cache
    cache = read(folder / "index.json")
    source = read(ROOT / "experiments/rabbit-real-v3-sim-v1/setup.json")["policy_bundle"]["sha256"]
    require(cache["source"] == source and cache["width"] == args.width, "Cache model mismatch")
    for part, item in data.items():
        meta = cache["sets"][part]
        require(meta["source"] == part and meta["sha256"] == item["sha256"], part)
        require(meta["shape"] == [item["n"], (args.width // 64) ** 2, 960], part)
        image = folder / (part + ".bf16")
        labels = folder / (part + ".safetensors")
        require(image.stat().st_size == math.prod(meta["shape"]) * 2, part)
        require(
            sha(labels) == meta["label_hash"] and sha(image) == meta["image_hash"],
            f"Broken cache for {part}",
        )
    return cache


def load_partition(unit, args, cache, name):
    """Держим на GPU только нормализованные числовые тензоры и маску."""
    import numpy as np
    import torch
    from safetensors.torch import load_file

    folder = OUT / args.cache
    dims = tuple(cache["sets"][name]["shape"])
    visual = np.memmap(folder / (name + ".bf16"), mode="r", dtype=np.uint16, shape=dims)
    y = load_file(str(folder / (name + ".safetensors")), device="cpu")
    state, action, counts = (y[k].cuda() for k in ("state", "action", "valid"))
    require(state.shape == (len(visual), 6) and action.shape == (len(visual), HORIZON, 6), name)
    require(counts.shape == (len(visual),) and counts.dtype in (torch.int32, torch.int64), name)
    require(bool(((counts >= 1) & (counts <= HORIZON)).all()), f"Invalid valid lengths in {name}")
    mask = torch.arange(HORIZON, device="cuda")[None, :] < counts[:, None]
    with torch.no_grad():
        q, a = unit.normalize(state.float(), action.float())
        require(
            bool(torch.isfinite(q).all() & torch.isfinite(a).all()), f"Non-finite labels in {name}"
        )
    return dict(visual=visual, state=q, target=a, valid=mask)


def gather_visual(real, sim, ids):
    """Индексируем mmap на CPU. Никакого изменения bf16-битов или загрузки всего файла."""
    import numpy as np

    if sim is None:
        return np.asarray(real[ids])
    choose = ids >= len(real)
    buf = np.empty((len(ids), *real.shape[1:]), dtype=np.uint16)
    buf[~choose] = real[ids[~choose]]
    buf[choose] = sim[ids[choose] - len(real)]
    return buf


def validation_images(args, part, item, ids):
    """Читает соответствующие исходные RGB только для проверки публичного API."""
    import numpy as np

    out = np.empty((len(ids), 240, 320, 3), np.uint8)
    count = 0
    offset = 0
    for filename, expected, n in item["shards"]:
        selected = np.flatnonzero((ids >= offset) & (ids < offset + n))
        if len(selected):
            path = OUT / args.data / part / filename
            require(sha(path) == expected, f"RGB shard changed {path}")
            with np.load(path, allow_pickle=False) as shard:
                frames = shard["rgb"]
                require(frames.shape == (n, 240, 320, 3) and frames.dtype == np.uint8, str(path))
                out[selected] = frames[ids[selected] - offset]
            count += len(selected)
        offset += n
    require(count == len(ids), "Missing validation frames")
    return out


def resource_guard():
    sample = free()
    if sample["ram"] < 1400 or sample["vram"] < 1050 or sample.get("commit", 9999) < 750:
        raise RuntimeError(f"Малый запас памяти {sample}")
    return sample


def train(net, args, cache, order, plan, output, info):
    import numpy as np
    import psutil
    import torch
    from src.simv4_cases import save

    process = psutil.Process()
    real = load_partition(net, args, cache, "real-train")
    labels = [real]
    sim_images = None
    if args.source == "mixed":
        sim = load_partition(net, args, cache, "sim-train")
        sim_images = sim["visual"]
        labels.append(sim)
    state, action, valid = [
        torch.cat([v.pop(k) for v in labels], dim=0) for k in ("state", "target", "valid")
    ]
    train_ids = torch.as_tensor(order, device="cuda")
    b, steps = args.batch, args.steps
    torch.manual_seed(plan["time_seed"])
    times = net.policy.model.sample_time(b * steps, torch.device("cuda")).reshape(steps, b)
    plan["time_table_sha256"] = array_hash(times.cpu().numpy())
    generator = torch.Generator(device="cuda").manual_seed(plan["noise_seed"])
    controls = torch.empty((steps, b), device="cuda")
    params = [v for _, v in net.learned]
    rate = torch.zeros((), device="cuda")
    optimizer = torch.optim.AdamW(
        params,
        lr=rate,
        betas=(0.9, 0.95),
        eps=1.0e-8,
        weight_decay=0.0005,
        capturable=True,
        fused=True,
    )
    warm = min(args.warmup, steps)
    lr = torch.tensor(
        [
            args.lr
            * min(step / warm, 1.0)
            * (
                0.03
                + 0.97
                * (1.0 + math.cos(math.pi * max(0, step - warm) / max(1, steps - warm)))
                / 2.0
            )
            for step in range(1, steps + 1)
        ],
        dtype=torch.float32,
        device="cuda",
    )
    plan["lr_sha256"] = array_hash(lr.cpu().numpy())
    save(output / "info.json", info)
    ids = train_ids[0].clone()
    visual = torch.empty((b, *real["visual"].shape[1:]), device="cuda", dtype=torch.bfloat16)
    noise = torch.zeros((b, HORIZON, 32), device="cuda", dtype=torch.float32)
    moment = torch.full((b,), 0.5, device="cuda")
    diagnostics = torch.empty((steps, 2), device="cuda")
    recorded = {}

    def copy_visual(step):
        rows = gather_visual(real["visual"], sim_images, order[step])
        cuda_rows = torch.as_tensor(rows).view(torch.bfloat16).cuda(non_blocking=True)
        visual.copy_(cuda_rows)

    def body():
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = net.loss(visual, state[ids], action[ids], noise, moment, valid[ids])
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, foreach=True)
        optimizer.step()
        recorded["stats"] = torch.stack((loss.detach().float(), norm.detach().float()))

    # Компиляция и заполнение состояний AdamW проходят с нулевым lr.
    copy_visual(0)
    anchor = net.policy.model.action_out_proj.weight.detach().clone()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            body()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    print(
        "WARM",
        recorded["stats"].tolist(),
        torch.cuda.max_memory_reserved() // 2**20,
        resource_guard(),
        flush=True,
    )
    optimizer.zero_grad(set_to_none=True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        body()
    for item in optimizer.state.values():
        for value in item.values():
            if torch.is_tensor(value):
                value.zero_()
    require(torch.equal(anchor, net.policy.model.action_out_proj.weight), "Warmup modified weights")
    torch.cuda.synchronize()
    events = []
    start = tick = time.perf_counter()
    last = 0
    for i in range(steps):
        copy_visual(i)
        ids.copy_(train_ids[i])
        noise.normal_(generator=generator)
        controls[i].copy_(noise[:, 0, 0])
        moment.copy_(times[i])
        rate.copy_(lr[i])
        graph.replay()
        diagnostics[i].copy_(recorded["stats"])
        step = i + 1
        if step not in (1, steps) and step % args.interval:
            continue
        torch.cuda.synchronize()
        now = time.perf_counter()
        actual = int(optimizer.state[net.policy.model.action_out_proj.weight]["step"].item())
        require(actual == step, f"AdamW step {actual} != {step}")
        sample = diagnostics[last:step].cpu().numpy()
        require(np.isfinite(sample).all(), f"Nonfinite loss/gradient by step {step}")
        rss = process.memory_info()
        row = dict(
            step=step,
            loss=float(sample[:, 0].mean()),
            grad=float(sample[:, 1].mean()),
            lr=float(rate),
            step_ms=round((now - tick) * 1000 / (step - last), 3),
            wall_s=round(now - start, 3),
            peak_vram=int(torch.cuda.max_memory_allocated() // 2**20),
            reserved=int(torch.cuda.max_memory_reserved() // 2**20),
            peak_commit=int(getattr(rss, "peak_pagefile", rss.rss) // 2**20),
            rss=int(getattr(rss, "peak_wset", rss.rss) // 2**20),
            free=resource_guard(),
        )
        events.append(row)
        save(output / "progress.json", events)
        print("STEP", row, flush=True)
        last = step
        tick = time.perf_counter()
    require(
        not torch.equal(anchor, net.policy.model.action_out_proj.weight),
        "No update in output projection",
    )
    return dict(
        train_wall_s=time.perf_counter() - start,
        noise_probe_sha256=array_hash(controls.cpu().numpy()),
        loss=events[-1]["loss"],
        peak_vram=events[-1]["peak_vram"],
        reserved=events[-1]["reserved"],
    )


def metrics(predicted, reference, valid, std):
    """Первые пять осей в градусах. Захват — в пунктах шкалы раскрытия real-v3."""
    import numpy as np

    error = np.abs(predicted - reference)[valid]
    require(len(error) > 0 and np.isfinite(error).all(), "Nonfinite validation error")
    units = error * std
    return dict(
        valid_steps=len(error),
        mae_normalized=float(error.mean()),
        max_normalized=float(error.max()),
        per_joint=units.mean(0).tolist(),
        arm_mae_deg=float(units[:, :5].mean()),
        arm_p95_deg=float(np.percentile(units[:, :5], 95)),
        arm_max_deg=float(units[:, :5].max()),
        gripper_mae=float(units[:, 5].mean()),
        gripper_p95=float(np.percentile(units[:, 5], 95)),
    )


def validate(net, args, data, cache, part, ids, seed):
    import numpy as np
    import torch
    from lerobot.utils.constants import ACTION

    split = load_partition(net, args, cache, part)
    rgb = validation_images(args, part, data[part], ids)
    ix = torch.as_tensor(ids, device="cuda")
    state, target, valid = [split[k][ix] for k in ("state", "target", "valid")]
    rng = torch.Generator(device="cuda").manual_seed(seed)
    noise = torch.randn((len(ids), HORIZON, 32), device="cuda", generator=rng)
    official, fast = [], []
    sample = {}
    net.eval()
    # Ошибки измеряются по нативному прогнозу на исходном RGB. Путь из кэша
    # сравнивается на том же наборе с идентичным начальным шумом и сеткой времени.
    batch = 4
    with torch.no_grad():
        for start in range(0, len(ids), batch):
            sl = slice(start, start + batch)
            initial = noise[sl]
            visual = torch.as_tensor(split["visual"][ids[sl]]).view(torch.bfloat16).cuda()
            inputs = net.inputs(rgb[sl], state[sl])
            net.policy.reset()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                prediction = net.policy.predict_action_chunk(dict(inputs), noise=initial.clone())
                if start == 0:
                    t = torch.full((len(initial),), 0.625, device="cuda")
                    teacher = dict(inputs, action_is_pad=~valid[sl])
                    teacher[ACTION] = target[sl]
                    orig = net.policy(teacher, noise=initial.clone(), time=t)[0]
                    cached = net.loss(visual, state[sl], target[sl], initial, t, valid[sl])
                    sample = dict(official_loss=float(orig), cached_loss=float(cached))
                    require(all(math.isfinite(v) for v in sample.values()), "Nonfinite comparison")
                x = initial.clone()
                dt = -1.0 / DENOISE
                for k in range(DENOISE):
                    time_t = torch.full(
                        (len(initial),), 1.0 + dt * k, dtype=torch.float32, device="cuda"
                    )
                    field = net.prepared(visual, state[sl], x, time_t)
                    x = x + dt * field
            require(prediction.shape == (len(initial), HORIZON, 6), "Bad native action shape")
            official.append(prediction.float())
            fast.append(x[:, :, :6].float())
    decoded, cached, truth, mask, std = [
        v.cpu().numpy()
        for v in (torch.cat(official), torch.cat(fast), target, valid, net.u_std.float())
    ]
    require(np.isfinite(decoded).all() and np.isfinite(cached).all(), "Nonfinite chunk")
    return dict(
        n=len(ids),
        episodes=len({data[part]["rows"][j][0] for j in ids}),
        noise_sha256=array_hash(noise.cpu().numpy()),
        native=metrics(decoded, truth, mask, std),
        cached=metrics(cached, truth, mask, std),
        difference=metrics(cached, decoded, mask, std),
        loss_probe=sample,
    )


def write_checkpoint(net, output, source):
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file, load_file

    destination = output / "best.safetensors"
    tmp = output / "weights.partial"
    save_file(net.fitted(), str(tmp), metadata={"source": source})
    with safe_open(str(tmp), framework="pt") as f:
        require(f.metadata()["source"] == source, "Lost checkpoint metadata")
        require(set(f.keys()) == {k for k, _ in net.learned}, "Adapter layer mismatch")
    loaded = load_file(str(tmp), device="cpu")
    for k, v in net.learned:
        require(torch.equal(v.detach().cpu(), loaded[k]), f"Changed weights after save {k}")
    net.restore(loaded)
    tmp.replace(destination)
    return sha(destination)


def engine(args, output, initial, data, cache, order, indices, plan):
    import gc
    from importlib.metadata import version
    from src.simv4_cases import save
    import simv4_smol as s
    from simv4_chunk_model import FullUnit
    import torch

    start = time.perf_counter()
    s.resource_setup(args.budget)
    torch.set_num_threads(2)
    net = FullUnit(s.base_policy().cuda(), args)
    require(
        net.policy.config.num_steps == DENOISE
        and net.policy.config.resize_imgs_with_padding[1] == args.width,
        "Unexpected model config",
    )
    require(cache["source"] == s.BASE_SPEC["sha256"], "Wrong vision backbone")
    files = [
        Path(__file__),
        *(
            ROOT / "scripts" / ("simv4_" + sfx + ".py")
            for sfx in ("chunk_data", "chunk_cache", "chunk_model", "smol", "flow", "native")
        ),
    ]
    info = dict(
        schema="simv4-raw-50",
        config=vars(args),
        cmd=sys.argv[1:],
        seed=args.seed,
        initial=initial,
        source=s.BASE_SPEC,
        layers=[k for k, _ in net.learned],
        params=sum(v.numel() for _, v in net.learned),
        selection="last_fixed_step",
        plan=plan,
        cache_sha256=sha(OUT / args.cache / "index.json"),
        cache=cache["sets"],
        files={p.name: sha(p) for p in files},
        gpu=torch.cuda.get_device_name(0),
        cuda=torch.version.cuda,
        python=sys.version,
        versions={
            k: version(k) for k in ("torch", "lerobot", "transformers", "safetensors", "numpy")
        },
    )
    print("MODEL", info["params"], cache["source"], resource_guard(), flush=True)
    training = train(net, args, cache, order, plan, output, info)
    net.zero_grad(set_to_none=True)
    gc.collect()
    torch.cuda.empty_cache()
    checksum = write_checkpoint(net, output, s.BASE_SPEC["sha256"])
    print("SAVED", args.steps, checksum, resource_guard(), flush=True)
    validation = {}
    for k, part in enumerate(("real-val", "sim-val")):
        validation[part] = validate(
            net, args, data, cache, part, indices[part], plan["validation_seed"] + k
        )
        print("VALIDATION", part, validation[part], resource_guard(), flush=True)
    result = dict(
        best=args.steps,
        step=args.steps,
        selection="last_fixed_step",
        weights_sha256=checksum,
        train=training,
        validation=validation,
        total_wall_s=time.perf_counter() - start,
        peak_reserved_mib=int(torch.cuda.max_memory_reserved() // 2**20),
        reload="ok",
    )
    save(output / "result.json", result)
    print("TRAINED", output.name, result["weights_sha256"], result["total_wall_s"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", help="Имя нового каталога в outputs/rabbit-sim-v4")
    p.add_argument("--source", choices=("real", "mixed"), required=True)
    p.add_argument("--data", "--dataset", default="chunkset")
    p.add_argument("--cache", default="chunk512")
    p.add_argument("--width", type=int, choices=(512,), default=512)
    p.add_argument("--depth", type=int, choices=(2,), default=2)
    p.add_argument("--batch", type=int, choices=(8, 12, 16), default=8)
    p.add_argument("--steps", type=int, default=2800)
    p.add_argument("--interval", type=int, default=200)
    p.add_argument("--warmup", type=int, default=140)
    p.add_argument("--lr", type=float, default=8.0e-5)
    p.add_argument("--seed", type=int, default=104519)
    p.add_argument("--val-count", type=int, default=64)
    p.add_argument("--budget", type=int, default=3700, help="Лимит CUDA процесса в МиБ")
    p.add_argument("--min-commit", type=int, default=5200, help="Начальный резерв commit, МиБ")
    p.add_argument(
        "--check-data", action="store_true", help="Только индексы, разбиение и семплер, без Torch"
    )
    p.add_argument(
        "--check-cache", action="store_true", help="Дополнительно проверить хеши кэша, без Torch"
    )
    args = p.parse_args()
    dry = args.check_data or args.check_cache
    if not dry and not args.run:
        p.error("Для обучения укажите --run")
    if any(
        Path(v).name != v or v in ("", ".", "..")
        for v in (args.data, args.cache, args.run or "dry")
    ):
        p.error("Ожидается имя каталога внутри outputs/rabbit-sim-v4")
    if (
        min(args.steps, args.interval, args.warmup, args.budget, args.min_commit) < 1
        or args.val_count < 64
        or args.seed < 0
        or not math.isfinite(args.lr)
        or args.lr <= 0
    ):
        p.error("Проверьте размеры, начальное зерно и скорость обучения")
    data = metadata(args)
    order, indices, plan = schedule(args, data)
    print("DATA", {k: v["n"] for k, v in data.items()}, flush=True)
    print("PAIR", {k: v for k, v in plan.items() if k != "validation"}, flush=True)
    if args.check_data and not args.check_cache:
        return
    cache = cache_index(args, data)
    if dry:
        print("CACHE_OK", args.cache, cache["source"], flush=True)
        return
    output = OUT / args.run
    if output.exists():
        p.error(f"Каталог уже существует {output}")
    initial = check(5600, args.budget + 1380, 1024, commit=args.min_commit)
    output.mkdir(exist_ok=False)
    engine(args, output, initial, data, cache, order, indices, plan)


if __name__ == "__main__":
    main()
