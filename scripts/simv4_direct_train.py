"""Прямая SmolVLA 50×6 с новой разметкой темпа и коррекциями DAgger. Без изменения Native."""

from __future__ import annotations

import argparse
import gc
import math
from pathlib import Path
import sys
import time

import simv4_chunk_train as base
from simv4_chunk_train import OUT, ROOT, array_hash, read, require, sha
from simv4_chunk_extra import memory_check, train, CONSUMED, OVERLAP
from simv4_direct_data import folder, load_index, STRIDE, HORIZON, CORRECT
from src.simv4_cases import SETUP, save
import numpy as np


def draw(pool, n, rng):
    """Случайный порядок без замены, пока все окна этой группы не пройдены."""
    if not n:
        return np.empty((0, 2), dtype=np.int64)
    require(len(pool) > 0, "Запрошена группа без примеров")
    return np.vstack([rng.permutation(pool) for _ in range(math.ceil(n / len(pool)))])[:n]


def schedule(args, meta, labels):
    rows, episodes = meta["rows"], meta["episodes"]
    index = {tuple(r): i for i, r in enumerate(rows)}
    pairs = np.array(
        [
            (i, index[uid, t + STRIDE])
            for i, (uid, t) in enumerate(rows)
            if (uid, t + STRIDE) in index
        ],
        dtype=np.int64,
    )
    require(len(pairs) > 0 and len(np.unique(pairs)) == len(rows), "Потеря соседнего окна")
    require(
        rows
        and labels["action"].shape == (len(rows), HORIZON, 6)
        and labels["edge"].shape == (len(rows), HORIZON)
        and np.all(labels["valid"] == HORIZON),
        "Размеры целей",
    )
    # Проверяем совпадение перекрывающихся команд без большой временной копии разметки.
    for j in range(0, len(pairs), 256):
        before, after = pairs[j : j + 256].T
        require(
            np.array_equal(labels["action"][before, STRIDE:], labels["action"][after, :-STRIDE]),
            "Несогласованные окна",
        )
    onset = labels["edge"][:, :STRIDE].sum(1) >= 2
    close = labels["action"][:, STRIDE - 1, 5] < labels["action"][:, 0, 5]
    # Перед взятием захват тоже открывается. В отдельной группе нужны отпускания после смыкания.
    closing_tick = {}
    for j, (uid, tick) in enumerate(rows):
        if onset[j] and close[j]:
            closing_tick.setdefault(uid, tick)
    released = np.array([tick > closing_tick.get(uid, 10**6) for uid, tick in rows])
    corrective = np.array(
        [
            episodes[u]["split"] in CORRECT and t - episodes[u]["first"] < args.correction_ticks
            for u, t in rows
        ]
    )
    normal = np.array([episodes[u]["split"] not in CORRECT for u, _ in rows])
    i = pairs[:, 0]
    # Точки перехода распределяются поровну между захватом и отпусканием. Это только веса сэмплирования.
    count = args.steps * (args.batch // 2)
    edge_draws = round(count * args.transition)
    correction_draws = round(count * args.correction)
    groups = {
        "coverage": (np.ones(len(pairs), dtype=bool), count - edge_draws - correction_draws),
        "closing": (normal[i] & onset[i] & close[i], edge_draws // 2),
        "opening": (normal[i] & onset[i] & ~close[i] & released[i], edge_draws - edge_draws // 2),
        "corrective": (corrective[i], correction_draws),
    }
    rng = np.random.default_rng(args.seed + 1)
    batches = [draw(pairs[mask], draws, rng) for mask, draws in groups.values()]
    chosen = rng.permutation(np.vstack(batches))
    order = chosen.reshape(args.steps, args.batch)
    plan = dict(
        seed=args.seed,
        steps=args.steps,
        batch=args.batch,
        order_sha256=array_hash(order),
        inputs="wrist RGB 640x480, measured q6 and fixed instruction",
        target="raw",
        sim_draws=order.size,
        real_draws=0,
        unique_windows=int(np.unique(order).size),
        pairs_drawn=len(chosen),
        pair_count=len(pairs),
        time_seed=args.seed + 3,
        noise_seed=args.seed + 4,
        validation_seed=args.seed + 5,
        gripper_edge_weight=args.grip_edge,
        replan=STRIDE,
        motion_window=CONSUMED,
        overlap=OVERLAP,
        overlap_scale=args.consistency,
        horizon_weights=list(args.horizon_weights),
        groups={k: dict(pool=int(mask.sum()), draws=n) for k, (mask, n) in groups.items()},
        on_policy_examples=int(corrective[order].sum()),
        coverage_pairs=int(len(set(chosen[:, 0].tolist()))),
    )
    return order, plan


def initial_overlay(args):
    if args.init == "real-v3":
        return dict(name=args.init)
    upstream = OUT / args.init if args.init == "chunk-extra-raw" else folder(args.init)
    info = read(upstream / "info.json")
    result = read(upstream / "result.json")
    digest = sha(upstream / "best.safetensors")
    require(
        result["weights_sha256"] == digest and info["schema"] == "simv4-raw-50", "Неверный адаптер"
    )
    if args.init == "chunk-extra-raw":
        require(
            digest == "aa5035dd3bea061ac30eab9365591f8abc717c0b91024b2e0d5fdcdf0c26f583",
            "Не тот адаптер на 288 train",
        )
    else:
        require(info["trainer"] == "direct-v1", "Нужен исходный адаптер direct")
    return dict(
        name=args.init,
        weights_sha256=digest,
        metadata_sha256=sha(upstream / "info.json"),
        step=result["step"],
        layers=info["layers"],
    )


def apply_overlay(net, overlay, base_sha):
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file

    if overlay["name"] == "real-v3":
        return
    path = OUT / overlay["name"] / "best.safetensors"
    require(sha(path) == overlay["weights_sha256"], "Изменение весов между проверкой и загрузкой")
    with safe_open(str(path), framework="pt") as f:
        require(f.metadata()["source"] == base_sha, "Иная исходная модель")
    parameters = dict(net.learned)
    loaded = load_file(str(path), device="cpu")
    require(
        set(loaded) == set(overlay["layers"]) <= set(parameters),
        "Уменьшение глубины при продолжении запрещено",
    )
    with torch.no_grad():
        for name, tensor in loaded.items():
            target = parameters[name]
            require(target.shape == tensor.shape and target.dtype == tensor.dtype, name)
            target.copy_(tensor)


def events(meta, targets):
    """Выбираем только по эталонным командам валидации. Случайность модели не влияет на выбор окон."""
    lo, hi = SETUP["gripper_deg"]
    jaw = np.deg2rad(lo + targets[:, STRIDE - 1, 5] * (hi - lo) / 100.0)
    ids = {}
    for i, (uid, tick) in enumerate(meta["rows"]):
        ids.setdefault(uid, []).append(i)
    selected = []
    for uid, indices in ids.items():
        first = next(i for i in indices if jaw[i] < 0.65)
        last = next(i for i in indices if i > first and jaw[i] > 0.8)
        group = [first - 1, first, first + 1, last - 1, last, last + 1]
        require(all(j in indices for j in group), uid)
        require(
            all(
                meta["rows"][i + 1][1] - meta["rows"][i][1] == STRIDE
                for i in (first - 1, first, last - 1, last)
            ),
            uid,
        )
        selected.append(group)
    return np.asarray(selected, dtype=np.int64)


def validate(net, args, cache, table, output, seed):
    """Проверка нативного вызова на 16 исходных изображениях и соседних окон до и после срабатывания пальцев."""
    from safetensors.numpy import load_file
    import torch

    part = "sim-val"
    path = folder(args.cache)
    data = load_file(str(path / (part + ".safetensors")))
    with np.load(path / "probe.npz", allow_pickle=False) as z:
        ids, rgb = z["ids"], z["rgb"]
    require(rgb.shape == (len(ids), 480, 640, 3) and rgb.dtype == np.uint8, "Входной RGB")
    event = events(table, data["action"])
    all_ids = np.r_[ids, event.ravel()]
    src = base.load_partition(net, args, cache, part)
    generator = torch.Generator(device="cuda").manual_seed(seed)
    gen = torch.randn((len(all_ids), HORIZON, 32), device="cuda", generator=generator)
    net.eval()
    native, cached = [], []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for start in range(0, len(ids), 4):
            ix = slice(start, start + 4)
            q = src["state"][torch.as_tensor(ids[ix], device="cuda")]
            net.policy.reset()
            guess = net.policy.predict_action_chunk(net.inputs(rgb[ix], q), noise=gen[ix].clone())
            native.append(guess.float())
        for start in range(0, len(all_ids), 8):
            ix = all_ids[start : start + 8]
            state = src["state"][torch.as_tensor(ix, device="cuda")]
            visual = torch.as_tensor(src["visual"][ix]).view(torch.bfloat16).cuda()
            z = gen[start : start + len(ix)].clone()
            for k in range(base.DENOISE):
                t = torch.full((len(ix),), 1 - k / base.DENOISE, device="cuda")
                z = z - net.prepared(visual, state, z, t) / base.DENOISE
            cached.append(z[:, :, :6].float())
    predicted = torch.cat(native).cpu().numpy()
    fast = torch.cat(cached).cpu().numpy()
    require(fast.shape == (len(all_ids), 50, 6) and np.isfinite(fast).all(), "Неверный прогноз")
    mean, std = (t.detach().cpu().numpy() for t in (net.u_mean, net.u_std))
    normalized = (data["action"][ids] - mean) / (std + 1e-8)
    mask = np.ones((len(ids), HORIZON), dtype=bool)
    metrics = dict(
        n=len(ids),
        native=base.metrics(predicted, normalized, mask, std),
        difference=base.metrics(fast[: len(ids)], predicted, mask, std),
        noise_sha256=array_hash(gen.cpu().numpy()),
    )
    output_u = fast[len(ids) :].reshape(len(event), 6, HORIZON, 6) * (std + 1e-8) + mean
    truth = data["action"][event]
    actual = np.abs(output_u[:, :, :STRIDE] - truth[:, :, :STRIDE])
    delta = np.abs(output_u[:, [0, 1, 3, 4], STRIDE:CONSUMED] - output_u[:, [1, 2, 4, 5], :OVERLAP])
    lo, hi = SETUP["gripper_deg"]
    jaw = np.deg2rad(lo + output_u[:, :, STRIDE - 1, 5] * (hi - lo) / 100.0)

    def report(d):
        return dict(
            arm_mae_deg=float(d[..., :5].mean()),
            grip_mae_points=float(d[..., 5].mean()),
            arm_p95_deg=float(np.percentile(d[..., :5], 95)),
        )

    metrics["events"] = dict(
        episodes=len(event),
        near=report(actual),
        overlap=report(delta),
        closed=int(np.sum(jaw[:, 1] < 0.65)),
        open=int(np.sum(jaw[:, 4] > 0.8)),
        closed_next=int(np.sum(jaw[:, 2] < 0.65)),
        open_next=int(np.sum(jaw[:, 5] > 0.8)),
    )
    np.savez(
        output / "diagnostics.npz",
        ids=ids,
        native=predicted * (std + 1e-8) + mean,
        event=event,
        pred=output_u,
        target=truth,
    )
    metrics["sha256"] = sha(output / "diagnostics.npz")
    return metrics


def engine(args, cache, table, labels, order, plan, overlay, initial):
    import torch
    import simv4_smol as s
    from simv4_chunk_model import FullUnit

    start = time.perf_counter()
    s.resource_setup(args.budget)
    torch.set_num_threads(2)
    net = FullUnit(s.base_policy().cuda(), args)
    require(
        net.policy.config.num_steps == base.DENOISE and cache["source"] == s.BASE_SPEC["sha256"],
        "Неверная основа SmolVLA",
    )
    apply_overlay(net, overlay, s.BASE_SPEC["sha256"])
    out = folder(args.run)
    out.mkdir(exist_ok=False)
    files = [
        Path(__file__).resolve(),
        *(
            ROOT / "scripts" / ("simv4_" + suffix + ".py")
            for suffix in (
                "direct_profile",
                "direct_data",
                "direct_cache",
                "chunk_extra",
                "chunk_train",
                "chunk_model",
                "native",
                "smol",
                "flow",
            )
        ),
    ]
    metadata = dict(
        schema="simv4-raw-50",
        trainer="direct-v1",
        cmd=sys.argv[1:],
        config=vars(args),
        source=s.BASE_SPEC,
        initial=initial,
        seed=args.seed,
        layers=[k for k, _ in net.learned],
        params=sum(v.numel() for _, v in net.learned),
        selection="last_fixed_step",
        plan=plan,
        cache_sha256=sha(folder(args.cache) / "index.json"),
        cache=cache["sets"],
        initial_overlay=overlay,
        files={p.name: sha(p) for p in files},
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0),
        python=sys.version,
    )
    print("START", args.init, metadata["params"], base.resource_guard(), flush=True)
    training = train(net, args, cache, order, plan, out, metadata, labels["action"], labels["edge"])
    net.zero_grad(set_to_none=True)
    gc.collect()
    torch.cuda.empty_cache()
    checksum = base.write_checkpoint(net, out, s.BASE_SPEC["sha256"])
    print("SAVED", args.steps, checksum, base.resource_guard(), flush=True)
    validation = validate(net, args, cache, table["sim-val"], out, plan["validation_seed"])
    print("DIAGNOSTICS", validation, base.resource_guard(), flush=True)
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
    save(out / "result.json", result)
    print("TRAINED", args.run, checksum, result["total_wall_s"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run")
    parser.add_argument("--cache", required=True)
    parser.add_argument("--init", default="chunk-extra-raw")
    parser.add_argument("--steps", type=int, default=3120)
    parser.add_argument("--warmup", type=int, default=120)
    parser.add_argument("--interval", type=int, default=120)
    parser.add_argument("--seed", type=int, default=104519)
    parser.add_argument("--lr", type=float, default=4e-5)
    parser.add_argument("--batch", type=int, choices=(8, 12, 16), default=8)
    parser.add_argument("--depth", type=int, choices=(2, 4), default=2)
    parser.add_argument("--horizon-weights", nargs=3, type=float, default=(2.0, 1.0, 0.5))
    parser.add_argument("--grip-edge", type=float, default=2.5)
    parser.add_argument("--consistency", type=float, default=0.25)
    parser.add_argument("--transition", type=float, default=0.25)
    parser.add_argument("--correction", type=float, default=0.0)
    parser.add_argument("--correction-ticks", type=int, default=40)
    parser.add_argument("--budget", type=int, default=3700)
    parser.add_argument("--min-commit", type=int, default=5700)
    parser.add_argument(
        "--check", action="store_true", help="Проверка входов без Torch и загрузки модели"
    )
    parser.set_defaults(width=512)
    args = parser.parse_args()
    require(
        0 <= args.transition < 1
        and 0 <= args.correction < 1
        and args.transition + args.correction < 1,
        "Укажите доли для переходов и коррекций",
    )
    require(
        1 <= args.steps <= 50000
        and min(args.warmup, args.interval, args.budget, args.min_commit, args.correction_ticks)
        > 0,
        "Параметры расписания",
    )
    require(
        args.seed >= 0
        and all(
            math.isfinite(x) and x > 0 for x in [args.lr, args.grip_edge, *args.horizon_weights]
        )
        and math.isfinite(args.consistency)
        and args.consistency >= 0,
        "Параметры оптимизации",
    )
    if not args.check:
        require(args.run and not folder(args.run).exists(), "Нужен новый каталог direct-...")
    memory_check(2600)
    from safetensors.numpy import load_file

    cache, table = load_index(args.cache)
    labels = load_file(str(folder(args.cache) / "sim-train.safetensors"))
    order, plan = schedule(args, table["sim-train"], labels)
    overlay = initial_overlay(args)
    print("SCHEDULE", plan, flush=True)
    if args.check:
        val = load_file(str(folder(args.cache) / "sim-val.safetensors"))
        selection = events(table["sim-val"], val["action"])
        print("CHECKED", selection.shape, overlay["name"], memory_check(2600), flush=True)
        return
    initial = base.check(5600, args.budget + 1380, 1024, commit=args.min_commit)
    engine(args, cache, table, labels, order, plan, overlay, initial)


if __name__ == "__main__":
    main()
