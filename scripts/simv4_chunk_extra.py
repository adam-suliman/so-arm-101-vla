"""Отдельный опыт SmolVLA на 288 симуляционных траекториях. Архитектура исходных 50×6 сохранена."""

from __future__ import annotations

import argparse
from collections import defaultdict
import ctypes
import math
import os
from pathlib import Path
import sys
import time

import simv4_chunk_train as base
from simv4_chunk_train import HORIZON, OUT, ROOT, array_hash, read, require, sha

STRIDE = 10
CONSUMED = 24  # 10 исполняемых + 15 видимых в окне сглаживания − 1
OVERLAP = CONSUMED - STRIDE


def memory_check(mib):
    """Для проверки траекторий не нужны Torch и запрос состояния видеокарты."""
    import psutil

    process = psutil.Process().memory_info()
    avail = psutil.virtual_memory().available // 2**20
    if os.name == "nt":

        class Status(ctypes.Structure):
            _fields_ = [("size", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [
                (key, ctypes.c_uint64)
                for key in ("ram", "free", "total", "commit", "va", "vf", "ext")
            ]

        status = Status()
        status.size = ctypes.sizeof(status)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise OSError("GlobalMemoryStatusEx")
        avail = min(avail, status.commit // 2**20)
    peak = getattr(process, "peak_pagefile", process.rss) // 2**20
    require(avail >= mib, f"Свободно RAM/commit {avail}, требуется {mib} МиБ")
    return dict(available_mib=avail, peak_commit_mib=peak)


def schedule(args, data):
    """По две соседние передачи управления на каждую пару. Последний блок не переходит в другой эпизод."""
    import numpy as np

    rows = data["sim-train"]["rows"]
    index = {tuple(row): i for i, row in enumerate(rows)}
    pairs = np.array(
        [
            (i, index[uid, frame + STRIDE])
            for i, (uid, frame) in enumerate(rows)
            if (uid, frame + STRIDE) in index
        ],
        dtype=np.int64,
    )
    require(len(pairs) and len(np.unique(pairs)) == len(rows), "Потеря окна при составлении пар")
    rng = np.random.default_rng(args.seed + 1)
    # В каждой эпохе перебираются все соседние пары в новом порядке.
    count = args.steps * (args.batch // 2)
    order = np.concatenate([rng.permutation(pairs) for _ in range(math.ceil(count / len(pairs)))])
    order = order[:count].reshape(args.steps, args.batch)
    # Валидационные индексы и шум сохраняют контракт исходного сравнения.
    _, val, p = base.schedule(argparse.Namespace(**dict(vars(args), steps=1)), data)
    plan = {
        key: p[key]
        for key in (
            "seed",
            "batch",
            "time_seed",
            "noise_seed",
            "validation_seed",
            "validation_offset_seed",
            "validation",
        )
    }
    plan.update(
        steps=args.steps,
        pair_count=len(pairs),
        real_draws=0,
        sim_draws=order.size,
        pairs_drawn=count,
        unique_windows=int(np.unique(order).size),
        order_sha256=array_hash(order),
        source="sim-train",
        target=args.targets,
        replan=STRIDE,
        motion_window=CONSUMED,
        overlap=OVERLAP,
        overlap_scale=args.consistency,
        horizon_weights=list(args.horizon_weights),
        gripper_edge_weight=args.grip_edge,
        gripper_change_points=0.05,
    )
    return order, val, plan


def replay(start, values, setup, limits):
    """Восстанавливает цикл команд из simv4_chunk_tracks.py с той же историей двух предшествующих целей."""
    import numpy as np
    from src.rabbit_sim import MotionPlan

    smooth = MotionPlan(setup, limits, start)
    extended = np.pad(values, ((0, HORIZON), (0, 0)), mode="edge")
    u = [
        q
        for j in range(0, len(values), STRIDE)
        for q, _, _ in smooth.block(extended[j : j + HORIZON], STRIDE)
    ]
    return np.array(u[: len(values)], np.float32)


def convert(rad, setup):
    """Векторизованная state_for_policy. Пять осей в градусах, раскрытие в процентах."""
    import numpy as np

    degrees = np.rad2deg(np.asarray(rad, dtype=np.float64))
    degrees[:, :5] -= setup["sim_zero_deg"]
    lo, hi = setup["gripper_deg"]
    degrees[:, 5] = np.clip((degrees[:, 5] - lo) * 100 / (hi - lo), 0.0, 100.0)
    return degrees


def trajectories(args, data, split, full=False):
    """Читает только train или val. Для входа используются только состояния и сохранённые RGB."""
    import json
    import numpy as np
    from safetensors.numpy import load_file
    from src.simv4_action import LIMITS
    from src.simv4_cases import SETUP
    from src.rabbit_sim import state_for_policy, action_for_sim

    part = "sim-" + split
    meta = data[part]
    folder = OUT / args.tracks
    source = folder / (split + ".jsonl")
    settings = read(folder / "run.json")
    require(
        settings["setup"] == SETUP and SETUP["motion"]["lookahead"] + STRIDE - 1 == CONSUMED,
        "Изменилось сглаживание исходных демонстраций",
    )
    config = read(ROOT / "configs/rabbit_search.json")
    require(config["policy"]["actions_per_replan"] == STRIDE, "Сменился интервал перепланирования")
    require(sha(source) == meta["parent_sha256"], f"Сменился журнал {part}")
    labels = OUT / args.cache / (part + ".safetensors")
    require(sha(labels) == read(OUT / args.cache / "index.json")["sets"][part]["label_hash"], part)
    cached = load_file(str(labels))
    by_episode = defaultdict(list)
    for i, (uid, frame) in enumerate(meta["rows"]):
        by_episode[uid].append((i, frame))
    expected = {"train": 288, "val": 48}[split]
    require(len(by_episode) == expected, f"Ожидалось {expected} эпизодов {split}")
    width = STRIDE if split == "train" else 30
    y = np.empty_like(cached["action"])
    grip = np.empty(y.shape[:2], dtype=np.bool_)
    history = np.empty((len(y), 2, 6), dtype=np.float64)
    tested, seen = 0, set()
    mismatch, peak = 0.0, 0.0
    double = []
    for line in source.read_bytes().splitlines():
        item = json.loads(line)
        uid = item["case"]["id"]
        require(
            uid in by_episode and uid not in seen and item["split"] == split and item["full"], uid
        )
        seen.add(uid)
        if len(seen) % 8 == 1:
            memory_check(2600)
        path = folder / item["file"]
        require(
            path.parent.resolve() == folder.resolve() and sha(path) == item["sha256"], str(path)
        )
        with np.load(path, allow_pickle=False) as f:
            raw, applied, start = f["raw"], f["commands"], f["home"]
            observed = np.vstack([f["initial"][:6], f["track"][:-1, :6]])
        length = len(raw)
        require(
            length == item["n"] and raw.shape == observed.shape == applied.shape == (length, 6), uid
        )
        require(all(np.isfinite(x).all() for x in (raw, applied, observed, start)), uid)
        raw_u, issued = convert(raw, SETUP), convert(applied, SETUP)
        require(np.array_equal(raw_u[0], state_for_policy(raw[0], SETUP)), "Система координат")
        require(
            np.allclose(action_for_sim(raw_u[-1], SETUP), raw[-1], rtol=0, atol=1e-7), "Единицы raw"
        )
        ids, frames = np.asarray(by_episode[uid], dtype=np.int64).T
        require(np.array_equal(frames, np.arange(0, length, width)), "Неверный шаг сохранения")
        ix = (frames[:, None] + np.arange(HORIZON)).clip(max=length - 1)
        target = raw_u if args.targets == "raw" else issued
        y[ids] = target[ix]
        edge = np.abs(np.diff(target[:, 5], prepend=target[0, 5])) > 0.05
        grip[ids] = edge[ix]
        prior = np.vstack((start, start, applied))
        history[ids] = prior[frames[:, None] + np.arange(2)]
        require(
            np.array_equal(convert(observed[frames], SETUP).astype("f"), cached["state"][ids]), uid
        )
        require(np.array_equal(issued[ix].astype("f"), cached["action"][ids]), uid)
        require(np.array_equal(np.minimum(length - frames, HORIZON), cached["valid"][ids]), uid)
        if full or tested == 0:
            once = replay(start, raw_u, SETUP, LIMITS)
            d = np.abs(once - applied)
            mismatch = max(mismatch, float(d.max()))
            require(np.array_equal(once, applied), f"Другое воспроизведение {uid}, {mismatch} рад")
            # Реальный тензор обучения хранится в FP32. Отдельно измеряем влияние этого округления.
            rounded = replay(start, raw_u.astype("f"), SETUP, LIMITS)
            peak = max(peak, float(np.abs(rounded - applied).max()))
            require(peak < 1e-5, f"Слишком большая ошибка FP32 {peak} рад")
            double.append(np.rad2deg(abs(replay(start, issued, SETUP, LIMITS) - applied)))
            tested += 1
    require(set(by_episode) == seen and np.isfinite(y).all(), "Неполный набор")
    doubled = np.concatenate(double, axis=0)
    diagnostic = dict(
        episodes=len(seen),
        windows=len(y),
        replayed=tested,
        replay_max_rad=mismatch,
        replay_fp32_max_rad=peak,
        double_max_deg=doubled.max(0).tolist(),
        double_mae_deg=doubled.mean(0).tolist(),
        gripper_edge_steps=int(grip.sum()),
        target_sha256=array_hash(y),
        journal_sha256=sha(source),
        label_sha256=sha(labels),
    )
    print("TRAJECTORIES", part, diagnostic, flush=True)
    return y, grip, history, diagnostic


def objective(velocity, y, noise, time_t, valid, grip, temporal, edge_scale, consistency):
    """Один вызов эксперта. Две независимые реализации шума на общей части команд соседних окон."""
    residual = velocity[:, :, :6].float() - (noise[:, :, :6] - y)
    weights = temporal * valid
    finger = weights * (1.0 + (edge_scale - 1.0) * grip)
    loss = (
        (residual[:, :, :5].square().sum(-1) * weights).sum()
        + (residual[:, :, 5].square() * finger).sum()
    ) / (5.0 * weights.sum() + finger.sum()).clamp_min(1.0)
    # x_t = (1-t)y + t z и v = z-y. Ошибка реконструкции y равна -t*(v_hat-v).
    # У соседей абсолютные целевые команды на общем участке идентичны.
    clean_error = time_t[:, None, None] * residual
    delta = clean_error[::2, STRIDE:CONSUMED] - clean_error[1::2, :OVERLAP]
    both = valid[::2, STRIDE:CONSUMED] & valid[1::2, :OVERLAP]
    agreement = (delta.square().sum(-1) * both).sum() / (6.0 * both.sum()).clamp_min(1.0)
    return loss + consistency * agreement, loss, agreement


def train(net, args, cache, order, plan, output, info, targets, edge):
    """Как в парном тренере, но на одной sim-части и соседних парах в одном графе."""
    import numpy as np
    import psutil
    import torch
    import torch.nn.functional as F
    from src.simv4_cases import save

    batch, steps = args.batch, args.steps
    src = base.load_partition(net, args, cache, "sim-train")
    del src["target"]
    action = (torch.from_numpy(targets).cuda() - net.u_mean) / (net.u_std + 1.0e-8)
    valid = src["valid"]
    change = torch.from_numpy(edge).cuda()
    train_ids = torch.as_tensor(order, device="cuda")
    temporal = torch.tensor(
        [args.horizon_weights[0]] * STRIDE
        + [args.horizon_weights[1]] * OVERLAP
        + [args.horizon_weights[2]] * (HORIZON - CONSUMED),
        device="cuda",
        dtype=torch.float32,
    )
    require(bool(torch.isfinite(action).all()), "Невалидные цели")
    torch.manual_seed(plan["time_seed"])
    times = net.policy.model.sample_time(batch * steps, torch.device("cuda")).reshape(steps, batch)
    plan["time_table_sha256"] = array_hash(times.cpu().numpy())
    generator = torch.Generator(device="cuda").manual_seed(plan["noise_seed"])
    params = [param for _, param in net.learned]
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
    visual = torch.empty((batch, *src["visual"].shape[1:]), device="cuda", dtype=torch.bfloat16)
    noise = torch.zeros((batch, HORIZON, 32), device="cuda", dtype=torch.float32)
    moment = torch.full((batch,), 0.5, device="cuda")
    diagnostics = torch.empty((steps, 4), device="cuda")
    controls = torch.empty((steps, batch), device="cuda")
    recorded = {}

    def copy_visual(i):
        rows = np.asarray(src["visual"][order[i]])
        visual.copy_(torch.as_tensor(rows).view(torch.bfloat16).cuda(non_blocking=True))

    def body():
        optimizer.zero_grad(set_to_none=True)
        y = action[ids]
        z = moment[:, None, None] * noise + (1.0 - moment[:, None, None]) * F.pad(y, (0, 26))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            velocity = net.prepared(visual, src["state"][ids], z, moment)
        loss, weighted, agreement = objective(
            velocity,
            y,
            noise,
            moment,
            valid[ids],
            change[ids],
            temporal,
            args.grip_edge,
            args.consistency,
        )
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, foreach=True)
        optimizer.step()
        recorded["stats"] = torch.stack(
            [v.detach().float() for v in (loss, norm, weighted, agreement)]
        )

    copy_visual(0)
    head = net.policy.model.action_out_proj.weight
    anchor = head.detach().clone()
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
        base.resource_guard(),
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
    require(torch.equal(anchor, head), "Прогрев изменил параметры")
    torch.cuda.synchronize()
    proc, events = psutil.Process(), []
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
        require(int(optimizer.state[head]["step"].item()) == step, "Неверный счётчик AdamW")
        sample = diagnostics[last:step].cpu().numpy()
        require(np.isfinite(sample).all(), f"Невалидная ошибка на шаге {step}")
        mem = proc.memory_info()
        row = dict(zip(("loss", "grad", "weighted", "agreement"), map(float, sample.mean(0))))
        row.update(
            step=step,
            lr=float(rate),
            step_ms=round((now - tick) * 1000 / (step - last), 3),
            wall_s=round(now - start, 3),
            peak_vram=int(torch.cuda.max_memory_allocated() // 2**20),
            reserved=int(torch.cuda.max_memory_reserved() // 2**20),
            peak_commit=int(getattr(mem, "peak_pagefile", mem.rss) // 2**20),
            rss=int(getattr(mem, "peak_wset", mem.rss) // 2**20),
            free=base.resource_guard(),
        )
        events.append(row)
        save(output / "progress.json", events)
        print("STEP", row, flush=True)
        last, tick = step, time.perf_counter()
    require(not torch.equal(anchor, head), "Выходная проекция не обновилась")
    return dict(
        train_wall_s=time.perf_counter() - start,
        noise_probe_sha256=array_hash(controls.cpu().numpy()),
        loss=events[-1]["loss"],
        peak_vram=events[-1]["peak_vram"],
        reserved=events[-1]["reserved"],
    )


def drift_metrics(prediction, target, commands, history, frames):
    """Входные состояния учителя. Измеряем один интервал исполнения и перекрытие на валидации."""
    import numpy as np
    from src.rabbit_sim import MotionPlan
    from src.simv4_action import LIMITS
    from src.simv4_cases import SETUP

    require(prediction.shape == target.shape == commands.shape, "Форма контрольных блоков")
    require(np.isfinite(prediction).all(), "Невалидные прогнозы")
    planner = MotionPlan(SETUP, LIMITS, history[0, 1])
    sent = np.empty((len(prediction), STRIDE, 6))
    for k, block in enumerate(prediction):
        planner.q = history[k, 1].copy()
        planner.velocity = history[k, 1] - history[k, 0]
        sent[k] = np.stack([q for q, _, _ in planner.block(block, STRIDE)])
    physical = convert(sent.reshape(-1, 6), SETUP).reshape(sent.shape)
    error = physical - commands[:, :STRIDE]

    def summary(x):
        ax = np.abs(x)
        return dict(
            arm_mae_deg=float(ax[..., :5].mean()),
            arm_p95_deg=float(np.percentile(ax[..., :5], 95)),
            grip_mae_points=float(ax[..., 5].mean()),
            bias=x.reshape(-1, 6).mean(0).tolist(),
        )

    lo, hi = SETUP["gripper_deg"]
    jaw = sent[:, -1, 5]
    reference = np.deg2rad(lo + commands[:, STRIDE - 1, 5] * (hi - lo) / 100.0)
    close = (frames == 120) & (reference < 0.65)
    release = (frames == 360) & (reference > 0.8)
    require(close.any() and release.any(), "Нет примеров закрытия или открытия")
    # Валидационные наблюдения идут через 30 тактов, поэтому проверяем 20 общих.
    require(np.array_equal(target[::2, 30:], target[1::2, :20]), "Нарушение временного совмещения")
    delta = prediction - target
    return dict(
        n=len(frames),
        first10=summary(delta[:, :STRIDE]),
        lookahead=summary(delta[:, STRIDE:CONSUMED]),
        rest=summary(delta[:, CONSUMED:]),
        issued_first10=summary(error),
        end_bias=summary(error[:, -1]),
        overlap30=summary(prediction[::2, 30:] - prediction[1::2, :20]),
        jaw_closed=[int(np.sum(jaw[close] < 0.65)), int(close.sum())],
        jaw_open=[int(np.sum(jaw[release] > 0.8)), int(release.sum())],
    )


def probe(net, args, data, cache, output, reference):
    """Дополнительная диагностика на валидации по кэшированному зрению. Метрика политики остаётся физической."""
    import numpy as np
    import torch
    from safetensors.numpy import load_file

    labels, history = reference
    lookup = {tuple(row): i for i, row in enumerate(data["sim-val"]["rows"])}
    uids = sorted({x[0] for x in lookup})[: args.probe_episodes]
    frames = np.tile([90, 120, 150, 180, 300, 330, 360, 390], len(uids))
    names = np.repeat(uids, 8)
    ids = np.array([lookup[uid, int(frame)] for uid, frame in zip(names, frames, strict=True)])
    known = load_file(str(OUT / args.cache / "sim-val.safetensors"))
    require((known["valid"][ids] == HORIZON).all(), "Укороченное контрольное окно")
    part = base.load_partition(net, args, cache, "sim-val")
    gen = torch.Generator(device="cuda").manual_seed(args.seed + 8)
    predicted = []
    net.eval()
    with torch.no_grad():
        for i in range(0, len(ids), 8):
            subset = ids[i : i + 8]
            state = part["state"][torch.as_tensor(subset, device="cuda")]
            visual = torch.as_tensor(part["visual"][subset]).view(torch.bfloat16).cuda()
            z = torch.randn((len(subset), HORIZON, 32), device="cuda", generator=gen)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                for k in range(base.DENOISE):
                    t = torch.full((len(subset),), 1.0 - k / base.DENOISE, device="cuda")
                    z = z - net.prepared(visual, state, z, t) / base.DENOISE
            predicted.append((z[:, :, :6] * (net.u_std + 1e-8) + net.u_mean).cpu().numpy())
    pred = np.concatenate(predicted)
    report = drift_metrics(pred, labels[ids], known["action"][ids], history[ids], frames)
    artifact = output / "drift.npz"
    np.savez(
        artifact,
        uid=names,
        frame=frames,
        pred=pred,
        target=labels[ids],
        history=history[ids],
        issued=known["action"][ids],
    )
    report.update(episodes=len(uids), seed=args.seed + 8, sha256=sha(artifact))
    return report


def engine(
    args, output, initial, data, cache, order, indices, plan, targets, edge, report, reference
):
    import gc
    from importlib.metadata import version
    import simv4_smol as s
    import torch
    from src.simv4_cases import save
    from simv4_chunk_model import FullUnit

    start = time.perf_counter()
    s.resource_setup(args.budget)
    torch.set_num_threads(2)
    net = FullUnit(s.base_policy().cuda(), args)
    require(
        net.policy.config.num_steps == base.DENOISE
        and net.policy.config.resize_imgs_with_padding[1] == args.width,
        "Не тот контракт SmolVLA",
    )
    require(cache["source"] == s.BASE_SPEC["sha256"], "Другая основа визуальных признаков")
    files = [
        Path(__file__),
        *(
            ROOT / "scripts" / ("simv4_" + suffix + ".py")
            for suffix in (
                "chunk_train",
                "chunk_data",
                "chunk_tracks",
                "chunk_cache",
                "chunk_model",
                "smol",
                "flow",
                "native",
            )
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
        trajectory_check=report,
        additional_files={
            p: sha(ROOT / p)
            for p in (
                "src/rabbit_sim.py",
                "src/simv4_action.py",
                "configs/rabbit_search.json",
                "configs/sim_rabbit_vla_smooth.json",
            )
        },
    )
    print("MODEL", info["params"], cache["source"], base.resource_guard(), flush=True)
    training = train(net, args, cache, order, plan, output, info, targets, edge)
    net.zero_grad(set_to_none=True)
    gc.collect()
    torch.cuda.empty_cache()
    checksum = base.write_checkpoint(net, output, s.BASE_SPEC["sha256"])
    print("SAVED", args.steps, checksum, base.resource_guard(), flush=True)
    validation = {}
    for k, part in enumerate(("real-val", "sim-val")):
        validation[part] = base.validate(
            net, args, data, cache, part, indices[part], plan["validation_seed"] + k
        )
        print("VALIDATION", part, validation[part]["native"], base.resource_guard(), flush=True)
    drift = probe(net, args, data, cache, output, reference)
    print("DRIFT", drift, base.resource_guard(), flush=True)
    result = dict(
        best=args.steps,
        step=args.steps,
        selection="last_fixed_step",
        weights_sha256=checksum,
        train=training,
        validation=validation,
        drift=drift,
        total_wall_s=time.perf_counter() - start,
        peak_reserved_mib=int(torch.cuda.max_memory_reserved() // 2**20),
        reload="ok",
    )
    save(output / "result.json", result)
    print("TRAINED", output.name, checksum, result["total_wall_s"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", help="Новое имя в outputs/rabbit-sim-v4")
    p.add_argument("--targets", choices=("raw", "issued"), default="raw")
    p.add_argument("--batch", type=int, choices=(8, 12, 16), default=8)
    p.add_argument("--depth", type=int, choices=(2, 4), default=2)
    p.add_argument("--steps", type=int, default=6480)
    p.add_argument("--interval", type=int, default=180)
    p.add_argument("--warmup", type=int, default=240)
    p.add_argument("--lr", type=float, default=8.0e-5)
    p.add_argument("--seed", type=int, default=104519)
    p.add_argument("--budget", type=int, default=3700)
    p.add_argument("--min-commit", type=int, default=5700)
    p.add_argument("--probe-episodes", type=int, default=48)
    p.add_argument("--horizon-weights", nargs=3, type=float, default=(2.0, 1.0, 0.5))
    p.add_argument("--grip-edge", type=float, default=2.5)
    p.add_argument("--consistency", type=float, default=0.25)
    p.add_argument(
        "--check-data", action="store_true", help="Проверить состав и соседство окон без Torch"
    )
    p.add_argument(
        "--check-tracks",
        action="store_true",
        help="Воспроизвести все команды train/val на CPU без Torch",
    )
    p.add_argument(
        "--check-cache", action="store_true", help="Дополнительно сверить все файлы кэша без Torch"
    )
    p.set_defaults(
        source="sim",
        data="chunkset",
        cache="chunk512",
        tracks="chunk-tracks",
        width=512,
        val_count=64,
    )
    args = p.parse_args()
    dry = args.check_data or args.check_tracks or args.check_cache
    if not dry and (not args.run or args.run in (".", "..") or Path(args.run).name != args.run):
        p.error("Укажите --run с именем нового каталога")
    if (
        not 1 <= args.probe_episodes <= 48
        or args.steps < 1
        or args.steps > 50000
        or args.seed < 0
        or min(args.warmup, args.interval, args.budget, args.min_commit) < 1
        or not all(
            math.isfinite(x) and x > 0 for x in (*args.horizon_weights, args.grip_edge, args.lr)
        )
        or not math.isfinite(args.consistency)
        or args.consistency < 0
    ):
        p.error("Проверьте значения параметров обучения")
    memory_check(2600)
    data = base.metadata(args)
    order, indices, plan = schedule(args, data)
    print("PLAN", {k: v for k, v in plan.items() if k != "validation"}, flush=True)
    if args.check_tracks or not dry:
        targets, edge, _, report = trajectories(args, data, "train", args.check_tracks)
    if args.check_tracks or not dry:
        if args.check_tracks:
            del targets, edge
        val_target, _, val_history, val_report = trajectories(args, data, "val", args.check_tracks)
    if args.check_cache or not dry:
        cache = base.cache_index(args, data)
    if dry:
        print("CHECKED", memory_check(2600), flush=True)
        return
    output = OUT / args.run
    require(not output.exists(), f"Каталог уже существует {output}")
    initial = base.check(5600, args.budget + 1380, 1024, commit=args.min_commit)
    output.mkdir(exist_ok=False)
    engine(
        args,
        output,
        initial,
        data,
        cache,
        order,
        indices,
        plan,
        targets,
        edge,
        {"train": report, "val": val_report},
        (val_target, val_history),
    )


if __name__ == "__main__":
    main()
