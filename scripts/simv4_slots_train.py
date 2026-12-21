"""Начальные условия эксперта 50×6. Состояние обзора и код времени будущей команды."""

import argparse
import sys
import time
import math
from pathlib import Path

from simv4_budget import ROOT, OUT, free, check

sys.path.insert(0, str(ROOT))
from src.benchmark_sources import matches_source
from src.simv4_manifest import digest
from src.simv4_cases import save
from src.simv4_horizon import STRIDE, XT, POSE_SCALE


from simv4_horizon_train import read, examples


def run(a):
    t0 = time.perf_counter()
    initial = check(6810, a.budget + 1290, 1800, commit=6460)
    import simv4_slots_model as h
    from simv4_horizon_cache import samples
    import torch
    import numpy as np
    import psutil
    from safetensors.torch import load_file, save_file

    h.s.resource_setup(a.budget)
    torch.set_num_threads(2)
    s = OUT / a.cache
    meta = read(s / "index.json")
    assert meta["source"] == h.s.BASE_SPEC["sha256"] and meta["schema"] == "horizon-vision-1"
    a.width = meta["width"]
    for file, sha in meta["files"].items():
        assert matches_source(file, digest(ROOT / file), sha), file
    d = OUT / a.run
    d.mkdir(exist_ok=False)
    train, val = [examples(s, k, meta["sets"][k]) for k in ("train", "val")]
    assert not set(train["seeds"]) & set(val["seeds"])
    net = h.Model(h.s.base_policy().cuda(), a)
    if a.adapter:
        p = OUT / a.adapter
        assert digest(p / "best.safetensors") == read(p / "result.json")["weights_sha256"]
        net.restore(load_file(str(p / "best.safetensors")))
    state_linear = net.policy.model.state_proj
    assert isinstance(state_linear, torch.nn.Linear) and state_linear.in_features == 32
    if a.drop_q == 1.0:
        # At inference q will still be measured by the controller. The action model
        # cannot use q through either the zeroed projection or the 26 slot channels.
        with torch.no_grad():
            state_linear.weight[:, :6].zero_()
    files = dict(meta["files"])
    sources = [
        Path(__file__).resolve(),
        ROOT / "scripts/simv4_horizon_train.py",
        ROOT / "scripts/simv4_horizon_model.py",
        ROOT / "src/simv4_slot_clock.py",
        Path(h.__file__).resolve(),
        s / "index.json",
        ROOT / "scripts/simv4_chunk_model.py",
        ROOT / "scripts/simv4_flow.py",
        ROOT / "scripts/simv4_native.py",
    ]
    if a.adapter:
        sources.append(OUT / a.adapter / "best.safetensors")
    for path in sources:
        files[path.relative_to(ROOT).as_posix()] = digest(path)
    b = a.batch
    num_train = len(train["x"])
    num_val = len(val["x"])
    # Для каждой контрольной фазы представлены разные исходные положения. Тесты не участвуют.
    rng = np.random.default_rng(a.seed)
    per = min(num_val, (a.validation // b) * b)
    vi = rng.choice(num_val, per, replace=False)
    weights = [dict(params=[], mult=m) for m in (1.0, 0.25, 0.5)]
    params = []
    for name, p in net.learned:
        sub = 1 if ".lm_expert.layers." in name else 2 if ".lm_expert.norm" in name else 0
        weights[sub]["params"].append(p)
        params.append(p)
    assert all(g["params"] for g in weights)
    info = dict(
        schema="simv4-slots-1",
        args=vars(a),
        cmd=sys.argv[1:],
        source=meta["source"],
        sources=files,
        cache_sha=digest(s / "index.json"),
        initial=initial,
        train=num_train,
        validation=num_val,
        validation_rows=vi.tolist(),
        trainable=sum(p.numel() for p in params),
        layers=[k for k, _ in net.learned],
        task="Measured wrist at 3 Hz, 6 joints, 16 calibrated visual memory features, 10 clock features. "
        "Predictions are 50 absolute actions. First 10 passed to MotionPlan. "
        "Initial noise uses the same visual memory plus a future clock in 26 unused channels. "
        "The first six components carry no commanded joint information.",
        objective="0.40*executed MAE + 0.35*MAE shifted q + 0.10*p95 + 0.10*p95 shifted q + 0.05*all MAE",
        augmentation="Same-clock interpolation of measured joints, heteroscedastic noise on q and separate memory perturbations",
        seed=h.s.SEED,
        device=torch.cuda.get_device_name(0),
    )
    save(d / "info.json", info)
    order = rng.integers(0, num_train, (a.steps, b))
    shift = np.random.default_rng(a.seed + 31)
    # Команда и текущий кадр неизменны. Донор только из обучения и на том же такте.
    donor = (order + len(XT) * shift.integers(1, num_train // len(XT), order.shape)) % num_train
    assert np.all((donor != order) & ((donor - order) % len(XT) == 0))
    assert np.array_equal(
        train["x"][order[:3], 22:].cpu().numpy(), train["x"][donor[:3], 22:].cpu().numpy()
    )
    donor_ids = torch.as_tensor(donor, device="cuda")
    alpha = shift.uniform(0, a.mix, (a.steps, b, 1)) * (shift.random((a.steps, b, 1)) < a.prob)
    mixture = torch.as_tensor(alpha.astype("f"), device="cuda")
    magnitude = shift.uniform(0.1, 1.4, (a.steps, b, 1)).astype("f")
    q_noise = torch.as_tensor(magnitude, device="cuda")
    if a.drop_q:
        masks = np.random.default_rng(a.seed + 491).random((a.steps, b, 1)) >= a.drop_q
        use_q = torch.as_tensor(masks.astype("f"), device="cuda")
        q_mask = use_q[0].clone()
    bias = shift.normal(0, 1, (per, 6)) * np.deg2rad([2.0, 2.0, 2.0, 2.0, 3.0, 1.0]) / POSE_SCALE
    bias = torch.as_tensor(bias.astype("f"), device="cuda")
    times = rng.beta(1.5, 1.0, (a.steps, b)).astype("f")
    times[rng.random(times.shape) < 0.25] = 1.0
    if a.denoise == 1:
        times[:] = 1.0
    moment_table = torch.from_numpy(times).cuda()
    table = torch.from_numpy(order).cuda()
    lr = [torch.zeros((), device="cuda") for _ in weights]
    for g, r in zip(weights, lr):
        g["lr"] = r
    schedule = torch.tensor(
        [
            [
                a.lr
                * g["mult"]
                * min((i + 1) / a.warmup, 1.0)
                * (
                    0.02
                    + 0.98
                    * (
                        1
                        + math.cos(math.pi * max(0, i + 1 - a.warmup) / max(a.steps - a.warmup, 1))
                    )
                    / 2
                )
                for g in weights
            ]
            for i in range(a.steps)
        ],
        device="cuda",
        dtype=torch.float32,
    )
    opt = torch.optim.AdamW(
        weights, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0007, fused=True, capturable=True
    )
    ids = table[0].clone()
    t = moment_table[0].clone()
    transfer = donor_ids[0].clone()
    blend = mixture[0].clone()
    magnitude = q_noise[0].clone()
    jitter = torch.zeros((b, 32), device="cuda")
    gain = np.r_[
        np.deg2rad([0.5, 0.5, 0.5, 0.5, 0.7, 1.0]) / POSE_SCALE,
        np.array([0.003, 0.003, 0.006, 0.002, 0.003, 0.0, 0.0, 0.0] * 2),
        np.zeros(10),
    ].astype("f")
    gain[:6] *= a.augment
    gain[6:] *= a.jitter_memory
    aug = torch.as_tensor(gain, device="cuda")
    z = torch.zeros((b, 50, 32), device="cuda")
    generator = torch.Generator(device="cuda").manual_seed(a.seed + 1)
    buf = {}
    records = torch.empty(a.steps, 2, device="cuda")

    def visible(part, rows):
        return torch.from_numpy(part["vis"][rows]).view(torch.bfloat16).cuda(non_blocking=True)

    visual = visible(train, order[0])

    def body():
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x = train["x"][ids].clone()
            x[:, :6] = (
                torch.lerp(x[:, :6], train["x"][transfer, :6], blend)
                + jitter[:, :6] * aug[None, :6] * magnitude
            )
            if a.drop_q:
                x[:, :6] *= q_mask
            x[:, 6:] = x[:, 6:] + jitter[:, 6:] * aug[None, 6:]
            loss = net.loss(visual, x, train["y"][ids], z, t, ids % len(XT))
        loss.backward()
        clip = torch.nn.utils.clip_grad_norm_(params, 1.0, foreach=True)
        opt.step()
        buf["loss"] = torch.stack([loss.detach().float(), clip.detach().float()])

    @torch.no_grad()
    def quality(shuffle="normal"):
        predictions = []
        for i in range(0, per, b):
            index = vi[i : i + b]
            x = val["x"][index].clone()
            v = visible(val, index)
            if shuffle == "visual":
                v = v.roll(1, 0)
            if shuffle == "memory":
                x[:, 6:22] = x[:, 6:22].roll(1, 0)
            slots = torch.as_tensor(index % len(XT), device="cuda")
            if shuffle == "clock":
                x[:, 22:] = x[:, 22:].roll(1, 0)
                slots = slots.roll(1, 0)
            if shuffle == "q":
                x[:, :6] = x[:, :6].roll(1, 0)
            if shuffle == "bias":
                x[:, :6] += bias[i : i + b]
            predictions.append(net.sample(v, x, slots))
        predicted = torch.cat(predictions)
        degrees = torch.rad2deg(((predicted - val["y"][vi]) * net.gain).abs())
        error = degrees[:, :STRIDE]
        return dict(
            mae=float(error.mean()),
            p95=float(error.quantile(0.95)),
            all=float(degrees.mean()),
            by_axis=error.mean((0, 1)).tolist(),
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    anchor = net.policy.model.action_out_proj.weight.detach().clone()
    with torch.cuda.stream(stream):
        for _ in range(4):
            body()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    opt.zero_grad(set_to_none=True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        body()
    for item in opt.state.values():
        for value in item.values():
            if torch.is_tensor(value):
                value.zero_()
    assert torch.equal(anchor, net.policy.model.action_out_proj.weight)
    process = psutil.Process()
    print(
        "WARM",
        info["trainable"],
        buf["loss"].tolist(),
        int(torch.cuda.max_memory_reserved() / 2**20),
        free(),
        flush=True,
    )
    t1 = tick = time.perf_counter()
    last = 0
    recorded = []
    best = math.inf
    for i in range(a.steps):
        ids.copy_(table[i])
        transfer.copy_(donor_ids[i])
        blend.copy_(mixture[i])
        magnitude.copy_(q_noise[i])
        if a.drop_q:
            q_mask.copy_(use_q[i])
        visual.copy_(visible(train, order[i]))
        z.normal_(std=a.sigma, generator=generator)
        jitter.normal_(generator=generator)
        t.copy_(moment_table[i])
        for j, var in enumerate(lr):
            var.copy_(schedule[i, j])
        graph.replay()
        records[i].copy_(buf["loss"])
        step = i + 1
        if step not in (1, a.steps) and step % a.interval:
            continue
        torch.cuda.synchronize()
        now = time.perf_counter()
        assert int(opt.state[params[0]]["step"].item()) == step
        sample = records[last:step].cpu().numpy()
        assert np.isfinite(sample).all()
        if i > 3:
            assert not torch.equal(anchor, net.policy.model.action_out_proj.weight)
        result = quality()
        shifted = quality("bias")
        metric = (
            0.4 * result["mae"]
            + 0.35 * shifted["mae"]
            + 0.1 * result["p95"]
            + 0.1 * shifted["p95"]
            + 0.05 * result["all"]
        )
        assert math.isfinite(metric)
        if metric < best:
            tmp = d / "best.partial"
            save_file(
                net.fitted(), str(tmp), metadata={"source": meta["source"], "step": str(step)}
            )
            tmp.replace(d / "best.safetensors")
            best = metric
            beststep = step
        headroom = free()
        row = dict(
            step=step,
            loss=float(sample[:, 0].mean()),
            grad=float(sample[:, 1].mean()),
            lr=float(lr[0]),
            best=beststep,
            ms=round(1000 * (now - tick) / (step - last), 3),
            wall=round(now - t1, 2),
            reserved=int(torch.cuda.max_memory_reserved() // 2**20),
            alloc=int(torch.cuda.max_memory_allocated() // 2**20),
            private=process.memory_info().peak_pagefile // 2**20,
            available=headroom,
            score=metric,
            biased_mae=shifted["mae"],
            biased_p95=shifted["p95"],
            **result,
        )
        print("STEP", row, flush=True)
        recorded.append(row)
        save(d / "progress.json", recorded)
        if headroom["vram"] < 1200 or headroom["ram"] < 1900 or headroom.get("commit", 9999) < 1430:
            raise MemoryError(headroom)
        last = step
        tick = time.perf_counter()
    t2 = time.perf_counter()
    net.restore(load_file(str(d / "best.safetensors")))
    metric = quality()
    np.testing.assert_allclose(
        metric["mae"], next(r["mae"] for r in recorded if r["step"] == beststep), atol=0.0001
    )
    stress = {k: quality(k) for k in ("visual", "memory", "clock", "q", "bias")}
    if a.drop_q == 1.0:
        assert not torch.count_nonzero(state_linear.weight[:, :6]).item()
        for key in ("q", "bias"):
            np.testing.assert_allclose(
                metric["by_axis"], stress[key]["by_axis"], atol=1.0e-6, rtol=0.0
            )
    # На тех же сырых RGB сопоставляем путь обучения и исходный вызов LeRobot.
    rows = samples(OUT / meta["args"]["data"], True, meta["args"]["pilot"])
    assert [r["case"]["seed"] for r in rows] == val["seeds"]
    from simv4_horizon_cache import load

    pixels, *_ = load(OUT / meta["args"]["data"], rows[0])
    num = min(6, len(pixels))
    tensor = val["x"][:num]
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        batch = net.inputs(pixels[:num], tensor)
        first = net.policy.prepare_images(batch)[0][0]
        features = net.policy.model.vlm_with_expert.embed_image(first)
        slots = torch.arange(num, device="cuda")
        codes = net.code(tensor, slots)
        assert not codes[:, :, :6].count_nonzero() and codes[:, :, 6:].count_nonzero()
        py = net.policy.predict_action_chunk(batch, noise=codes)
        if a.drop_q == 1.0:
            alt = tensor.clone()
            alt[:, :6] = alt[:, :6].roll(1, 0)
            other = net.policy.predict_action_chunk(
                net.inputs(pixels[:num], alt), noise=net.code(alt, slots)
            )
            torch.testing.assert_close(py, other, rtol=0.0, atol=0.0)
        fast = net.sample(features, tensor, slots)
    diff = float(((py - fast) * net.gain).abs().max().rad2deg())
    assert diff < 1.0, diff
    final = dict(
        step=beststep,
        validation=metric,
        shuffled=stress,
        official_max_diff_deg=diff,
        weights_sha256=digest(d / "best.safetensors"),
        train_s=t2 - t1,
        total_s=time.perf_counter() - t0,
        reload=True,
    )
    save(d / "result.json", final)
    print("FITTED", a.run, beststep, metric, "native_max_deg", diff, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    p.add_argument("--cache", default="horizon-tokens")
    p.add_argument("--adapter")
    p.add_argument("--batch", type=int, choices=[4, 8, 12, 16, 20, 24, 32], default=16)
    p.add_argument("--steps", type=int, default=12400)
    p.add_argument("--lr", type=float, default=0.00036)
    p.add_argument("--denoise", type=int, default=1, choices=[1, 2, 4, 5, 10])
    p.add_argument("--clock", choices=("phase", "blend"), default="phase")
    p.add_argument("--padded", type=float, default=0.008)
    p.add_argument("--hint", type=float, default=1.0)
    p.add_argument("--warmup", type=int, default=250)
    p.add_argument("--validation", type=int, default=256)
    p.add_argument("--interval", type=int, default=620)
    p.add_argument("--depth", type=int, default=2, choices=[1, 2, 3])
    p.add_argument("--sigma", type=float, default=0.035)
    p.add_argument("--first", type=float, default=3.0)
    p.add_argument("--augment", type=float, default=5.0)
    p.add_argument("--jitter-memory", type=float, default=0.6)
    p.add_argument("--mix", type=float, default=0.22)
    p.add_argument("--prob", type=float, default=0.18)
    p.add_argument(
        "--drop-q",
        type=float,
        default=0.0,
        help="Доля маскирования всех шести суставов за один пример",
    )
    p.add_argument("--budget", type=int, default=3120, choices=range(2100, 4210))
    p.add_argument("--seed", type=int, default=63410)
    a = p.parse_args()
    if (
        not __debug__
        or not a.run.startswith("slots-")
        or Path(a.run).name != a.run
        or min(a.warmup, a.steps, a.interval) < 1
        or a.validation < a.batch
        or (OUT / a.run).exists()
    ):
        p.error("Имя серии должно быть свободным, а параметры положительными")
    if not (0 <= a.mix <= 1 and 0 <= a.prob <= 1 and min(a.jitter_memory, a.augment) >= 0):
        p.error("Недопустимые возмущения")
    if not (0 < a.hint <= 3 and 0 <= a.padded <= 0.2):
        p.error("Проверьте масштаб начального условия")
    if not 0.0 <= a.drop_q <= 1.0:
        p.error("Доля маскирования должна быть от 0 до 1")
    run(a)
