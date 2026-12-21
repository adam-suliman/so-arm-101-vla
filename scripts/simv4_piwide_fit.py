"""Прямая регрессия четырёх опорных поз на каждом из двух ракурсов через 18 слоёв π."""

from __future__ import annotations
from pathlib import Path
from datetime import datetime
import math
import argparse
import time
import numpy as np
import simv4_piwide_base as b
import simv4_piwide_model as m
import simv4_piwide_cache as c
from simv4_piwide_data import normalized
from simv4_piwide_control import write_prediction, training


def source():
    return dict(
        **c.sources(),
        fit=b.sha(__file__),
        control=b.sha(Path(__file__).with_name("simv4_piwide_control.py")),
    )


def spatial(x):
    """Как tokens_for в KeyPolicy, по r, азимуту, ориентации и индикатору роли."""
    r, az, a = x.reshape(-1, 3).T.astype(float)
    role = np.tile([-1.0, 1.0], len(x))
    z = (r - 0.206) / 0.1
    near = np.logaddexp(0, (0.135 - r) / 0.012) * 0.20
    far = np.logaddexp(0, (r - 0.262) / 0.012) * 0.15
    return np.column_stack(
        [
            z,
            az,
            a,
            role,
            np.ones_like(z),
            z * z,
            a * a,
            az * az,
            a * z,
            z * az,
            a * az,
            near,
            far,
            z**3 * 0.25,
            np.sin(a),
            np.cos(a),
            a * a * z,
            near * a,
            far * a,
            near * near,
            far * far,
            role * z,
            role * a,
            role * az,
        ]
    ).astype("f")


def layout(q, x):
    features = spatial(x)
    states = normalized(q.reshape(-1, 6)).astype("f")
    onehot = np.broadcast_to(np.eye(4, dtype="f"), (len(states), 4, 4))
    token = np.broadcast_to(features[:, None, :], (len(states), 4, 24))
    measured = np.broadcast_to(states[:, None, :4], (len(states), 4, 4))
    design = np.concatenate([onehot, token, measured], axis=-1)
    state = np.pad(np.column_stack([states, features]), ((0, 0), (0, 2)))
    condition = np.concatenate(
        [design, np.broadcast_to(states[:, None, 4:], (len(states), 4, 2))], axis=-1
    )
    b.need(
        design.shape == (len(states), 4, 32)
        and state.shape == (len(states), 32)
        and condition.shape == (len(states), 4, 34)
    )
    return design, state, condition


def standard(y):
    # Для четырёх захватных и четырёх целевых поз отдельные нормы углов по демонстрациям.
    center = y.mean(0)
    scale = np.maximum(y.std(0), 0.008)
    return center, scale


def matrix(tag, stage):
    if stage in ("train", "smoke"):
        q, x, y = training()
        if stage == "smoke":
            q, x, y = q[:4], x[:4], y[:4]
    else:
        folder, metadata = b.inputs(stage)
        signal = b.batch(folder, metadata, range(len(metadata["rows"])), images=False)
        q, x, y = signal["q_rad"], signal["x"], None
    return layout(q, x), y


class Prefix:
    """Кэш на диске. На GPU переносится только выбранный батч из обеих ролей."""

    def __init__(self, tag, stage):
        self.values, self.details = c.mapped(tag, stage)
        self.lengths = np.array(self.details["valid"], dtype="i8")
        self.tokens = m.torch.arange(self.details["context"], device="cuda")[None]
        self.hash = b.sha(b.OUT / tag / "cache" / stage / "index.json")

    def load(self, idx):
        kv = c.tensor(self.values[idx])
        lengths = m.torch.from_numpy(self.lengths[idx]).cuda()
        return kv, self.tokens < lengths[:, None]


def shuffle(n, batch, steps, seed):
    b.need(n % batch == 0)
    rng = np.random.default_rng(seed)
    p = np.vstack([rng.permutation(n) for _ in range(math.ceil(steps * batch / n))])
    return p.reshape(-1, batch)[:steps]


def run_dir(tag, pilot):
    return b.OUT / tag / ("fit-smoke" if pilot else "fit")


def parameter_count(values):
    return int(sum(p.numel() for p in values))


class Adapter:
    """Обучаемый входной проектор и выход первых шести каналов с небольшим скрытым адаптером."""

    def __init__(self, bank):
        torch = m.torch
        nn = torch.nn
        self.bank = bank
        self.clock = m.timestep(bank)
        with torch.no_grad():
            self.mods = m.adarms(bank, self.clock)
        self.heads = {}
        for root in ["action_in_proj", "action_out_proj"] + (
            ["state_proj"] if bank.tag == "pi0" else []
        ):
            for suffix in ("weight", "bias"):
                k = root + "." + suffix
                raw = bank(k).detach().float().clone()
                if root == "action_out_proj":
                    if suffix == "weight":
                        raw[:6] *= 0.05 / raw[:6].norm(dim=1, keepdim=True).clamp_min(0.01)
                    else:
                        raw.zero_()
                self.heads[k] = nn.Parameter(raw)
        bank.trainable = self.heads
        self.aux = nn.Sequential(nn.Linear(34, 192), nn.SiLU(), nn.Linear(192, 1024)).cuda()
        nn.init.normal_(self.aux[-1].weight, std=0.0008)
        nn.init.zeros_(self.aux[-1].bias)
        self.params = {**self.heads, **{"aux." + k: v for k, v in self.aux.named_parameters()}}

    def call(self, kv, valid, design, state, condition):
        torch = m.torch
        s = m.action_embed(self.bank, design, state, self.clock)
        residual = self.aux(condition)
        if self.bank.tag == "pi0":
            residual = torch.nn.functional.pad(residual, (0, 0, 1, 0))
        z = m.expert(self.bank, kv, valid, (s.float() + residual).to(s.dtype), self.mods)
        normalized = torch.nn.functional.rms_norm(z.float(), (1024,), eps=1.0e-6)
        return self.bank.linear(normalized, "action_out_proj")[:, :, :6]

    def cpu(self):
        return {key: p.detach().cpu().numpy().copy() for key, p in self.params.items()}

    def restore(self, weights):
        with m.torch.no_grad():
            for name, p in self.params.items():
                p.copy_(m.torch.from_numpy(weights[name]).to("cuda"))


def ramp(step, total, warm):
    pct = min(1.0, max(0.0, (step + 1 - warm) / max(total - warm, 1)))
    return min(1.0, (step + 1) / warm) * (0.04 + 0.48 * (1.0 + math.cos(math.pi * pct)))


def gradients(values):
    return float(m.torch.nn.utils.clip_grad_norm_(values, 0.8, foreach=True))


def optimizers(net, lr):
    groups = [dict(params=[], lr=lr, scale=scale) for scale in (1.0, 0.35, 0.70)]
    for name, p in net.params.items():
        i = 0 if name.startswith("aux.") else 1 if name.startswith("action_out_proj.") else 2
        groups[i]["params"].append(p)
    return m.torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.96), weight_decay=0.0005, fused=True)


def cuda(arrays):
    return tuple(m.torch.as_tensor(a, dtype=m.torch.float32, device="cuda") for a in arrays)


def fit(args):
    target = run_dir(args.model, args.pilot)
    b.need(not (target / "result.json").exists(), "Обучение уже закончено")
    target.mkdir(exist_ok=True, parents=True)
    stage = "smoke" if args.pilot else "train"
    b.preflight()
    t0 = time.perf_counter()
    schedule, y = matrix(args.model, stage)
    torch, system = b.gpu_setup(args.budget)
    bank = m.Bank(args.model, "cuda", torch.bfloat16)
    cache = Prefix(args.model, stage)
    b.need(len(y) * 2 == len(cache.values))
    center, scale = standard(y)
    raw_target = ((y - center) / scale).reshape(-1, 4, 6)
    design, state, conditions, target_y = cuda((*schedule, raw_target))
    net = Adapter(bank)
    b.device_memory(torch, 150)
    opt = optimizers(net, args.lr)
    n = len(design)
    batch = min(args.batch, n)
    order = shuffle(n, batch, args.steps, b.RNG)
    config = dict(
        schema="piwide-fit-v1",
        model=args.model,
        seed=b.RNG,
        steps=args.steps,
        lr=args.lr,
        batch=batch,
        pilot=args.pilot,
        cap=args.budget,
        source=source(),
        model_sha256=b.MODELS[args.model][2],
        cache_sha256=cache.hash,
        tuning={k: list(v.shape) for k, v in net.params.items()},
        trainable=parameter_count(net.params.values()),
        samples=n // 2,
        data_sha256=b.sha(b.source("train") / "index.json"),
        time=1.0,
        expert_layers=18,
    )
    b.save(target / "config.json", config, replace=True)
    period = max(1, min(args.interval, args.steps))
    warm = max(1, min(90, args.steps // 10))
    history = []
    duration = []
    losses = []
    residuals = []
    step = 0
    epoch = target / "resume.pt"
    if epoch.exists():
        prev = torch.load(epoch, map_location="cpu", weights_only=True)
        b.need(prev["config"] == config, "Изменены параметры обучения при возобновлении")
        for name, w in prev["params"].items():
            net.params[name].data.copy_(w)
        opt.load_state_dict(prev["optimizer"])
        step = int(prev["step"])
        history = prev["history"]
        del prev
        b.log("PIWIDE_RESUME", step=step)

    def snapshot(completed):
        tmp = epoch.with_suffix(".temporary")
        torch.save(
            dict(
                step=completed,
                history=history,
                config=config,
                params={k: p.detach().cpu() for k, p in net.params.items()},
                optimizer=opt.state_dict(),
            ),
            tmp,
        )
        tmp.replace(epoch)

    begin = time.perf_counter()
    for i in range(step, args.steps):
        if i % 8 == 0:
            try:
                c.stop(args)
                b.device_memory(torch, 145)
            except (MemoryError, SystemExit):
                if i > step:
                    snapshot(i)
                raise
        current = time.perf_counter()
        idx = order[i]
        rate = args.lr * ramp(i, args.steps, warm)
        for group in opt.param_groups:
            group["lr"] = rate * group["scale"]
        ix = torch.as_tensor(idx, device="cuda")
        kv, valid = cache.load(idx)
        output = net.call(kv, valid, design[ix], state[ix], conditions[ix])
        residual = output - target_y[ix]
        reg = torch.nn.functional.smooth_l1_loss(output, target_y[ix], beta=0.08)
        loss = reg + 0.12 * residual.square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = gradients(tuple(net.params.values()))
        if not math.isfinite(norm):
            raise ValueError("Неконечный градиент")
        opt.step()
        with torch.no_grad():
            losses.append(float(loss))
            residuals.append(float(residual.abs().mean()))
        duration.append(1000 * (time.perf_counter() - current))
        del kv, valid, loss, reg, residual, output, ix
        if i in (0, 3, 15) or (i + 1) % period == 0 or i + 1 == args.steps:
            info = dict(
                step=i + 1,
                loss=round(float(np.mean(losses[-32:])), 6),
                absolute=round(float(np.mean(residuals[-32:])), 6),
                clip=round(norm, 5),
                median_ms=round(float(np.median(duration[-128:])), 2),
                lr=rate,
                wall=round(time.perf_counter() - begin, 3),
                **b.device_memory(torch),
            )
            history.append(info)
            b.log("PIWIDE_FIT", **info)
            snapshot(i + 1)

    weights = target / "adapter.npz"
    b.save_npz(weights, center=center, scale=scale, **net.cpu())
    with torch.no_grad():
        values = predict_angles(net, cache, schedule, center, scale, batch)
        delta = np.abs(values - y.reshape(-1, 8, 6))
        with np.load(weights, allow_pickle=False) as z:
            net.restore(z)
            restored = predict_angles(
                net, cache, tuple(x[:batch] for x in schedule), z["center"], z["scale"], batch
            )
        error = float(np.max(np.abs(values[: len(restored)] - restored)))
        b.need(error < 1.0e-6, "Не восстановлен адаптер")
    report = dict(
        schema="piwide-fit-result-v1",
        model=args.model,
        pilot=args.pilot,
        trainable=config["trainable"],
        fit_sha256=b.sha(target / "config.json"),
        adapter_sha256=b.sha(weights),
        system=system,
        history=history,
        seconds=round(time.perf_counter() - t0, 3),
        restored_delta_rad=error,
        training_mae_deg=np.rad2deg(delta.mean((0, 1))).tolist(),
        resources=b.device_memory(torch),
    )
    b.save(target / "result.json", report)
    b.log(
        "PIWIDE_TRAINED",
        model=args.model,
        pilot=args.pilot,
        mean_degrees=report["training_mae_deg"],
        trainable=report["trainable"],
        restored_delta_rad=error,
        wall=report["seconds"],
        **report["resources"],
    )


def predict_angles(net, cache, schedule, center, scale, batch, blank=None):
    torch = m.torch
    n = len(schedule[0])
    b.need(n % 2 == 0 and batch % 2 == 0)
    design, state, condition = cuda(schedule)
    output = []
    for start in range(0, n, batch):
        b.device_memory(torch, 80)
        ids = np.arange(start, min(n, start + batch))
        if blank is None:
            pair, valid = cache.load(ids)
        else:
            pair, valid = blank.load(ids % 2)
        obs = slice(start, start + len(ids))
        y = net.call(pair, valid, design[obs], state[obs], condition[obs])
        output.append(y.cpu().numpy())
        del pair, valid, y
    raw = np.concatenate(output).reshape(-1, 2, 4, 6)
    return (raw * scale + center).reshape(-1, 8, 6)


def fit_proof(tag):
    root = run_dir(tag, False)
    info = b.read(root / "config.json")
    result = b.read(root / "result.json")
    b.need(
        result["fit_sha256"] == b.sha(root / "config.json")
        and result["adapter_sha256"] == b.sha(root / "adapter.npz")
    )
    b.need(info["model"] == tag and info["model_sha256"] == b.MODELS[tag][2] and not info["pilot"])
    b.need(info["source"] == source(), "Изменились исходники")
    b.need(info["data_sha256"] == b.sha(b.source("train") / "index.json"))
    b.need(info["cache_sha256"] == b.sha(b.OUT / tag / "cache/train/index.json"))
    return root, result


def predict(args):
    b.preflight()
    t0 = time.perf_counter()
    if args.stage == "test":
        from simv4_piwide_register import verify

        verify()
    folder, ref = fit_proof(args.model)
    data, _ = matrix(args.model, args.stage)
    torch, system = b.gpu_setup(args.budget)
    bank = m.Bank(args.model, "cuda", torch.bfloat16)
    original = Prefix(args.model, args.stage)
    reference = Prefix(args.model, "train")
    b.need(len(data[0]) == len(original.values))
    with torch.no_grad(), np.load(folder / "adapter.npz", allow_pickle=False) as weights:
        center, scale = weights["center"], weights["scale"]
        net = Adapter(bank)
        net.restore(weights)
        for blind in (False, True):
            c.stop(args)
            values = predict_angles(
                net, original, data, center, scale, args.batch, reference if blind else None
            )
            detail = dict(
                model=args.model,
                precision="BF16",
                adapter_sha256=ref["adapter_sha256"],
                fit_sha256=ref["fit_sha256"],
                source=source(),
                cache_sha256=original.hash,
                context=("fixed first train pair per role" if blind else "observed"),
                reference_sha256=reference.hash if blind else None,
                elapsed_s=round(time.perf_counter() - t0, 3),
                resources=b.device_memory(torch),
            )
            variant = args.model + ("-blind" if blind else "")
            pred = b.OUT / args.stage / "predictions" / (variant + ".npz")
            if pred.exists():
                with np.load(pred, allow_pickle=False) as old:
                    b.need(np.array_equal(values, old["key_rad"]), pred)
            else:
                write_prediction(variant, args.stage, values, detail)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("fit", "predict"))
    p.add_argument("--model", choices=b.MODELS, required=True)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--stage", choices=b.COUNTS, default="dev")
    p.add_argument("--budget", type=int, default=2750)
    p.add_argument("--batch", type=int, choices=(4, 8, 16, 32), default=16)
    p.add_argument("--steps", type=int)
    p.add_argument("--lr", type=float, default=0.0014)
    p.add_argument("--interval", type=int, default=120)
    p.add_argument("--stop-at")
    a = p.parse_args()
    if a.steps is None:
        a.steps = 32 if a.pilot else 2200
    b.need(not a.pilot or a.action == "fit")
    b.need(1 <= a.steps <= 10000 and 0.00001 <= a.lr <= 0.01)
    b.need(not a.stop_at or a.stop_at.endswith("Z"))
    a.deadline = datetime.fromisoformat(a.stop_at).timestamp() if a.stop_at else None
    c.stop(a)
    fit(a) if a.action == "fit" else predict(a)


if __name__ == "__main__":
    main()
