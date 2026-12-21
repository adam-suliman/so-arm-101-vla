"""Два независимых fine-tune. Выбор веса отложен до офлайн-валидации всех интервалов."""

import argparse
import json
import os
import time
import numpy as np
import torch
from safetensors.torch import save_file, load_file
from rabbit_v3_runtime import BASE, BASE_HASH, OUT, EXP, read, write, digest, load, save_bundle
from rabbit_v3_pilot import Monitor, config
from rabbit_v3_engine import Engine, inputs

TOTALS = {"baseline": 10000, "extended": 22000}


def save_chunks(engine, path):
    weights = {
        k: v.detach().cpu().contiguous()
        for k, v in engine.policy.named_parameters()
        if v.requires_grad
    }
    temp = path.with_suffix(".part")
    save_file(weights, temp)
    os.replace(temp, path)


def restore_weights(policy, path):
    state = load_file(path, device="cpu")
    names = {k: p for k, p in policy.named_parameters() if p.requires_grad}
    if state.keys() != names.keys():
        raise ValueError("Checkpoint parameter list mismatch")
    with torch.no_grad():
        for k, param in names.items():
            param.copy_(state[k])


def save_resume(path, eng, count):
    # Одна атомарно обновляемая копия состояния оптимизатора.
    temp = path.with_suffix(".part")
    torch.save(
        dict(optimizer=eng.optim.state_dict(), step=count, noise=eng.sampling.get_state()), temp
    )
    os.replace(temp, path)


def resume(path, eng):
    state = torch.load(path, weights_only=True, map_location="cpu")
    step = state["step"]
    restore_weights(eng.policy, path.parent / f"step-{step:06d}.safetensors")
    # Граф хранит адреса, поэтому копируем в существующие тензоры.
    for idx, param in enumerate(eng.params):
        group = state["optimizer"]["state"].get(idx, {})
        assert group.keys() == eng.optim.state[param].keys()
        for k, t in group.items():
            eng.optim.state[param][k].copy_(t)
    eng.sampling.set_state(state["noise"])
    eng.check(step)
    return step


def train(name, mode, reference_warmup=False):
    total = TOTALS[name]
    root = OUT / name
    root.mkdir(parents=True, exist_ok=True)
    state_file = root / "resume.pt"
    rec = config(mode, total)
    rec.update(
        id="real-v3-" + name,
        eval_interval=500,
        checkpoint_interval=500,
        selection="minimum moving normalized MAE, horizon 30, 6 time bins per val episode, seed 42",
    )
    summary = EXP / f"{name}.json"
    if summary.exists():
        last = read(summary)
        for key in ["mode", "steps", "split_sha256", "base_sha256", "stats_sha256", "batch_size"]:
            assert last[key] == rec[key], key
        if last.get("finished"):
            print("Already complete", name)
            return
        if last.get("step", 0) >= 500 and not state_file.exists():
            raise RuntimeError("Missing optimizer state")
    assert digest(BASE / "model.safetensors") == BASE_HASH
    pilot = read(EXP / f"pilot-{mode}.json")
    assert (
        pilot["steps_done"] == 100
        and pilot["probe"]
        and rec["split_sha256"] == pilot["split_sha256"]
    )
    assert (
        rec["script_hashes"]["rabbit_v3_engine.py"] == pilot["script_hashes"]["rabbit_v3_engine.py"]
    )
    monitor = Monitor()
    torch.manual_seed(42)
    bundle = load(steps=total)
    eng = Engine(bundle, inputs(bundle), mode, total)
    # Перед более длинным запуском повторяем прогрев LeRobot из пилота.
    # Градиенты проверки отброшены. Веса и AdamW сбрасываются в start().
    if name == "extended" or reference_warmup:
        rec["parity"] = eng.parity(bundle[1])
    eng.start()
    rec["parameters"] = sum(v.numel() for v in eng.params)
    start = resume(state_file, eng) if state_file.exists() else 0
    rec["resumed_at"] = start
    rec["finished"] = False
    started = time.perf_counter()
    print("Training", name, total, mode, "starting", start, flush=True)
    metrics = root / "train.jsonl"
    for first in range(start, total, 100):
        begin = time.perf_counter()
        block = [eng.step(i) for i in range(first, first + 100)]
        vals = torch.stack(block).cpu().numpy()
        end = time.perf_counter()
        count = first + 100
        if not np.isfinite(vals).all():
            raise FloatingPointError(count)
        eng.check(count)
        point = dict(
            step=count,
            loss=float(vals[:, 0].mean()),
            grad=float(vals[:, 1].mean()),
            lr=float(eng.lr),
            ms=(end - begin) * 10,
            elapsed=end - started,
            **monitor.report(begin, end),
        )
        with metrics.open("a", encoding="utf-8") as f:
            f.write(json.dumps(point, allow_nan=False) + "\n")
        if count % 500 == 0:
            save_chunks(eng, root / f"step-{count:06d}.safetensors")
            save_resume(state_file, eng, count)
        elapsed = time.perf_counter() - started
        rec.update(
            step=count,
            seconds=elapsed,
            perf=monitor.report(started, time.perf_counter()),
            latest=point,
            eta_sec=(total - count) * elapsed / (count - start),
        )
        write(summary, rec)
        print(
            f"{name} {count}/{total} loss {point['loss']:.5f} lr {point['lr']:.3g} "
            f"{point['ms']:.2f} ms {point['gpu_mean']:.1f}% {point['temp_max']:.0f}C ETA {rec['eta_sec']:.0f}s",
            flush=True,
        )
    assert all(torch.isfinite(p).all() for p in eng.params)
    if not (root / "last/pretrained_model").exists():
        save_bundle(bundle, root / "last/pretrained_model", rec)
    rec.update(
        finished=True,
        step=total,
        seconds=time.perf_counter() - started,
        perf=monitor.report(started, time.perf_counter()),
    )
    write(summary, rec)
    monitor.close()
    print("Training completed", name, rec["seconds"], rec["perf"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=TOTALS)
    parser.add_argument("--mode", choices=["eager", "graph", "graph-sdpa"], required=True)
    parser.add_argument(
        "--reference-warmup",
        action="store_true",
        help="Для baseline тоже прогреть штатный forward/backward LeRobot до захвата CUDA Graph",
    )
    args = parser.parse_args()
    train(args.experiment, args.mode, args.reference_warmup)
