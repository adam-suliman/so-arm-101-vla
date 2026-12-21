"""Дисковый кэш ключей и значений PaliGemma. Сначала SigLIP, затем группы слоёв Gemma."""

from __future__ import annotations
from datetime import datetime
from pathlib import Path
import argparse
import gc
import time
import hashlib
import numpy as np
import simv4_piwide_base as b
import simv4_piwide_model as model
from simv4_piwide_data import normalized


def array(x):
    return x.detach().contiguous().view(model.torch.int16).cpu().numpy()


def tensor(x):
    return model.torch.from_numpy(x).view(model.torch.bfloat16).to("cuda")


def sources():
    return {
        s: b.sha(Path(__file__).with_name("simv4_piwide_" + s + ".py"))
        for s in ("base", "data", "model", "cache")
    }


def verified(tag):
    folder = b.OUT / tag
    ref = b.read(folder / "functional.json")
    b.need(
        ref["model_tag"] == tag
        and ref["source"] == b.sha(model.__file__)
        and ref["reference_sha256"] == b.sha(folder / "lerobot-reference.npz"),
        "Требуется актуальная сверка FP32",
    )
    b.need(
        max(q["relative_rms"] for q in ref["errors"].values()) < 0.0005, "Ошибка эталонного прогона"
    )
    return b.sha(folder / "functional.json")


def prepare(args, stage):
    smoke = stage == "smoke"
    src, spec = b.inputs("train" if smoke else stage)
    rows = spec["rows"][:4] if smoke else spec["rows"]
    b.need(len(rows) > 0, "Нет кадров")
    root = b.OUT / args.model / "cache" / stage
    root.mkdir(parents=True, exist_ok=True)
    record = dict(
        schema="piwide-kv-v1",
        model=args.model,
        precision="BF16",
        weights=b.MODELS[args.model][2],
        sources=sources(),
        input_sha256=b.sha(src / "index.json"),
        n=len(rows),
        ids=[r["source"] for r in rows],
        stage=stage,
        reference=verified(args.model),
        head=256,
        depth=model.M,
        block=args.batch,
        group=args.group,
        context=model.PREFIX_LEN[args.model],
    )
    path = root / "contract.json"
    if path.exists():
        b.need(b.read(path) == record, "Кэш принадлежит иному протоколу")
    else:
        b.save(path, record)
    return root, src, spec, record


def blocks(contract):
    n = contract["n"]
    for i in range(0, n, contract["block"]):
        yield list(range(i, min(n, i + contract["block"])))


def part(root, j, group):
    return root / f"block-{j:04d}-{group:02d}.npz"


def stamp(path):
    return path.with_suffix(".sha256")


def complete(path):
    if not path.exists() or not stamp(path).exists():
        return False
    b.need(stamp(path).read_text("ascii") == b.sha(path), "Повреждение кэша " + path.name)
    return True


def commit(path, **arrays):
    b.save_npz(path, **arrays)
    stamp(path).write_text(b.sha(path), encoding="ascii")


def stop(args):
    if (b.OUT / "pause").exists() or (args.deadline is not None and time.time() >= args.deadline):
        b.log("PIWIDE_PAUSE", reason="pause request or deadline", resources=b.memory())
        raise SystemExit(71)


def process(bank, args, item, lo, hi):
    torch = model.torch
    root, folder, spec, info = item
    group = 0 if lo is None else hi
    started = time.perf_counter()
    used = 0
    for j, ids in enumerate(blocks(info)):
        stop(args)
        out = part(root, j, group)
        if complete(out):
            continue
        b.device_memory(torch, 96)
        if lo is None:
            src = b.batch(folder, spec, ids)
            rgb = src["rgb"].reshape(-1, 240, 320, 3)
            picture = model.visual(bank, rgb)
            q = normalized(src["q_rad"].reshape(-1, 6).astype("f")).astype("f")
            tokens = model.token_ids(bank.tag, q)
            x, mask = model.prefix(bank, picture, tokens)
            b.need(bool(torch.isfinite(x).all()), "SigLIP")
            commit(out, x=array(x), mask=mask.cpu().numpy())
            del src, rgb, picture, tokens, x, mask
        else:
            p = part(root, j, lo)
            b.need(complete(p), p)
            with np.load(p, allow_pickle=False) as z:
                x = tensor(z["x"])
                mask = torch.from_numpy(z["mask"]).cuda()
            y, kv = model.language(bank, x, mask, lo, hi)
            b.need(bool(torch.isfinite(y).all()) and bool(torch.isfinite(kv).all()), "PaliGemma")
            extra = {} if hi == model.M else dict(x=array(y))
            commit(out, kv=array(kv), mask=mask.cpu().numpy(), **extra)
            del x, y, kv, mask, extra
        used += len(ids)
        if j % 10 == 0 or ids[-1] == info["n"] - 1:
            b.log(
                "PIWIDE_LAYER",
                tag=args.model,
                stage=info["stage"],
                layer=group,
                scenes=ids[-1] + 1,
                wall=round(time.perf_counter() - started, 3),
                **b.device_memory(torch),
            )
    return dict(
        layer=group,
        stage=info["stage"],
        processed=used,
        wall_s=round(time.perf_counter() - started, 3),
    )


def pack(item, args):
    """Сохранить смежно все слои для быстрого обучения с произвольной выборкой сцен."""
    root, src, spec, info = item
    dest = root / "packed.bin"
    index = root / "index.json"
    if index.exists():
        b.need(b.read(index)["sha256"] == b.sha(dest), dest)
        return b.read(index)
    temp = dest.with_suffix(".partial")
    h = hashlib.sha256()
    lengths = []
    shape = [2 * info["n"], model.M, 2, info["context"], 256]
    t = time.perf_counter()
    with temp.open("wb") as f:
        for j, idx in enumerate(blocks(info)):
            stop(args)
            b.reserve(120)
            values = []
            mask = None
            for hi in range(args.group, model.M + 1, args.group):
                p = part(root, j, hi)
                b.need(complete(p), p)
                with np.load(p, allow_pickle=False) as z:
                    values.append(z["kv"])
                    current = z["mask"]
                    if mask is not None:
                        b.need(np.array_equal(current, mask), "Изменение маски")
                    mask = current
            width = mask.sum(1)
            b.need(np.array_equal(np.arange(info["context"])[None, :] < width[:, None], mask))
            lengths.extend(width.tolist())
            block = np.ascontiguousarray(np.concatenate(values, axis=1))
            b.need(
                block.shape == (len(idx) * 2, *shape[1:]) and block.dtype == np.int16,
                "Неверный формат K/V",
            )
            view = memoryview(block).cast("B")
            h.update(view)
            b.need(f.write(view) == len(view), "Неполная запись")
            del block, view, values
    b.need(temp.stat().st_size == int(np.prod(shape)) * 2 and len(lengths) == shape[0])
    temp.replace(dest)
    record = dict(
        **info,
        shape=shape,
        valid=lengths,
        sha256=h.hexdigest(),
        contract_sha256=b.sha(root / "contract.json"),
        pack_s=round(time.perf_counter() - t, 3),
    )
    b.save(index, record)
    b.log(
        "PIWIDE_KV",
        model=args.model,
        stage=info["stage"],
        shape=shape,
        sha=h.hexdigest(),
        **b.memory(),
    )
    return record


def mapped(tag, stage, verify=True):
    root = b.OUT / tag / "cache" / stage
    spec = b.read(root / "index.json")
    need_input = b.source("train" if stage == "smoke" else stage) / "index.json"
    b.need(
        spec["model"] == tag
        and spec["stage"] == stage
        and spec["input_sha256"] == b.sha(need_input)
    )
    b.need(spec["weights"] == b.MODELS[tag][2] and spec["sources"] == sources())
    path = root / "packed.bin"
    b.need(path.stat().st_size == int(np.prod(spec["shape"])) * 2, "Неполная матрица")
    if verify:
        b.need(spec["sha256"] == b.sha(path), "Сбой хеша K/V")
    return np.memmap(path, mode="r", dtype=np.int16, shape=tuple(spec["shape"])), spec


def gpu_parity(bank, stage):
    from simv4_piwide_parity import compare

    torch = model.torch
    mmap, spec = mapped(bank.tag, stage)
    kv = tensor(mmap[:1].copy())
    mask = torch.arange(spec["context"], device="cuda")[None, :] < spec["valid"][0]
    root = b.OUT / bank.tag / "cache" / stage
    with np.load(part(root, 0, 0), allow_pickle=False) as z:
        image = tensor(z["x"][:1, :256]).float().cpu().numpy()
    with np.load(b.OUT / bank.tag / "lerobot-reference.npz", allow_pickle=False) as ref:
        result, hidden = model.velocity(
            bank,
            kv,
            mask,
            torch.from_numpy(ref["xt"]).cuda(),
            torch.from_numpy(ref["vector"]).cuda(),
        )
    stats = compare(
        bank.tag, kv.float().cpu().numpy(), image, result.cpu().numpy(), hidden.cpu().numpy()
    )
    b.log("PIWIDE_BF16", model=bank.tag, errors=stats, **b.device_memory(torch))
    b.need(
        stats["image"]["cosine"] > 0.985
        and stats["kv"]["cosine"] > 0.98
        and stats["velocity"]["cosine"] > 0.95,
        "Слишком большое отклонение пониженной точности",
    )
    return stats


def make(args):
    args.deadline = datetime.fromisoformat(args.stop_at).timestamp() if args.stop_at else None
    b.need(not args.stop_at or args.stop_at.endswith("Z"), "Укажите время в UTC с суффиксом Z")
    stop(args)
    b.preflight()
    t = time.perf_counter()
    if "test" in args.stage:
        from simv4_piwide_register import verify

        verify()
    active = [prepare(args, s) for s in args.stage]
    torch, config = b.gpu_setup(args.budget)
    bank = model.Bank(args.model, "cuda", torch.bfloat16)
    b.device_memory(torch, 150)
    measurements = []
    with torch.no_grad():
        for lo, hi in [(None, None)] + [(i, i + args.group) for i in range(0, model.M, args.group)]:
            for item in active:
                measurements.append(process(bank, args, item, lo, hi))
            gc.collect()
            bank.clear()
            b.device_memory(torch, 160)
        parity = None
        for item in active:
            pack(item, args)
            if item[3]["stage"] in ("smoke", "train"):
                parity = gpu_parity(bank, item[3]["stage"])
                bank.clear()
    rec = dict(
        model=args.model,
        stages=args.stage,
        config=config,
        schedule=measurements,
        errors=parity,
        elapsed_s=round(time.perf_counter() - t, 3),
        resources=b.device_memory(torch),
    )
    b.log("PIWIDE_DONE", **rec)
    for root, *_ in active:
        b.save(root / "timing.json", rec, replace=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, choices=b.MODELS)
    p.add_argument("--stage", nargs="+", default=["smoke"], choices=("smoke", *b.STAGES))
    p.add_argument("--batch", type=int, choices=(1, 2, 4, 6), default=4)
    p.add_argument("--group", type=int, choices=(1, 2, 3, 6, 9), default=6)
    p.add_argument("--budget", type=int, default=2700)
    p.add_argument("--stop-at")
    a = p.parse_args()
    b.need(len(a.stage) == len(set(a.stage)))
    make(a)


if __name__ == "__main__":
    main()
