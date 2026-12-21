"""Проверяемый экспорт фиксированной задачи двухкадровой SmolVLA, только симуляция."""

import argparse
from pathlib import Path
import time
import json
import sys
import os
from simv4_budget import check, free, ROOT, OUT

sys.path.insert(0, str(ROOT))
from src.simv4_cases import save, CELL
from src.simv4_manifest import digest
import numpy as np


def resources():
    import torch
    import psutil

    mi = psutil.Process().memory_info()
    return dict(
        free=free(),
        peak_commit_mib=getattr(mi, "peak_pagefile", mi.rss) // 2**20,
        peak_rss_mib=getattr(mi, "peak_wset", mi.rss) // 2**20,
        seconds=time.monotonic(),
        reserved_mib=torch.cuda.max_memory_reserved() // 2**20,
        allocated_mib=torch.cuda.max_memory_allocated() // 2**20,
    )


def batch_inputs():
    # Артефакты валидации, цели и фигуры уже найдены локализатором по RGB.
    data = []
    for name in ("ry4dev", "ry4base", "ry4far", "ry4wide", "ry4flush", "ry4near", "ry4goal"):
        root = OUT / name
        spec = json.loads((root / "run.json").read_bytes())
        assert spec["args"]["split"].startswith("dev")
        with (root / "episodes.jsonl").open(encoding="utf8") as log:
            for i, line in enumerate(log):
                if i >= 3:
                    break
                row = json.loads(line)
                pred = row["prediction"]
                pose = pred["estimate"]
                src = root / (row["id"] + "-frames.npz")
                with np.load(src) as f:
                    order = [pose["frame"], pose["goal_frame"]]
                    data.append(
                        (row["id"], f["q_rad"][order], f["rgb"][order], pose["aim_features"])
                    )
    assert len(data) == 21
    return data


def inputs(s, images, q, features):
    import torch

    img = s.compress_images(images)
    obs = s.normalize_q(np.array(q))
    geom = np.array(features)
    assert img.shape == (2, 240, 320, 3) and obs.shape == (2, 6) and geom.shape == (2, 3)
    return (
        torch.as_tensor(img, device="cuda"),
        torch.as_tensor(obs, device="cuda", dtype=torch.float32),
        torch.as_tensor(geom, device="cuda", dtype=torch.float32),
    )


def export(args, root):
    check(6100, 3900, 2600, commit=5850)
    import torch
    from simv4_predict import Policy
    from simv4_smol import SEED
    from importlib.metadata import version

    root.mkdir(exist_ok=False)
    start = time.perf_counter()
    policy = Policy(args.checkpoint, args.budget)
    s = policy.s
    perf = [resources()]
    role = torch.tensor([-1.0, 1.0], device="cuda")
    model = policy.net

    # Подпись включает два входных кадра, измеренные суставы и признаки из зрительного модуля.
    def run(image, state, features):
        vis = s.visual_features(policy.policy, image)
        return (model(vis, state, features, role) * model.std + model.mean).reshape(8, 6)

    examples = batch_inputs()
    tests = []
    for uid, q, img, feat in examples:
        record = inputs(s, img, q, feat)
        reference = policy.batch(s.compress_images(img), q, np.array(feat)[None])[0]
        tests.append((uid, record, reference))
    # Дополнительные входы независимо меняют каждый из трёх тензоров.
    uid, first, _ = tests[0]
    _, alt, _ = tests[-2]
    for i, name in enumerate(("image", "state", "features")):
        parts = list(first)
        parts[i] = alt[i]
        tests.append((name, tuple(parts), run(*parts).cpu().numpy()))
    # Разный порядок входов не должен превратиться в константу графа.
    samples = [torch.stack([z[i] for _, z, _ in tests]).cpu().numpy() for i in range(3)]
    ys = np.stack([y for _, _, y in tests])
    np.savez(
        root / "test.npz",
        images=samples[0],
        state=samples[1],
        features=samples[2],
        outputs=ys,
        names=[name for name, _, _ in tests],
    )
    assert all(not np.array_equal(y, ys[0]) for y in ys[-3:])
    assert all(np.isfinite(y).all() for y in ys)
    perf.append(resources())
    print("EAGER", len(tests), perf[-1], flush=True)
    torch._C._jit_set_autocast_mode(False)
    if free().get("commit", 9999) < 1490:
        raise RuntimeError("Недостаточно резерва для трассировки")
    # В Transformers 5.5.4 при трассировке длина последовательности превращается
    # в скалярный тензор, SDPA трактует её как вектор cache_position. Для двух
    # RGB без маски все патчи всегда видимы. Проверяем это в обычном forward и
    # фиксируем ровно ту маску, которую вернула бы модель, на время трассировки.
    from transformers.models.smolvlm import modeling_smolvlm as vision
    from unittest.mock import patch

    masks = []
    original = vision.create_bidirectional_mask

    def remember(*a, **kw):
        assert bool(kw["attention_mask"].all())
        masks.append(original(*a, **kw))
        return masks[-1]

    with torch.no_grad(), patch.object(vision, "create_bidirectional_mask", remember):
        check_output = run(*first).cpu().numpy()
    assert len(masks) == 1 and np.allclose(check_output, ys[0], rtol=0, atol=5e-5)

    def fixed_attention(mask, batch, dim, qs, ks, vs):
        # Для фиксированной архитектуры число голов — целое Python. JIT иначе
        # создаёт индексный тензор на CPU при repeat_interleave в SDPA.
        q, k, v = [x.transpose(1, 2) for x in (qs, ks, vs)]
        count = int(q.size(1)) // int(k.size(1))
        return (
            torch.nn.functional.scaled_dot_product_attention(
                q,
                k.repeat_interleave(count, 1),
                v.repeat_interleave(count, 1),
                attn_mask=mask[:, None],
                dropout_p=0.0,
            )
            .transpose(1, 2)
            .reshape(batch, -1, q.size(1) * dim)
        )

    with (
        torch.no_grad(),
        patch.object(vision, "create_bidirectional_mask", lambda *a, **kw: masks[0]),
        patch.object(s, "sdpa", fixed_attention),
    ):
        fn = torch.jit.trace(run, first, check_trace=False, strict=False)
    perf.append(resources())
    print("TRACED", perf[-1], flush=True)
    assert not any(node.kind() in ("prim::PythonOp", "prim::PyFunc") for node in fn.graph.nodes())
    path = root / "task.pt"
    if free().get("commit", 9999) < 1260:
        raise RuntimeError("Недостаточно резерва для записи")
    torch.jit.save(fn, str(path))
    perf.append(resources())
    info = dict(
        checkpoint=args.checkpoint,
        source=s.BASE_SPEC["sha256"],
        adapter=policy.sha,
        seed=SEED,
        dataset="development",
        task=CELL["task_instruction"],
        cmd=sys.argv[1:],
        sha256=digest(path),
        size=path.stat().st_size,
        test_sha256=digest(root / "test.npz"),
        log=perf,
        seconds=time.perf_counter() - start,
        versions={k: version(k) for k in ["torch", "transformers", "lerobot"]},
        scripts={
            p.name: digest(p)
            for p in (
                Path(__file__),
                ROOT / "scripts/simv4_smol.py",
                ROOT / "scripts/simv4_predict.py",
            )
        },
    )
    save(root / "export.json", info)
    print("SAVED", info["sha256"], info["size"], info["seconds"], perf[-1], flush=True)


def load_engine(root, budget, validated=True):
    import torch
    import simv4_smol as s

    info = json.loads((root / "export.json").read_bytes())
    path = root / "task.pt"
    assert digest(path) == info["sha256"] and s.BASE_SPEC["sha256"] == info["source"]
    assert digest(OUT / info["checkpoint"] / "best.safetensors") == info["adapter"]
    assert info["task"] == CELL["task_instruction"]
    if validated:
        verification = json.loads((root / "verification.json").read_bytes())
        assert (
            verification["export_sha256"] == digest(root / "export.json") and verification["passed"]
        )
    s.resource_setup(budget)
    torch._C._jit_set_autocast_mode(False)
    return torch.jit.load(str(path), map_location="cuda"), s, info


def verify(args, root):
    check(5350, 3900, 1024, commit=4800)
    import torch

    tic = time.perf_counter()
    fn, s, info = load_engine(root, args.budget, False)
    samples = root / "test.npz"
    assert digest(samples) == info["test_sha256"]
    with np.load(samples) as d:
        data = [torch.as_tensor(d[k], device="cuda") for k in ("images", "state", "features")]
        out = d["outputs"]
        ids = d["names"]
    profile = [resources()]
    lat = []
    errors = []
    computed = []
    print("LOADED", profile[-1], flush=True)
    with torch.no_grad(), torch.jit.optimized_execution(not args.plain):
        for step in range(2):
            for i, name in enumerate(ids):
                t = time.perf_counter()
                values = fn(*(z[i] for z in data)).cpu().numpy()
                lat.append((time.perf_counter() - t) * 1000)
                if step == 0:
                    computed.append(values.copy())
                diff = np.abs(values - out[i])
                assert np.isfinite(diff).all() and values.shape == (8, 6)
                errors.append(
                    dict(
                        name=str(name),
                        max_rad=float(diff.max()),
                        mean_deg=float(np.rad2deg(diff).mean()),
                    )
                )
    profile.append(resources())
    worst = max(item["max_rad"] for item in errors)
    sensitivity = {
        str(name): dict(
            jit_deg=float(np.degrees(np.abs(computed[-3 + i] - computed[0])).max()),
            eager_deg=float(np.degrees(np.abs(out[-3 + i] - out[0])).max()),
        )
        for i, name in enumerate(ids[-3:])
    }
    print("PERTURB", sensitivity, flush=True)
    valid = worst < 0.00005 and all(z["jit_deg"] > 0 for z in sensitivity.values())
    report = dict(
        passed=valid,
        export_sha256=digest(root / "export.json"),
        inputs=len(ids),
        seconds=time.perf_counter() - tic,
        latency_ms=np.percentile(lat[4:], [50, 95]).tolist(),
        largest_rad=worst,
        max_deg=float(np.rad2deg(worst)),
        errors=errors,
        profile=profile,
        sensitivity=sensitivity,
        optimized=not args.plain,
    )
    save(root / ("plain.json" if args.plain else "verification.json"), report)
    print(
        "COMPARED",
        report["inputs"],
        report["latency_ms"],
        report["largest_rad"],
        profile[-1],
        flush=True,
    )
    if not valid:
        raise ValueError("Граф не эквивалентен исходной политике")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--checkpoint", default="key4")
    parser.add_argument("--budget", type=int, default=2330)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument(
        "--plain", action="store_true", help="Измерить результат с отключённой оптимизацией JIT"
    )
    args = parser.parse_args()
    assert args.run.replace("-", "").replace("_", "").isalnum()
    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    (verify if args.verify else export)(args, OUT / args.run)


if __name__ == "__main__":
    main()
