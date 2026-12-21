"""Сверка со штатным LeRobot на одном учебном кадре. Только независимые CPU-процессы."""

from __future__ import annotations
import argparse
import gc
import sys
import os
import time
import numpy as np
import simv4_piwide_base as b
from simv4_piwide_data import normalized
from simv4_piwide_model import Bank, visual, prefix, language, velocity, token_ids

SEED = 120639


def sample():
    folder, details = b.inputs("train")
    first = b.batch(folder, details, [0])
    rgb = first["rgb"][:, 0]
    q = first["q_rad"][:, 0].astype("f")
    state = normalized(q).astype("f")
    x = np.random.default_rng(SEED).standard_normal((1, 50, 32)).astype("f")
    return rgb, q, state, x


def reference(tag):
    from types import SimpleNamespace
    import simv4_pi_stream as stream
    import simv4_pi_flow as flow

    stream.set_worker_budget(1110)
    guard = getattr(stream, "_original_guard", stream.guard)
    stream._original_guard = guard

    def check(extra_mib=0):
        b.reserve(min(220, extra_mib), 2250, 1110)
        return guard(extra_mib)

    stream.guard = check
    if not hasattr(flow, "torch"):
        flow.setup()
    torch = flow.torch
    torch.set_num_threads(4)
    rgb, q, state, x = sample()
    wt = stream.Weights(b.MODELS[tag][0], verify=True)
    model = stream.build(wt)
    data = SimpleNamespace(
        pi0=tag == "pi0", so101=False, normalize_state=lambda q: normalized(q).astype("f")
    )
    traces = []

    def projected(module, args, out):
        traces.append(out.detach().numpy().copy())

    with torch.no_grad():
        handle = (
            model.paligemma_with_expert.paligemma.model.multi_modal_projector.register_forward_hook(
                projected
            )
        )
        args, vec = flow.input_batch(data, rgb, q, b.ORIGINAL_TASK)
        first, _ = flow.prepared(model, args, vec)
        handle.remove()
        mask, cache, _ = first
        result, hidden = flow.capture_velocity(
            model, data, first, torch.from_numpy(x), torch.ones(1)
        )
        kv = torch.stack([torch.cat((k, v), 1) for k, v, _ in cache], 1)
        b.need(len(traces) == 1 and kv.shape[1:3] == (18, 2) and bool(mask.all()))
        b.need(torch.isfinite(kv).all() and torch.isfinite(result).all())
        path = b.OUT / tag / "lerobot-reference.npz"
        b.save_npz(
            path,
            rgb=rgb,
            q=q,
            normalized=state,
            xt=x,
            ids=args[2].numpy(),
            pixels=args[0][0].numpy(),
            kv=kv.numpy(),
            hidden=hidden.numpy(),
            out=result.numpy(),
            image=traces[0],
            vector=vec.numpy(),
        )
        return dict(
            sha256=b.sha(path),
            path=path.name,
            shape=list(kv.shape),
            touched=len(wt.touched),
            pytorch=torch.__version__,
            code=b.sha(__file__),
            source=b.sha(flow.__file__),
            mapper=b.sha(stream.__file__),
            model=b.MODELS[tag][2],
            peak=b.reserve(0, 2250, 1110),
        )


def metric(ref, current):
    a = np.asarray(ref, np.float32).ravel()
    b.need(a.shape == np.ravel(current).shape)
    v = np.asarray(current, np.float32).ravel()
    b.need(np.isfinite(v).all())
    norm = max(float(np.linalg.norm(a)), 1.0e-8)
    return dict(
        max_abs=float(abs(a - v).max()),
        mae=float(abs(a - v).mean()),
        relative_rms=float(np.linalg.norm(a - v) / norm),
        cosine=float((a @ v) / (norm * max(float(np.linalg.norm(v)), 1.0e-8))),
    )


def compare(tag, kv, image, out, hidden):
    with np.load(b.OUT / tag / "lerobot-reference.npz", allow_pickle=False) as ref:
        n = ref["kv"].shape[3]
        return dict(
            kv=metric(ref["kv"], kv[:, :, :, :n]),
            image=metric(ref["image"], image),
            velocity=metric(ref["out"], out),
            hidden=metric(ref["hidden"], hidden),
        )


def functional(tag, already_checked=False):
    import simv4_piwide_model as model

    sys.path.insert(0, str(b.CACHE / "cpu"))
    import torch

    b.need(torch.version.cuda is None)
    torch.set_num_threads(4)
    if "simv4_pi_stream" not in sys.modules:
        torch.set_num_interop_threads(1)
    folder = b.OUT / tag
    refpath = folder / "lerobot-reference.npz"
    b.need(
        b.sha(refpath) == b.read(folder / "reference.json")["sha256"], "Подмена эталонного кадра"
    )
    bank = Bank(tag, "cpu", torch.float32, verify=not already_checked)
    rgb, q, state, x = sample()
    tokens = token_ids(tag, state)
    with torch.no_grad(), np.load(refpath, allow_pickle=False) as ref:
        n = ref["ids"].shape[-1]
        ids = tokens[:, :n]
        for name, value in [("rgb", rgb), ("q", q), ("normalized", state), ("xt", x), ("ids", ids)]:
            b.need(np.array_equal(ref[name], value), name)
        px = model.pixels(bank, rgb)
        np.testing.assert_allclose(px.numpy(), ref["pixels"], rtol=0, atol=1.0e-6)
        picture = visual(bank, rgb)
        z, mask = prefix(bank, picture, ids)
        b.reserve(160, 2250, 1110)
        _, kv = language(bank, z, mask, 0, 18)
        b.reserve(100, 2250, 1110)
        out, hidden = velocity(bank, kv, mask, torch.from_numpy(x), torch.from_numpy(ref["vector"]))
        result = compare(tag, kv.numpy(), picture.numpy(), out.numpy(), hidden.numpy())
    record = dict(
        errors=result,
        torch=torch.__version__,
        tensors=len(bank.touched),
        source=b.sha(model.__file__),
        reference_sha256=b.sha(refpath),
        code=b.sha(__file__),
        peak=b.reserve(0, 2250, 1110),
    )
    return record


def execute(tag, step, verified=False):
    start = time.perf_counter()
    initial = b.reserve(0, 3000, 1110)
    b.log("PIWIDE_CPU", step=step, model=tag, initial=initial)
    check = reference(tag) if step == "reference" else functional(tag, verified)
    check.update(step=step, model_tag=tag, initial=initial, wall_s=time.perf_counter() - start)
    b.log("PIWIDE_PARITY", **check)
    if step == "functional":
        b.need(
            max(c["relative_rms"] for c in check["errors"].values()) < 0.0005,
            "Расхождение с эталоном. Пилот заблокирован",
        )
    b.save(b.OUT / tag / (step + ".json"), check, replace=True)
    gc.collect()


def main():
    from datetime import datetime

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("step", choices=["reference", "functional", "both"])
    ap.add_argument("--model", nargs="+", required=True, choices=b.MODELS)
    ap.add_argument("--stop-at")
    a = ap.parse_args()
    b.need(not a.stop_at or a.stop_at.endswith("Z"), "Требуется время UTC")
    deadline = datetime.fromisoformat(a.stop_at).timestamp() if a.stop_at else None
    os.environ.update(
        CUDA_VISIBLE_DEVICES="", HF_HOME=str(b.CACHE / "hf"), HF_HUB_DISABLE_TELEMETRY="1"
    )
    if deadline:
        os.environ["PIWIDE_CPU_UNTIL"] = str(deadline)
    b.reserve(0, 3900, 1110)
    stamps = {}
    # Сначала оба эталона, затем быстрые независимые прогоны без повторной инициализации LeRobot.
    for step in ("reference", "functional") if a.step == "both" else (a.step,):
        for tag in a.model:
            if (deadline and time.time() + 8 > deadline) or (b.OUT / "pause").exists():
                b.log("PIWIDE_PAUSE", step=step, model=tag)
                return
            wt = b.MODELS[tag][0].stat()
            signature = (wt.st_mtime_ns, wt.st_size)
            execute(tag, step, stamps.get(tag) == signature)
            if step == "reference":
                stamps[tag] = signature


if __name__ == "__main__":
    main()
