"""Получить 8 абсолютных ключевых поз для LeIsaac из RGB и суставных углов USD, без привода."""

import argparse
from pathlib import Path
import sys
import time

import simv4_pi_flow as flow
from simv4_pi_fit import FEATURES, infer_head, load_npz, to_radians
from simv4_pi_fetch import ROOT, digest
from simv4_pi_stream import guard
import numpy as np

sys.path.insert(0, str(ROOT))
from src.rabbit_sim import state_for_policy


class Deployment:
    """Только параметры адаптера. Здесь нет доступа к окнам обучения и разметке."""

    normalize_state = flow.Windows.normalize_state
    decoded = flow.Windows.decoded

    def __init__(self, folder):
        self.meta = flow.read(folder / "deploy.json")
        self.profile = p = self.meta["profile"]
        self.pi0 = p["tag"] == "pi0"
        self.so101 = p["tag"] == "so101"
        assert p["model"] == flow.MODELS[p["tag"]]
        assert self.meta["noise_seed"] == flow.SEED and self.meta["mode"] == "key"
        self.center, self.scale, self.action_center, self.action_scale = [
            np.asarray(p[k], np.float32)
            for k in ("state_center", "state_scale", "action_center", "action_scale")
        ]
        assert self.scale.shape == self.action_scale.shape == (6,)
        assert digest(folder / "keys.npz") == self.meta["keys_sha256"]
        assert digest(folder / "flow-delta.npz") == self.meta["delta_sha256"]
        self.keys = load_npz(folder / "keys.npz")
        self.delta = load_npz(folder / "flow-delta.npz")


def load_inputs(path):
    with np.load(path, allow_pickle=False) as f:
        rgb, q, uid = f["rgb"], f["q_rad"], f["uid"]
    if (
        rgb.dtype != np.uint8
        or rgb.shape != (len(q), 480, 640, 3)
        or q.shape != (len(rgb), 6)
        or not np.isfinite(q).all()
        or uid.shape != (len(q),)
        or len(set(uid.tolist())) != len(q)
        or not 0 < len(q) <= 128
    ):
        raise ValueError("Ожидается 1..128 уникальных uid, RGB uint8[N,480,640,3] и q_rad[N,6]")
    return rgb, q, uid


def infer(d, model, rgb, q, policy, cache=None, all_heads=False):
    torch = flow.torch
    with torch.no_grad():
        state = np.array([state_for_policy(row, d.meta["config"]) for row in q], dtype=np.float32)
        args, vector = flow.input_batch(d, rgb, state, d.meta["task"])
        prefix, feat = flow.prepared(model, args, vector)
        if cache is not None:
            feat.update(flow.fixed_features(model, d, prefix))
            cache.update({"emb_" + name: feat[name].numpy() for name in FEATURES})
        if all_heads:
            assert cache is not None
            noise = flow.noise_for(d, range(len(rgb)))
            delta = (d.delta["weight"], d.delta["bias"])
            y = flow.predict(model, d, prefix, noise, [delta], steps=10)
            for j, key in enumerate(("base", "adapted")):
                a = d.decoded(y[:, j, :, :6].numpy(), state)
                cache["candidate_" + key] = to_radians(d, a[:, d.meta["key_indices"]])
            cache["candidate_readout"] = infer_head(d.keys, feat, q)["readout"]
            return cache["candidate_" + policy]
        if policy == "readout":
            if cache is None and ("w_expert" in d.keys or "w_one_step" in d.keys):
                feat.update(flow.fixed_features(model, d, prefix))
            return infer_head(d.keys, feat, q)["readout"]
        hook = None
        if policy == "adapted":
            dw = torch.from_numpy(d.delta["weight"])
            db = torch.from_numpy(d.delta["bias"])

            def apply_delta(mod, inputs, output):
                output[:, :, :6] += torch.nn.functional.linear(inputs[0], dw, db)
                return output

            hook = model.action_out_proj.register_forward_hook(apply_delta)
        try:
            noise = flow.noise_for(d, range(len(rgb)))
            y = flow.predict(model, d, prefix, noise, steps=10)[:, 0, :, :6].numpy()
        finally:
            if hook:
                hook.remove()
        absolute = d.decoded(y, state)
        return to_radians(d, absolute[:, d.meta["key_indices"]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", choices=list(flow.MODELS), default="pi05")
    parser.add_argument("--policy", choices=("base", "adapted", "readout"), required=True)
    parser.add_argument("--batch", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument("--times", type=int, default=3)
    parser.add_argument("--threads", type=int, choices=(1, 2, 3, 4), default=4)
    parser.add_argument("--stop-at-utc")
    parser.add_argument("--cache-observation", action="store_true")
    parser.add_argument("--all-heads", action="store_true")
    parser.add_argument("--worker-mib", type=int, default=1070)
    opt = parser.parse_args()
    flow.stream.set_worker_budget(opt.worker_mib)
    if opt.all_heads:
        opt.cache_observation = True
    flow.stream.set_deadline(opt.stop_at_utc)
    if opt.input.resolve() == opt.output.resolve():
        parser.error("Выходной файл должен отличаться от входного")
    guard(750)
    run = flow.OUT / opt.model / f"sim-key-t{opt.times}"
    d = Deployment(run)
    from simv4_pi_audit import snapshot

    flow.log("launch", path=snapshot(run, opt.model))
    rgb, q, uid = load_inputs(opt.input)
    profile = dict(
        input_sha256=digest(opt.input),
        deploy_sha256=digest(run / "deploy.json"),
        model=opt.model,
        policy=opt.policy,
        count=len(q),
        batch_size=opt.batch,
        threads=opt.threads,
        dtype="float32",
        seed=flow.SEED,
        cache_observation=opt.cache_observation,
    )
    if opt.all_heads:
        profile["all_heads"] = True
    work = opt.output.parent / (opt.output.stem + "-cache")
    if (work / "profile.json").exists() and flow.read(work / "profile.json") != profile:
        raise ValueError("Этот выход уже использован для другого расчёта")
    flow.save(work / "profile.json", profile)
    weights, model = flow.launch(d)
    flow.torch.set_num_threads(opt.threads)
    result, timings = [], []
    extra = {key: [] for key in ("base", "adapted", "readout")} if opt.all_heads else {}
    for i in range(0, len(q), opt.batch):
        guard(230)
        sl = slice(i, i + opt.batch)
        artifact = work / f"block-{i:04d}.npz"
        if not artifact.exists():
            start = time.monotonic()
            cache = {}
            pred = infer(
                d,
                model,
                rgb[sl],
                q[sl],
                opt.policy,
                cache=cache if opt.cache_observation else None,
                all_heads=opt.all_heads,
            )
            seconds = time.monotonic() - start
            flow.npz(artifact, uid=uid[sl], key_rad=pred, seconds=seconds, **cache)
            flow.log("keys", start=i, count=len(pred), seconds=round(seconds, 3))
        with np.load(artifact, allow_pickle=False) as data:
            pred = data["key_rad"]
            assert np.array_equal(data["uid"], uid[sl])
            for key, values in extra.items():
                values.append(data["candidate_" + key])
            timings.append(dict(start=i, seconds=float(data["seconds"]), n=len(pred)))
        assert pred.shape == (len(q[sl]), 8, 6) and np.isfinite(pred).all()
        result.append(pred)
    flow.npz(opt.output, uid=uid, key_rad=np.concatenate(result, axis=0))
    info = dict(
        **profile, timings=timings, output_sha256=digest(opt.output), **flow.stream.memory()
    )
    if extra:
        info["candidates"] = {}
        for key, chunks in extra.items():
            dest = opt.output.with_name(opt.output.stem + "-" + key + ".npz")
            x = np.concatenate(chunks, axis=0)
            assert x.shape == (len(uid), 8, 6) and np.isfinite(x).all()
            flow.npz(dest, uid=uid, key_rad=x)
            info["candidates"][key] = digest(dest)
        assert info["candidates"][opt.policy] == info["output_sha256"]
    flow.save(opt.output.with_suffix(".json"), info)
    flow.log("complete", output_sha256=digest(opt.output), model_sha=weights.sha, policy=opt.policy)


if __name__ == "__main__":
    main()
