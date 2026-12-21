"""Инференс и кэширование латентных признаков π0.5 / π0 по wrist RGB, состоянию и тексту."""

import argparse
import json
import os
from pathlib import Path
import time

import simv4_pi_stream as stream
from simv4_pi_fetch import ROOT, CACHE, MODEL, SHA, PI0_SHA, SO_SHA, digest
import numpy as np


OUT = ROOT / "outputs/rabbit-sim-v4-pi"
FEATURE_VERSION = 2
SEED = 1219047
MODELS = {"pi05": SHA, "pi0": PI0_SHA, "so101": SO_SHA}


def read(path):
    return json.loads(Path(path).read_bytes())


def save(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".part")
    tmp.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    tmp.replace(path)


def npz(path, **arrays):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez(f, **arrays)
    tmp.replace(path)


def log(event, **kwargs):
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    print(
        json.dumps(
            {"event": event, "pid": os.getpid(), "utc": now, **kwargs, **stream.memory()},
            allow_nan=False,
        ),
        flush=True,
    )


class Windows:
    def __init__(self, dataset, tag, times):
        self.path = OUT / dataset
        self.meta = read(self.path / "manifest.json")
        self.records = self.meta["samples"]
        self.pi0 = tag == "pi0"
        self.so101 = tag == "so101"
        if self.so101:
            from simv4_pi_so101 import normalization

            self.center, self.scale, self.action_center, self.action_scale = normalization()
        elif self.pi0:
            s = self.meta["mean_std"]
            self.center, self.scale = [np.asarray(x, np.float32) for x in s["state"]]
            self.action_center, self.action_scale = [np.asarray(x, np.float32) for x in s["action"]]
        else:
            s = self.meta["q01_q99"]

            def convert(a):
                lo, hi = np.asarray(a, np.float32)
                return (lo + hi) / 2, (hi - lo) / 2

            self.center, self.scale = convert(s["state"])
            self.action_center, self.action_scale = convert(s["action"])
        assert (self.scale > 0).all() and (self.action_scale > 0).all()
        self.train = [i for i, item in enumerate(self.records) if item["split"] == "train"]
        self.val = [i for i, item in enumerate(self.records) if item["split"] == "val"]
        assert set(self.train).isdisjoint(self.val)
        assert {self.records[i]["uid"] for i in self.train}.isdisjoint(
            {self.records[i]["uid"] for i in self.val}
        )
        self.times = times
        self.run = OUT / tag / (dataset + f"-t{times}")
        self.profile = dict(
            feature_version=FEATURE_VERSION,
            tag=tag,
            model=MODELS[tag],
            samples=digest(self.path / "manifest.json"),
            dataset=dataset,
            times=times,
            seed=SEED,
            precision="float32",
            camera="observation.images.wrist",
            train_windows=len(self.train),
            val_windows=len(self.val),
            state_center=self.center.tolist(),
            state_scale=self.scale.tolist(),
            action_center=self.action_center.tolist(),
            action_scale=self.action_scale.tolist(),
        )
        desc = self.run / "contract.json"
        if desc.exists() and read(desc) != self.profile:
            raise RuntimeError("Изменился контракт, новый кэш обязателен")
        if not desc.exists():
            save(desc, self.profile)

    def sample(self, i):
        row = self.records[i]
        path = self.path / row["file"]
        if digest(path) != row["sha256"]:
            raise ValueError(f"Изменился вход {path}")
        with np.load(path, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}

    def batch(self, ids):
        rows = [self.sample(i) for i in ids]
        return {k: np.stack([x[k] for x in rows]) for k in rows[0]}

    def normalize_state(self, states):
        return (states - self.center) / self.scale

    def norm_target(self, b):
        y = b["target"].copy()
        if not self.so101:
            y[:, :, :5] -= b["state"][:, None, :5]
        y = (y - self.action_center) / self.action_scale
        for j, valid in enumerate(b["valid"]):
            k = int(valid.sum())
            assert k and valid[:k].all() and not valid[k:].any()
            y[j, k:] = y[j, k - 1]
        return y

    def decoded(self, normalized, state):
        y = normalized * self.action_scale + self.action_center
        if not self.so101:
            y[:, :, :5] += state[:, None, :5]
        return y

    def feature_path(self, i):
        return self.run / "train-features" / f"{i:04d}.npz"


def setup():
    global torch, DynamicCache, euler_integrate
    stream.import_model()
    torch = stream.torch
    from transformers.cache_utils import DynamicCache
    from lerobot.policies.common.flow_matching import euler_integrate


def tokenize(d, states, task):
    import sentencepiece

    tok = sentencepiece.SentencePieceProcessor(model_file=str(CACHE / "tokenizer.model"))
    text = task.strip().replace("_", " ").replace("\n", " ")
    if d.so101:
        ids = [tok.encode(f"Task: {text};\nAction: ", add_bos=True) for _ in states]
        limit = 200
    elif d.pi0:
        ids = [tok.encode(text, add_bos=True) + tok.encode("\n") for _ in states]
        limit = 48
    else:
        discrete = np.digitize(states, bins=np.linspace(-1, 1, 257)[:-1]) - 1
        ids = [
            tok.encode(f"Task: {text}, State: {' '.join(map(str, row))};\nAction: ", add_bos=True)
            for row in discrete
        ]
        limit = 200
    if max(map(len, ids)) > limit:
        raise ValueError("Задание не помещается в контекст")
    return ids


def input_batch(d, rgb, states, task):
    """RGB [B,H,W,3]. Исключаем только полностью замаскированные камеры и правое заполнение."""
    if rgb.dtype != np.uint8 or rgb.ndim != 4 or rgb.shape[-1] != 3:
        raise ValueError("Ожидается RGB uint8")
    state_norm = d.normalize_state(np.asarray(states, np.float32))
    assert state_norm.shape == (len(rgb), 6) and np.isfinite(state_norm).all()
    ids = tokenize(d, state_norm, task)
    tokens = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(row, dtype=torch.long) for row in ids], batch_first=True, padding_value=0
    )
    imag = torch.from_numpy(np.ascontiguousarray(rgb)).float().div_(255)
    if d.so101:
        from lerobot.policies.common.vla_utils import resize_with_pad

        image = resize_with_pad(imag.permute(0, 3, 1, 2), 224, 224, pad_value=0).mul_(2).sub_(1)
    else:
        image = stream.resize_with_pad_torch(imag, 224, 224).mul_(2).sub_(1).permute(0, 3, 1, 2)
    args = ([image], [torch.ones(len(rgb), dtype=torch.bool)], tokens, tokens != 0)
    vector = torch.nn.functional.pad(torch.from_numpy(state_norm), (0, 26))
    return args, vector


def pooled(x, width=4):
    # У каждой видимой камеры ровно 256 визуальных токенов SigLIP.
    t = x[:, :256].transpose(1, 2).reshape(len(x), -1, 16, 16)
    return torch.nn.functional.adaptive_avg_pool2d(t, (width, width)).flatten(1).contiguous()


def prepared(m, args, vector):
    prefix, mask, att = m.embed_prefix(*args)
    bias = stream.prepare_attention_masks_4d(stream.make_att_2d_masks(mask, att))
    m.paligemma_with_expert.paligemma.model.language_model.config._attn_implementation = "eager"
    (hidden, _), kv = m.paligemma_with_expert.forward(
        attention_mask=bias,
        position_ids=torch.cumsum(mask, dim=1) - 1,
        past_key_values=None,
        inputs_embeds=[prefix, None],
        use_cache=True,
    )
    assert len(kv) == 18 and torch.isfinite(hidden).all()
    features = {
        "image": pooled(prefix),
        "context": pooled(hidden),
        "last": hidden[torch.arange(len(hidden)), mask.sum(1) - 1],
        "kv": torch.cat(
            [pooled(v[:, 0]) for j, (k, v, _) in enumerate(kv) if j in (0, 5, 11, 17)], dim=1
        ),
    }
    return (mask, kv, vector), features


def repeat_prefix(p, n):
    if n == 1:
        return p
    mask, kv, state = p
    stream.guard((n + 1) * len(mask) * 13)

    def copy(x):
        return x.repeat_interleave(n, dim=0)

    return copy(mask), DynamicCache(tuple((copy(k), copy(v), s) for k, v, s in kv)), copy(state)


def velocity(m, d, prefix, x_t, time_t):
    mask, kv, state = prefix
    if d.so101:
        m._so101_state = state
    kwargs = {"state": state} if d.pi0 else {}
    return m.denoise_step(
        prefix_pad_masks=mask, past_key_values=kv, x_t=x_t, timestep=time_t, **kwargs
    )


def capture_velocity(m, d, prefix, x_t, time_t):
    rows = []

    def intercept(mod, inputs):
        rows.append(inputs[0].detach())

    h = m.action_out_proj.register_forward_pre_hook(intercept)
    try:
        velocity_pred = velocity(m, d, prefix, x_t, time_t)
    finally:
        h.remove()
    assert (
        len(rows) == 1 and rows[0].shape == (len(x_t), 50, 1024) and torch.isfinite(rows[0]).all()
    )
    return velocity_pred, rows[0]


def fixed_features(m, d, prefix):
    n = len(prefix[0])
    v, z = capture_velocity(m, d, prefix, torch.zeros(n, 50, 32), torch.ones(n))
    return {
        "expert": torch.cat(
            [z[:, :6].mean(1), z[:, 6:24].mean(1), z[:, 24:43].mean(1), z[:, 43:].mean(1)], dim=1
        ),
        "one_step": -v[:, :, :6].flatten(1),
    }


def noise_for(d, ids):
    if d.meta.get("mode") == "key":
        return torch.randn(1, 50, 32, generator=torch.Generator().manual_seed(SEED)).expand(
            len(ids), -1, -1
        )
    return torch.stack(
        [
            torch.randn(50, 32, generator=torch.Generator().manual_seed(d.records[i]["seed"]))
            for i in ids
        ]
    )


def training_features(m, d, ids, batch, prefix):
    # Конечные временные окна эпизода не получают градиента на искусственных целях.
    y = torch.nn.functional.pad(torch.from_numpy(d.norm_target(batch)), (0, 26))
    rng = [torch.Generator().manual_seed(d.records[i]["seed"] + SEED) for i in ids]
    k = d.times
    t = torch.stack([torch.rand(k, generator=g) for g in rng])
    t = 0.001 + 0.999 * ((torch.arange(k)[None] + t) / k).pow(1 / 1.5)
    noise = torch.stack([torch.randn(k, 50, 32, generator=g) for g in rng])
    assert t.shape == (len(ids), k) and (t > 0.001).all() and (t <= 1).all()
    xt = t[..., None, None] * noise + (1 - t[..., None, None]) * y[:, None]
    z, v = [], []
    per = max(1, 6 // len(ids))
    for j in range(0, k, per):
        part = xt[:, j : j + per]
        reps = part.shape[1]
        p = repeat_prefix(prefix, reps)
        out, h = capture_velocity(m, d, p, part.flatten(0, 1), t[:, j : j + per].flatten())
        z.append(h.reshape(len(ids), reps, 50, 1024))
        v.append(out.reshape(len(ids), reps, 50, 32)[:, :, :, :6])
        del p
    return dict(
        hidden=torch.cat(z, dim=1),
        base=torch.cat(v, dim=1),
        tau=t,
        velocity=(noise - y[:, None])[:, :, :, :6],
        valid=torch.from_numpy(batch["valid"]),
    )


def predict(m, d, prefix, noise, deltas=(), steps=10):
    k = 1 + len(deltas)
    repeated = repeat_prefix(prefix, k)
    params = [
        (torch.as_tensor(w, dtype=torch.float32), torch.as_tensor(b, dtype=torch.float32))
        for w, b in deltas
    ]

    def fn(x, t):
        if not params:
            return velocity(m, d, repeated, x, t)
        out, h = capture_velocity(m, d, repeated, x, t)
        for j, (w, b) in enumerate(params, start=1):
            out[j::k, :, :6] += torch.nn.functional.linear(h[j::k], w, b)
        return out

    y = euler_integrate(fn, noise.repeat_interleave(k, dim=0), steps)
    assert torch.isfinite(y).all()
    return y.view(len(noise), k, 50, 32)


def launch(d):
    start = time.monotonic()
    log("preflight")
    setup()
    stream.guard(390)
    log("imports", torch=torch.__version__, cuda=torch.version.cuda)
    file = (CACHE / "pi0" if d.pi0 else CACHE / "so101" if d.so101 else CACHE) / MODEL
    w = stream.Weights(file)
    model = stream.build(w)
    log(
        "ready",
        seconds=round(time.monotonic() - start, 3),
        model_sha256=w.sha,
        tensors=len(w.index),
    )
    return w, model


def batch_inputs(m, d, ids):
    stream.guard(230)
    batch = d.batch(ids)
    args, vec = input_batch(d, batch["rgb"], batch["state"], d.meta["task"])
    prefix, feat = prepared(m, args, vec)
    if d.meta.get("mode") == "key":
        feat.update(fixed_features(m, d, prefix))
    return batch, prefix, feat


def extract_batch(m, d, ids, parity=False):
    start = time.monotonic()
    with torch.no_grad():
        batch, prefix, feat = batch_inputs(m, d, ids)
        elapsed = time.monotonic() - start
        feat.update(training_features(m, d, ids, batch, prefix))
        if parity:
            # Сравниваем с исходным API LeRobot на идентичном шуме, без адаптера.
            a = noise_for(d, ids)
            mine = predict(m, d, prefix, a, steps=1)[:, 0]
            args, vec = input_batch(d, batch["rgb"], batch["state"], d.meta["task"])
            args = (*args, vec) if d.pi0 else args
            ref = m.sample_actions(*args, noise=a, num_steps=1)
            err = float((mine - ref).abs().max())
            log("api_parity", max_abs_diff=err)
            assert err < 1e-5
        for index, row in enumerate(ids):
            values = {k: v[index].numpy() for k, v in feat.items()}
            assert all(np.isfinite(v).all() for v in values.values())
            npz(d.feature_path(row), uid=d.records[row]["uid"], **values)
    log(
        "train_features",
        ids=ids,
        prefix_s=round(elapsed, 3),
        seconds=round(time.monotonic() - start, 3),
    )


def extract(m, d, batch, parity=False, limit=None):
    rows = [i for i in d.train[:limit] if not d.feature_path(i).is_file()]
    for k in range(0, len(rows), batch):
        extract_batch(m, d, rows[k : k + batch], parity=parity and k == 0)


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=list(MODELS), default="pi05")
    p.add_argument("--dataset", choices=["sim-key", "sim-chunk", "data"], default="sim-key")
    p.add_argument("--batch", type=int, choices=[1, 2, 3], default=2)
    p.add_argument("--times", type=int, choices=[1, 2, 3, 4, 6], default=3)
    p.add_argument("--limit", type=int)
    p.add_argument("--parity", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    options = parse()
    data = Windows(options.dataset, options.model, options.times)
    weights, model = launch(data)
    extract(model, data, options.batch, options.parity, options.limit)
    log(
        "done",
        tensors_used=len(weights.touched),
        skipped=sorted(set(weights.index) - weights.touched),
    )
