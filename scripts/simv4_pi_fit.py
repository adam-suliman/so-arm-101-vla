"""Дообучение π0.5/π0 по кэшу собственного flow-expert и сравнение на целых эпизодах."""

import argparse
import time
from collections import defaultdict

import simv4_pi_flow as flow
from simv4_pi_flow import Windows, npz, save, log
from simv4_pi_fetch import digest
from simv4_pi_stream import guard, memory
import numpy as np

HIDDEN = 1024
FEATURES = ("image", "context", "kv", "last", "expert", "one_step")
RIDGE = [0.003, 0.03, 0.3, 3.0, 30.0, 300.0]


def residual_batch(d, i):
    assert i in d.train
    with np.load(d.feature_path(i), allow_pickle=False) as feat:
        assert str(feat["uid"]) == d.records[i]["uid"]
        valid = feat["valid"]
        x = feat["hidden"][:, valid, :].reshape(-1, HIDDEN)
        y = (feat["velocity"] - feat["base"])[:, valid, :].reshape(-1, 6)
    assert len(x) == len(y) == d.times * d.records[i]["valid"]
    assert np.isfinite(x).all() and np.isfinite(y).all()
    return x, y


def pilot(d, count=2, steps=32):
    """Прямая проверка forward/backward и AdamW на настоящих скрытых представлениях."""
    import torch

    if torch.version.cuda is not None:
        raise RuntimeError("Ожидается отдельное CPU-окружение")
    guard(130)
    torch.manual_seed(flow.SEED)
    x, y = (
        torch.from_numpy(np.vstack(t))
        for t in zip(*(residual_batch(d, i) for i in d.train[:count]))
    )
    layer = torch.nn.Linear(HIDDEN, 6)
    with torch.no_grad():
        layer.weight.zero_()
        layer.bias.zero_()
    opt = torch.optim.AdamW(layer.parameters(), lr=2e-4, weight_decay=0.01)
    losses, timings = [], []
    for j in range(steps):
        start = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        loss = (layer(x) - y).square().mean()
        loss.backward()
        assert torch.isfinite(loss) and all(
            torch.isfinite(p.grad).all() for p in layer.parameters()
        )
        torch.nn.utils.clip_grad_norm_(layer.parameters(), 1.0)
        opt.step()
        losses.append(loss.item())
        timings.append(time.perf_counter() - start)
    path = d.run / "pilot.npz"
    with torch.no_grad():
        npz(path, weight=layer.weight.numpy(), bias=layer.bias.numpy())
        with np.load(path, allow_pickle=False) as result:
            restored = torch.nn.functional.linear(
                x, torch.from_numpy(result["weight"]), torch.from_numpy(result["bias"])
            )
        err = (layer(x) - restored).abs().max().item()
    info = dict(
        seed=flow.SEED,
        examples=count,
        valid_tokens=len(x),
        optimizer="AdamW",
        lr=2e-4,
        weight_decay=0.01,
        clip=1.0,
        steps=steps,
        trainable=sum(p.numel() for p in layer.parameters()),
        precomputed=True,
        loss_start=losses[0],
        loss_end=losses[-1],
        reload_max_diff=err,
        median_cached_step_ms=1e3 * float(np.median(timings[4:])),
        **memory(),
    )
    assert err == 0
    save(d.run / "pilot.json", info)
    log("adam_pilot", loss_start=losses[0], loss_end=losses[-1], reload=err)
    return (layer.weight.detach().numpy(), layer.bias.detach().numpy())


class Moments:
    def __init__(self):
        self.gram = np.zeros((HIDDEN + 1, HIDDEN + 1), dtype=np.float64)
        self.cross = np.zeros((HIDDEN + 1, 6), dtype=np.float64)
        self.ss = 0.0

    def add(self, x, y):
        a = np.ones((len(x), HIDDEN + 1), dtype=np.float64)
        a[:, :-1] = x
        self.gram += a.T @ a
        self.cross += a.T @ y
        self.ss += float((y.astype(np.float64) ** 2).sum())

    @property
    def n(self):
        return int(self.gram[-1, -1])

    def solve(self, ratio):
        center = self.gram[:-1, -1] / self.n
        mean = self.cross[-1] / self.n
        g = self.gram[:-1, :-1] - self.n * np.outer(center, center)
        reg = max(float(g.trace()) / HIDDEN, 1e-10) * ratio
        g[np.diag_indices_from(g)] += reg
        w = np.linalg.solve(g, self.cross[:-1] - self.n * np.outer(center, mean))
        b = mean - center @ w
        return np.vstack((w, b))

    def mse(self, coef=None):
        e = self.ss
        if coef is not None:
            e += (coef * (self.gram @ coef)).sum() - 2 * (coef * self.cross).sum()
        return float(e / (6 * self.n))


def flow_head(d):
    """Точное решение ridge-задачи для поправки первых шести выходов action_out_proj."""
    guard(125)
    episodes = list(dict.fromkeys(d.records[i]["uid"] for i in d.train))
    fold = set(episodes[3::5])
    if not fold:
        raise ValueError("Недостаточно целых эпизодов для подбора регуляризации")
    train, valid = Moments(), Moments()
    for i in d.train:
        holder = valid if d.records[i]["uid"] in fold else train
        holder.add(*residual_batch(d, i))
    trials = [{"ratio": ratio, "inner_mse": valid.mse(train.solve(ratio))} for ratio in RIDGE]
    best = min(trials, key=lambda r: r["inner_mse"])
    train.gram += valid.gram
    train.cross += valid.cross
    train.ss += valid.ss
    weights = train.solve(best["ratio"])
    assert np.isfinite(weights).all()
    w, b = np.ascontiguousarray(weights[:-1].T, dtype=np.float32), weights[-1].astype(np.float32)
    path = d.run / "flow-delta.npz"
    npz(path, weight=w, bias=b)
    info = dict(
        mode="delta_action_out_proj_0_5",
        inner_fold=sorted(fold),
        base_inner_mse=valid.mse(),
        grid=trials,
        selected=best,
        n_tokens=train.n,
        trainable=int(weights.size),
        base_train_mse=train.mse(),
        adapted_train_mse=train.mse(weights),
        model_sha=d.profile["model"],
        profile_sha=digest(d.run / "contract.json"),
        artifact_sha=digest(path),
    )
    save(path.with_suffix(".json"), info)
    log("flow_fit", base_inner=valid.mse(), selected=best, adapted_train=info["adapted_train_mse"])
    return w, b


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def split_keys(d):
    groups = defaultdict(list)
    for i in d.train:
        groups[d.records[i]["uid"]].append(i)
    return list(groups.values())


def pan_offset(q):
    prior = np.zeros((len(q), 8, 6))
    prior[:, :4, 0] = q[:, 0, None]
    prior[:, :4, 4] = q[:, 0, None]
    return prior


def center_kernel(g, tr, te):
    a = g[np.ix_(tr, tr)]
    b = g[np.ix_(te, tr)]
    m = a.mean(axis=0)
    grand = m.mean()
    a = a - m[None] - m[:, None] + grand
    b = b - m[None] - b.mean(axis=1, keepdims=True) + grand
    s = max(float(np.trace(a) / len(a)), 1e-8)
    return a / s, b / s, s


def feature_array(d, ids, name):
    rows = []
    for i in ids:
        with np.load(d.feature_path(i), allow_pickle=False) as feat:
            rows.append(feat[name])
    z = np.stack(rows)
    return unit(z.astype(np.float64))


def key_head(d):
    """Контрольная регрессия восьми суставных поз. Группы в CV — полные эпизоды."""
    if d.meta.get("mode") != "key":
        raise ValueError("Нужны сжатые эпизоды")
    uid = np.array([d.records[i]["uid"] for i in d.train])
    raw = [d.sample(i) for i in d.train]
    gt = np.stack([r["key_rad"] for r in raw])
    q = np.stack([r["q_rad"] for r in raw])
    del raw
    y = (gt - pan_offset(q)).reshape(len(q), -1)
    gram = {}
    for name in FEATURES:
        x = feature_array(d, d.train, name)
        gram[name] = x @ x.T
    del x
    groups = [(f,) for f in FEATURES] + [("context", "kv"), ("image", "context", "kv"), FEATURES]
    candidates = [((), 0.0)] + [(g, a) for g in groups for a in [0.001, 0.01, 0.1, 1.0, 10.0]]
    pred = np.full((len(candidates), *y.shape), np.nan)
    for group in np.unique(uid):
        tr = np.flatnonzero(uid != group)
        te = np.flatnonzero(uid == group)
        center = y[tr].mean(0)
        mats = {k: center_kernel(g, tr, te) for k, g in gram.items()}
        for j, (block, ratio) in enumerate(candidates):
            if not block:
                pred[j, te] = center
                continue
            k = sum(mats[f][0] for f in block) / len(block)
            kp = sum(mats[f][1] for f in block) / len(block)
            pred[j, te] = center + kp @ np.linalg.solve(k + ratio * np.eye(len(tr)), y[tr] - center)
    assert np.isfinite(pred).all()
    errors = np.rad2deg(abs(pred - y[None])).reshape(len(candidates), len(y), 8, 6)
    score = {
        "pan": errors[:, :, :4, 0].mean(axis=(1, 2)),
        "reach": errors[:, :, :4, 1:4].mean(axis=(1, 2, 3)),
        "roll": errors[:, :, :4, 4].mean(axis=(1, 2)),
    }
    columns = np.arange(48).reshape(8, 6)
    indices = {"pan": columns[:4, 0], "reach": columns[:4, 1:4].ravel(), "roll": columns[:4, 4]}
    full = np.arange(len(q))
    mats = {k: center_kernel(g, full, full) for k, g in gram.items()}
    weights = {}
    report = {}
    outputs = {"base": gt.mean(0), "adjusted": (gt - pan_offset(q)).mean(0)}
    # Остальные каналы — статистические средние обучающих эпизодов с фиксированной целью.
    for tag, err in score.items():
        selected = int(err.argmin())
        names, strength = candidates[selected]
        report[tag] = dict(
            features=list(names),
            ratio=strength,
            oof_mae_deg=float(err[selected]),
            prior_oof_mae_deg=float(err[0]),
        )
        if not names:
            continue
        k = sum(mats[f][0] for f in names) / len(names)
        target = y[:, indices[tag]]
        alpha = np.linalg.solve(k + strength * np.eye(len(k)), target - target.mean(axis=0))
        for f in names:
            if f not in weights:
                weights[f] = np.zeros((len(k), 48))
            weights[f][:, indices[tag]] += alpha / (len(names) * mats[f][2])
    for name, alpha in weights.items():
        x = feature_array(d, d.train, name)
        outputs["mu_" + name] = x.mean(axis=0).astype(np.float32)
        outputs["w_" + name] = ((x - x.mean(axis=0)).T @ alpha).astype(np.float32)
    path = d.run / "keys.npz"
    npz(path, **outputs)
    save(
        path.with_suffix(".json"),
        dict(
            method="linear_readout_fixed_target",
            train_episodes=len(set(uid)),
            selected=report,
            artifact_sha=digest(path),
            profile_sha=digest(d.run / "contract.json"),
        ),
    )
    log("auxiliary_fit", selected=report)
    return outputs


def infer_head(params, feat, q):
    fitted = np.zeros((len(q), 48))
    for k, w in params.items():
        if k.startswith("w_"):
            tag = k[2:]
            x = unit(np.asarray(feat[tag], dtype=np.float64))
            fitted += (x - params["mu_" + tag]) @ w
    prior = params["adjusted"][None] + pan_offset(q)
    return {
        "mean": np.broadcast_to(params["base"], prior.shape).copy(),
        "pan_mean": prior,
        "readout": prior + fitted.reshape(prior.shape),
    }


def to_radians(d, x):
    cfg = d.meta["config"]
    y = np.asarray(x, np.float64).copy()
    y[..., :5] += cfg["sim_zero_deg"]
    lo, hi = cfg["gripper_deg"]
    y[..., 5] = lo + (hi - lo) * y[..., 5] / 100
    return np.deg2rad(y)


def score(d, b, pred):
    target = b["target"]
    stats = {}
    scale = np.asarray(d.meta["scale"])
    hold = np.broadcast_to(b["state"][:, None], target.shape)
    for h in [10, 30, 50]:
        valid = b["valid"][:, :h]
        base = np.abs(hold[:, :h] - target[:, :h]) / scale
        moving = valid & (np.sqrt(np.mean(base**2, axis=-1)) > 0.25)
        err = np.abs(pred[:, :h] - target[:, :h])
        normalized = err / scale
        stats[str(h)] = dict(
            n=int(valid.sum()),
            moving=int(moving.sum()),
            per_axis_mae=err[valid].mean(axis=0).tolist(),
            normalized_mae=float(normalized[valid].mean()),
            moving_normalized_mae=float(normalized[moving].mean()) if moving.any() else None,
        )
    return stats


def infer(d, m, ids, delta, readout):
    t0 = time.monotonic()
    with flow.torch.no_grad():
        batch, prefix, feat = flow.batch_inputs(m, d, ids)
        t1 = time.monotonic()
        y = flow.predict(m, d, prefix, flow.noise_for(d, ids), [delta], steps=10)
        t2 = time.monotonic()
        pred = {}
        for j, name in enumerate(("base", "adapted")):
            pred[name] = d.decoded(y[:, j, :, :6].numpy(), batch["state"])
        pred["hold"] = np.broadcast_to(batch["state"][:, None], batch["target"].shape)
        result = {name: batch[name] for name in ("state", "target", "valid")}
        result.update({"pred_" + k: v for k, v in pred.items()})
        if d.meta.get("mode") == "key":
            result["key_rad"] = batch["key_rad"]
            result["q_rad"] = batch["q_rad"]
            take = d.meta["key_indices"]
            assert np.max(abs(to_radians(d, batch["target"][:, take]) - batch["key_rad"])) < 1e-6
            keys = {k: to_radians(d, x[:, take]) for k, x in pred.items()}
            if readout is not None:
                keys.update(infer_head(readout, feat, batch["q_rad"]))
                # Только признаки наблюдения. Нужны для отдельной проверки вклада VLA
                # в регрессию по геометрии запястной камеры на тех же пяти сценах.
                result.update({"emb_" + name: feat[name].numpy() for name in FEATURES})
            result.update({"pred_rad_" + k: v for k, v in keys.items()})
    assert all(np.isfinite(x).all() for x in result.values())
    secs = dict(prefix_s=t1 - t0, flow_pair_s=t2 - t1, seconds=time.monotonic() - t0)
    log("prediction", ids=ids, **secs)
    return result, secs


def load_npz(path):
    with np.load(path, allow_pickle=False) as file:
        return dict(file)


def validate(d, m, batch_size):
    rows = []
    flow_path = d.run / "flow-delta.npz"
    key_path = d.run / "keys.npz"
    flow_meta = flow.read(flow_path.with_suffix(".json"))
    assert flow_meta["artifact_sha"] == digest(flow_path) and flow_meta["profile_sha"] == digest(
        d.run / "contract.json"
    )
    head = load_npz(flow_path)
    key_head_weights = load_npz(key_path) if d.meta.get("mode") == "key" else None
    artifacts = dict(flow=digest(flow_path))
    if key_head_weights is not None:
        artifacts["keys"] = digest(key_path)
        assert flow.read(key_path.with_suffix(".json"))["artifact_sha"] == artifacts["keys"]
    for start in range(0, len(d.val), batch_size):
        ids = d.val[start : start + batch_size]
        dest = d.run / "validation" / f"block-{start:05d}.npz"
        meta_path = dest.with_suffix(".json")
        if not (
            dest.exists()
            and meta_path.exists()
            and flow.read(meta_path)["artifacts"] == artifacts
            and flow.read(meta_path)["ids"] == ids
        ):
            result, secs = infer(d, m, ids, (head["weight"], head["bias"]), key_head_weights)
            npz(dest, **result)
            save(
                meta_path,
                {"ids": ids, "timings": secs, "artifacts": artifacts, "file_sha": digest(dest)},
            )
            del result
        saved = flow.read(meta_path)
        assert digest(dest) == saved["file_sha"]
        rows.append((saved, load_npz(dest)))
    batch = {k: np.concatenate([v[k] for _, v in rows]) for k in rows[0][1]}
    assert len(batch["state"]) == len(d.val)
    npz(d.run / "predictions.npz", **batch)
    if d.meta.get("mode") == "key":
        uid = np.array([d.records[i]["uid"] for i in d.val])
        for name, values in batch.items():
            if name.startswith("pred_rad_"):
                npz(d.run / ("fixed-val-" + name[9:] + ".npz"), uid=uid, key_rad=values)
    summary = dict(
        dataset=d.profile["dataset"],
        model=d.profile["tag"],
        windows=len(d.val),
        episodes=len({d.records[i]["uid"] for i in d.val}),
        denoise=10,
        artifacts=artifacts,
        units="degrees_5_gripper_percent",
        chunk_mode=d.meta.get("mode", "physical"),
        metrics={
            name: score(d, batch, batch["pred_" + name]) for name in ("hold", "base", "adapted")
        },
        timings=[r["timings"] for r, _ in rows],
        **memory(),
    )
    save(d.run / "validation.json", summary)
    log("validation", scores={k: v["50"]["normalized_mae"] for k, v in summary["metrics"].items()})


def fit(d):
    t0 = time.monotonic()
    flow_head(d)
    if d.meta.get("mode") == "key":
        key_head(d)
        params = {k: d.meta[k] for k in ("config", "key_indices", "phases", "mode", "task")}
        params.update(
            profile=d.profile,
            noise_seed=flow.SEED,
            keys_sha256=digest(d.run / "keys.npz"),
            delta_sha256=digest(d.run / "flow-delta.npz"),
        )
        save(d.run / "deploy.json", params)
    log("fit_complete", elapsed_s=time.monotonic() - t0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["pilot", "all", "fit", "validate"])
    p.add_argument("--model", choices=list(flow.MODELS), default="pi05")
    p.add_argument("--dataset", choices=["sim-key", "sim-chunk", "data"], default="sim-key")
    p.add_argument("--batch", type=int, choices=[1, 2, 3], default=2)
    p.add_argument("--train-batch", type=int, choices=[1, 2, 3])
    p.add_argument("--worker-mib", type=int, default=1070)
    p.add_argument("--times", type=int, choices=[1, 2, 3, 4, 6], default=3)
    p.add_argument("--threads", type=int, choices=[1, 2, 3, 4], default=4)
    p.add_argument("--stop-at-utc")
    opt = p.parse_args()
    flow.stream.set_worker_budget(opt.worker_mib)
    flow.stream.set_deadline(opt.stop_at_utc)
    d = Windows(opt.dataset, opt.model, opt.times)
    from simv4_pi_audit import snapshot

    log("launch", path=snapshot(d.run, opt.model))
    if opt.mode == "fit":
        fit(d)
        return
    start = time.monotonic()
    w, model = flow.launch(d)
    flow.torch.set_num_threads(opt.threads)
    log(
        "runtime",
        threads=flow.torch.get_num_threads(),
        train_batch=opt.train_batch or opt.batch,
        eval_batch=opt.batch,
        worker_mib=flow.stream.WORKER_MIB,
    )
    if opt.mode == "pilot" or (opt.mode == "all" and not (d.run / "pilot-inference.json").exists()):
        flow.extract(model, d, 1, parity=True, limit=2)
        delta = pilot(d)
        result, times = infer(d, model, [d.train[0]], delta, None)
        npz(d.run / "pilot-inference.npz", **result)
        save(
            d.run / "pilot-inference.json",
            dict(
                source="train",
                ids=[d.train[0]],
                times=times,
                denoise=10,
                elapsed_s=time.monotonic() - start,
                **memory(),
            ),
        )
    if opt.mode == "all":
        flow.extract(model, d, opt.train_batch or opt.batch)
        fit(d)
    if opt.mode in ("all", "validate"):
        validate(d, model, opt.batch)
    log(
        "complete",
        elapsed_s=time.monotonic() - start,
        tensors_used=len(w.touched),
        skipped=sorted(set(w.index) - w.touched),
    )


if __name__ == "__main__":
    main()
