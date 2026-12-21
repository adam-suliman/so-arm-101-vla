"""Проверка линейной регрессии по калиброванной камере с замороженными признаками π и без них."""

import argparse
from pathlib import Path
import time

import simv4_pi_flow as flow
import simv4_pi_fit as fit
from simv4_pi_fetch import digest
import numpy as np

OUT = flow.OUT
SPATIAL = OUT / "spatial"
BASIS = [(power, order) for power in (2, 3, 4) for order in (0, 1, 2)]
STRENGTHS = [1e-6, 1e-4, 1e-2, 1.0]
MIX = [1e-5, 0.001, 0.1]
ACTIVE = np.arange(48).reshape(8, 6)[:4, :5].reshape(-1)


def camera(pose, basis):
    x, y, az = pose.T
    theta = np.arctan2(-y, x)
    roll = theta + az
    base = np.zeros((len(pose), 8, 6))
    base[:, :4, 0] = theta[:, None]
    base[:, :4, 4] = roll[:, None]
    r = (np.hypot(x, y) - 0.24) / 0.1
    degree, orientation = basis
    fields = [r**j for j in range(1, degree + 1)]
    if orientation:
        c, s = np.cos(roll), np.sin(roll)
        fields += [c, s, c * r, s * r]
        if orientation == 2:
            fields += [c * r * r, s * r * r, c**2 - s**2, 2 * c * s]
    return np.column_stack(fields), base


def select(uid, y, grams, grid):
    # Центрирование и масштаб каждой группы признаков определяются только по train в данном фолде.
    values = np.zeros((len(grid), len(y), len(ACTIVE)), dtype=float)
    for group in np.unique(uid):
        tr = np.flatnonzero(uid != group)
        te = np.flatnonzero(uid == group)
        kernels = {k: fit.center_kernel(g, tr, te) for k, g in grams.items()}
        mean = y[tr].mean(0)
        for i, (basis, channel, gamma, ratio) in enumerate(grid):
            k, kp, _ = kernels[basis]
            if channel:
                k = k + gamma * kernels[channel][0]
                kp = kp + gamma * kernels[channel][1]
            alpha = np.linalg.solve(k + ratio * np.eye(len(k)), y[tr] - mean)
            values[i, te] = mean + kp @ alpha
    mae = np.rad2deg(abs(values - y[None])).mean(axis=(1, 2))
    assert np.isfinite(mae).all()
    best = int(np.argmin(mae))
    basis, channel, gamma, ratio = grid[best]
    result = dict(
        basis=basis,
        channel=channel,
        gamma=gamma,
        ratio=ratio,
        train_episodes=len(set(uid)),
        candidates=len(grid),
        oof_mae_deg=float(mae[best]),
    )
    return result


def solve(pose, gt, uid, embeddings):
    fields = {}
    for basis in BASIS:
        fields[basis], prior = camera(pose, basis)
    delta = (gt - prior).reshape(len(gt), -1)
    y = delta[:, ACTIVE]
    grams = {b: a @ a.T for b, a in fields.items()}
    candidates = [(basis, "", 0.0, reg) for basis in BASIS for reg in STRENGTHS]
    spatial = select(uid, y, grams, candidates)
    choice = spatial.copy()
    if embeddings:
        fields.update(embeddings)
        grams = {
            k: a @ a.T for k, a in fields.items() if isinstance(k, str) or k == spatial["basis"]
        }
        candidates = [
            (spatial["basis"], channel, mix, reg)
            for channel in embeddings
            for mix in MIX
            for reg in STRENGTHS
        ]
        choice = select(uid, y, grams, candidates)
    idx = np.arange(len(uid))
    parts = [(choice["basis"], 1.0, "camera")]
    if choice["channel"]:
        parts.append((choice["channel"], choice["gamma"], "vla"))
    kernel = choice["ratio"] * np.eye(len(idx))
    scales = {}
    for name, coeff, key in parts:
        k, _, scale = fit.center_kernel(grams[name], idx, idx)
        kernel += k * coeff
        scales[key] = coeff / scale
    a = np.linalg.solve(kernel, y - y.mean(0))
    state = {"mean": delta.mean(0).reshape(8, 6)}
    for name, _, key in parts:
        f = fields[name]
        state["mu_" + key] = mu = f.mean(0)
        state["w_" + key] = (f - mu).T @ a * scales[key]
    return state, {"selected": choice, "without_vla": spatial}


def predict(params, config, pose, status, q, emb=None):
    features, base = camera(pose, config["basis"])
    pred = base + params["mean"]
    y = pred.reshape(len(pred), -1)
    y[:, ACTIVE] += (features - params["mu_camera"]) @ params["w_camera"]
    correction = np.zeros((len(y), len(ACTIVE)))
    if config["channel"]:
        correction = (fit.unit(emb.astype(float)) - params["mu_vla"]) @ params["w_vla"]
        y[:, ACTIVE] += correction
    # Если наблюдение не удалось, предсказываем удержание и засчитываем эпизод как пропуск.
    missing = status != "ok"
    pred[missing] = q[missing, None]
    assert np.isfinite(pred).all()
    return pred, correction


def training(tag):
    flow.stream.guard(170)
    d = flow.Windows("sim-key", tag or "pi05", 3)
    obs = fit.load_npz(SPATIAL / "observations.npz")
    assert obs["uid"].tolist() == [r["uid"] for r in d.records]
    assert obs["rgb_sha256"].tolist() == [r["rgb_sha256"] for r in d.records]
    # Один кадр на сцену в точке передачи. После начала движения робот
    # закрывает часть изображения, иногда нарушая сегментацию.
    ids = [
        i
        for i in d.train
        if obs["status"][i] == "ok" and d.records[i]["frame"] == d.records[i]["handoff"]
    ]
    assert len(set(obs["uid"][ids])) >= 12
    gt = np.stack([d.sample(i)["key_rad"] for i in ids])
    emb = {name: fit.feature_array(d, ids, name) for name in fit.FEATURES} if tag else {}
    path = d.run / "spatial" if tag else SPATIAL
    mode = "hybrid" if tag else "geometry"
    params, report = solve(obs["raw"][ids], gt, obs["uid"][ids], emb)
    del emb
    flow.npz(path / "weights.npz", **params)
    report.update(
        mode=mode,
        tag=tag,
        weights_sha256=digest(path / "weights.npz"),
        calibration_sha256=digest(SPATIAL / "observations.npz"),
        train_sha256=d.profile["samples"],
        command_indices=ACTIVE.tolist(),
        feature_train_windows=len(ids),
        version_sha256=digest(Path(__file__)),
    )
    policy = report["selected"]
    val = d.batch(d.val)
    features = None
    if tag:
        report.update(model_sha256=d.profile["model"])
        with np.load(d.run / "predictions.npz", allow_pickle=False) as z:
            features = z["emb_" + policy["channel"]]
    pred, corr = predict(
        params, policy, obs["raw"][d.val], obs["status"][d.val], val["q_rad"], features
    )
    flow.npz(path / "predictions.npz", key_rad=val["key_rad"], **{"pred_rad_" + mode: pred})
    flow.npz(path / f"fixed-val-{mode}.npz", key_rad=pred, uid=obs["uid"][d.val])
    report.update(
        vla_rms_deg=float(np.rad2deg(np.sqrt((corr**2).mean()))),
        val_missing=int((obs["status"][d.val] != "ok").sum()),
        val_mae_deg=float(np.rad2deg(abs(pred - val["key_rad"])).mean()),
    )
    flow.save(path / "weights.json", report)
    flow.log(
        "spatial_fit",
        mode=mode,
        selected=policy,
        val_mae_deg=report["val_mae_deg"],
        missing=report["val_missing"],
        vla_rms_deg=report["vla_rms_deg"],
    )


def deploy(tag, input_path, measurements, cached, output_path):
    flow.stream.guard(120)
    path = OUT / tag / "sim-key-t3/spatial" if tag else SPATIAL
    desc = flow.read(path / "weights.json")
    assert desc["weights_sha256"] == digest(path / "weights.npz")
    assert desc["tag"] == tag
    assert desc["version_sha256"] == digest(Path(__file__))
    config = desc["selected"]
    data = fit.load_npz(measurements)
    meta = flow.read(measurements.with_suffix(".json"))
    assert meta["source_sha256"] == digest(input_path) and meta["output_sha256"] == digest(
        measurements
    )
    with np.load(input_path, allow_pickle=False) as f:
        assert np.array_equal(f["uid"], data["uid"])
        q = f["q_rad"]
    embeddings = None
    if tag:
        profile = flow.read(cached / "profile.json")
        assert profile["model"] == tag and profile["input_sha256"] == digest(input_path)
        parts, uids = [], []
        for p in sorted(cached.glob("block-*.npz")):
            with np.load(p, allow_pickle=False) as state:
                uids.append(state["uid"])
                parts.append(state["emb_" + config["channel"]])
        assert np.array_equal(np.concatenate(uids), data["uid"])
        embeddings = np.concatenate(parts)
    params = fit.load_npz(path / "weights.npz")
    start = time.perf_counter()
    pred, corr = predict(params, config, data["raw"], data["status"], q, embeddings)
    elapsed = time.perf_counter() - start
    flow.npz(output_path, uid=data["uid"], key_rad=pred)
    report = dict(
        weights_sha256=desc["weights_sha256"],
        method=desc["mode"],
        model=tag,
        config=config,
        input_sha256=meta["source_sha256"],
        output_sha256=digest(output_path),
        n=len(pred),
        missing=int((data["status"] != "ok").sum()),
        readout_seconds=elapsed,
        vla_rms_deg=float(np.rad2deg(np.sqrt((corr**2).mean()))),
    )
    flow.save(output_path.with_suffix(".json"), report)
    flow.log("external", **report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=list(flow.MODELS))
    p.add_argument("--input", type=Path)
    p.add_argument("--measurements", type=Path)
    p.add_argument("--cached", type=Path)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    if a.input:
        if not a.output or not a.measurements or (a.model and not a.cached):
            p.error("Нужны --measurements и --output, для модели дополнительно нужен --cached")
        if not a.output.resolve().is_relative_to(OUT) or a.input.resolve() == a.output.resolve():
            p.error("Выходной файл должен лежать в каталоге эксперимента")
        deploy(a.model, a.input, a.measurements, a.cached, a.output)
    else:
        training(a.model)


if __name__ == "__main__":
    main()
