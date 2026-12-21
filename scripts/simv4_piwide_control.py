"""Контроль только по тем же пространственным признакам. Не использует эксперт π или ключи key4."""

from __future__ import annotations
import argparse
import numpy as np
import simv4_piwide_base as b

TRAINING = b.OUT / "train"


def training():
    source, details = b.inputs("train")
    targets = TRAINING / "teacher.npz"
    b.need(len(details["rows"]) == b.TRAIN and b.sha(targets) == details["teacher_sha256"])
    with np.load(targets, allow_pickle=False) as z:
        ids = z["seed"].tolist()
        y = z["y"]
    b.need([r["seed"] for r in details["rows"]] == ids and y.shape == (b.TRAIN, 2, 4, 6))
    source = b.batch(source, details, range(len(ids)), images=False)
    return source["q_rad"], source["x"], y


def design(x):
    """Пространственные параметры роли из key4, без информации об объектах от среды."""
    r, az, a = np.asarray(x, float).T
    z = (r - 0.206) / 0.1
    near = np.logaddexp(0, (0.135 - r) / 0.012) * 0.2
    far = np.logaddexp(0, (r - 0.262) / 0.012) * 0.15
    return np.column_stack(
        [
            np.ones_like(r),
            z,
            az,
            a,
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
        ]
    )


def kernel(x, y):
    delta = (x[:, None].astype(float) - y[None].astype(float)) / np.asarray([0.046, 1.55, 0.93])
    r = np.sqrt(np.square(delta).sum(-1))
    # Линейно-квадратичный тренд и локальная гладкая поправка, две шкалы по радиусу.
    return design(x) @ design(y).T + (1 + r) * np.exp(-r) + 0.25 * np.exp(-r * r * 2.0)


def fit(x, y):
    result = dict(x=x)
    for role in range(2):
        z = x[:, role]
        k = kernel(z, z) + np.eye(len(z)) * 0.00001
        result["weights_" + str(role)] = np.linalg.solve(k, y[:, role].reshape(len(z), 24))
    return result


def evaluate(model, x):
    return np.stack(
        [kernel(x[:, i], model["x"][:, i]) @ model["weights_" + str(i)] for i in range(2)], 1
    ).reshape(-1, 8, 6)


def write_prediction(variant, stage, values, details):
    root, spec = b.inputs(stage)
    pred = b.OUT / stage / "predictions" / (variant + ".npz")
    b.need(
        not pred.exists() and not pred.with_suffix(".json").exists(), "Есть предыдущие предсказания"
    )
    ids = [r["source"] for r in spec["rows"]]
    b.need(values.shape == (len(ids), 8, 6) and np.isfinite(values).all())
    b.save_npz(pred, uid=np.array(ids), key_rad=values)
    info = dict(
        schema="piwide-predict-v1",
        stage=stage,
        variant=variant,
        input_sha256=b.sha(root / "index.json"),
        sha256=b.sha(pred),
        count=len(values),
        contract="8 × 6 absolute rad",
        details=details,
    )
    b.save(pred.with_suffix(".json"), info)
    b.log("PIWIDE_PREDICTIONS", stage=stage, variant=variant, n=len(values), sha256=info["sha256"])


def train():
    root = b.OUT / "geometry"
    path = root / "model.npz"
    b.need(not path.exists(), path)
    _, x, y = training()
    small = fit(x[:-32], y[:-32])
    errors = np.abs(evaluate(small, x[-32:]) - y[-32:].reshape(-1, 8, 6))
    model = fit(x, y)
    b.save_npz(path, **model)
    detail = dict(
        script_sha256=b.sha(__file__),
        train_sha256=b.sha(b.source("train") / "index.json"),
        sha256=b.sha(path),
        n=len(x),
        internal_mae_deg=np.rad2deg(errors.mean((0, 1))).tolist(),
        input="x3 per role",
        model="separate regularized kernel regression",
        resource=b.light(),
    )
    b.save(root / "fit.json", detail)
    b.log("PIWIDE_LINEAR", **detail)


def predict(stage):
    if stage == "test":
        from simv4_piwide_register import verify

        verify()
    root = b.OUT / "geometry"
    path = root / "model.npz"
    info = b.read(root / "fit.json")
    b.need(info["script_sha256"] == b.sha(__file__) and info["sha256"] == b.sha(path))
    b.need(info["train_sha256"] == b.sha(b.source("train") / "index.json"))
    source, spec = b.inputs(stage)
    x = b.batch(source, spec, range(len(spec["rows"])), images=False)["x"]
    with np.load(path, allow_pickle=False) as z:
        values = evaluate(z, x)
    write_prediction("geometry", stage, values, info)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=b.STAGES)
    a = p.parse_args()
    b.light()
    train() if a.action == "train" else predict(a.action)
