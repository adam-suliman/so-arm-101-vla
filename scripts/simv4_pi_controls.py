"""Контроль без зрительных входов. Средние восемь поз и поправка на разворот основания."""

import argparse
from pathlib import Path
import time

import simv4_pi_flow as flow
from simv4_pi_fit import pan_offset, load_npz
from simv4_pi_fetch import digest
import numpy as np

OUT = flow.OUT
FOLDER = OUT / "controls"


def fit():
    d = flow.Windows("sim-key", "pi05", 3)
    q, y = [], []
    for i in d.train:
        row = d.sample(i)
        q.append(row["q_rad"])
        y.append(row["key_rad"])
    y = np.asarray(y)
    q = np.asarray(q)
    assert len(y) == 57
    path = FOLDER / "pan-mean.npz"
    flow.npz(path, base=y.mean(0), adjusted=(y - pan_offset(q)).mean(0))
    flow.save(
        path.with_suffix(".json"),
        dict(
            model="none",
            train_windows=len(y),
            train_episodes=19,
            samples_sha256=d.profile["samples"],
            weights_sha256=digest(path),
            code_sha256=digest(Path(__file__)),
        ),
    )


def predict(path, external):
    weights = FOLDER / "pan-mean.npz"
    params = flow.read(weights.with_suffix(".json"))
    assert params["weights_sha256"] == digest(weights)
    assert params["code_sha256"] == digest(Path(__file__))
    model = load_npz(weights)
    with np.load(path, allow_pickle=False) as obs:
        uid = obs["uid"]
        q = obs["q_rad"]
    assert uid.shape == ((24,) if external else (5,)) and q.shape == (len(uid), 6)
    assert np.isfinite(q).all() and len(set(uid)) == len(uid)
    start = time.perf_counter()
    pred = model["adjusted"][None] + pan_offset(q)
    elapsed = time.perf_counter() - start
    dest = FOLDER / ("sector24.npz" if external else "fixed-val-pan_mean.npz")
    flow.npz(dest, uid=uid, key_rad=pred)
    report = dict(
        n=len(uid),
        method="pan_mean",
        seed=None,
        weights_sha256=params["weights_sha256"],
        input_sha256=digest(path),
        output_sha256=digest(dest),
        seconds=elapsed,
    )
    flow.save(dest.with_suffix(".json"), report)
    print("SAVED", dest, len(uid))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path)
    args = p.parse_args()
    if not args.input:
        fit()
    predict(args.input or OUT / "fixed-val-input.npz", args.input is not None)


if __name__ == "__main__":
    main()
