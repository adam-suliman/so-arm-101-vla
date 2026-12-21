"""Fit a joint-space temporal readout from dense command demonstrations, independently of camera or scene."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

from simv4_budget import check, ROOT, OUT

sys.path.insert(0, str(ROOT))

import numpy as np
from src.simv4_manifest import digest
from src.simv4_cases import save
from src.simv4_feedback import home

DATA = ("horizon-1024", "horizon-extreme")
COMMANDS = 546


def observations(part, *, small=False):
    """Training utility. Targets are actuator traces. The retreat is demonstrated by the same expert."""
    rows = []
    for name in DATA:
        d = OUT / name
        for split in ("train", "edges") if part == "train" else ("val",):
            for i, line in enumerate((d / (split + ".jsonl")).open(encoding="utf8")):
                if small and i >= 40:
                    break
                r = json.loads(line)
                if not r["success"]:
                    continue
                p = d / r["file"]
                if digest(p) != r["sha256"]:
                    raise ValueError(p)
                with np.load(p, allow_pickle=False) as z:
                    k = z["keys"].astype(np.float64)
                    y = z["commands"]
                assert k.shape == (8, 6) and y.shape == (450, 6)
                rcmd = home(y[-1])
                n = len(y) + len(rcmd)
                assert n <= COMMANDS
                y = np.vstack((y, rcmd, np.repeat(rcmd[-1:], COMMANDS - n, 0)))
                rows.append((r["case"]["seed"], k, y))
    ids, K, Y = map(np.array, zip(*rows, strict=True))
    assert len(np.unique(ids)) == len(ids)
    return ids, K, Y


def estimate(k, y, cut=0.002):
    """Independent truncated least squares per actuator. The constant column also covers the final home pose."""
    n = len(k)
    weight = []
    for j in range(6):
        X = np.column_stack((k[:, :, j], np.ones(n)))
        w = np.linalg.lstsq(X, y[:, :, j].astype(float), rcond=cut)[0]
        weight.append(w.T)
    return np.stack(weight).astype("f")


def expand(k, w):
    return np.einsum("npa,atp->nta", k.astype("f"), w[:, :, :8]) + w[:, :, -1].T[None]


def diagnostics(k, y, w):
    z = expand(k, w)
    assert z.shape == y.shape and np.isfinite(z).all()
    e = np.abs(np.rad2deg(z - y))
    return dict(
        n=len(k),
        mae_deg=float(e.mean()),
        mae_axis_deg=e.mean((0, 1)).tolist(),
        p95_deg=float(np.percentile(e, 95)),
        p999_deg=float(np.percentile(e, 99.9)),
        worst_deg=float(e.max()),
        tail_deg=float(e[:, -30:].max()),
    )


def fit(name, small):
    check(3770, 0, 270, commit=2700 if small else 3140)
    target = OUT / name
    if target.exists():
        raise FileExistsError(target)
    ids, k, y = observations("train", small=small)
    w = estimate(k, y)
    train = diagnostics(k, y, w)
    del k, y
    held, k, y = observations("val", small=small)
    assert not set(ids) & set(held)
    valid = diagnostics(k, y, w)
    print("MAE", train, valid, flush=True)
    files = [
        Path(__file__),
        ROOT / "src/simv4_feedback.py",
        ROOT / "src/simv4_action.py",
        *[
            OUT / folder / (part + ".jsonl")
            for folder in DATA
            for part in ("train", "val", "edges")
        ],
    ]
    target.mkdir(exist_ok=False)
    out = target / "readout.npz"
    np.savez(out, weight=w, train=ids, validation=held)
    save(
        target / "fit.json",
        dict(
            schema="linear-actions-1",
            sources={p.absolute().relative_to(ROOT).as_posix(): digest(p) for p in files},
            small=small,
            training=train,
            validation=valid,
            shape=list(w.shape),
            sha256=digest(out),
            method="546 absolute 6-joint setpoints, per-axis linear decoder fitted to successful training rollouts only. "
            "The last 96 targets include demonstrated return and a stationary tail. No phase information in deployment.",
        ),
    )
    print("FITTED", target, tuple(w.shape), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    a = parser.parse_args()
    if not __debug__:
        parser.error("Assertions required")
    fit("latent-basis-pilot" if a.pilot else "latent-basis", a.pilot)
