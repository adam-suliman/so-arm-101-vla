"""Обучение поправки положения на исходах симуляции учителя по train_*."""

from pathlib import Path
import argparse
import json
import sys
from simv4_budget import ROOT, OUT, check

sys.path.insert(0, str(ROOT))
from src.simv4_cases import labels, save, EXP, fingerprint
from src.simv4_features import spatial
from src.simv4_aim import design, world_axes, predicted_mm
from src.simv4_manifest import digest
import numpy as np


def data(folder, training):
    folder = OUT / folder
    inp = folder / "episodes.jsonl"
    meta = json.loads((folder / "run.json").read_bytes())
    rows = [json.loads(x) for x in inp.read_bytes().splitlines()]
    assert len(rows) == len(meta["cases"]) and (folder / "result.json").exists()
    split = meta["args"]["split"]
    if training:
        assert split.startswith("train") and meta["args"]["mode"] == "smooth"
        assert meta["args"]["params"] == "local6.json"
    else:
        assert split.startswith("dev") and meta["args"]["mode"] == "learned"
    ids = []
    x = []
    y = []
    for item, row in zip(meta["cases"], rows, strict=True):
        assert item["id"] == row["id"]
        ids.append(item["seed"])
        if not row["success"]:
            continue
        if training:
            center, a = labels(np.asarray(row["initial"][6:13]))
            f = spatial(center[0], a[0], item["goal"])
        else:
            loc = row["prediction"]["estimate"]
            f = spatial(loc["xy"], loc["angle"], loc["goal"])
        x.append(f)
        y.append(row["offset_mm"])
    spec = dict(episodes=len(ids), valid=len(y), hash=digest(inp), cases=fingerprint(meta["cases"]))
    return np.asarray(x), np.asarray(y), ids, spec


def fit(f, y, l2):
    z = design(f)
    a = world_axes(f)
    ref = np.einsum("...ij,...j->...i", a, y)
    w = np.ones(len(y))
    eye = np.eye(z.shape[1])
    for _ in range(4):
        v = z.T * w
        weights = np.linalg.solve(v @ z + eye * l2, v @ ref)
        e = np.linalg.norm(z @ weights - ref, axis=1)
        w = 1 / np.sqrt(1 + (e / 4.0) ** 2)
    return weights


def summary(f, y, weights):
    pred = predicted_mm(f, weights)

    def stats(v):
        d = np.linalg.norm(v, axis=1)
        return dict(
            mean_mm=float(d.mean()), p95_mm=float(np.percentile(d, 95)), max_mm=float(d.max())
        )

    return dict(original=stats(y), residual=stats(y - pred), magnitude=stats(pred))


def train(a):
    f_list = []
    y_list = []
    used = set()
    report = dict(train={}, validation={}, ridge=a.ridge, files={})
    for name in a.train:
        f, y, ids, stats = data(name, True)
        assert len(ids) == len(set(ids)) and not used.intersection(ids)
        used.update(ids)
        report["train"][name] = stats
        f_list.append(f)
        y_list.append(y)
    f, y = np.concatenate(f_list), np.concatenate(y_list)
    weights = fit(f, y, a.ridge)
    report["fit"] = summary(f, y, weights)
    print("TRAIN", len(f), report["fit"])
    for name in a.dev:
        fx, yx, seeds, stats = data(name, False)
        assert not used.intersection(seeds)
        report["validation"][name] = dict(**stats, **summary(fx, yx, weights))
        print(
            "OFFLINE",
            name,
            len(fx),
            report["validation"][name]["original"],
            report["validation"][name]["residual"],
        )
    report.update(
        seed_count=len(used),
        seed_hash=fingerprint(sorted(used)),
        cmd=sys.argv[1:],
        note="Диагностика по отложенным старым смещениям. Изменение успеха требует новых симуляций.",
    )
    for p in [Path(__file__).resolve(), ROOT / "src/simv4_aim.py", EXP / "local6.json"]:
        report["files"][p.relative_to(ROOT).as_posix()] = digest(p)
    dest = EXP / a.output
    with dest.open("xb") as fout:
        np.savez(fout, weights=weights, seeds=np.array(sorted(used), dtype=np.int32))
    report["sha256"] = digest(dest)
    save(dest.with_suffix(".json"), report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", nargs="+", required=True)
    p.add_argument("--dev", nargs="+", required=True)
    p.add_argument("--output", default="aim.npz")
    p.add_argument("--ridge", type=float, default=1.5)
    a = p.parse_args()
    check(1024, 0, 512, commit=950)
    train(a)
