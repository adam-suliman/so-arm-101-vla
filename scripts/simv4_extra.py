"""Больше обучающих примеров у кромок. Отложенные расстановки не используются."""

import argparse
import json
import os
from pathlib import Path
import sys
from simv4_budget import ROOT, OUT, check

sys.path.insert(0, str(ROOT))
os.environ.setdefault("PXR_WORK_THREAD_LIMIT", "2")


def read(p):
    return json.loads(p.read_bytes())


def build(a):
    check(2800, 0, 3700, commit=2990)
    from simv4_data import build as write
    from src.simv4_cases import cases, save, EXP, CELL

    profile = read(EXP / "local7.json")
    out = OUT / a.data
    out.mkdir(exist_ok=False)
    records = {
        "val": cases("train_flush", 192, 70000) + cases("train_anywhere", 64, 70000),
        "train": cases("train_flush", 2048, 5000) + cases("train_anywhere", 1024, 5000),
    }
    datasets = {}
    for k, rows in records.items():
        datasets[k] = write(k, rows, profile, out)
        assert datasets[k]["valid"] == len(rows)
    save(
        out / "index.json",
        dict(
            schema=1,
            sets=datasets,
            profile=profile,
            task=CELL["task_instruction"],
            cmd=sys.argv[1:],
        ),
    )


def combine(a):
    check(2800, 0, 1024, commit=2450)
    from src.simv4_cases import save, EXP, CELL, fingerprint
    from src.simv4_manifest import digest
    from safetensors import safe_open
    from safetensors.numpy import save_file
    from simv4_teacher import anchors
    import numpy as np

    profile = read(EXP / "local7.json")
    base = OUT / a.base
    extra = OUT / a.data
    folder = OUT / a.run
    folder.mkdir(exist_ok=False)
    sets = {}
    used = set()
    for name in ("val", "train"):
        groups = []
        rows = []
        parents = []
        token = None
        for origin in [base, extra]:
            p = origin / (name + ".safetensors")
            parents.append(dict(folder=origin.name, sha256=digest(p)))
            with safe_open(str(p), framework="numpy") as f:
                group = {k: f.get_tensor(k) for k in f.keys()}
                meta = f.metadata()
            if groups:
                assert token == meta["source"]
            token = meta["source"]
            ds = read(origin / (name + "-scenes.json"))
            assert ds["sha256"] == fingerprint(ds["cases"])
            assert np.array_equal(group["seed"], [c["seed"] for c in ds["cases"]])
            assert not used.intersection(group["seed"])
            used.update(group["seed"])
            rows.extend(ds["cases"])
            groups.append(group)
        data = {k: np.concatenate([x[k] for x in groups], axis=0) for k in groups[0].keys()}
        del groups, group
        f = data["x"].reshape(-1, 2, 3).astype(float)
        y, ok = anchors(f, **profile)
        assert ok.all() and np.isfinite(y).all(), np.where(~ok)[0][:8]
        data["y"] = y.reshape(-1, 4, 6).astype("f")
        assert len(set(data["seed"].tolist())) == len(y) == len(rows)
        dest = folder / (name + ".safetensors")
        save_file(data, str(dest), metadata=dict(schema="simv4-key-3", source=token))
        sets[name] = dict(
            count=len(rows),
            valid=int(ok.sum()),
            parents=parents,
            sha256=digest(dest),
            scenes_sha256=fingerprint(rows),
        )
        save(
            folder / (name + "-scenes.json"),
            dict(
                name=name,
                source="sim",
                cases=rows,
                profile=profile,
                sha256=fingerprint(rows),
                cameras=ds["cameras"],
                teacher="simv4_teacher.anchors",
                parents=parents,
            ),
        )
        del data
        print("COMBINED", name, sets[name], flush=True)
    sources = [
        Path(__file__).resolve(),
        ROOT / "scripts/simv4_teacher.py",
        ROOT / "scripts/simv4_data.py",
        EXP / "local7.json",
    ]
    save(
        folder / "index.json",
        dict(
            schema=3,
            sets=sets,
            profile=profile,
            task=CELL["task_instruction"],
            cmd=sys.argv[1:],
            files={p.name: digest(p) for p in sources},
        ),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--base", default="keyset2")
    ap.add_argument("--data", default="keyextra")
    ap.add_argument("--run", default="keyset3")
    a = ap.parse_args()
    if a.build:
        build(a)
    else:
        combine(a)
