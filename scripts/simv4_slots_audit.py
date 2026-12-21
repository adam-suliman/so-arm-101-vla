"""Независимо восстановить все начальные условия каждого запроса, включая повторный захват."""

from __future__ import annotations
import argparse
import hashlib
import re
import json
import numpy as np
from simv4_budget import OUT, check
from simv4_temporal_audit import proof
from simv4_slots_run import dependency_set, digest, read, save
from src.benchmark_sources import matches_files
from src.simv4_slot_clock import reference
from src.simv4_horizon import state


def audit(name):
    if not re.fullmatch("tempo-slots-[a-z0-9-]+", name):
        raise ValueError(name)
    d = OUT / name
    meta = read(d / "slots.json")
    assert matches_files(dependency_set(), meta["files"]) and meta["mixture"] == digest(
        d / "mixture.json"
    )
    opts = read(OUT / read(d / "run.json")["args"]["checkpoint"] / "info.json")["args"]
    assert all(meta[k] == opts[k] for k in ("clock", "hint", "denoise"))
    proof(name)
    summary = read(d / "temporal.json")
    total = 0
    for row in map(json.loads, (d / "episodes.jsonl").read_bytes().splitlines()):
        with np.load(d / (row["id"] + ".npz")) as archive:
            trace = archive["track"]
        iterator = iter(e["begin"] for e in row["events"] if e["name"] == "predict")
        for decision in row["decisions"]:
            if not decision["blocks"]:
                continue
            feats = np.array(decision["scan"]["features"])
            for j, item in enumerate(decision["blocks"]):
                t = next(iterator)
                assert item["tick"] == 10 * j and t > 0
                q = trace[t - 1, :6].astype(np.float64)
                x = state(q, feats, item["tick"])
                code = reference(x, item["tick"], opts["clock"], opts["hint"])
                assert np.all(code[:, :6] == 0)
                assert hashlib.sha256(code.tobytes()).hexdigest() == item["initial_sha"]
                total += 1
        assert next(iterator, None) is None
    assert total == summary["forecasts"]
    save(
        d / "slots-checked.json",
        dict(**summary, extra=digest(d / "slots.json"), initial_conditions=total),
    )
    print("SLOTS", name, total, summary["completed"], summary["full_cycle"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Нужны проверки")
    check(3000, 0, 220, commit=2450)
    for run in args.runs:
        audit(run)
