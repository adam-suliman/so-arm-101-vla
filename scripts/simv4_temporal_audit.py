"""Сверка покомандных прогнозов, каузальности объединения, кадров и метрик переноса."""

import argparse
import re
import numpy as np
from simv4_horizon_audit import audit, OUT, digest, save, check, read, json, STRIDE
from simv4_temporal_run import hashes


def proof(name):
    if not re.fullmatch("tempo-[a-z0-9_-]+", name):
        raise ValueError(name)
    folder = OUT / name
    data = read(folder / "mixture.json")
    args = data["args"]
    config = read(folder / "run.json")["args"]
    assert all(args[k] == config[k] for k in args if k not in {"windows", "growth"})
    assert data["files"] == hashes() and data["result"] == digest(folder / "result.json")
    n = 0
    for line in (folder / "episodes.jsonl").read_bytes().splitlines():
        row = json.loads(line)
        with np.load(folder / (row["id"] + ".npz")) as f:
            actual = f["outputs"]
        cursor = 0
        for decision in row["decisions"]:
            seq = decision["blocks"]
            history = []
            for j, block in enumerate(seq):
                assert block["tick"] == j * STRIDE
                raw = np.asarray(block["forecast"])
                assert raw.shape == (50, 6) and np.isfinite(raw).all()
                history.append(raw)
                np.testing.assert_array_equal(actual[cursor, STRIDE:], raw[STRIDE:])
                # Independent construction, oldest to newest. Reset at every rescan.
                total = np.zeros((STRIDE, 6))
                scale = 0.0
                for k in range(max(0, j - args["windows"] + 1), j + 1):
                    distance = j - k
                    w = np.exp(-args["growth"] * distance)
                    now = distance * STRIDE
                    total += w * history[k][now : now + STRIDE]
                    scale += w
                np.testing.assert_allclose(
                    actual[cursor, :STRIDE], total / scale, rtol=0.0, atol=1.0e-12
                )
                cursor += 1
        assert len(actual) == row["n_actions"] == cursor
        n += cursor
    control = audit(name)
    assert control["query_count"] == data["calls"]
    report = dict(
        control,
        mixture=digest(folder / "mixture.json"),
        forecasts=n,
        windows=args["windows"],
        growth=args["growth"],
        source=hashes(),
    )
    save(folder / "temporal.json", report)
    print("CAUSAL", name, n, "forecasts", report["completed"], report["full_cycle"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Включите assert")
    check(2900, 0, 220, commit=2440)
    for name in args.names:
        proof(name)
