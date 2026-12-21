"""Сопоставить перекрывающиеся прогнозы после опытов, без обратной связи и выводов об успехе."""

from __future__ import annotations
import argparse
import re
from simv4_horizon_diagnose import (
    ROOT,
    OUT,
    read,
    check,
    json,
    save,
    np,
    digest,
    reference,
    STRIDE,
    XT,
    tip,
    SO101Kinematics,
    ENDS,
    quant,
)
from src.simv4_temporal import blend
from pathlib import Path

OPTIONS = [(1, 0), (2, 0), (3, 0), (5, 0), (5, 0.55), (5, -0.55), (5, -0.15)]


def measure(name):
    if not re.fullmatch("horizon-dev[a-z0-9_-]+", name):
        raise ValueError(name)
    p = OUT / name
    spec = read(p / "run.json")
    logs = p / "episodes.jsonl"
    assert spec["args"]["split"].startswith("dev")
    assert digest(logs) == read(p / "checked.json")["rows"]
    model = SO101Kinematics()
    data = {pair: [] for pair in OPTIONS}
    for row in map(json.loads, logs.read_bytes().splitlines()):
        decision = row["decisions"][0]
        if "error" in decision["scan"]:
            continue
        n = len(decision["blocks"])
        if n != len(XT):
            continue
        file = p / (row["id"] + ".npz")
        assert digest(file) == row["track_sha"]
        with np.load(file, allow_pickle=False) as f:
            pred = f["outputs"][:n]
        raw, _, _ = reference(decision["scan"])
        truth = raw[: n * STRIDE]
        for pair in OPTIONS:
            act = blend(pred, *pair)[:, :STRIDE].reshape(-1, 6)
            e = abs(np.rad2deg(act - truth))
            steps = (ENDS[[2, 5]] - 1).tolist()
            delta = [np.linalg.norm(tip(model, act[j]) - tip(model, truth[j])) for j in steps]
            data[pair].append([e.mean(), *delta])
    assert data[OPTIONS[0]]
    result = []
    for mode, rows in data.items():
        arr = np.asarray(rows)
        result.append(
            dict(
                windows=mode[0],
                growth=mode[1],
                scenes=len(rows),
                mae=float(arr[:, 0].mean()),
                close_mm=quant(arr[:, 1]),
                lower_mm=quant(arr[:, 2]),
            )
        )
        print(
            name,
            mode,
            "mae",
            round(result[-1]["mae"], 3),
            "close",
            quant(arr[:, 1])[:2],
            "lower",
            quant(arr[:, 2])[:2],
        )
    output = dict(
        protocol="Open-loop counterfactual only on existing predictions. Raw commands, no recalculated RGB or dynamics.",
        script=digest(Path(__file__)),
        module=digest(ROOT / "src/simv4_temporal.py"),
        rows=digest(logs),
        table=result,
    )
    file = p / "temporal-probe.json"
    if file.is_file():
        assert output == read(file)
    else:
        save(file, output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("names", nargs="+")
    args = p.parse_args()
    check(3000, 0, 210, commit=2270)
    for name in args.names:
        measure(name)
