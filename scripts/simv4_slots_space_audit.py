"""Независимая сверка исходных состояний, входов политики, прогнозов и результата PhysX."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
from types import SimpleNamespace

import numpy as np
import simv4_slots_space as m
from simv4_slots_space import check, OUT, read, digest, save, fingerprint, PREFIX
from simv4_horizon_audit import replay, Renderer, SO101Kinematics, interval
from src.simv4_horizon import state, HORIZON, STRIDE
from src.simv4_slot_clock import reference


def drop_check(folder, case, row):
    path = folder / "drops" / (case["id"] + ".npz")
    assert digest(path) == row["drop_sha256"]
    with np.load(path, allow_pickle=False) as data:
        x = data["track"]
        np.testing.assert_allclose(
            data["pose"], m.kinds.drop.release_pose(case), atol=1e-12, rtol=0
        )
    assert x.ndim == 2 and x.shape[1] == 21 and np.isfinite(x).all()
    np.testing.assert_array_equal(x[-1], row["initial"])
    info = m.kinds.drop.describe(case, x)
    for k, v in info.items():
        if isinstance(v, (float, list)):
            np.testing.assert_allclose(v, row[k], atol=1e-9, rtol=0)
        else:
            assert v == row[k]
    return "outcome" not in info


def check_predictions(path, row, opts, model):
    with np.load(path, allow_pickle=False) as file:
        q = file["track"][:, :6]
        output = file["outputs"]
    count = 0
    moves = iter(ev for ev in row["events"] if ev["name"] == "predict")
    for seq in row["decisions"]:
        history = []
        for i, block in enumerate(seq["blocks"]):
            tick = i * STRIDE
            ev = next(moves)
            assert block["tick"] == tick and ev["begin"] > 0 and ev["end"] - ev["begin"] == STRIDE
            args = state(
                q[ev["begin"] - 1, :6].astype("d"), np.array(seq["scan"]["features"]), tick
            )
            code = reference(args, tick, model["clock"], model["hint"])
            assert np.count_nonzero(code[:, :6]) == 0
            assert hashlib.sha256(code.tobytes()).hexdigest() == block["initial_sha"]
            forecast = np.asarray(block["forecast"])
            assert forecast.shape == (HORIZON, 6) and np.isfinite(forecast).all()
            history.append(forecast)
            # Only past and current forecasts referring to exactly the same future ticks.
            weighted = np.zeros((STRIDE, 6))
            norm = 0.0
            for age in reversed(range(min(opts.windows, len(history)))):
                weight = np.exp(-opts.growth * age)
                weighted += history[i - age][age * STRIDE : (age + 1) * STRIDE] * weight
                norm += weight
            np.testing.assert_allclose(output[count, :STRIDE], weighted / norm, rtol=0, atol=1e-12)
            count += 1
    assert count == len(output) and next(moves, None) is None
    return count


def audit(name):
    if not re.fullmatch(PREFIX + "[0-9a-z-]+", name):
        raise ValueError("Имя готовой записи")
    d = OUT / name
    config = read(d / "run.json")
    a = SimpleNamespace(**config["args"])
    assert (
        a.run == name
        and a.kit
        and config["setup"] == m.SETUP
        and config["hz"] == m.HZ
        and config["cell"] == m.CELL
    )
    rows, files = m.verify(a)
    assert config["hash"] == fingerprint(rows) and rows == config["cases"]
    assert files == config["files"] and config["plan"] == digest(m.P)
    assert config["lock"] == (None if a.group in m.DEV else digest(m.L))
    evidence = read(d / "execution.json")
    assert evidence["files"] == m.source_files() and evidence["params"] == vars(a)
    assert evidence["model"] == digest(OUT / a.checkpoint / "best.safetensors")
    assert evidence["result"] == digest(d / "result.json")
    result = read(d / "result.json")
    assert result["spec"] == digest(d / "run.json") and result["rows"] == digest(
        d / "episodes.jsonl"
    )
    model = read(OUT / a.checkpoint / "info.json")["args"]
    cam = Renderer(SO101Kinematics(), m.SETUP, cache_views=0, fast=True)
    images = predictions = 0
    slim = []
    with (d / "episodes.jsonl").open(encoding="utf8") as stream:
        for i, (case, line) in enumerate(zip(rows, stream, strict=True)):
            row = json.loads(line)
            path = d / (case["id"] + ".npz")
            assert digest(path) == row["track_sha"] and row["id"] == case["id"]
            ok = a.split not in m.kinds.SETTLE_ID or drop_check(d, case, row)
            if ok:
                images += replay(d, case, row, cam, a)
                predictions += check_predictions(path, row, a, model)
                for proposal in row["decisions"]:
                    if "error" not in proposal["scan"]:
                        est = proposal["scan"]["estimate"]
                        assert est["yolo_conf"] >= 0.25 and len(est["yolo_bbox"]) == 4
            else:
                assert (
                    row["n_actions"] == row["scans"] == 0
                    and not row["completed"]
                    and not row["strict"]
                )
                assert row["outcome"] in ("reset_unstable", "reset_outside")
            slim.append({k: v for k, v in row.items() if k not in ("events", "decisions")})
            if not i % 32:
                print("REPLAY", i + 1, images, predictions, flush=True)
    assert all(result[k] == v for k, v in m.control.stats(slim).items())
    assert evidence["calls"] == result["query_count"] == predictions + sum(r["scans"] for r in slim)
    assert images == predictions + 9 * sum(r["scans"] for r in slim)
    n = len(rows)
    summary = dict(
        **result,
        run=name,
        script=digest(Path(__file__).resolve()),
        images=images,
        forecasts=predictions,
        evidence=digest(d / "execution.json"),
        completion_ci95=interval(result["completed"], n),
        full_ci95=interval(result["full_cycle"], n),
    )
    if (d / "checked.json").exists():
        assert read(d / "checked.json") == summary
    else:
        save(d / "checked.json", summary)
    print(
        "VERIFIED",
        name,
        result["completed"],
        result["full_cycle"],
        images,
        predictions,
        result["outcomes"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+")
    args = parser.parse_args()
    if not __debug__:
        raise ValueError("Проверки обязательны")
    check(3130, 0, 290, commit=2460)
    for run in args.runs:
        audit(run)
