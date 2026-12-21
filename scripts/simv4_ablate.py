"""Сколько меняется физический результат при подмене входов key4 после поиска."""

from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from simv4_budget import ROOT, OUT, check, kit

sys.path.insert(0, str(ROOT))
MODES = ("intact", "swap_rgb", "swap_q", "swap_pair", "swap_estimate", "zero_visual", "zero_state")
SOURCE = OUT / "rx100"
PIN = "fc01be92f41654c2ed3f1993bf2dc0cac234d990e7f45b01d8bd69c213167afe"
SHA = "14e1d7f4b21e7c2a616115e965eb183faf9ba70ea47e8662b85846a2cb43d46c"


def load(path):
    return json.loads(path.read_bytes())


def lines(path):
    return list(map(json.loads, path.read_bytes().splitlines()))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def original(n):
    from src.simv4_cases import cases

    data = load(SOURCE / "run.json")
    logs = lines(SOURCE / "episodes.jsonl")
    assert load(SOURCE / "audit.json")["logs_sha256"] == PIN
    assert load(SOURCE / "policy.json")["sha256"] == SHA
    assert digest(SOURCE / "episodes.jsonl") == PIN
    assert len(logs) == len(data["cases"]) == 100 and all(
        r["full"] and not r["extra_settle_steps"] for r in logs
    )
    assert data["cases"] == cases("rtx_test", 100, 0)
    assert [r["id"] for r in logs] == [c["id"] for c in data["cases"]]
    assert 2 <= n <= len(logs)
    return logs[:n], data["cases"][:n]


def inputs(row):
    import numpy as np
    from src.simv4_features import observed_features

    pred = row["prediction"]
    estimate = pred["estimate"]
    names = [estimate[k] for k in ("frame", "goal_frame")]
    with np.load(SOURCE / (row["id"] + "-frames.npz")) as f:
        rgb = f["rgb"]
        q = f["q_rad"].astype(float)
    assert hashlib.sha256(rgb.tobytes()).hexdigest() == pred["rgb_sha256"]
    with np.load(SOURCE / (row["id"] + ".npz")) as f:
        assert np.array_equal(q, f["scan_track"][f["observations"] - 1, :6])
    return rgb[names], q[names], observed_features(estimate)[None]


def interventions(src, other):
    image, q, x = src
    foreign, p, y = other
    return dict(
        intact=(image, q, x, None),
        swap_rgb=(foreign, q, x, None),
        swap_q=(image, p, x, None),
        swap_pair=(foreign, p, x, None),
        swap_estimate=(image, q, y, None),
        zero_visual=(image, q, x, "vision"),
        zero_state=(image, q, x, "states"),
    )


def predict(directory, n):
    from src.simv4_cases import save
    from simv4_predict import Policy

    logs, _ = original(n)
    check(6350, 4100, 1600, commit=5780)
    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    policy = Policy("key4")
    assert policy.sha == SHA
    directory.mkdir(parents=True, exist_ok=False)
    shift = 37 if n > 37 else 1
    save(
        directory / "protocol.json",
        dict(
            source=SOURCE.name,
            logs=PIN,
            sha=SHA,
            n=n,
            modes=MODES,
            shift=shift,
            script=digest(Path(__file__)),
            selection="first N, cyclic donor (index+shift) mod N",
        ),
    )
    with (directory / "predictions.jsonl").open("x", encoding="utf8", buffering=1) as stream:
        for i, row in enumerate(logs):
            donor = logs[(i + shift) % n]
            received = inputs(row)
            other = inputs(donor)
            changes = interventions(received, other)
            assert tuple(changes) == MODES
            output = {}
            for mode, (image, q, x, zero) in changes.items():
                response = policy.batch(policy.s.compress_images(image), q, x, ablate=zero)[0]
                output[mode] = response.tolist()
            assert output["intact"] == row["keys"] == row["prediction"]["actions"], row["id"]
            stream.write(
                json.dumps(dict(id=row["id"], donor=donor["id"], poses=output), allow_nan=False)
                + "\n"
            )
            if i % 10 == 0:
                print("PREDICTION", i, flush=True)
    save(
        directory / "ready.json",
        dict(
            predictions=digest(directory / "predictions.jsonl"),
            protocol=digest(directory / "protocol.json"),
        ),
    )
    print("EXACT", n, "references", n * len(MODES), "policy calls")


def verified(directory):
    spec = load(directory / "protocol.json")
    assert spec["script"] == digest(Path(__file__))
    assert tuple(spec["modes"]) == MODES and spec["sha"] == SHA
    ready = load(directory / "ready.json")
    assert ready == dict(
        predictions=digest(directory / "predictions.jsonl"),
        protocol=digest(directory / "protocol.json"),
    )
    predictions = lines(directory / "predictions.jsonl")
    rows, samples = original(spec["n"])
    assert len(rows) == len(predictions)
    for i, (row, pred) in enumerate(zip(rows, predictions)):
        assert (
            row["id"] == pred["id"] and rows[(i + spec["shift"]) % len(rows)]["id"] == pred["donor"]
        )
        assert tuple(pred["poses"]) == MODES and row["keys"] == pred["poses"]["intact"]
    return rows, samples, predictions


def replay(directory, mode, sim):
    import numpy as np
    from src.simv4_cases import reset_pose, save
    from src.simv4_action import scan_motion, motion
    from src.simv4_wrist import stations
    from src.simv4_score import score, summary

    rows, samples, preds = verified(directory)
    here = directory / mode
    here.mkdir(exist_ok=False)
    scan, ends = scan_motion(stations())
    records = []
    with (here / "episodes.jsonl").open("x", encoding="utf8", buffering=1) as s:
        for row, case, pred in zip(rows, samples, preds):
            initial = sim.reset(reset_pose(case), stations()[0], case["goal"])
            assert np.array_equal(initial, row["initial"]), case["id"]
            first = sim.step(scan)
            with np.load(SOURCE / (case["id"] + ".npz")) as known:
                assert np.array_equal(first, known["scan_track"]), case["id"]
                assert np.array_equal(ends, known["observations"])
                poses = np.array(pred["poses"][mode])
                commands, stops = motion(scan[-1], poses)
                track = sim.step(commands)
                if mode == "intact":
                    assert np.array_equal(commands, known["commands"])
                    assert np.array_equal(track, known["track"])
            metrics = score(track, case["goal"])
            out = here / (case["id"] + ".npz")
            np.savez(out, commands=commands, ends=stops, track=track, scan_track=first)
            records.append(dict(id=case["id"], sha=digest(out), **metrics))
            s.write(json.dumps(records[-1], allow_nan=False) + "\n")
            if len(records) % 20 == 0:
                print(mode, len(records), summary(records), flush=True)
    save(here / "result.json", summary(records))


def report(directory):
    import numpy as np
    from src.simv4_cases import save
    from src.simv4_action import scan_motion, motion
    from src.simv4_wrist import stations
    from src.simv4_score import score, summary

    rows, samples, preds = verified(directory)
    scan, _ = scan_motion(stations())
    table = {}
    for mode in MODES:
        here = directory / mode
        records = lines(here / "episodes.jsonl")
        assert len(rows) == len(records)
        displacements = []
        for case, pred, r in zip(samples, preds, records):
            out = here / (case["id"] + ".npz")
            assert digest(out) == r["sha"] and r["id"] == case["id"]
            with np.load(out) as f, np.load(SOURCE / (case["id"] + ".npz")) as base:
                keys = np.array(pred["poses"][mode])
                delta = np.rad2deg(keys - np.array(pred["poses"]["intact"]))
                displacements.append(abs(delta))
                cmds, ends = motion(scan[-1], keys)
                assert np.array_equal(ends, f["ends"]) and np.array_equal(cmds, f["commands"])
                assert np.array_equal(base["scan_track"], f["scan_track"])
                assert len(f["track"]) == len(cmds)
                if mode == "intact":
                    assert np.array_equal(f["track"], base["track"])
                actual = score(f["track"], case["goal"])
                for k, v in actual.items():
                    assert r[k] == v, (k, r[k], v)
        totals = summary(records)
        assert totals == load(here / "result.json")
        mm = [r["distance_mm"] for r in records]
        table[mode] = dict(
            **totals,
            logs=digest(here / "episodes.jsonl"),
            mean_change_deg=float(np.mean(displacements)),
            max_change_deg=float(np.max(displacements)),
            median_distance_mm=float(np.median(mm)),
            worst_distance_mm=float(max(mm)),
        )
        print("ABLATE", mode, totals, "mean deg", round(float(np.mean(displacements)), 4))
    save(
        directory / "verified.json",
        dict(
            inputs=load(directory / "ready.json"),
            protocol=load(directory / "protocol.json"),
            results=table,
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kit", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--run", required=True)
    p.add_argument("--count", type=int, default=100)
    p.add_argument("step", choices=["predict", "report", *MODES])
    a = p.parse_args()
    if not a.run.startswith("ablate-") or Path(a.run).name != a.run:
        p.error("Ожидалось имя ablate-*")
    directory = OUT / a.run
    if a.step == "predict":
        check(6450, 4200, 1700, commit=5930)
        return predict(directory, a.count)
    if a.step == "report":
        check(2400, 0, 120, commit=2210)
        return report(directory)
    if not a.kit:
        check(4250, 0, 680, commit=3160)
        code = kit(Path(__file__).resolve(), sys.argv[1:])
        if not (directory / a.step / "result.json").is_file():
            raise RuntimeError("Нет результата " + a.step)
        raise SystemExit(code)
    import simv4_physx

    app = simv4_physx.boot()
    try:
        sim = simv4_physx.Sim()
        try:
            replay(directory, a.step, sim)
        finally:
            sim.close()
    finally:
        app.shutdown()


if __name__ == "__main__":
    main()
