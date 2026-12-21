"""Настройки PhysX и регуляризации действий из реальных записей и предыдущих прогнозов."""

import argparse
from pathlib import Path
import sys
import json

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.rabbit_sim import MotionPlan

DEST = ROOT / "experiments/rabbit-motion-v1"
CACHE = ROOT / ".cache/rabbit-motion-v1"
REF = ROOT / "outputs/sim/vla-lk2qo6lp"


def read(path):
    return json.loads(path.read_bytes())


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf8")


def paired(src, path, part):
    with np.load(path) as run:
        ids = run["ids"]
        assert np.array_equal(src["uid"][ids], run["uid"])
        pred = run["pred"].astype(float)
    keep = src["split"][ids] == part
    ids = ids[keep]
    assert np.array_equal(ids, np.flatnonzero(src["split"] == part))
    t = np.arange(pred.shape[1])
    assert src["count"][ids].max() <= len(t)
    valid = (t >= 30) & (t[None, :] < src["count"][ids, None])
    return (
        pred[keep],
        *(src[key][ids, : len(t)].astype(float) for key in ("state", "action")),
        valid,
    )


def spacing(data, valid, order):
    return np.diff(data, n=order, axis=1)[valid[:, order:]]


def metric(delta, valid):
    pos = np.abs(delta[valid]).mean(0)
    speed = np.abs(spacing(delta, valid, 1)).mean(0)
    return pos + 6 * speed  # Цена ошибки скорости на интервале 0,2 с.


def rms(data):
    return float(np.mean(data**2) ** 0.5)


def smooth_settings(profile, commands, valid, reference):
    unit = np.ones(6)
    unit[5] = np.ptp(profile["gripper_deg"]) / 100
    targets = commands * unit
    speed = np.abs(spacing(targets, valid, 1))
    accel = np.abs(spacing(targets, valid, 2))
    motion = dict(
        lookahead=15,
        speed_deg=np.minimum(np.percentile(speed, 99, axis=0), profile["max_delta_deg"]).tolist(),
        acceleration_deg=np.percentile(accel, 95, axis=0).tolist(),
    )
    target = [rms(accel[:, :5]), rms(accel[:, 5])]
    records = []
    for episode in reference["runs"]:
        path = REF / episode["id"]
        start = json.loads(
            (path / "trajectory.jsonl").read_bytes().splitlines()[episode["handoff"] - 1]
        )["target_rad"]
        records.append((start, [row["actions"] for row in read(path / "inference.json")]))
    history = {}
    for w in [1, 2, 4, 8, 16, 32, 64, 128]:
        cfg = dict(profile, motion=dict(motion, penalty=[w] * 6))
        values = []
        for start, chunks in records:
            plan = MotionPlan(cfg, reference["limits_rad"], start)
            out = [cmd for block in chunks for cmd, _, _ in plan.block(block, 10)]
            values.append(np.diff(np.rad2deg(out), n=2, axis=0))
        d = np.vstack(values)
        history[w] = [rms(d[:, :5]), rms(d[:, 5])]
    arm, jaw = [min(history, key=lambda w: abs(history[w][j] - target[j])) for j in range(2)]
    motion["penalty"] = [arm] * 5 + [jaw]
    return motion, dict(training_command_rms=target, smoothed_reference_rms=history)


def main(folder):
    source = dict(np.load(CACHE / "motion.npz"))
    grid = read(folder / "grid.json")
    assert len(grid) == 13
    scores = {}
    for key in grid:
        pred, real, cmd, mask = paired(source, folder / (key + ".npz"), "train")
        score = metric(pred - real, mask)
        # Проверка раскрытия вдали от типичных процентов удержания объекта.
        opened = mask & (real[:, :, 5] > 24) & (cmd[:, :, 5] > 24)
        score[5] = metric(pred - real, opened)[5]
        scores[key] = score.tolist()
    selected = [min(scores, key=lambda k: scores[k][i]) for i in range(6)]
    drives = {key: [grid[mode][key][i] for i, mode in enumerate(selected)] for key in grid["stock"]}
    ref = read(REF / "run.json")
    setup = dict(ref["setup"], drives=drives)
    setup["motion"], filtering = smooth_settings(setup, cmd, mask, ref)
    dump(DEST / "fit.json", dict(sweep=folder.name, scores=scores, per_axis=selected, **filtering))
    dump(DEST / "profile.json", setup)
    # Вторая проверка. Ограничение непосредственно в приводе действует и при снятии нагрузки.
    per_frame = np.percentile(np.abs(spacing(real, mask, 1)), 99.5, axis=0)
    per_frame[5] *= np.ptp(setup["gripper_deg"]) / 100
    capped = dict(drives, velocity=np.deg2rad(30 * per_frame).tolist())
    dump(DEST / "capped.json", dict(setup, drives=capped))
    # Отдельная гипотеза для контактов, не измеренный момент реального мотора.
    soft = dict(drives, effort=[10.0] * 5 + [0.30])
    dump(DEST / "soft.json", dict(setup, drives=soft))
    print(
        "Train episodes", int((source["split"] == "train").sum()), selected, drives, setup["motion"]
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sweep", type=Path)
    main(parser.parse_args().sweep)
