"""Подготовка учительских трасс SO-101 из LeIsaac и независимая оценка по FK."""

import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import sys

os.environ.update(
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    PXR_WORK_THREAD_LIMIT="2",
    CUDA_VISIBLE_DEVICES="",
)
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.rabbit_sim import state_for_policy, action_for_sim

OUT = ROOT / "outputs/rabbit-sim-v4-pi"
RUNS = {"train": "vla-ir9vav0j", "val": "vla-mb7p0t_o"}
PHASES = ("align", "descend", "close", "lift", "transfer", "lower", "release", "retreat")
# Эпизод сводится к 50 отсчётам с фиксированными индексами концов восьми фаз.
# Номера кадров и названия фаз используются только при подготовке целей.
ENDS = np.array([5, 11, 17, 23, 30, 36, 42, 49])
STRIDE = 640 * 480 * 3


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def pack(split, folder, setup, mode):
    meta = read(folder / "result.json")
    if not meta["success"]:
        return [], None
    assert meta["full_video"] and meta["fps"] == 30 and meta["source"] == "sim"
    frames = [json.loads(line) for line in (folder / "trajectory.jsonl").read_bytes().splitlines()]
    assert (folder / "wrist.rgb").stat().st_size == len(frames) * STRIDE
    assert len(frames) == meta["frames"]
    assert all(
        i == frame["frame"] and abs(i / 30 - frame["t"]) < 1e-6 for i, frame in enumerate(frames)
    )
    handoff = meta["handoff"]
    blocks = {
        phase: [r["frame"] for r in rows]
        for phase, rows in itertools.groupby(frames[handoff:], key=lambda r: r["phase"])
    }
    assert list(blocks) == ["policy", *PHASES] and len(blocks["policy"]) == 10
    keys = np.asarray([blocks[p][-1] for p in PHASES], np.int32)
    state = np.asarray([f["state"] for f in frames])
    measured = np.asarray([f["q_rad"] for f in frames])
    targets = np.asarray([f["target_rad"] for f in frames])
    commands = np.array([state_for_policy(q, setup) for q in targets])
    assert np.allclose([state_for_policy(q, setup) for q in measured], state, atol=1e-5)
    assert np.allclose([action_for_sim(v, setup) for v in commands], targets, atol=1e-6)
    assert np.isfinite(state).all() and np.isfinite(targets).all()
    if mode == "key":
        anchors = [handoff, handoff + 5, handoff + 10] if split == "train" else [handoff]
    else:
        anchors = [handoff] + [blocks[p][0] for p in PHASES]
        if split == "train":
            anchors += [blocks[p][len(blocks[p]) // 2] for p in PHASES]
    result = []
    with (folder / "wrist.rgb").open("rb") as video:
        for i in anchors:
            video.seek(i * STRIDE)
            raw = video.read(STRIDE)
            rgb_sha = hashlib.sha256(raw).hexdigest()
            if i == handoff:
                assert rgb_sha == frames[i]["yolo_rgb_sha256"]
            rgb = np.frombuffer(raw, np.uint8).reshape(480, 640, 3)
            if mode == "key":
                take = np.concatenate(
                    [
                        np.rint(np.linspace(a, b, e - s)).astype(int)
                        for a, b, s, e in zip(
                            [i, *(keys[:-1] + 1)], keys, [-1, *ENDS[:-1]], ENDS, strict=True
                        )
                    ]
                )
                assert np.array_equal(take[ENDS], keys)
                valid = np.ones(50, dtype=bool)
            else:
                take = np.arange(i, i + 50)
                valid = take < len(frames)
                take = np.minimum(take, len(frames) - 1)
            uid = folder.parent.name + "/" + folder.name
            sample = {
                "uid": uid,
                "episode": int(folder.name[-2:]),
                "source": "sim",
                "split": split,
                "seed": meta["seed"] + i - handoff,
                "frame": i,
                "phase": frames[i]["phase"],
                "handoff": handoff,
                "rgb_sha256": rgb_sha,
                "valid": int(valid.sum()),
                "task": meta["task"],
                "key_frames": keys.tolist(),
                "sample_frames": take.tolist(),
            }
            values = dict(
                rgb=rgb,
                state=state[i].astype(np.float32),
                target=commands[take].astype(np.float32),
                valid=valid,
                q_rad=measured[i],
                key_rad=targets[keys],
            )
            result.append((sample, values))
    return result, state[handoff:]


def prepare(mode):
    import psutil

    assert psutil.virtual_memory().available > 2_800_000_000
    dest = OUT / ("sim-" + mode)
    dest.mkdir(exist_ok=True, parents=True)
    records, omitted, state_rows, action_rows, target_rows = [], [], [], [], []
    config = None
    unique = set()
    for split, run in RUNS.items():
        base = ROOT / "outputs/sim" / run
        run_cfg = read(base / "run.json")
        setup = run_cfg["setup"]
        cfg = {k: setup[k] for k in ("sim_zero_deg", "gripper_deg")}
        cfg.update(joint_names=run_cfg["joint_names"], wrist=setup["wrist"])
        if config is None:
            config = cfg
        assert config == cfg
        for sub in sorted(base.glob("episode-*")):
            meta = read(sub / "result.json")
            reset = tuple(meta["reset"])
            if reset in unique:
                raise ValueError("Повтор стартовой позы")
            unique.add(reset)
            rows, states = pack(split, sub, setup, mode)
            if not rows:
                omitted.append([run, sub.name, meta["outcome"]])
                continue
            if split == "train":
                state_rows.append(states)
            trajectory_sha = digest(sub / "trajectory.jsonl")
            for rec, arrays in rows:
                if split == "train":
                    y = arrays["target"][arrays["valid"]].copy()
                    target_rows.append(y.copy())
                    y[:, :5] -= arrays["state"][:5]
                    action_rows.append(y)
                path = dest / f"sample-{len(records):04d}.npz"
                np.savez(path, **arrays)
                rec.update(file=path.name, sha256=digest(path), trajectory_sha256=trajectory_sha)
                records.append(rec)
    assert omitted == [["vla-ir9vav0j", "episode-02", "no_lift"]]
    assert len({r["uid"] for r in records if r["split"] == "train"}) == 19
    assert len({r["uid"] for r in records if r["split"] == "val"}) == 5
    states, actions, targets = [
        np.vstack(x).astype(np.float64) for x in (state_rows, action_rows, target_rows)
    ]

    def q(x):
        z = np.quantile(x, [0.01, 0.99], axis=0)
        if (z[1] <= z[0]).any():
            raise ValueError("Недостаточный разброс целевых команд")
        return z.tolist()

    def mean_std(x):
        return [x.mean(axis=0).tolist(), x.std(axis=0).tolist()]

    assert len({r["task"] for r in records}) == 1
    m = dict(
        schema=1,
        dataset="LeIsaac/FloraRabbit-SO101",
        mode=mode,
        fps_source=30,
        key_indices=ENDS.tolist() if mode == "key" else None,
        task=records[0]["task"],
        camera="observation.images.wrist",
        phases=PHASES,
        config=config,
        train_runs=RUNS["train"],
        val_runs=RUNS["val"],
        exclusions=omitted,
        scale=targets.std(axis=0).tolist(),
        training_frames_for_stats=len(states),
        q01_q99={"state": q(states), "action": q(actions), "action_absolute": q(targets)},
        mean_std={"state": mean_std(states), "action": mean_std(actions)},
        samples=records,
    )
    (dest / "manifest.json").write_text(json.dumps(m, indent=2, allow_nan=False), encoding="utf-8")
    if mode == "key":
        validation_views(dest, records)
    print(
        "READY",
        mode,
        len(records),
        len(states),
        len(actions),
        round(psutil.Process().memory_info().peak_wset / 2**20, 1),
        "MiB",
    )


def validation_views(folder, records):
    data = {k: [] for k in ("rgb", "q_rad", "key_rad")}
    uids = []
    for row in records:
        if row["split"] != "val":
            continue
        assert row["frame"] == row["handoff"]
        uids.append(row["uid"])
        with np.load(folder / row["file"], allow_pickle=False) as values:
            assert hashlib.sha256(values["rgb"].tobytes()).hexdigest() == row["rgb_sha256"]
            for k in data:
                data[k].append(values[k])
    assert len(set(uids)) == len(uids) == 5
    np.savez(
        OUT / "fixed-val-input.npz",
        uid=np.array(uids),
        rgb=np.stack(data["rgb"]),
        q_rad=np.stack(data["q_rad"]),
    )
    np.savez(OUT / "fixed-val-teacher.npz", uid=np.array(uids), key_rad=np.stack(data["key_rad"]))


def compare(path):
    from so101_kinematics import SO101Kinematics

    robot = SO101Kinematics()
    data = np.load(path, allow_pickle=False)
    gt = data["key_rad"]
    assert gt.shape == (5, 8, 6)
    metrics = {}
    for name in data.files:
        if not name.startswith("pred_rad_"):
            continue
        pred = data[name]
        assert pred.shape == gt.shape and np.isfinite(pred).all()
        diff = np.rad2deg(abs(pred - gt))
        tcp = np.array(
            [
                [
                    np.linalg.norm(robot.tcp(p) - robot.tcp(g)) * 1000
                    for p, g in zip(pr, gr, strict=True)
                ]
                for pr, gr in zip(pred, gt, strict=True)
            ]
        )
        lim = np.any((pred < robot.limits[:, 0]) | (pred > robot.limits[:, 1]), axis=-1)
        metrics[name[9:]] = dict(
            key_mean_deg=diff.mean(),
            joint_mae_deg=diff.mean(axis=(0, 1)).tolist(),
            tcp_mm_by_phase=tcp.mean(axis=0).tolist(),
            descend_mm=tcp[:, 1].tolist(),
            descend_median_mm=float(np.median(tcp[:, 1])),
            descend_roll_mae_deg=diff[:, 1, 4].mean(),
            outside=int(lim.sum()),
        )
    if not metrics:
        raise ValueError("Нет предсказаний")
    summary = {
        "reference": "logged_command_tcp",
        "phases": PHASES,
        "episodes": gt.shape[0],
        "metrics": metrics,
    }
    path.with_suffix(".fk.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                k: [
                    round(m[x], 3)
                    for x in ("key_mean_deg", "descend_median_mm", "descend_roll_mae_deg")
                ]
                for k, m in metrics.items()
            }
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    g = parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--prepare", choices=["key", "chunk"])
    g.add_argument("--fk", type=Path)
    opt = parser.parse_args()
    if opt.prepare:
        prepare(opt.prepare)
    else:
        compare(opt.fk)
