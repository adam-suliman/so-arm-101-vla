"""Наблюдения SO-101, квантили и маски для послойного эксперимента с π0.5."""

import argparse
import json
import os

os.environ.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
import av
import numpy as np
import psutil
import pyarrow.parquet as pq

from simv4_pi_fetch import ROOT, digest

EXP = ROOT / "experiments" / "rabbit-real-v3"
DATA = ROOT / "datasets" / "flora-rabbit-real-v3"
OUT = ROOT / "outputs" / "rabbit-sim-v4-pi" / "data"
STATE = "observation.state"
JOINTS = [
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_roll.pos",
    "gripper.pos",
]
HORIZON = 50


def read(path):
    return json.loads(path.read_bytes())


def quantiles(x):
    q = np.quantile(x, [0.01, 0.99], axis=0)
    assert np.isfinite(q).all() and (q[1] > q[0]).all()
    return q.tolist()


def summarize(train_state, train_action, train_eps):
    """Окна relative-action. Пять осей относительно текущего состояния, gripper абсолютный."""
    buf = np.empty((len(train_state) * HORIZON, 6), dtype=np.float32)
    count = 0
    for t in range(HORIZON):
        mask = train_eps[: len(train_eps) - t] == train_eps[t:]
        x = train_action[t:][mask].copy()
        x[:, :5] -= train_state[: len(mask), :5][mask]
        buf[count : count + len(x)] = x
        count += len(x)
    q = [np.quantile(buf[:count, i], [0.01, 0.99]) for i in range(6)]
    assert np.all(np.diff(q, axis=1) > 0)

    def moments(x):
        return [x.mean(axis=0, dtype=np.float64).tolist(), x.std(axis=0, dtype=np.float64).tolist()]

    return (
        {
            "state": quantiles(train_state),
            "action": np.array(q).T.tolist(),
            "action_absolute": quantiles(train_action),
            "valid_pairs": count,
        },
        {"state": moments(train_state), "action": moments(buf[:count])},
    )


def prepare(windows):
    from simv4_pi_stream import guard

    guard(300)
    info, stats = [read(DATA / "meta" / name) for name in ("info.json", "stats.json")]
    split = read(EXP / "split.json")
    assert [info["features"][k]["names"] for k in (STATE, "action")] == [JOINTS, JOINTS]
    assert info["fps"] == 30 and split["train_episode_indices"] == list(range(85))
    assert split["validation_episode_indices"] == list(range(85, 105))
    assert set(split["train_sessions"]).isdisjoint(split["validation_sessions"])
    assert set(split["train_sessions"] + split["validation_sessions"]).isdisjoint(
        split["test_sessions"]
    )
    pq_path = DATA / "data/chunk-000/file-000.parquet"
    assert (
        digest(pq_path) == split["parquet_sha256"]
        and digest(DATA / "meta/stats.json") == split["stats_sha256"]
    )
    train_n = split["train_frames"]
    total = train_n + split["validation_frames"]
    tbl = pq.read_table(
        pq_path, columns=[STATE, "action", "episode_index", "frame_index"], use_threads=False
    ).slice(0, total)
    state, action = [np.stack(tbl[k].to_numpy()).astype(np.float32) for k in (STATE, "action")]
    eps, frame = [tbl[k].to_numpy() for k in ("episode_index", "frame_index")]
    assert (
        np.isfinite(state).all()
        and np.isfinite(action).all()
        and state.shape == action.shape == (total, 6)
    )
    assert np.allclose(
        action[:train_n].astype(np.float64).std(0), stats["action"]["std"], atol=2e-4
    )
    summary, mean_std = summarize(state[:train_n], action[:train_n], eps[:train_n])
    assert len(set(eps[:train_n])) == 85 and min(eps[train_n:]) == 85
    assert summary["valid_pairs"] == sum(
        sum(max(0, ep["frames"] - i) for i in range(HORIZON)) for ep in split["episodes"][:85]
    )
    anchors = read(EXP / "validation-anchors.json")
    assert anchors["split"] == digest(EXP / "split.json") and len(anchors["frames"]) == 120
    train = []
    for ep in split["episodes"][:85]:
        for j in range(windows):
            offset = int((j + 0.5) * ep["frames"] / windows)
            train.append(
                dict(
                    uid=ep["uid"],
                    episode=ep["episode_index"],
                    frame=offset,
                    seed=713047 + ep["episode_index"] * 100_003 + offset,
                )
            )
    samples = train + anchors["frames"]
    by_video = {}
    for index, sample in enumerate(samples):
        ep = split["episodes"][sample["episode"]]
        assert ep["uid"] == sample["uid"] and ep["split"] in ("train", "val")
        offset = sample["frame"]
        at = ep["start"] + offset
        assert eps[at] == sample["episode"] and frame[at] == offset
        clip_len = min(HORIZON, ep["frames"] - offset)
        assert clip_len > 0 and (ep["split"] == "train" or clip_len >= 30)
        mat = by_video.setdefault(ep["video_id"], {})
        ix = ep["video_start"] + offset
        assert ix not in mat
        mat[ix] = (index, at, clip_len, ep["video_sha256"])
        sample.update(
            split=ep["split"],
            source="real",
            frame_in_video=ix,
            video_id=ep["video_id"],
            valid=clip_len,
            file=f"sample-{index:04d}.npz",
        )
    OUT.mkdir(exist_ok=True, parents=True)
    for video_id, offsets in sorted(by_video.items()):
        path = DATA / f"videos/observation.images.wrist/chunk-000/file-{video_id:03d}.mp4"
        assert {v[-1] for v in offsets.values()} == {digest(path)}
        with av.open(str(path)) as video:
            stream = video.streams.video[0]
            stream.thread_count = 2
            for j, fr in enumerate(video.decode(stream)):
                if j not in offsets:
                    continue
                assert abs(fr.time * 30 - j) < 0.01
                index, at, clip_len, _ = offsets.pop(j)
                rgb = fr.to_ndarray(format="rgb24")
                assert rgb.shape == (480, 640, 3) and rgb.dtype == np.uint8
                target = np.zeros((HORIZON, 6), dtype=np.float32)
                target[:clip_len] = action[at : at + clip_len]
                assert np.all(eps[at : at + clip_len] == samples[index]["episode"])
                dest = OUT / samples[index]["file"]
                np.savez(
                    dest,
                    rgb=rgb,
                    state=state[at],
                    target=target,
                    valid=np.arange(HORIZON) < clip_len,
                )
                samples[index]["sha256"] = digest(dest)
                if not offsets:
                    break
        if offsets:
            raise ValueError(f"Пропущены кадры {video_id} {list(offsets)}")
        print(
            "VIDEO",
            video_id,
            "peak_MiB",
            round(psutil.Process().memory_info().peak_wset / 2**20),
            flush=True,
        )
    return {
        "schema": 1,
        "dataset": split["dataset_id"],
        "task": split["task"],
        "split_sha256": anchors["split"],
        "camera": "observation.images.wrist",
        "training_frames_for_stats": train_n,
        "joints": JOINTS,
        "scale": anchors["scale"],
        "train_windows_per_episode": windows,
        "q01_q99": summary,
        "mean_std": mean_std,
        "legacy_meta_state_q01_q99": [stats[STATE][key] for key in ("q01", "q99")],
        "samples": samples,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-windows", type=int, default=4)
    p.add_argument(
        "--refresh-stats",
        action="store_true",
        help="Пересчитать статистику по train без декодирования",
    )
    args = p.parse_args()
    if not 1 <= args.train_windows <= 6:
        p.error("1..6 окон на эпизод")
    if args.refresh_stats:
        from simv4_pi_stream import guard

        guard(300)
        meta = read(OUT / "manifest.json")
        split = read(EXP / "split.json")
        path = DATA / "data/chunk-000/file-000.parquet"
        assert (
            digest(path) == split["parquet_sha256"]
            and digest(EXP / "split.json") == meta["split_sha256"]
        )
        table = pq.read_table(
            path, columns=[STATE, "action", "episode_index"], use_threads=False
        ).slice(0, split["train_frames"])
        ep = table["episode_index"].to_numpy()
        assert sorted(set(ep)) == split["train_episode_indices"]
        q, moments = summarize(
            np.stack(table[STATE].to_numpy()), np.stack(table["action"].to_numpy()), ep
        )
        assert q == meta["q01_q99"]
        meta.update(mean_std=moments)
    else:
        meta = prepare(args.train_windows)
    (OUT / "manifest.json").write_text(
        json.dumps(meta, indent=2, allow_nan=False), encoding="utf-8"
    )
    print("READY", len(meta["samples"]), meta["q01_q99"]["valid_pairs"])


if __name__ == "__main__":
    main()
