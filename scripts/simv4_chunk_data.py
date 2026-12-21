"""Сбор парных наблюдений и 50 будущих уставок из реальных записей и новых симуляций.

У обоих источников та же система единиц LeRobot и тот же порядок суставов.
Реальное разбиение строго соответствует исходному real-v3, тестовые кадры не декодируются.
"""

from pathlib import Path
import argparse
import json
import sys
import time
import os
import numpy as np
from simv4_budget import ROOT, OUT, check, free

sys.path.insert(0, str(ROOT))
from src.simv4_cases import save, SETUP, CELL
from src.simv4_manifest import digest

os.environ.setdefault("PXR_WORK_THREAD_LIMIT", "2")
import cv2

cv2.setNumThreads(1)
N = 50
D = ROOT / "datasets/flora-rabbit-real-v3"


def read(p):
    return json.loads(p.read_bytes())


class Store:
    def __init__(self, name, split, parent, args):
        self.folder = OUT / args.run / (name + "-" + split)
        self.folder.mkdir(exist_ok=False, parents=True)
        self.name = name
        self.split = split
        self.rows = []
        self.parent = parent
        self.batch = []
        self.shards = []
        self.start = time.perf_counter()

    def add(self, image, obs, act, uid, ix):
        rgb = cv2.resize(image, (320, 240), interpolation=cv2.INTER_AREA)
        assert rgb.dtype == np.uint8 and rgb.shape == (240, 320, 3)
        n = len(act)
        assert 0 < n <= N and obs.shape == (6,) and act.shape == (n, 6)
        self.batch.append(
            (
                rgb,
                np.asarray(obs, "f"),
                np.pad(act, ((0, N - n), (0, 0)), mode="edge").astype("f"),
                n,
            )
        )
        self.rows.append([uid, ix])
        if len(self.batch) == 64:
            self.flush()

    def flush(self):
        if not self.batch:
            return
        rgb, q, a, n = map(np.array, zip(*self.batch))
        assert np.isfinite(q).all() and np.isfinite(a).all()
        path = self.folder / f"shard-{len(self.shards):04}.npz"
        with path.open("xb") as f:
            np.savez(f, rgb=rgb, state=q, action=a, valid=n.astype(np.int32))
        self.shards.append([path.name, digest(path), len(q)])
        self.batch.clear()
        if len(self.shards) % 16 == 1:
            mem = free()
            print(
                "CHUNK_DATA",
                self.name,
                self.split,
                len(self.rows),
                round(time.perf_counter() - self.start, 2),
                mem,
                flush=True,
            )
            if mem.get("commit", 1e6) < 860 or mem["ram"] < 1440 or mem["disk"] < 1600:
                raise RuntimeError("Мало памяти для следующего блока")

    def close(self):
        self.flush()
        assert sum(x[2] for x in self.shards) == len(self.rows)
        result = dict(
            source=self.name,
            split=self.split,
            parent_sha256=self.parent,
            shards=self.shards,
            rows=self.rows,
            n=len(self.rows),
            units="real-v3",
            hz=30,
            camera="observation.images.wrist",
            task=CELL["task_instruction"],
            size=[320, 240],
            horizon=N,
            command=sys.argv[1:],
            script=digest(Path(__file__).resolve()),
        )
        save(self.folder / "index.json", result)
        print("SAVED", self.name, self.split, len(self.rows), flush=True)


def real(args):
    import pyarrow.parquet as pq
    import av

    profile = ROOT / "experiments/rabbit-real-v3/split.json"
    s = read(profile)
    a, b = s["train_episode_indices"], s["validation_episode_indices"]
    assert a == list(range(85)) and b == list(range(85, 105))
    expect = [
        "shoulder_pan.pos",
        "shoulder_lift.pos",
        "elbow_flex.pos",
        "wrist_flex.pos",
        "wrist_roll.pos",
        "gripper.pos",
    ]
    for key in ("observation.state", "action"):
        assert read(D / "meta/info.json")["features"][key]["names"] == expect
    pqpath = D / "data/chunk-000/file-000.parquet"
    assert digest(pqpath) == s["parquet_sha256"]
    tbl = pq.read_table(
        pqpath,
        columns=["observation.state", "action", "episode_index", "frame_index"],
        use_threads=False,
    )
    tbl = tbl.slice(0, s["train_frames"] + s["validation_frames"])
    q, u = [np.stack(tbl[k].to_numpy()).astype("f") for k in ("observation.state", "action")]
    ep, frame = [tbl[k].to_numpy() for k in ("episode_index", "frame_index")]
    for split, ids, stride in [("val", b, 15), ("train", a, 4)]:
        result = Store("real", split, digest(profile), args)
        by_video = {}
        hashes = {}
        for i in ids:
            z = s["episodes"][i]
            assert (
                z["split"] == split
                and z["episode_index"] == i
                and z["task"] == CELL["task_instruction"]
            )
            video = z["video_id"]
            hashes[video] = z["video_sha256"]
            n = z["frames"]
            for j in range(0, n, stride):
                offset = z["start"] + j
                assert frame[offset] == j and ep[offset] == i
                by_video.setdefault(video, {})[z["video_start"] + j] = (
                    z["uid"],
                    offset,
                    j,
                    min(n - j, N),
                )
        for num, table in by_video.items():
            src = D / f"videos/observation.images.wrist/chunk-000/file-{num:03d}.mp4"
            assert digest(src) == hashes[num]
            with av.open(str(src)) as movie:
                stream = movie.streams.video[0]
                stream.thread_count = 2
                for k, fr in enumerate(movie.decode(stream)):
                    if k not in table:
                        continue
                    assert abs(fr.time * 30 - k) < 0.01
                    name, offset, ix, length = table.pop(k)
                    assert ep[offset] == ep[offset + length - 1]
                    result.add(
                        fr.to_ndarray(format="rgb24"),
                        q[offset],
                        u[offset : offset + length],
                        name,
                        ix,
                    )
                    if not table:
                        break
            assert not table
        result.close()


def synthetic(args):
    from src.simv4_render import Renderer
    from src.rabbit_sim import state_for_policy
    from so101_kinematics import SO101Kinematics

    source = OUT / args.tracks
    assert (source / "result.json").exists()
    render = Renderer(SO101Kinematics(), SETUP, fast=True)
    for split, stride in [("val", 30), ("train", 10)]:
        index = source / (split + ".jsonl")
        result = Store("sim", split, digest(index), args)
        for row in map(json.loads, index.read_bytes().splitlines()):
            if not row["full"]:
                continue
            path = source / row["file"]
            assert digest(path) == row["sha256"]
            case = row["case"]
            assert 53300000 <= case["seed"] < 53500000
            with np.load(path) as z:
                states = np.vstack([z["initial"], z["track"][:-1]])
                u = np.stack([state_for_policy(a, SETUP) for a in z["commands"]]).astype("f")
            for j in range(0, len(states), stride):
                obs = states[j]
                img = render.wrist(obs[:6], obs[6:13], case["goal"])
                result.add(img, state_for_policy(obs[:6], SETUP), u[j : j + N], case["id"], j)
        result.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", choices=["real", "sim"], required=True)
    p.add_argument("--run", default="chunkset")
    p.add_argument("--tracks", default="chunk-tracks")
    args = p.parse_args()
    check(3250, 0, 6200, commit=3150)
    if args.source == "real":
        real(args)
    else:
        synthetic(args)
