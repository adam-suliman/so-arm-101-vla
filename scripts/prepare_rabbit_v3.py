"""Сборка локального real-v3. Сохраняем оригинальные H.264 и временные смещения."""

import os
from pathlib import Path
import json
import hashlib
import shutil
import tempfile

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
os.environ.update(
    HF_HOME=str(ROOT / ".cache/huggingface"),
    HF_HUB_OFFLINE="1",
    HF_DATASETS_OFFLINE="1",
    HF_HUB_DISABLE_TELEMETRY="1",
)
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from lerobot.datasets.io_utils import write_stats
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from prepare_h200_dataset import training_stats

WRIST = "observation.images.wrist"
STATE = "observation.state"
V = "videos/" + WRIST + "/"
EXP = Path("experiments/rabbit-real-v3")
DEST = Path("datasets/flora-rabbit-real-v3")
SPLIT = Path("meta/train_validation_split.json")
SOURCE = Path("experiments/rabbit-motion-v1/episodes.json")


def read(path):
    return json.loads(Path(path).read_bytes())


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def build(out):
    source = read(SOURCE)
    rows = sorted(source["used"], key=lambda r: ["train", "val", "test"].index(r["split"]))
    if len(rows) != 124 or any(len({r[k] for r in rows}) != 124 for k in ["uid", "motion_sha256"]):
        raise ValueError("Duplicate or missing episodes")
    original = Path("datasets/flora-rabbit-real-v2")
    info = read(original / "meta/info.json")
    tables, metas, videos, origins, seen = {}, {}, {}, [], {}
    chunks, entries, cursor = [], [], 0
    for ep, row in enumerate(rows):
        name, old = row["dataset"], row["episode"]
        root = original if name == original.name else Path(".cache/rabbit-review/raw") / name
        if name not in tables:
            src_info = read(root / "meta/info.json")
            if (
                src_info["features"] != info["features"]
                or src_info["fps"] != 30
                or src_info["robot_type"] != "so_follower"
                or src_info["total_tasks"] != 1
            ):
                raise ValueError(f"Schema: {name}")
            (table,) = (root / "data").rglob("*.parquet")
            (meta,) = (root / "meta/episodes").rglob("*.parquet")
            tables[name] = pq.read_table(table)
            metas[name] = pq.read_table(meta).to_pylist()
        item = metas[name][old].copy()
        if (
            item["episode_index"] != old
            or item["tasks"] != [source["task"]]
            or item["length"] != row["frames"]
        ):
            raise ValueError(row["uid"])
        movie = root / row["video"]
        if abs(item[V + "from_timestamp"] * 30 - row["video_start"]) > 0.01:
            raise ValueError(movie)
        if movie not in videos:
            vid = len(videos)
            target = out / info["video_path"].format(video_key=WRIST, chunk_index=0, file_index=vid)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(movie, target)
            videos[movie] = (vid, digest(target))
        vid, sha = videos[movie]
        count = row["frames"]
        data = tables[name].slice(item["dataset_from_index"], count)
        if not (
            np.all(data["episode_index"].to_numpy() == old)
            and np.array_equal(data["frame_index"].to_numpy(), np.arange(count))
            and np.allclose(data["timestamp"].to_numpy(), np.arange(count) / 30, rtol=0, atol=1e-4)
            and np.all(data["task_index"].to_numpy() == 0)
        ):
            raise ValueError("Index inconsistent: " + row["uid"])
        for key, vec in [
            ("episode_index", np.full(count, ep, np.int64)),
            ("index", np.arange(cursor, cursor + count, dtype=np.int64)),
        ]:
            data = data.set_column(data.schema.get_field_index(key), key, pa.array(vec))
            for stat, func in [
                ("min", np.min),
                ("max", np.max),
                ("mean", np.mean),
                ("std", np.std),
                *[
                    (f"q{p:02}", lambda x, p=p: np.quantile(x, p / 100))
                    for p in [1, 10, 50, 90, 99]
                ],
            ]:
                key_stat = f"stats/{key}/{stat}"
                if key_stat in item:
                    item[key_stat] = [float(func(vec))]
        chunks.append(data.cast(tables[original.name].schema))
        item.update(
            {
                "episode_index": ep,
                "dataset_from_index": cursor,
                "dataset_to_index": cursor + count,
                V + "file_index": vid,
                V + "chunk_index": 0,
                "data/chunk_index": 0,
                "data/file_index": 0,
                "meta/episodes/chunk_index": 0,
                "meta/episodes/file_index": 0,
            }
        )
        entries.append(item)
        session = row["uid"].partition(":")[0]
        if seen.setdefault(session, row["split"]) != row["split"]:
            raise ValueError("Session leakage")
        origins.append(
            {
                **row,
                "episode_index": ep,
                "recording": session,
                "start": cursor,
                "task": source["task"],
                "video_sha256": sha,
                "video_id": vid,
            }
        )
        cursor += count
    assert cursor == 49557
    out_data = out / "data/chunk-000/file-000.parquet"
    out_meta = out / "meta/episodes/chunk-000/file-000.parquet"
    for p in (out_data, out_meta):
        p.parent.mkdir(parents=True, exist_ok=True)
    full = pa.concat_tables(chunks)
    pq.write_table(full, out_data)
    pq.write_table(pa.Table.from_pylist(entries), out_meta)
    shutil.copyfile(original / "meta/tasks.parquet", out / "meta/tasks.parquet")
    info.update(
        total_episodes=len(rows),
        total_frames=cursor,
        splits={"train": "0:85", "validation": "85:105", "test": "105:124"},
    )
    write(out / "meta/info.json", info)
    manifest = dict(
        schema_version=1,
        seed=42,
        dataset_id="local/" + DEST.name,
        source_sha256=digest(SOURCE),
        task=source["task"],
        eval_split=20 / 105,
        excluded=source["excluded"],
        normalization_basis="train_episode_indices",
        episodes=origins,
        parquet_sha256=digest(out_data),
    )
    for part, key, n, nf in [
        ("train", "train", 85, 33277),
        ("val", "validation", 20, 8661),
        ("test", "test", 19, 7619),
    ]:
        subset = [x for x in origins if x["split"] == part]
        assert (len(subset), sum(x["frames"] for x in subset)) == (n, nf)
        manifest[key + "_episode_indices"] = [x["episode_index"] for x in subset]
        manifest[key + "_sessions"] = sorted({x["recording"] for x in subset})
        manifest[key + "_frames"] = nf
    stats = training_stats(out, origins[:85], info["features"])
    for k in [STATE, "action"]:
        arr = np.array(full[k].slice(0, manifest["train_frames"]).to_pylist(), dtype=np.float64)
        assert np.isfinite(arr).all() and np.allclose(stats[k]["mean"], arr.mean(0), atol=2e-5)
        assert np.allclose(stats[k]["std"], arr.std(0), atol=2e-4)
        print(k, "mean", stats[k]["mean"], "std", stats[k]["std"])
    write_stats(stats, out)
    manifest["stats_sha256"] = digest(out / "meta/stats.json")
    write(out / SPLIT, manifest)
    return manifest


def verify(out):
    m = read(out / SPLIT)
    data = pq.read_table(out / "data/chunk-000/file-000.parquet")
    assert digest(out / "meta/stats.json") == m["stats_sha256"]
    assert digest(out / "data/chunk-000/file-000.parquet") == m["parquet_sha256"]
    for key in ["train", "validation", "test"]:
        ds = LeRobotDataset(
            m["dataset_id"],
            root=out.resolve(),
            episodes=m[key + "_episode_indices"],
            video_backend="pyav",
            delta_timestamps={"action": [i / 30 for i in range(50)]},
        )
        assert len(ds) == m[key + "_frames"]
        for i in [0, len(ds) // 2, len(ds) - 1]:
            row = ds[i]
            e = m["episodes"][int(row["episode_index"])]
            start = int(row["index"])
            n = min(50, e["start"] + e["frames"] - start)
            assert row["task"] == m["task"] and list(row[WRIST].shape) == [3, 480, 640]
            assert np.allclose(
                row["action"][:n].numpy(), np.array(data["action"].slice(start, n).to_pylist())
            )
            assert int(row["action_is_pad"].sum()) == 50 - n
        print("LeRobot verified", key, len(ds), flush=True)


if __name__ == "__main__":
    if not DEST.exists():
        with tempfile.TemporaryDirectory(dir=DEST.parent, prefix="rabbit-v3-") as tmp:
            staged = Path(tmp) / DEST.name
            build(staged)
            verify(staged)
            staged.rename(DEST)
    else:
        verify(DEST)
    write(EXP / "split.json", read(DEST / SPLIT))
