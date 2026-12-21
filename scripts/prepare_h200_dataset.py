"""Prepare a LeRobot v3 training copy with a session holdout and train-only statistics."""

import argparse
import hashlib
import json
import math
import shutil
import tempfile
from pathlib import Path

import pyarrow.parquet as pq
from lerobot.datasets.compute_stats import aggregate_stats
from lerobot.datasets.io_utils import cast_stats_to_numpy, write_stats
from lerobot.utils.utils import unflatten_dict


EXCLUDED_REVIEW_TYPES = {"setup_hand_in_frame", "recorded_reset", "edge_placement"}


def episode_split(provenance, validation_sessions, training_exclusions=None):
    episodes = sorted(provenance["episodes"], key=lambda row: row["episode_index"])
    if [row["episode_index"] for row in episodes] != list(range(len(episodes))):
        raise ValueError("Source provenance must have a contiguous episode index")
    for key in ("uid", "motion_sha256", "video_yuv_sha256"):
        if len({row[key] for row in episodes}) != len(episodes):
            raise ValueError(f"Duplicate source episode by {key}")

    train, validation, excluded = [], [], []
    for row in episodes:
        review = (row.get("review_note") or {}).get("type")
        if review in EXCLUDED_REVIEW_TYPES or row["outcome"] not in {"success", "unscored"}:
            excluded.append(row)
        elif row["recording"] in validation_sessions:
            validation.append(row)
        else:
            train.append(row)

    if training_exclusions:
        train_indices = {row["episode_index"] for row in train}
        unknown = training_exclusions.keys() - train_indices
        if unknown:
            raise ValueError(
                f"Explicit exclusions must select eligible training episodes: {sorted(unknown)}"
            )
        retained = []
        for row in train:
            reason = training_exclusions.get(row["episode_index"])
            if reason is None:
                retained.append(row)
            else:
                excluded.append(
                    {
                        **row,
                        "review_note": {"type": "manual_train_exclusion", "detail": reason},
                    }
                )
        train = retained
        excluded.sort(key=lambda row: row["episode_index"])

    if not train or not validation:
        raise ValueError("The split must have at least one train and one validation episode")
    if {row["recording"] for row in validation} != set(validation_sessions):
        raise ValueError("Every requested validation session must contain eligible episodes")
    return train, validation, excluded


def training_stats(source, train, features):
    expected = {row["episode_index"]: row["frames"] for row in train}
    columns = ["episode_index", "length"]
    episode_stats = {}
    for file in sorted((source / "meta" / "episodes").rglob("*.parquet")):
        stats_columns = [key for key in pq.read_schema(file).names if key.startswith("stats/")]
        for row in pq.read_table(file, columns=columns + stats_columns).to_pylist():
            index = row["episode_index"]
            if index not in expected:
                continue
            if index in episode_stats or row["length"] != expected[index]:
                raise ValueError(f"Invalid metadata for training episode {index}")
            flat_stats = {
                key.removeprefix("stats/"): row[key]
                for key in stats_columns
                if row[key] is not None
            }
            stats = cast_stats_to_numpy(unflatten_dict(flat_stats))
            if set(stats) != set(features):
                raise ValueError(f"Missing or unexpected statistics for episode {index}")
            episode_stats[index] = stats
    if set(episode_stats) != set(expected):
        raise ValueError("Training metadata does not cover all selected episodes")
    return aggregate_stats([episode_stats[index] for index in sorted(expected)])


def prepare(source, destination, validation_sessions, seed, training_exclusions=None):
    source, destination = source.resolve(strict=True), destination.resolve()
    if destination.exists() or destination.is_relative_to(source):
        raise ValueError("Destination must be a new directory outside the source dataset")
    provenance_path = source / "meta" / "real_provenance.json"
    provenance_bytes = provenance_path.read_bytes()
    train, validation, excluded = episode_split(
        json.loads(provenance_bytes), validation_sessions, training_exclusions
    )
    info = json.loads((source / "meta" / "info.json").read_text(encoding="utf-8"))
    episode_count = len(train) + len(validation) + len(excluded)
    if info["codebase_version"] != "v3.0" or info["total_tasks"] != 1:
        raise ValueError("This preparation expects one task in LeRobotDataset v3")
    if info["total_episodes"] != episode_count:
        raise ValueError("Source metadata and provenance episode counts differ")
    stats = training_stats(source, train, info["features"])

    # LeRobot takes the last ceil(N * eval_split) entries of dataset.episodes for this task.
    eligible_count = len(train) + len(validation)
    eval_split = len(validation) / eligible_count
    if math.ceil(eligible_count * eval_split) != len(validation):
        eval_split = math.nextafter(eval_split, 0.0)
    manifest = {
        "schema_version": 1,
        "source_dataset": source.name,
        "source_provenance_sha256": hashlib.sha256(provenance_bytes).hexdigest(),
        "dataset_id": f"local/{destination.name}",
        "seed": seed,
        "eval_split": eval_split,
        "train_episode_indices": [row["episode_index"] for row in train],
        "validation_episode_indices": [row["episode_index"] for row in validation],
        "excluded_episode_indices": [row["episode_index"] for row in excluded],
        "train_sessions": sorted({row["recording"] for row in train}),
        "validation_sessions": sorted(set(validation_sessions)),
        "train_frames": sum(row["frames"] for row in train),
        "validation_frames": sum(row["frames"] for row in validation),
        "excluded": [
            {
                "episode_index": row["episode_index"],
                "uid": row["uid"],
                "outcome": row["outcome"],
                "review_note": row.get("review_note"),
            }
            for row in excluded
        ],
        "normalization_basis": "train_episode_indices",
    }
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".split-") as staging:
        dataset = Path(staging) / destination.name
        shutil.copytree(source, dataset)
        write_stats(stats, dataset)
        (dataset / "meta" / "train_validation_split.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        dataset.rename(destination)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--validation-session", action="append", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--exclude-train-episode", action="append", default=[], metavar="INDEX:REASON"
    )
    args = parser.parse_args()
    training_exclusions = {}
    for entry in args.exclude_train_episode:
        index, separator, reason = entry.partition(":")
        if not separator or not index.isascii() or not index.isdecimal() or not reason.strip():
            parser.error("--exclude-train-episode requires a nonnegative index and a stated reason")
        if int(index) in training_exclusions:
            parser.error(f"Repeated training exclusion for episode {index}")
        training_exclusions[int(index)] = reason.strip()
    manifest = prepare(
        args.source, args.destination, args.validation_session, args.seed, training_exclusions
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
