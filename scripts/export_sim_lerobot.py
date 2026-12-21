"""Export successful simulation episodes to a local LeRobot v3 dataset and read it back."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path

import numpy as np

from so101_alignment import JOINTS, lerobot_to_radians, radians_to_lerobot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="leisaac-task-* run directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repo-id", default="local/flora-rabbit-sim")
    parser.add_argument(
        "--finalize-existing",
        action="store_true",
        help="Verify existing frame data and finish metadata after an interrupted export",
    )
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    if output.exists() and not args.finalize_existing:
        parser.error(f"Output already exists; choose a new dataset directory: {output}")
    included, excluded = [], []
    for path in sorted(source.glob("episode_*/episode.json")):
        item = json.loads(path.read_text(encoding="utf-8"))
        if item["success"]:
            included.append((path.parent, item))
        else:
            excluded.append({"episode_id": item["episode_id"], "reason": item.get("failure")})
    if not included:
        parser.error("No successful, fully recorded simulation episodes found")
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.datasets.compute_stats import aggregate_stats
    from lerobot.datasets.utils import write_info, write_stats

    fps = included[0][1]["fps"]
    camera = included[0][1].get("camera", {})
    image_key = "observation.images." + camera.get("camera_name", "top")
    with np.load(included[0][0] / "episode.npz", allow_pickle=False) as first:
        image_shape = tuple(first["rgb"].shape[1:])
    if len(image_shape) != 3 or image_shape[-1] != 3:
        raise ValueError(f"Expected HWC RGB frames, got {image_shape}")
    names = [f"{name}.pos" for name in JOINTS]
    features = {
        "observation.state": {"dtype": "float32", "shape": (6,), "names": names},
        "action": {"dtype": "float32", "shape": (6,), "names": names},
        image_key: {
            "dtype": "image",
            "shape": image_shape,
            "names": ["height", "width", "channels"],
        },
        "next.done": {"dtype": "bool", "shape": (1,), "names": None},
        "next.success": {"dtype": "bool", "shape": (1,), "names": None},
    }
    dataset = (
        None
        if args.finalize_existing
        else LeRobotDataset.create(
            repo_id=args.repo_id,
            fps=fps,
            root=output,
            features=features,
            robot_type="so101_follower",
            use_videos=False,
            video_backend="pyav",
        )
    )
    provenance = {
        "schema_version": 1,
        "source": "sim",
        "controller": "scripted_usd_ik",
        "raw_run": str(source),
        "lerobot_version": importlib.metadata.version("lerobot"),
        "physical_alignment_validated": False,
        "value_mapping": "upstream_leisaac_affine_limits",
        "excluded_episodes": excluded,
        "episodes": [],
        "readback_passed": False,
        "camera": camera,
        "image_key": image_key,
        "image_shape_hwc": image_shape,
    }
    expected_frames = 0
    try:
        for directory, metadata in included:
            raw_path = directory / "episode.npz"
            with np.load(raw_path, allow_pickle=False) as data:
                states, actions, images = data["states"], data["actions"], data["rgb"]
                count = len(actions)
                if (
                    metadata["fps"] != fps
                    or images.shape != (count, *image_shape)
                    or metadata.get("camera", {}) != camera
                ):
                    raise ValueError(f"Inconsistent camera/FPS contract in {directory}")
                if (
                    states.shape != (count, 6)
                    or actions.shape != states.shape
                    or not np.isfinite(states).all()
                    or not np.isfinite(actions).all()
                ):
                    raise ValueError(f"Invalid state/action arrays in {directory}")
                if not np.allclose(data["timestamp"], np.arange(count) / fps, atol=1e-7):
                    raise ValueError(f"Irregular simulation timestamps in {directory}")
                normalized_states, normalized_actions = (
                    radians_to_lerobot(states),
                    radians_to_lerobot(actions),
                )
                if not np.allclose(lerobot_to_radians(normalized_actions), actions, atol=1e-6):
                    raise ValueError("Action conversion is not numerically reversible")
                if dataset is not None:
                    for index in range(count):
                        last = index == count - 1
                        dataset.add_frame(
                            {
                                "observation.state": normalized_states[index],
                                "action": normalized_actions[index],
                                image_key: images[index],
                                "task": metadata["task_instruction"],
                                "next.done": np.array([last]),
                                "next.success": np.array([last]),
                            }
                        )
                    dataset.save_episode(parallel_encoding=False)
                expected_frames += count
            provenance["episodes"].append(
                {
                    "dataset_episode_index": len(provenance["episodes"]),
                    "source_episode_id": metadata["episode_id"],
                    "frames": count,
                    "success": True,
                    "raw_sha256": hashlib.sha256(raw_path.read_bytes()).hexdigest(),
                }
            )
            print(f"Exported {directory.name}: {count} frames", flush=True)
    finally:
        if dataset is not None:
            dataset.finalize()
            dataset.stop_image_writer()
    # Read persisted metadata rows; the recorder's latest_episode adds a batch axis.
    import pyarrow.parquet as parquet

    rows = []
    for path in sorted((output / "meta/episodes").rglob("*.parquet")):
        rows.extend(parquet.read_table(path).to_pylist())
    rows.sort(key=lambda row: row["episode_index"])
    if len(rows) != len(included) or [row["episode_index"] for row in rows] != list(
        range(len(included))
    ):
        raise RuntimeError("Existing dataset episode IDs do not match source episodes")
    episode_stats = []
    for row, (_, metadata) in zip(rows, included):
        if row["length"] != metadata["frames"]:
            raise RuntimeError("Existing dataset episode lengths do not match source episodes")
        stats = {}
        for key, value in row.items():
            if key.startswith("stats/"):
                _, feature, statistic = key.split("/", 2)
                stats.setdefault(feature, {})[statistic] = np.asarray(value)
        episode_stats.append(stats)
    total = len(included)
    holdout = max(1, int(total * 0.1)) if total >= 5 else 0
    train_end = total - 2 * holdout
    validation_end = train_end + holdout
    splits = {"train": list(range(train_end))}
    if validation_end < total:
        splits.update(
            validation=list(range(train_end, validation_end)),
            test=list(range(validation_end, total)),
        )
    train_stats = aggregate_stats(episode_stats[:train_end])
    write_stats(train_stats, output)
    info = json.loads((output / "meta/info.json").read_text(encoding="utf-8"))
    info["splits"] = {name: f"{indices[0]}:{indices[-1] + 1}" for name, indices in splits.items()}
    write_info(info, output)
    (output / "meta/splits.json").write_text(
        json.dumps(
            {
                "strategy": "contiguous_episodes_80_10_10",
                "episode_indices": splits,
                "normalization_statistics_split": "train",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    loaded = LeRobotDataset(args.repo_id, root=output, video_backend="pyav")
    if len(loaded) != expected_frames or loaded.num_episodes != len(included):
        raise RuntimeError("Episode/frame counts changed during LeRobot readback")
    frame_offset = 0
    for directory, metadata in included:
        with np.load(directory / "episode.npz", allow_pickle=False) as raw:
            for local_index in (0, metadata["frames"] - 1):
                frame = loaded[frame_offset + local_index]
                if not np.allclose(
                    frame["action"].numpy(),
                    radians_to_lerobot(raw["actions"][local_index]),
                    atol=1e-6,
                ):
                    raise RuntimeError("Existing dataset actions do not match the selected source")
                actual_rgb = np.rint(frame[image_key].numpy().transpose(1, 2, 0) * 255).astype(
                    np.uint8
                )
                if not np.array_equal(actual_rgb, raw["rgb"][local_index]):
                    raise RuntimeError("Image pixels changed during LeRobot export")
        frame_offset += metadata["frames"]
    for index in sorted({0, len(loaded) // 2, len(loaded) - 1}):
        frame = loaded[index]
        if tuple(frame[image_key].shape) != (3, image_shape[0], image_shape[1]) or tuple(
            frame["action"].shape
        ) != (6,):
            raise RuntimeError(f"Unexpected frame contract after readback at {index}")
        if not np.isfinite(frame["action"].numpy()).all():
            raise RuntimeError("Non-finite action after readback")
    provenance.update(
        {
            "readback_passed": True,
            "num_frames": expected_frames,
            "num_episodes": len(included),
            "fps": fps,
            "image_storage": "embedded_png_in_parquet",
            "splits": splits,
            "normalization_statistics_episodes": splits["train"],
        }
    )
    if not np.allclose(loaded.meta.stats["action"]["mean"], train_stats["action"]["mean"]):
        raise RuntimeError("Readback did not preserve training-only normalization statistics")
    (output / "meta/sim_provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
    )
    print(f"LeRobot export and readback passed: {output}", flush=True)


if __name__ == "__main__":
    main()
