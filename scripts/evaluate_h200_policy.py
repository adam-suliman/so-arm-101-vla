"""Compare SmolVLA's denoised action chunks against held-out SO-101 demos."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path

from h200_train_entry import CAMERA_MAP, DATASET_ID, STATE, WRIST, guarded_cuda, load_split


def sample_anchors(dataset, episodes, samples_per_episode, horizon):
    import numpy as np

    episode_column = dataset.hf_dataset.data.column("episode_index").to_numpy()
    anchors = []
    for episode in episodes:
        indices = np.flatnonzero(episode_column == episode)
        usable = len(indices) - horizon + 1
        if usable < samples_per_episode:
            raise ValueError(f"Episode {episode} has only {usable} complete evaluation windows")
        offsets = (np.arange(samples_per_episode) + 0.5) * usable / samples_per_episode
        anchors.extend((episode, int(offset), int(indices[int(offset)])) for offset in offsets)
    return anchors


def score_predictions(predictions, commands, state, scale, axes, horizon):
    targets = commands[:, :horizon]
    policy_error = (predictions[:, :horizon] - targets).abs()
    hold_error = (state.unsqueeze(1) - targets).abs()
    normalized_error = policy_error / scale
    normalized_hold = hold_error / scale
    moving = normalized_hold.square().mean(dim=-1).sqrt() > 0.25

    def average(tensor):
        return float(tensor.mean()) if tensor.numel() else None

    return {
        "normalized_mae": average(normalized_error),
        "hold_normalized_mae": average(normalized_hold),
        "moving_normalized_mae": average(normalized_error[moving]),
        "moving_hold_normalized_mae": average(normalized_hold[moving]),
        "moving_fraction": average(moving.float()),
        "per_axis": {
            name: {
                "mae": average(policy_error[..., axis]),
                "hold_mae": average(hold_error[..., axis]),
                "normalized_mae": average(normalized_error[..., axis]),
            }
            for axis, name in enumerate(axes)
        },
    }


def evaluate(args, torch):
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    split = load_split(args.dataset)
    episodes = split[f"{args.split}_episode_indices"]
    with (args.dataset / "meta/info.json").open(encoding="utf-8") as handle:
        info = json.load(handle)
    with (args.dataset / "meta/stats.json").open(encoding="utf-8") as handle:
        stats = json.load(handle)
    axes = info["features"]["action"]["names"]
    if len(axes) != 6 or info["features"][STATE]["names"] != axes:
        raise ValueError("Evaluation requires matching SO-101 state and command axes")
    scale = torch.as_tensor(stats["action"]["std"], dtype=torch.float32)
    if scale.shape != (6,) or not torch.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("Expected six finite positive training action standard deviations")

    dataset = LeRobotDataset(
        DATASET_ID,
        root=args.dataset,
        episodes=episodes,
        video_backend="pyav",
        delta_timestamps={"action": [offset / info["fps"] for offset in range(args.horizon)]},
    )
    anchors = sample_anchors(dataset, episodes, args.samples_per_episode, args.horizon)
    if args.shuffle_wrist and len(episodes) < 2:
        raise ValueError("The wrist-camera control needs at least two episodes")
    checkpoint = str(args.checkpoint.resolve(strict=True))
    device = torch.device(args.device)
    config = PreTrainedConfig.from_pretrained(checkpoint, cli_overrides=[f"--device={device}"])
    if config.chunk_size < args.horizon:
        raise ValueError(f"This checkpoint predicts only {config.chunk_size} steps")
    policy = SmolVLAPolicy.from_pretrained(checkpoint, config=config, strict=True)
    camera = WRIST if WRIST in config.image_features else CAMERA_MAP[WRIST]
    if camera not in config.image_features:
        raise ValueError(f"Checkpoint does not support wrist camera mapping {camera}")
    preprocessor, postprocessor = make_pre_post_processors(
        config,
        checkpoint,
        preprocessor_overrides={
            "device_processor": {"device": device.type},
            "rename_observations_processor": {
                "rename_map": {WRIST: camera} if camera != WRIST else {}
            },
        },
    )

    predictions, commands, states = [], [], []
    for start in range(0, len(anchors), args.batch_size):
        chunk = anchors[start : start + args.batch_size]
        frames = [dataset[index] for _, _, index in chunk]
        if any(frame["action_is_pad"].any() for frame in frames):
            raise ValueError("Evaluation selected an incomplete demonstration window")
        state = torch.stack([frame[STATE] for frame in frames])
        noise = torch.stack(
            [
                torch.randn(
                    (config.chunk_size, config.max_action_dim),
                    generator=torch.Generator().manual_seed(
                        args.seed + episode * 1_000_003 + offset
                    ),
                )
                for episode, offset, _ in chunk
            ]
        ).to(device)
        images = [frame[WRIST] for frame in frames]
        if args.shuffle_wrist:
            # Use the same fractional position in a different episode while
            # retaining this episode's state, action targets, and denoising seed.
            donors = [
                anchors[(index + args.samples_per_episode) % len(anchors)]
                for index in range(start, start + len(chunk))
            ]
            images = [dataset[index][WRIST] for _, _, index in donors]
        batch = {
            WRIST: torch.stack(images),
            STATE: state,
            "task": [frame["task"] for frame in frames],
        }
        autocast = (
            torch.autocast("cuda", dtype=torch.bfloat16)
            if device.type == "cuda" and config.use_amp
            else nullcontext()
        )
        with torch.inference_mode(), autocast:
            policy.reset()
            action = postprocessor(policy.predict_action_chunk(preprocessor(batch), noise=noise))
        if action.shape != (len(frames), config.chunk_size, 6) or not torch.isfinite(action).all():
            raise ValueError("Checkpoint returned incorrect or nonfinite action chunks")
        predictions.append(action.float().cpu())
        commands.append(torch.stack([frame["action"] for frame in frames]))
        states.append(state)
        print(
            f"Evaluated {min(start + len(chunk), len(anchors))}/{len(anchors)} anchors", flush=True
        )

    predictions = torch.cat(predictions)
    commands = torch.cat(commands)
    states = torch.cat(states)
    episode_ids = torch.tensor([episode for episode, _, _ in anchors])
    horizons = sorted({1, min(10, args.horizon), args.horizon})
    per_episode = {}
    for episode in episodes:
        mask = episode_ids == episode
        per_episode[str(episode)] = {
            str(horizon): score_predictions(
                predictions[mask],
                commands[mask],
                states[mask],
                scale,
                axes,
                horizon,
            )
            for horizon in horizons
        }
    report = {
        "checkpoint": checkpoint,
        "dataset": str(args.dataset.resolve()),
        "split": args.split,
        "noise_seed": args.seed,
        "wrist_images": "different_episode" if args.shuffle_wrist else "aligned",
        "fps": info["fps"],
        "episode_indices": episodes,
        "anchors": [{"episode": episode, "frame_index": offset} for episode, offset, _ in anchors],
        "normalized_mae_scale": "training command per-axis standard deviation",
        "moving_definition": "RMS normalized command delta from current state above 0.25",
        "metrics": {
            str(horizon): score_predictions(predictions, commands, states, scale, axes, horizon)
            for horizon in horizons
        },
        "per_episode": per_episode,
    }
    rendered = json.dumps(report, indent=2, allow_nan=False) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial = args.output.with_suffix(args.output.suffix + ".tmp")
    partial.write_text(rendered, encoding="utf-8")
    partial.replace(args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--split", choices=("validation", "train"), default="validation")
    parser.add_argument("--samples-per-episode", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--horizon", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shuffle-wrist", action="store_true")
    args = parser.parse_args()
    if min(args.samples_per_episode, args.batch_size, args.horizon) < 1 or args.seed < 0:
        parser.error(
            "Positive sample count, batch size, and horizon and a nonnegative seed are required"
        )

    import torch

    if args.device == "cuda":
        guarded_cuda(torch, lambda: evaluate(args, torch))
    else:
        evaluate(args, torch)


if __name__ == "__main__":
    main()
