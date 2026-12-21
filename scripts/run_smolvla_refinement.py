"""Run a short SmolVLA training comparison on a frozen real-data validation split."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from h200_train_entry import load_split


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--starting-step", type=int, default=1000)
    parser.add_argument("--from-base", action="store_true")
    parser.add_argument(
        "--dataset", type=Path, help="Alternative training data with the same held-out episodes"
    )
    parser.add_argument("--steps", type=int, default=160)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--save-every", type=int)
    parser.add_argument("--gpu", help="Use the shared GPU supervisor with this GPU UUID")
    parser.add_argument("--photometric-jitter", action="store_true")
    args = parser.parse_args()
    if min(args.starting_step, args.steps, args.batch_size) < 1:
        parser.error("The starting step, update count, and batch size must be positive")

    project = Path(__file__).resolve().parent.parent
    baseline = args.baseline.resolve(strict=True)
    if args.from_base:
        checkpoint = Path((project / "base-model.path").read_text(encoding="utf-8").strip())
    else:
        checkpoint = (
            baseline / "full" / "checkpoints" / f"{args.starting_step:06d}" / "pretrained_model"
        )
    checkpoint = checkpoint.resolve(strict=True)
    flags = dict(
        flag[2:].split("=", 1)
        for flag in json.loads((baseline / "full-argv.json").read_text(encoding="utf-8"))[2:]
    )
    interval = args.save_every if args.save_every is not None else max(1, args.steps // 2)
    learning_rate = (
        args.learning_rate
        if args.learning_rate is not None
        else (5e-5 if args.from_base else 2.5e-5)
    )
    if interval < 1 or not 2.5e-6 < learning_rate <= 1e-4:
        parser.error(
            "Check interval must be positive and learning rate must be above the scheduler floor and at most 1e-4"
        )
    flags.update(
        {
            "policy.path": str(checkpoint),
            "policy.device": "cuda" if args.gpu else "cpu",
            "policy.optimizer_lr": str(learning_rate),
            "policy.scheduler_warmup_steps": str(min(100, args.steps // 10)),
            "policy.scheduler_decay_steps": str(args.steps),
            "steps": str(args.steps),
            "batch_size": str(args.batch_size),
            # LeRobot's per-task cap selects the first frames. A separate stratified
            # action evaluation scores the numbered checkpoints across all sessions.
            "eval_steps": "0",
            "max_eval_samples": "0",
            "save_freq": str(interval),
            "output_dir": str(args.output.resolve()),
            "job_name": args.output.name,
        }
    )
    if args.dataset is not None:
        dataset = args.dataset.resolve(strict=True)
        split = load_split(dataset)
        baseline_split = load_split(Path(flags["dataset.root"]))
        for field in (
            "validation_episode_indices",
            "validation_sessions",
            "source_provenance_sha256",
        ):
            if split[field] != baseline_split[field]:
                raise ValueError(f"Alternative dataset changed {field}")
        flags.update(
            {
                "dataset.repo_id": split["dataset_id"],
                "dataset.root": str(dataset),
                "dataset.episodes": json.dumps(
                    split["train_episode_indices"] + split["validation_episode_indices"]
                ),
                "dataset.eval_split": str(split["eval_split"]),
            }
        )
    if args.photometric_jitter:
        transforms = {
            name: {"weight": 1.0, "type": "ColorJitter", "kwargs": {name: [0.85, 1.15]}}
            for name in ("brightness", "contrast")
        }
        flags.update(
            {
                "dataset.image_transforms.enable": "true",
                "dataset.image_transforms.max_num_transforms": "2",
                "dataset.image_transforms.tfs": json.dumps(transforms, separators=(",", ":")),
            }
        )

    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        HF_HOME=str(project / ".cache" / "huggingface"),
        HF_HUB_OFFLINE="1",
        WANDB_MODE="disabled",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="8",
        MKL_NUM_THREADS="8",
        PYTHONUNBUFFERED="1",
    )
    if args.gpu:
        output = flags.pop("output_dir")
        command = [
            sys.executable,
            str(project / "scripts" / "h200_supervise.py"),
            "--gpu",
            args.gpu,
            "--run-dir",
            output,
            "--",
            sys.executable,
            str(project / "scripts" / "h200_train_entry.py"),
        ]
    else:
        command = [sys.executable, "-m", "lerobot.scripts.lerobot_train"]
    command.extend(f"--{key}={value}" for key, value in flags.items())
    print(json.dumps(command), flush=True)
    subprocess.run(command, cwd=project, env=env, check=True)


if __name__ == "__main__":
    main()
