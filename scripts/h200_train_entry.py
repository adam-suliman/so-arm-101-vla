"""Configure and run the shared-GPU SmolVLA pilot and real-only baseline."""

import argparse
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter


WRIST = "observation.images.wrist"
STATE = "observation.state"
CAMERA_MAP = {WRIST: "observation.images.camera2"}
DEFAULT_MODEL = "lerobot/smolvla_base"
DATASET_ID = "local/flora-rabbit-real-v2-h200"


def load_split(dataset: Path) -> dict:
    manifest = dataset / "meta" / "train_validation_split.json"
    split = json.loads(manifest.read_text(encoding="utf-8"))
    train = split["train_episode_indices"]
    validation = split["validation_episode_indices"]
    episodes = train + validation
    if not train or not validation or len(set(episodes)) != len(episodes):
        raise ValueError(f"Empty or overlapping episode split in {manifest}")
    if math.ceil(len(episodes) * split["eval_split"]) != len(validation):
        raise ValueError(f"Split fraction in {manifest} disagrees with the validation list")
    return split


def plan(args: argparse.Namespace) -> None:
    dataset = args.dataset.resolve()
    split = load_split(dataset)
    episodes = split["train_episode_indices"] + split["validation_episode_indices"]
    is_pilot = args.phase == "pilot"
    steps = args.steps if args.steps is not None else (100 if is_pilot else 10_000)
    if steps < 1 or args.batch_size < 1:
        raise ValueError("Steps and batch size must be positive")
    if args.workers < 1:
        raise ValueError("At least one video decoding worker is required")
    save_freq = min(25 if is_pilot else 100, steps)
    eval_steps = steps if is_pilot else min(500, steps)
    argv = [
        sys.executable,
        str(Path(__file__).resolve()),
        f"--policy.path={args.model}",
        "--policy.device=cuda",
        "--policy.use_amp=true",
        "--policy.push_to_hub=false",
        "--policy.freeze_vision_encoder=true",
        "--policy.train_expert_only=true",
        "--policy.train_state_proj=true",
        "--policy.empty_cameras=0",
        f"--policy.scheduler_warmup_steps={min(300, max(1, steps // 10))}",
        f"--policy.scheduler_decay_steps={steps}",
        f"--rename_map={json.dumps(CAMERA_MAP, separators=(',', ':'))}",
        f"--dataset.repo_id={DATASET_ID}",
        f"--dataset.root={dataset}",
        f"--dataset.episodes={json.dumps(episodes, separators=(',', ':'))}",
        f"--dataset.eval_split={split['eval_split']}",
        "--dataset.video_backend=pyav",
        "--dataset.use_imagenet_stats=false",
        f"--seed={split['seed']}",
        f"--num_workers={args.workers}",
        "--prefetch_factor=2",
        f"--batch_size={args.batch_size}",
        f"--steps={steps}",
        f"--eval_steps={eval_steps}",
        f"--max_eval_samples={64 if is_pilot else 256}",
        "--env_eval_freq=0",
        f"--save_freq={save_freq}",
        f"--log_freq={min(10, steps)}",
        "--wandb.enable=false",
        f"--job_name=flora-rabbit-real-{args.phase}",
        f"--output_dir={args.output.resolve()}",
    ]
    print(json.dumps(argv))


def guarded_cuda(torch, run) -> None:
    cache = Path(__file__).resolve().parents[1] / ".cache" / "cuda"
    cache.mkdir(parents=True, exist_ok=True)
    os.environ["CUDA_CACHE_PATH"] = str(cache)
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one CUDA GPU for this run")
    fraction = float(os.environ.get("H200_TORCH_MEMORY_FRACTION", "0.15"))
    if not 0.0 < fraction <= 1.0:
        raise ValueError("H200_TORCH_MEMORY_FRACTION must be in (0, 1]")
    torch.cuda.set_per_process_memory_fraction(fraction, 0)
    torch.set_autocast_dtype("cuda", torch.bfloat16)
    free_bytes, total_bytes = torch.cuda.mem_get_info(0)
    print(
        "H200_CUDA "
        + json.dumps(
            {
                "gpu": torch.cuda.get_device_name(0),
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "autocast": "bfloat16",
                "allocator_limit_gib": round(total_bytes * fraction / 2**30, 3),
                "gpu_free_gib": round(free_bytes / 2**30, 3),
            }
        ),
        flush=True,
    )
    started = perf_counter()
    try:
        run()
    except torch.OutOfMemoryError as exc:
        print(f"H200_CUDA_OOM: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(75) from exc
    finally:
        print(
            "H200_CUDA_PEAK "
            + json.dumps(
                {
                    "allocated_gib": round(torch.cuda.max_memory_allocated(0) / 2**30, 3),
                    "reserved_gib": round(torch.cuda.max_memory_reserved(0) / 2**30, 3),
                    "seconds": round(perf_counter() - started, 3),
                }
            ),
            flush=True,
        )


def train() -> None:
    import torch

    def run() -> None:
        from lerobot.scripts.lerobot_train import main

        main()

    if {"-h", "--help"}.intersection(sys.argv[1:]):
        run()
        return
    guarded_cuda(torch, run)


def verify_checkpoint(args: argparse.Namespace) -> None:
    """Read saved policy and processors, then score one offline predicted action."""
    import torch

    def run() -> None:
        from lerobot.common.control_utils import predict_action
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        split = load_split(args.dataset)
        episode = split["validation_episode_indices"][0]
        dataset = LeRobotDataset(
            DATASET_ID,
            root=args.dataset,
            episodes=[episode],
            video_backend="pyav",
            return_uint8=True,
        )
        checkpoint = str(args.checkpoint.resolve(strict=True))
        device = torch.device(args.device)
        config = PreTrainedConfig.from_pretrained(checkpoint, cli_overrides=[f"--device={device}"])
        policy = SmolVLAPolicy.from_pretrained(checkpoint, config=config, strict=True)
        preprocessor, postprocessor = make_pre_post_processors(
            config,
            checkpoint,
            preprocessor_overrides={"device_processor": {"device": device.type}},
        )
        frame = dataset[dataset.num_frames // 2]
        observation = {
            WRIST: frame[WRIST].permute(1, 2, 0).contiguous().numpy(),
            STATE: frame[STATE].numpy(),
        }
        started = perf_counter()
        prediction = predict_action(
            observation, policy, device, preprocessor, postprocessor, config.use_amp, frame["task"]
        )
        action = prediction.reshape(-1).cpu()
        if action.shape != (6,) or not torch.isfinite(action).all().item():
            raise ValueError(f"Invalid six-joint prediction from {checkpoint}: {action}")
        print(
            "H200_CHECKPOINT_VERIFIED "
            + json.dumps(
                {
                    "checkpoint": checkpoint,
                    "validation_episode": episode,
                    "inference_ms": round((perf_counter() - started) * 1000, 2),
                    "action": action.tolist(),
                }
            ),
            flush=True,
        )

    if args.device == "cuda":
        guarded_cuda(torch, run)
    else:
        run()


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in ("plan", "verify"):
        train()
        return

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    planner = commands.add_parser("plan", help="Print the LeRobot trainer argv as JSON")
    planner.add_argument("--phase", choices=("pilot", "full"), required=True)
    planner.add_argument("--dataset", type=Path, required=True)
    planner.add_argument("--output", type=Path, required=True)
    planner.add_argument("--model", default=DEFAULT_MODEL)
    planner.add_argument("--steps", type=int)
    planner.add_argument("--batch-size", type=int, default=8)
    planner.add_argument("--workers", type=int, default=2)
    planner.set_defaults(handler=plan)

    verifier = commands.add_parser("verify", help="Run an offline checkpoint inference")
    verifier.add_argument("--dataset", type=Path, required=True)
    verifier.add_argument("--checkpoint", type=Path, required=True)
    verifier.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    verifier.set_defaults(handler=verify_checkpoint)

    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
