"""Run the supervised H200 pilot, reload its checkpoint, and start real-only training."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", required=True, help="H200 UUID returned by nvidia-smi")
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--steps", default=10000, type=int)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")

    script_dir = Path(__file__).resolve().parent
    project = script_dir.parent
    if not (project / ".bootstrap-ready").is_file() or not (project / ".dataset-ready").is_file():
        raise RuntimeError("The isolated environment and the verified dataset must both be ready")
    dataset = project / "datasets" / "flora-rabbit-real-v2-h200"
    model = (project / "base-model.path").read_text(encoding="utf-8").strip()
    run_root = args.run_root.resolve()
    run_root.mkdir(parents=True, exist_ok=True)
    env = dict(
        os.environ,
        HF_HOME=str(project / ".cache" / "huggingface"),
        HF_HUB_DISABLE_TELEMETRY="1",
        WANDB_MODE="disabled",
        TOKENIZERS_PARALLELISM="false",
        PYTHONUNBUFFERED="1",
    )
    trainer = [sys.executable, str(script_dir / "h200_train_entry.py")]

    def train(phase: str, batch_size: int) -> dict:
        output = run_root / phase
        plan = [
            *trainer,
            "plan",
            "--phase",
            phase,
            "--dataset",
            str(dataset),
            "--output",
            str(output),
            "--model",
            model,
            "--batch-size",
            str(batch_size),
        ]
        if phase == "full":
            plan.extend(["--steps", str(args.steps)])
        training_argv = json.loads(subprocess.check_output(plan, env=env, text=True))
        (run_root / f"{phase}-argv.json").write_text(
            json.dumps(training_argv, indent=2) + "\n",
            encoding="utf-8",
        )
        training_argv = [flag for flag in training_argv if not flag.startswith("--output_dir=")]
        supervisor = [
            sys.executable,
            str(script_dir / "h200_supervise.py"),
            "--gpu",
            args.gpu,
            "--run-dir",
            str(output),
            "--cap-mib",
            "20480",
            "--headroom-mib",
            "16384",
        ]
        if phase == "full":
            supervisor.extend(["--keep-recent", "3", "--keep-every", "500"])
        print(f"Starting {phase} on {args.gpu} with batch size {batch_size}", flush=True)
        subprocess.run([*supervisor, "--", *training_argv], env=env, check=True)
        return json.loads(
            (run_root / f"{phase}.supervisor" / "status.json").read_text(encoding="utf-8")
        )

    pilot = train("pilot", batch_size=8)
    pilot_checkpoint = run_root / "pilot" / "checkpoints" / "last" / "pretrained_model"
    smoke_env = dict(env, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
    subprocess.run(
        [
            *trainer,
            "verify",
            "--dataset",
            str(dataset),
            "--checkpoint",
            str(pilot_checkpoint),
            "--device",
            "cpu",
        ],
        env=smoke_env,
        check=True,
    )
    train("full", batch_size=pilot["batch_size"])


if __name__ == "__main__":
    main()
