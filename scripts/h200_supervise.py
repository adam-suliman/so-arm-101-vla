"""Run one LeRobot training job with a memory budget on a shared Linux GPU."""

import argparse
import json
import logging
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import threading
import time


OOM_EXIT = 75  # Shared with h200_train_entry.py.
OOM_MESSAGE = re.compile(
    r"CUDA out of memory|CUDA error: out of memory|CUBLAS_STATUS_ALLOC_FAILED", re.I
)
STEP_METRICS = re.compile(
    r"\bstep:(\d+(?:\.\d+)?)(K?)\s.*?\bloss:([\d.e+-]+).*?\bupdt_s:([\d.]+).*?\bdata_s:([\d.]+)"
)
CHECKPOINT_STEP = re.compile(r"Checkpoint policy after step (\d+)\b")


def query_gpu(selector):
    result = subprocess.run(
        [
            "nvidia-smi",
            "-i",
            selector,
            "--query-gpu=uuid,name,memory.total,memory.free",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=8,
    )
    uuid, name, total, free = (field.strip() for field in result.stdout.strip().split(","))
    if not uuid.startswith("GPU-"):
        raise ValueError(f"Expected one full GPU for {selector!r}, got {uuid!r}")
    return {"gpu_uuid": uuid, "gpu_name": name, "total_mib": int(total), "free_mib": int(free)}


def read_json(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_status(state_dir, status):
    write_json(state_dir / "status.json", {**status, "heartbeat_unix": time.time()})


def complete_safetensors(path):
    # Writing a checkpoint is not atomic. Header offsets detect a truncated payload
    # without loading the model or optimizer tensors back into process memory.
    with path.open("rb") as stream:
        header_size = int.from_bytes(stream.read(8), "little")
        if not 0 < header_size <= 100_000_000:
            return False
        header = json.loads(stream.read(header_size))
        data_size = max(
            (tensor["data_offsets"][1] for key, tensor in header.items() if key != "__metadata__"),
            default=0,
        )
        return path.stat().st_size == 8 + header_size + data_size


def complete_checkpoint(checkpoint):
    model_dir = checkpoint / "pretrained_model"
    state_dir = checkpoint / "training_state"
    try:
        step = read_json(state_dir / "training_step.json")["step"]
        if step != int(checkpoint.name):
            return False
        for path in (
            model_dir / "config.json",
            model_dir / "train_config.json",
            state_dir / "optimizer_param_groups.json",
            state_dir / "scheduler_state.json",
        ):
            read_json(path)
        tensors = [
            model_dir / "model.safetensors",
            state_dir / "optimizer_state.safetensors",
            state_dir / "rng_state.safetensors",
        ]
        for name in ("policy_preprocessor.json", "policy_postprocessor.json"):
            processor = read_json(model_dir / name)
            tensors.extend(
                model_dir / step["state_file"]
                for step in processor["steps"]
                if step.get("state_file")
            )
        return all(complete_safetensors(path) for path in tensors)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def numbered_checkpoints(checkpoint_dir):
    return sorted(
        (
            path
            for path in checkpoint_dir.glob("*")
            if path.name.isdigit() and not path.is_symlink() and path.is_dir()
        ),
        key=lambda path: int(path.name),
        reverse=True,
    )


def latest_checkpoint(run_dir):
    return next(
        (
            path
            for path in numbered_checkpoints(run_dir / "checkpoints")
            if complete_checkpoint(path)
        ),
        None,
    )


def prune_checkpoints(args, committed_step):
    if not args.keep_recent:
        return committed_step
    checkpoint_dir = args.run_dir / "checkpoints"
    last = checkpoint_dir / "last"
    try:
        # LeRobot updates this link only after it finishes writing a checkpoint.
        if checkpoint_dir.resolve() != checkpoint_dir or not last.is_symlink():
            return committed_step
        committed = last.resolve(strict=True)
        if committed.parent != checkpoint_dir or not committed.name.isdigit():
            return committed_step
        step = int(committed.name)
        if step <= committed_step or not complete_checkpoint(committed):
            return committed_step
    except OSError:
        return committed_step
    recent = 0
    for checkpoint in numbered_checkpoints(checkpoint_dir):
        checkpoint_step = int(checkpoint.name)
        if checkpoint_step > step or not complete_checkpoint(checkpoint):
            continue
        recent += 1
        if recent <= args.keep_recent or (
            args.keep_every and checkpoint_step % args.keep_every == 0
        ):
            continue
        try:
            # Only supervisor-owned runs use this path. Recheck the individual
            # directory and require ownership before removing any saved state.
            if (
                checkpoint.resolve(strict=True) == checkpoint
                and checkpoint.stat().st_uid == os.getuid()
            ):
                shutil.rmtree(checkpoint)
                logging.info("Pruned superseded checkpoint %s", checkpoint)
        except OSError as error:
            logging.warning("Could not prune checkpoint %s: %s", checkpoint, error)
    return step


def terminate_process_group(process, grace_seconds=8):
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return process.wait()
    try:
        process.wait(timeout=grace_seconds)
    except subprocess.TimeoutExpired:
        logging.warning(
            "Trainer did not stop after %s seconds. Stopping its process group.", grace_seconds
        )
    # Clean up DataLoader workers even when the parent exited before they did.
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    return process.wait()


def read_progress(log_path, offset, status, log_freq):
    oom = False
    with log_path.open("rb") as stream:
        stream.seek(offset)
        for line in stream:
            if not line.endswith(b"\n"):
                break
            offset += len(line)
            message = line.decode("utf-8", errors="replace")
            oom |= bool(OOM_MESSAGE.search(message))
            match = STEP_METRICS.search(message)
            if match:
                step, abbreviated, loss, update, data = match.groups()
                if abbreviated:
                    # LeRobot displays rounded steps above 1000. The regular
                    # metric log cadence recovers the exact step for this run.
                    step = (status["step"] // log_freq + 1) * log_freq
                else:
                    step = int(step)
                step_seconds = float(update) + float(data)
                status.update(
                    step=step,
                    loss=float(loss),
                    seconds_per_step=step_seconds,
                    eta_seconds=max(0, status["total_steps"] - step) * step_seconds,
                )
            checkpoint = CHECKPOINT_STEP.search(message)
            if checkpoint:
                status["step"] = max(status["step"], int(checkpoint.group(1)))
    return offset, oom


def monitor(args, stop, state_dir, command, env, status):
    log_path = state_dir / "train.log"
    with log_path.open("ab", buffering=0) as log:
        offset = log.tell()
        # Keep the lock held by the trainer as well. If the supervisor is
        # killed, a second launcher cannot start alongside its live trainer.
        process = subprocess.Popen(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
            pass_fds=(args.lock_fd,),
        )
    status.update(state="running", trainer_pid=process.pid, attempt_started_unix=time.time())
    logging.info(
        "Trainer started (PID %s) at step %s, batch size %s",
        process.pid,
        status["step"],
        status["batch_size"],
    )
    pressure = oom = False
    low_samples = 0
    committed_step = 0
    try:
        while process.poll() is None:
            try:
                gpu = query_gpu(status["gpu_uuid"])
                status.update(gpu)
                status["min_free_mib"] = min(status["min_free_mib"], gpu["free_mib"])
                low_samples = low_samples + 1 if gpu["free_mib"] < args.pressure_floor_mib else 0
            except (subprocess.SubprocessError, OSError, ValueError) as error:
                logging.warning("GPU memory query failed: %s", error)
                low_samples += 1
            offset, detected = read_progress(log_path, offset, status, args.log_freq)
            oom |= detected
            committed_step = prune_checkpoints(args, committed_step)
            if committed_step:
                status["checkpoint_step"] = committed_step
            write_status(state_dir, status)
            if low_samples >= 2 or stop.wait(args.poll_seconds):
                pressure = low_samples >= 2
                if pressure:
                    logging.warning(
                        "Sustained GPU memory pressure or missing telemetry. Releasing this job's allocation."
                    )
                break
    finally:
        if process.poll() != 0 or pressure or oom or stop.is_set():
            terminate_process_group(process)
    _, detected = read_progress(log_path, offset, status, args.log_freq)
    prune_checkpoints(args, committed_step)
    status["trainer_pid"] = None
    return process.returncode, pressure, oom or detected or process.returncode == OOM_EXIT


def supervise(args, state_dir, stop):
    gpu = query_gpu(args.gpu)
    minimum_free = args.cap_mib + args.headroom_mib
    if minimum_free >= gpu["total_mib"]:
        raise ValueError(f"Budget plus headroom ({minimum_free} MiB) exceeds available GPU size")
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=gpu["gpu_uuid"],
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        H200_TORCH_MEMORY_FRACTION=str(args.cap_mib / gpu["total_mib"]),
        PYTORCH_ALLOC_CONF="backend:native",
        PYTHONUNBUFFERED="1",
    )
    env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    status = dict(
        gpu,
        total_steps=args.steps,
        step=0,
        trainer_pid=None,
        batch_size=args.batch_size,
        cap_mib=args.cap_mib,
        min_free_mib=gpu["free_mib"],
    )
    checkpoint = latest_checkpoint(args.run_dir)
    start_step = 0
    batch_size = args.batch_size
    if checkpoint:
        start_step = int(checkpoint.name)
        batch_size = read_json(checkpoint / "training_state" / "training_step.json").get(
            "batch_size", batch_size
        )
    failures = 0
    while not stop.is_set():
        status.update(
            state="waiting_for_memory", step=start_step, batch_size=batch_size, eta_seconds=None
        )
        if start_step >= args.steps:
            status.update(state="complete", eta_seconds=0)
            write_status(state_dir, status)
            return 0
        while not stop.is_set():
            try:
                gpu = query_gpu(status["gpu_uuid"])
                status.update(gpu)
                if gpu["free_mib"] >= minimum_free:
                    break
            except (subprocess.SubprocessError, OSError, ValueError) as error:
                logging.warning("GPU memory query failed: %s", error)
            write_status(state_dir, status)
            stop.wait(args.poll_seconds)
        if stop.is_set():
            break
        if checkpoint:
            config = checkpoint / "pretrained_model" / "train_config.json"
            command = [
                *args.command[:2],
                "--resume=true",
                f"--config_path={config}",
                f"--batch_size={batch_size}",
            ]
        else:
            if args.run_dir.exists():
                # Keep partial artifacts for inspection. LeRobot requires a
                # nonexistent output directory when starting a fresh run.
                archived = state_dir / f"interrupted-{time.time_ns()}"
                args.run_dir.rename(archived)
            command = [*args.command, f"--output_dir={args.run_dir}", f"--batch_size={batch_size}"]
        exit_code, pressure, oom = monitor(args, stop, state_dir, command, env, status)
        checkpoint = latest_checkpoint(args.run_dir)
        checkpoint_step = int(checkpoint.name) if checkpoint else 0
        status["checkpoint_step"] = checkpoint_step
        if stop.is_set():
            break
        if exit_code == 0 and checkpoint_step >= args.steps:
            start_step = checkpoint_step
            continue
        if not pressure and not oom:
            status.update(state="failed", exit_code=exit_code)
            write_status(state_dir, status)
            logging.error(
                "Trainer ended (code %s) without a complete final checkpoint. See %s/train.log",
                exit_code,
                state_dir,
            )
            return 1
        failures = 0 if checkpoint_step > start_step else failures + 1
        start_step = checkpoint_step
        if oom and not pressure and failures >= 2:
            if batch_size == 1 and failures >= 5:
                status.update(state="failed_at_minimum_batch", exit_code=exit_code)
                write_status(state_dir, status)
                logging.error(
                    "Repeated CUDA allocation failures at batch size 1. See %s/train.log", state_dir
                )
                return 1
            if batch_size > 1:
                batch_size = max(1, batch_size // 2)
                failures = 0
        status.update(
            state="recovering",
            step=start_step,
            batch_size=batch_size,
            eta_seconds=None,
            reason="shared GPU memory pressure" if pressure else "CUDA allocation failure",
        )
        logging.warning(
            "%s. Resuming at step %s with batch size %s when memory is available.",
            status["reason"],
            start_step,
            batch_size,
        )
        write_status(state_dir, status)
        stop.wait(min(60, 5 * 2 ** min(failures, 4)))
    status.update(state="stopped", trainer_pid=None)
    write_status(state_dir, status)
    return 130


def main():
    import fcntl

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gpu", required=True, help="Full GPU UUID (preferred) or nvidia-smi index"
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--cap-mib", type=int, default=20480)
    parser.add_argument("--headroom-mib", type=int, default=16384)
    parser.add_argument("--pressure-floor-mib", type=int, default=8192)
    parser.add_argument("--poll-seconds", type=float, default=2)
    parser.add_argument(
        "--keep-recent",
        type=int,
        default=0,
        help="Keep at least this many complete checkpoints; 0 disables pruning",
    )
    parser.add_argument(
        "--keep-every",
        type=int,
        default=0,
        help="With pruning, preserve checkpoints at multiples of this step",
    )
    parser.add_argument(
        "command",
        nargs=argparse.REMAINDER,
        help="-- python h200_train_entry.py --steps=N --batch_size=N ...",
    )
    args = parser.parse_args()
    args.command = args.command[1:] if args.command[:1] == ["--"] else args.command
    flags = dict(
        arg[2:].split("=", 1) for arg in args.command[2:] if arg.startswith("--") and "=" in arg
    )
    if (
        len(args.command) < 2
        or not {"steps", "batch_size"} <= flags.keys()
        or {"output_dir", "resume", "config_path"} & flags.keys()
    ):
        parser.error(
            "Specify -- python h200_train_entry.py --steps=N --batch_size=N ...; the supervisor manages output and resume"
        )
    try:
        args.steps = int(flags["steps"])
        args.batch_size = int(flags["batch_size"])
        args.log_freq = int(flags.get("log_freq", 200))
    except ValueError:
        parser.error("steps, batch_size, and log_freq must be integers")
    if min(args.steps, args.batch_size, args.log_freq, args.cap_mib, args.poll_seconds) <= 0:
        parser.error("Steps, batch size, log interval, cap, and poll interval must be positive")
    if not 0 < args.pressure_floor_mib <= args.headroom_mib:
        parser.error("Require 0 < pressure floor <= launch headroom")
    if args.keep_recent < 0 or args.keep_every < 0 or (args.keep_every and not args.keep_recent):
        parser.error("Retention counts must be nonnegative and --keep-every requires --keep-recent")
    args.command = [arg for arg in args.command if not arg.startswith("--batch_size=")]
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args.run_dir = args.run_dir.resolve()
    state_dir = args.run_dir.with_name(f"{args.run_dir.name}.supervisor")
    state_dir.mkdir(parents=True, exist_ok=True)
    with (state_dir / "lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"A supervisor already owns {args.run_dir}")
        plan_path = state_dir / "plan.json"
        plan = {"command": args.command, "batch_size": args.batch_size}
        if plan_path.exists():
            if read_json(plan_path) != plan:
                parser.error("This run directory already belongs to a different training plan")
        elif args.run_dir.exists():
            parser.error("Use a new run directory or an existing supervised run")
        else:
            write_json(plan_path, plan)
        args.lock_fd = lock.fileno()
        stop = threading.Event()
        signal.signal(signal.SIGTERM, lambda *_: stop.set())
        signal.signal(signal.SIGINT, lambda *_: stop.set())
        return supervise(args, state_dir, stop)


if __name__ == "__main__":
    raise SystemExit(main())
