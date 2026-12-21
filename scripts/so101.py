"""Prepare and invoke SO-101 hardware tools with the project's Python.

check/ports only inspect software and enumerate devices. Hardware is opened only
by an explicitly selected LeRobot action. --dry-run never launches that action.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata as metadata
import json
import os
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STOCK_TELEOP_PYTHON = ROOT / ".cache" / "teleop" / "venv" / "Scripts" / "python.exe"
STOCK_TELEOP_VERSION = "0.6.2"
EXPECTED_VERSIONS = {
    "lerobot": "0.4.3",
    "feetech-servo-sdk": "1.0.0",
    "pyserial": "3.5",
}
MODULES = {
    "find-port": "lerobot.scripts.lerobot_find_port",
    "setup-motors": "lerobot.scripts.lerobot_setup_motors",
    "calibrate": "lerobot.scripts.lerobot_calibrate",
    "teleoperate": "lerobot.scripts.lerobot_teleoperate",
    "record": "lerobot.scripts.lerobot_record",
}


def serial_ports() -> list[dict]:
    from serial.tools import list_ports

    return [
        {
            "port": port.device,
            "description": port.description,
            "hwid": port.hwid,
        }
        for port in sorted(list_ports.comports(), key=lambda port: port.device)
    ]


def check_environment() -> dict:
    errors = []
    versions = {}
    for name, expected in EXPECTED_VERSIONS.items():
        try:
            versions[name] = metadata.version(name)
            if versions[name] != expected:
                errors.append(f"{name}: expected {expected}, found {versions[name]}")
        except metadata.PackageNotFoundError:
            errors.append(f"Missing package: {name}")

    for module in (
        "serial",
        "scservo_sdk",
        "torch",
        "torchvision",
        "lerobot.robots.so_follower.so_follower",
        "lerobot.teleoperators.so_leader.so_leader",
    ):
        try:
            importlib.import_module(module)
        except Exception as exc:
            errors.append(f"Cannot import {module}: {exc}")

    cuda = {"available": False}
    torch = sys.modules.get("torch")
    if torch is not None:
        versions["torch"] = torch.__version__
        cuda["build_version"] = torch.version.cuda
        try:
            cuda["available"] = torch.cuda.is_available()
            if cuda["available"]:
                gpu = torch.cuda.get_device_properties(0)
                cuda.update(name=gpu.name, total_memory_mib=gpu.total_memory // 2**20)
        except Exception as exc:
            cuda["diagnostic"] = str(exc)

    try:
        ports = serial_ports()
    except Exception as exc:
        ports = []
        errors.append(f"Cannot enumerate serial ports: {exc}")

    return {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "base_python": sys.base_prefix,
        "platform": platform.platform(),
        "versions": versions,
        "cuda": cuda,
        "serial_ports": ports,
        "software_ready": not errors,
        "robot_connection_verified": False,
        "notes": [
            "No motor ports were opened. No motor commands were sent.",
            "CUDA is optional for motor setup and calibration.",
            "The project venv shares installed packages with its base Python.",
        ],
        "errors": errors,
    }


def device_arguments(
    arm: str, port_override: str | None, config: dict, *, require_calibration: bool = False
) -> tuple[list[str], str]:
    device = config[arm]
    expected_type = f"so101_{arm}"
    if device["type"] != expected_type:
        raise ValueError(f"Expected {expected_type} in the hardware configuration.")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", device["id"]):
        raise ValueError("Arm id must contain only letters, digits, underscores and hyphens.")
    port = port_override or device["port"]
    if not port:
        raise ValueError("Choose a port with --port COMx or set it in configs/hardware.local.json.")
    if os.name == "nt" and not re.fullmatch(r"COM[1-9][0-9]*", port, flags=re.IGNORECASE):
        raise ValueError(f"Invalid Windows COM port: {port}")
    prefix = "robot" if arm == "follower" else "teleop"
    calibration_dir = ROOT / "outputs" / "calibration" / arm
    calibration_path = calibration_dir / f"{device['id']}.json"
    if require_calibration and not calibration_path.is_file():
        raise ValueError(f"Saved calibration is missing: {calibration_path}")
    return [
        f"--{prefix}.type={expected_type}",
        f"--{prefix}.port={port}",
        f"--{prefix}.id={device['id']}",
        f"--{prefix}.calibration_dir={calibration_dir}",
    ], port


def wrist_camera(config: dict) -> dict:
    cameras = config.get("cameras", {})
    if len(cameras) != 1:
        raise ValueError("Configure the single wrist camera in configs/hardware.local.json.")
    camera = next(iter(cameras.values())).copy()
    if camera.get("type") != "opencv":
        raise ValueError("The wrist camera must have type opencv.")
    if config.get("camera_backend") == "dshow":
        camera["backend"] = 700  # Cv2Backends.DSHOW in LeRobot 0.6.2.
    return camera


def recording_arguments(camera: dict, episodes: int) -> list[str]:
    task = json.loads((ROOT / "configs" / "sim_workcell.json").read_text(encoding="utf-8"))
    dataset = "flora-rabbit-real-" + datetime.now().strftime("%Y%m%d-%H%M%S")
    return [
        f"--robot.cameras={json.dumps({'wrist': camera}, separators=(',', ':'))}",
        f"--dataset.repo_id=local/{dataset}",
        f"--dataset.root={ROOT / 'datasets' / dataset}",
        f"--dataset.single_task={task['task_instruction']}",
        f"--dataset.fps={camera['fps']}",
        f"--dataset.num_episodes={episodes}",
        "--dataset.episode_time_s=45",
        "--dataset.reset_time_s=20",
        "--dataset.no_stamp=true",
        "--dataset.push_to_hub=false",
        "--dataset.rgb_encoder.vcodec=h264",
        "--display_data=false",
        "--play_sounds=false",
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "ports", "preview", *MODULES))
    parser.add_argument("--arm", choices=("follower", "leader"), default="follower")
    parser.add_argument("--port", help="Actual COM port; overrides the local configuration")
    parser.add_argument(
        "--config", type=Path, help="Hardware JSON; defaults to local, then example"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Print a LeRobot command without executing it"
    )
    parser.add_argument("--json-output", type=Path, help="Save the check report to this file")
    parser.add_argument(
        "--fps", type=int, default=60, help="Teleoperation update rate, default 60 Hz"
    )
    parser.add_argument(
        "--episodes", type=int, default=3, help="Number of episodes for record, default 3"
    )
    parser.add_argument(
        "--no-camera", action="store_true", help="Start teleoperation without the camera"
    )
    parser.add_argument(
        "--stock", action="store_true", help="Use the stock LeRobot 0.6.2 teleop without camera"
    )
    parser.add_argument(
        "--check-start",
        action="store_true",
        help="Verify saved motor calibration and start poses before stock teleop",
    )
    args = parser.parse_args()

    if Path(sys.prefix).resolve() != (ROOT / ".venv").resolve():
        raise ValueError("Run with .\\.venv\\Scripts\\python.exe scripts\\so101.py ...")
    if args.json_output and args.action != "check":
        raise ValueError("--json-output applies only to check.")
    if args.dry_run and args.action not in (*MODULES, "preview"):
        raise ValueError("--dry-run applies to launch actions.")
    if args.stock and args.action != "teleoperate":
        parser.error("--stock applies only to teleoperate.")
    if args.check_start and not args.stock:
        parser.error("--check-start requires teleoperate --stock.")

    if args.action == "check":
        report = check_environment()
        result = json.dumps(report, ensure_ascii=False, indent=2)
        print(result)
        if args.json_output:
            output = args.json_output if args.json_output.is_absolute() else ROOT / args.json_output
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(result + "\n", encoding="utf-8")
        return 0 if report["software_ready"] else 1

    if args.action == "ports":
        ports = serial_ports()
        print(json.dumps(ports, ensure_ascii=False, indent=2))
        if not ports:
            print("No COM ports found. Connect the USB adapter and run ports again.")
        return 0

    preview = args.action == "preview"
    record = args.action == "record"
    teleoperation = args.action == "teleoperate"
    stock_environment = args.stock or preview or record
    python = str(STOCK_TELEOP_PYTHON) if stock_environment else sys.executable
    command = (
        [python, str(ROOT / "scripts" / "show_wrist_camera.py")]
        if preview
        else [python, "-m", MODULES[args.action]]
    )
    selected_ports = []
    if args.action != "find-port":
        local_config = ROOT / "configs" / "hardware.local.json"
        config_path = args.config or (
            local_config if local_config.exists() else ROOT / "configs" / "hardware.example.json"
        )
        if not config_path.is_absolute():
            config_path = ROOT / config_path
        config = json.loads(config_path.read_text(encoding="utf-8-sig"))
        both_arms = teleoperation or record
        if both_arms and args.port:
            raise ValueError("Set both arm ports in the hardware configuration.")
        if not preview:
            for arm in ("follower", "leader") if both_arms else (args.arm,):
                arguments, port = device_arguments(
                    arm, args.port, config, require_calibration=both_arms
                )
                command.extend(arguments)
                selected_ports.append(port)
        if both_arms:
            if len({port.upper() for port in selected_ports}) != 2:
                raise ValueError("Leader and follower must use different serial ports.")
        if preview:
            command.append(json.dumps(wrist_camera(config), separators=(",", ":")))
        elif record:
            if args.episodes <= 0:
                raise ValueError("--episodes must be positive.")
            command[1:3] = [str(ROOT / "scripts" / "lerobot_record_windows.py")]
            command.extend(recording_arguments(wrist_camera(config), args.episodes))
        elif teleoperation:
            if args.fps <= 0:
                raise ValueError("--fps must be positive.")
            if args.check_start:
                command[1:3] = [str(ROOT / "scripts" / "teleop_checked.py")]
            command.append(f"--fps={args.fps}")
            if not args.stock:
                command.append("--robot.max_relative_target=2")
            cameras = config.get("cameras")
            if cameras and not (args.no_camera or args.stock):
                if config.get("camera_backend") == "dshow":
                    if os.name != "nt":
                        raise ValueError("DirectShow requires Windows.")
                    command[1:3] = [str(ROOT / "scripts" / "lerobot_teleoperate_dshow.py")]
                command.extend(
                    (
                        f"--robot.cameras={json.dumps(cameras, separators=(',', ':'))}",
                        "--display_data=true",
                        "--display_compressed_images=true",
                    )
                )
    print(subprocess.list2cmdline(command), flush=True)
    if args.dry_run:
        return 0

    if stock_environment:
        if not STOCK_TELEOP_PYTHON.is_file():
            raise ValueError("Stock teleop environment is missing. See the setup in README.md.")
        package_check = subprocess.run(
            [
                python,
                "-I",
                "-c",
                "from importlib.metadata import version; print(version('lerobot'))",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if package_check.returncode != 0 or package_check.stdout.strip() != STOCK_TELEOP_VERSION:
            raise ValueError(
                f"Stock teleop requires LeRobot {STOCK_TELEOP_VERSION}. See README.md."
            )
    else:
        if metadata.version("lerobot") != EXPECTED_VERSIONS["lerobot"]:
            raise ValueError("LeRobot version changed. Run check before using hardware commands.")
        importlib.import_module("scservo_sdk")
    if not preview:
        available = {port["port"].upper() for port in serial_ports()}
        if not available:
            raise ValueError("No serial ports detected. Connect the adapter first.")
        for port in selected_ports:
            if port.upper() not in available:
                raise ValueError(f"Port {port} is not connected. Run ports to see current devices.")
    child_env = dict(os.environ, PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    return subprocess.run(command, cwd=ROOT, env=child_env, check=False).returncode


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
    except (OSError, ValueError, KeyError, ImportError, metadata.PackageNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1)
