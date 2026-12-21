"""Document the provisional LeIsaac/LeRobot value mapping without opening hardware."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
SIM_LIMITS_DEG = np.array(
    [[-110, 110], [-100, 100], [-100, 90], [-95, 95], [-160, 160], [-10, 100]], dtype=float
)
NORMALIZED_LIMITS = np.array([[-100, 100]] * 5 + [[0, 100]], dtype=float)


def radians_to_lerobot(values):
    degrees = np.rad2deg(np.asarray(values, dtype=float))
    fractions = (degrees - SIM_LIMITS_DEG[:, 0]) / np.ptp(SIM_LIMITS_DEG, axis=1)
    return (fractions * np.ptp(NORMALIZED_LIMITS, axis=1) + NORMALIZED_LIMITS[:, 0]).astype(
        np.float32
    )


def lerobot_to_radians(values):
    fractions = (np.asarray(values) - NORMALIZED_LIMITS[:, 0]) / np.ptp(NORMALIZED_LIMITS, axis=1)
    return np.deg2rad(fractions * np.ptp(SIM_LIMITS_DEG, axis=1) + SIM_LIMITS_DEG[:, 0])


def write_alignment():
    arms = {}
    for arm in ("leader", "follower"):
        path = ROOT / "outputs/calibration" / arm / f"sylvanian_{arm}_arm.json"
        calibration = json.loads(path.read_text(encoding="utf-8"))
        arms[arm] = {
            "calibration_file": str(path.relative_to(ROOT)),
            "calibration_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "motors": calibration,
        }
    data = {
        "schema_version": 1,
        "physical_alignment_validated": False,
        "status": "prepared_offline_pending_reference_poses",
        "value_mapping": "upstream_leisaac_affine_limits",
        "joint_names": JOINTS,
        "sim_joint_limits_deg": SIM_LIMITS_DEG.tolist(),
        "lerobot_normalized_limits": NORMALIZED_LIMITS.tolist(),
        "joint_signs": [None] * 6,
        "joint_zero_offsets_rad": [None] * 6,
        "homing_offset_note": "Already applied by Feetech calibration; do not subtract twice from homed positions.",
        "real_calibrations": arms,
        "camera": {
            "sim": "configs/sim_workcell.json",
            "real": "configs/hardware.local.json",
            "extrinsics_measured": False,
            "intrinsics_measured": False,
            "sim_rgb": [256, 256, 3],
            "sim_fps": 10,
            "configured_real_rgb": [480, 640, 3],
            "configured_real_fps": 30,
            "image_preprocessing_alignment_validated": False,
        },
        "sources": [
            "LeIsaac 0.4.0 leisaac/assets/robots/lerobot.py and utils/robot_utils.py",
            "LeRobot 0.4.3 lerobot/motors/motors_bus.py::_normalize",
        ],
    }
    path = ROOT / "configs/sim_real_alignment.json"
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    grid = np.stack(
        [
            np.deg2rad(SIM_LIMITS_DEG[:, 0]),
            np.deg2rad(SIM_LIMITS_DEG.mean(axis=1)),
            np.deg2rad(SIM_LIMITS_DEG[:, 1]),
        ]
    )
    assert np.max(np.abs(lerobot_to_radians(radians_to_lerobot(grid)) - grid)) < 1e-6
    print(f"Prepared {path}; numeric round-trip passed. Physical signs/zeros remain unmeasured.")


if __name__ == "__main__":
    write_alignment()
