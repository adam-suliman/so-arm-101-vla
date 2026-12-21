"""Exercise real simulated joints and contact-based pick/place; never opens robot ports."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from so101_kinematics import JOINTS, ROOT, SO101Kinematics


class Episode:
    def __init__(self, env, directory, instruction, camera=None):
        self.env, self.directory, self.instruction = env, directory, instruction
        self.camera = camera or {}
        robot = env.scene["robot"]
        self.indices = [robot.joint_names.index(name) for name in JOINTS]
        self.states, self.actions, self.images, self.object_poses = [], [], [], []
        self.phases = []
        self.phase = "reset"

    def state(self):
        return self.env.scene["robot"].data.joint_pos[0, self.indices].detach().cpu().numpy().copy()

    def frame(self):
        return self.env.scene["front"].data.output["rgb"][0].detach().cpu().numpy().copy()

    def step(self, action, record=True):
        action = np.asarray(action, dtype=np.float32)
        if not np.isfinite(action).all():
            raise ValueError("Non-finite joint command")
        if record:
            # Both observations describe t; action is applied during [t, t + dt).
            self.states.append(self.state())
            self.images.append(self.frame())
            self.actions.append(action.copy())
            self.object_poses.append(
                self.env.scene["cube"].data.root_state_w[0, :7].detach().cpu().numpy().copy()
            )
            self.phases.append(self.phase)
        with torch.inference_mode():
            _, _, terminated, truncated, _ = self.env.step(
                torch.as_tensor(action[None], device=self.env.device)
            )
        if terminated.any() or truncated.any():
            raise RuntimeError("Unexpected automatic episode reset")

    def move(self, target, seconds=2.0, hold=0.3, record=True):
        start = self.state()
        count = max(int(seconds / self.env.step_dt), int(np.max(np.abs(target - start)) / 0.06) + 1)
        for weight in np.linspace(0, 1, count + 1)[1:]:
            smooth = weight * weight * (3 - 2 * weight)
            self.step(start + smooth * (target - start), record=record)
        for _ in range(round(hold / self.env.step_dt)):
            self.step(target, record=record)

    def save(self, result, *, episode_id=None, controller="scripted_usd_ik"):
        self.directory.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            self.directory / "episode.npz",
            states=np.asarray(self.states, dtype=np.float32),
            actions=np.asarray(self.actions, dtype=np.float32),
            rgb=np.asarray(self.images, dtype=np.uint8),
            object_poses=np.asarray(self.object_poses, dtype=np.float32),
            phases=np.asarray(self.phases),
            timestamp=np.arange(len(self.actions), dtype=np.float64) * self.env.step_dt,
        )
        Image.fromarray(self.frame()).save(self.directory / "final_camera.png")
        result.update(
            {
                "schema_version": 1,
                "episode_id": episode_id or self.directory.name,
                "source": "sim",
                "controller": controller,
                "task_instruction": self.instruction,
                "frames": len(self.actions),
                "fps": round(1 / self.env.step_dt),
                "state_action_units": "radians",
                "joint_names": JOINTS,
                "observation_action_alignment": "observation_t_then_absolute_target_t",
                "real_alignment_validated": False,
                "camera": self.camera,
            }
        )
        (self.directory / "episode.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8"
        )


def joint_check(episode, model):
    env = episode.env
    env.reset()
    home = np.zeros(6)
    episode.move(home, 0.5, record=False)
    results = []
    for index, name in enumerate(JOINTS):
        initial = episode.state()
        target = home.copy()
        target[index] = 0.45 if name == "gripper" else np.deg2rad(8)
        episode.move(target, 0.6, hold=0.4, record=False)
        measured = episode.state()
        motion = float(abs(measured[index] - initial[index]))
        results.append(
            {
                "joint": name,
                "command_delta_deg": float(np.rad2deg(target[index])),
                "measured_delta_deg": float(np.rad2deg(motion)),
                "passed": bool(motion > np.deg2rad(2)),
            }
        )
        episode.move(home, 0.6, record=False)
    robot = env.scene["robot"]
    actual = robot.data.body_pos_w[0, robot.body_names.index("gripper")].detach().cpu().numpy()
    expected = model.forward(episode.state())["gripper"][:3, 3]
    error = float(np.linalg.norm(expected - actual))
    report = {
        "joints": results,
        "usd_fk_position_error_m": error,
        "passed": all(row["passed"] for row in results) and error < 0.002,
    }
    print("JOINT_CHECK " + json.dumps(report), flush=True)
    return report


def prepare_pick(episode, workcell, corners, reset_jitter=None):
    """Reset once and derive the expert grasp from the settled simulation geometry."""
    from run_leisaac_pick_place import cube_corners_in_env

    env = episode.env
    env.reset()
    jitter = reset_jitter or {"x_m": 0.0, "y_m": 0.0, "yaw_rad": 0.0}
    if any(jitter.values()):
        from isaaclab.utils.math import quat_mul

        cube = env.scene["cube"]
        pose = cube.data.root_state_w[:, :7].clone()
        pose[:, 0] += jitter["x_m"]
        pose[:, 1] += jitter["y_m"]
        yaw = jitter["yaw_rad"]
        rotation = pose.new_tensor([[np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]])
        pose[:, 3:] = quat_mul(rotation, pose[:, 3:])
        # Change the initial pose only. No object pose/velocity writes occur during manipulation.
        cube.write_root_pose_to_sim(pose)
        cube.write_root_velocity_to_sim(torch.zeros((1, 6), device=env.device))
    episode.phase = "settle_source"
    for _ in range(30):
        episode.step(np.zeros(6))
    source = env.scene["cube"].data.root_pos_w[0].detach().cpu().numpy().copy()
    points = cube_corners_in_env(env, corners)[0].detach().cpu().numpy()
    source[:2] = (points[:, :2].min(axis=0) + points[:, :2].max(axis=0)) / 2
    source[2] = workcell["table_surface_z_m"] + 0.022
    _, axes = np.linalg.eigh(np.cov(points[:, :2].T))
    grip_axis = axes[:, 0]
    return source, grip_axis, jitter


def pick_place(episode, model, workcell, corners, reset_jitter=None):
    from run_leisaac_pick_place import cube_corners_in_env, cube_placed

    env = episode.env
    source, grip_axis, jitter = prepare_pick(episode, workcell, corners, reset_jitter)
    grip_open, grip_plan, grip_close = 1.15, 0.5, 0.0
    goal = source.copy()
    goal[:2] = workcell["goal_center_xy_m"]
    # The SO-101 wrist limit permits a vertical approach near z=0.81 m at this base height.
    hover_z = workcell["table_surface_z_m"] + 0.090
    report = {
        "success": False,
        "lifted": False,
        "released": False,
        "failure": None,
        "grasp_target_m": source.tolist(),
        "grip_axis_xy": grip_axis.tolist(),
        "reset_jitter": jitter,
        "object_pose_writes": "reset_only",
    }
    maximum_bottom = workcell["table_surface_z_m"]
    seed = np.zeros(6)
    try:
        for phase, target, grip, duration in (
            ("approach", [*source[:2], hover_z], grip_open, 3.0),
            ("descend", source, grip_open, 2.0),
            ("close", source, grip_close, 1.5),
            ("lift", [*source[:2], hover_z], grip_close, 2.0),
            ("transfer", [*goal[:2], hover_z], grip_close, 3.0),
            ("lower", goal, grip_close, 2.0),
            ("release", goal, grip_open, 1.5),
            ("retreat", [*goal[:2], hover_z], grip_open, 2.0),
        ):
            episode.phase = phase
            if phase not in ("close", "release"):
                seed = model.solve(target, seed, grip=grip_plan, grip_axis=grip_axis)
            command = seed.copy()
            command[-1] = grip
            episode.move(command, duration, hold=0.5)
            points = cube_corners_in_env(env, corners)[0]
            bottom = float(points[:, 2].min())
            maximum_bottom = max(maximum_bottom, bottom)
            cube_position = env.scene["cube"].data.root_pos_w[0].detach().cpu().numpy().tolist()
            print(
                "PHASE "
                + json.dumps(
                    {
                        "phase": phase,
                        "object_position_m": cube_position,
                        "bottom_m": bottom,
                        "joints_deg": np.rad2deg(episode.state()).round(2).tolist(),
                    }
                ),
                flush=True,
            )
            Image.fromarray(episode.frame()).save(episode.directory / f"{phase}.png")
            if phase == "lift":
                report["lifted"] = bottom > workcell["table_surface_z_m"] + 0.020
                if not report["lifted"]:
                    raise RuntimeError("Object did not lift through gripper contact")
            if phase == "release":
                report["released"] = True
        episode.phase = "settle"
        for _ in range(15):
            episode.step(command)
        report["success"] = bool(
            cube_placed(
                env,
                corners,
                workcell["goal_center_xy_m"],
                workcell["goal_size_xy_m"],
                workcell["table_surface_z_m"],
            )[0]
        )
        if not report["success"]:
            report["failure"] = "Object did not settle completely inside target zone"
    except (ValueError, RuntimeError) as exc:
        report["failure"] = str(exc)
    report["max_object_bottom_z_m"] = maximum_bottom
    report["object_final_pose"] = (
        env.scene["cube"].data.root_state_w[0, :7].detach().cpu().numpy().tolist()
    )
    episode.save(report)
    print("EPISODE " + json.dumps(report), flush=True)
    return report


@torch.inference_mode()
def run_validation(env, args, workcell, corners):
    output = Path(tempfile.mkdtemp(prefix="leisaac-task-", dir=ROOT / "outputs/sim"))
    print(f"TASK_OUTPUT {output}", flush=True)
    model = SO101Kinematics()
    camera = {key: value for key, value in workcell.items() if key.startswith("camera_")}
    dummy = Episode(env, output, workcell["task_instruction"], camera)
    report = {
        "task": args.task,
        "seed": args.seed,
        "joint_check": joint_check(dummy, model),
        "workcell_config": workcell,
        "physical_alignment_validated": False,
        "episodes": [],
    }
    (output / "validation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not report["joint_check"]["passed"]:
        raise RuntimeError(f"Joint/FK validation failed; see {output}")
    for index in range(args.episodes):
        directory = output / f"episode_{index:04d}"
        directory.mkdir()
        episode = Episode(env, directory, workcell["task_instruction"], camera)
        rng = np.random.default_rng(args.seed + index)
        jitter = (
            {
                "x_m": float(rng.uniform(-0.008, 0.008)),
                "y_m": float(rng.uniform(-0.008, 0.008)),
                "yaw_rad": float(rng.uniform(-0.12, 0.12)),
            }
            if args.episodes > 1
            else None
        )
        result = pick_place(episode, model, workcell, corners, jitter)
        report["episodes"].append(result)
        report["successes"] = sum(row["success"] for row in report["episodes"])
        (output / "validation.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        if not result["success"]:
            raise RuntimeError(f"Physical pick/place failed; see {directory}")
    print(f"TASK_PASSED {output}", flush=True)
