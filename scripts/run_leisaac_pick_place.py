"""Run the project workcell in Isaac Sim 5.1 / Isaac Lab 2.3 with LeIsaac 0.4.0."""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASPIRE_ROOT = ROOT.parent / "nvidia-aspire"
TASK_ID = "LeIsaac-SO101-LiftCube-v0"
HEIGHT_TOLERANCE_M = 0.008


def cube_geometry(scene_path, cube, center_xyz):
    """Find the asset's footprint relative to its rigid-body frame, including scale."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(str(scene_path))
    _, separator, relative_path = cube.prim_path.partition("/Scene/")
    if not separator or not stage or not stage.GetDefaultPrim():
        raise ValueError("Expected a USD default prim with the upstream LeIsaac object hierarchy.")
    prim = stage.GetPrimAtPath(stage.GetDefaultPrim().GetPath().AppendPath(relative_path))
    if not prim:
        raise ValueError(f"Workcell is missing the object prim: {relative_path}")
    world = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    pose = Gf.Transform(world)
    rotation = pose.GetRotation()
    origin = pose.GetTranslation()
    bound = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_]).ComputeWorldBound(
        prim
    )
    extent = bound.GetRange()
    if extent.IsEmpty() or min(extent.GetSize()) <= 0:
        raise ValueError("The composed object has no usable bounds.")
    corners = [
        tuple(
            rotation.GetInverse().TransformDir(
                bound.GetMatrix().Transform(extent.GetCorner(i)) - origin
            )
        )
        for i in range(8)
    ]
    collision_points = []
    for child in Usd.PrimRange(prim):
        if child.IsA(UsdGeom.Mesh) and child.HasAPI(UsdPhysics.CollisionAPI):
            matrix = UsdGeom.Xformable(child).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            collision_points.extend(
                tuple(
                    rotation.GetInverse().TransformDir(matrix.Transform(Gf.Vec3d(point)) - origin)
                )
                for point in UsdGeom.Mesh(child).GetPointsAttr().Get()
            )
    if collision_points:
        corners = (
            collision_points  # Irregular props need the physical hull, not empty AABB corners.
        )
    world_center = bound.GetMatrix().Transform(extent.GetMidpoint())
    cube.init_state.pos = tuple(Gf.Vec3d(*center_xyz) - (world_center - origin))
    quat = rotation.GetQuat()
    cube.init_state.rot = (quat.GetReal(), *quat.GetImaginary())
    return corners


def cube_corners_in_env(env, corners):
    from isaaclab.utils.math import quat_apply

    cube = env.scene["cube"].data
    position = cube.root_pos_w - env.scene.env_origins
    local_corners = position.new_tensor(corners).expand(env.num_envs, -1, -1)
    rotation = cube.root_quat_w[:, None, :].expand(-1, len(corners), -1)
    return position[:, None, :] + quat_apply(rotation, local_corners)


def cube_placed(env, corners, goal_center, goal_size, table_z):
    """Require the complete footprint on the goal, at tabletop height and settled."""
    points = cube_corners_in_env(env, corners)
    distances = (points[..., :2] - points.new_tensor(goal_center)).abs()
    inside = (distances <= points.new_tensor(goal_size) / 2).all(dim=-1).all(dim=-1)
    on_table = (points[..., 2].amin(dim=-1) - table_z).abs() <= HEIGHT_TOLERANCE_M
    cube = env.scene["cube"].data
    settled = (cube.root_lin_vel_w.norm(dim=-1) < 0.025) & (cube.root_ang_vel_w.norm(dim=-1) < 0.5)
    return inside & on_table & settled


def make_env_config(args, workcell):
    from isaaclab.managers import TerminationTermCfg
    from leisaac.tasks.lift_cube.lift_cube_env_cfg import LiftCubeEnvCfg
    from pxr import Gf

    cfg = LiftCubeEnvCfg()
    cfg.scene.num_envs = 1
    cfg.scene.scene.spawn.usd_path = str(args.scene)
    cfg.scene.robot.spawn.usd_path = str(args.robot)
    cfg.scene.robot.init_state.pos = tuple(workcell["robot_base_xyz_m"])
    half_yaw = math.radians(workcell["robot_yaw_deg"]) / 2
    cfg.scene.robot.init_state.rot = (math.cos(half_yaw), 0.0, 0.0, math.sin(half_yaw))
    cfg.scene.robot.spawn.activate_contact_sensors = True
    corners = cube_geometry(args.scene, cfg.scene.cube, workcell["figure_center_xyz_m"])
    cfg.use_teleop_device("so101leader")  # Select the six joint-position actions only.
    cfg.recorders = None
    cfg.sim.device = args.device
    cfg.sim.dt = 1 / workcell["physics_hz"]
    cfg.decimation = workcell["physics_hz"] // workcell["control_hz"]
    cfg.sim.render_interval = cfg.decimation
    cfg.sim.render.rendering_mode = args.rendering_mode
    cfg.seed = args.seed
    cfg.task_description = workcell["task_instruction"]
    if args.task != "smoke":
        cfg.episode_length_s = 180.0
        # Evaluate the same success function explicitly before any automatic reset.
        cfg.terminations.success = None
        cfg.dynamic_reset_gripper_effort_limit = False
    # LeIsaac adds dynamic domain_randomize_N attributes. The event manager skips None terms.
    for name in tuple(vars(cfg.events)):
        if name.startswith("domain_randomize_"):
            setattr(cfg.events, name, None)

    eye = Gf.Vec3d(*workcell["camera_eye_xyz_m"])
    look_at = Gf.Vec3d(*workcell["camera_look_at_xyz_m"])
    direction = look_at - eye
    if direction.GetLength() < 1e-9:
        raise ValueError("Camera eye and look-at must differ.")
    up = Gf.Vec3d(0, 0, 1) if math.hypot(direction[0], direction[1]) > 1e-9 else Gf.Vec3d(0, 1, 0)
    quat = Gf.Matrix4d().SetLookAt(eye, look_at, up).GetInverse().ExtractRotationQuat()
    camera = cfg.scene.front
    camera.prim_path = "{ENV_REGEX_NS}/" + (
        "TopCamera" if workcell.get("camera_name", "top") == "top" else "OverviewCamera"
    )
    camera.offset.pos = tuple(eye)
    camera.offset.rot = (quat.GetReal(), *quat.GetImaginary())
    camera.offset.convention = "opengl"
    camera.width, camera.height = workcell["camera_resolution"]
    camera.update_period = 1 / workcell["camera_fps"]
    camera.spawn.focal_length = camera.spawn.horizontal_aperture / (
        2 * math.tan(math.radians(workcell["camera_horizontal_fov_deg"]) / 2)
    )
    camera.spawn.vertical_aperture = camera.spawn.horizontal_aperture * camera.height / camera.width
    cfg.viewer.eye, cfg.viewer.lookat = tuple(eye), tuple(look_at)
    cfg.terminations.success = TerminationTermCfg(
        func=cube_placed,
        params={
            "corners": corners,
            "goal_center": workcell["goal_center_xy_m"],
            "goal_size": workcell["goal_size_xy_m"],
            "table_z": workcell["table_surface_z_m"],
        },
    )
    if args.task != "smoke":
        cfg.terminations.success = None
    return cfg, corners


def run_smoke(env, args, workcell, corners):
    import importlib.metadata
    import platform

    import torch
    from PIL import Image

    if tuple(env.action_space.shape) != (1, 6):
        raise RuntimeError(
            f"Expected a single SO-101 with six joint actions, got {env.action_space.shape}."
        )
    with torch.inference_mode():
        env.reset()
        actions = torch.zeros((1, 6), device=env.device)
        for _ in range(args.steps):
            _, _, terminated, truncated, _ = env.step(actions)
            if terminated.any() or truncated.any():
                raise RuntimeError("Unexpected episode end during the stationary smoke run.")
        frame = env.scene["front"].data.output["rgb"][0].detach().cpu()
        width, height = workcell["camera_resolution"]
        if frame.shape != (height, width, 3) or frame.dtype != torch.uint8:
            raise RuntimeError(
                f"Unexpected RGB image shape or dtype: {frame.shape}, {frame.dtype}."
            )
        if not (frame.amax(dim=(0, 1)) > frame.amin(dim=(0, 1))).any():
            raise RuntimeError("Camera returned a uniform image.")
        points = cube_corners_in_env(env, corners)[0]
        bottom = points[:, 2].min().item()
        if not math.isclose(bottom, workcell["table_surface_z_m"], abs_tol=HEIGHT_TOLERANCE_M):
            raise RuntimeError(
                f"Object did not settle at the table surface: bottom z={bottom:.4f} m."
            )
        if not torch.isfinite(env.scene["robot"].data.joint_pos).all():
            raise RuntimeError("Non-finite SO-101 joint state after simulation.")

    output_root = ASPIRE_ROOT / "runs/sim" if args.task == "aspire" else ROOT / "outputs/sim"
    if args.result_file and args.task in ("aspire", "smoke"):
        output_root = args.result_file.parent
    output_root.mkdir(parents=True, exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix="leisaac-smoke-", dir=output_root))
    camera_image = f"camera_{workcell.get('camera_name', 'top')}.png"
    Image.fromarray(frame.numpy()).save(run_dir / camera_image)
    report = {
        "base_task": TASK_ID,
        "scene": str(args.scene),
        "robot": str(args.robot),
        "config": str(args.config),
        "task_instruction": workcell["task_instruction"],
        "device": args.device,
        "graphics_api": args.graphics_api,
        "rendering_mode": args.rendering_mode,
        "versions": {
            "python": platform.python_version(),
            **{
                name: importlib.metadata.version(name)
                for name in ("isaaclab", "leisaac", "torch", "h5py", "numpy", "gymnasium")
            },
        },
        "seed": args.seed,
        "steps": args.steps,
        "simulated_seconds": env.step_dt * args.steps,
        "actions": 6,
        "physics_hz": workcell["physics_hz"],
        "control_hz": workcell["control_hz"],
        "camera_fps": workcell["camera_fps"],
        "rgb_shape": list(frame.shape),
        "object_bottom_z_m": bottom,
        "camera_image": camera_image,
        "camera": {key: value for key, value in workcell.items() if key.startswith("camera_")},
        "smoke_passed": True,
        "placement_exercised": False,
    }
    (run_dir / "smoke.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Isaac Sim smoke passed. RGB frame and report: {run_dir}", flush=True)
    return run_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "sim_workcell.json")
    parser.add_argument(
        "--vla-setup",
        type=Path,
        default=ROOT / "configs" / "sim_rabbit_vla_smooth.json",
        help="Simulation profile used only for vla and vla-probe",
    )
    parser.add_argument("--scene", type=Path, default=ROOT / "sim" / "workcell.usda")
    parser.add_argument("--robot", type=Path, default=ROOT / "sim" / "robot.usda")
    parser.add_argument(
        "--assets-root", type=Path, default=ROOT / "sim" / "vendor" / "leisaac" / "assets"
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--graphics-api", choices=("auto", "vulkan", "d3d12"), default="auto")
    parser.add_argument(
        "--rendering-mode", choices=("performance", "balanced", "quality"), default="performance"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--steps", type=int, default=45, help="Stationary simulation steps before RGB capture"
    )
    parser.add_argument(
        "--gui", action="store_true", help="Keep the preview open after the smoke run"
    )
    parser.add_argument(
        "--task",
        choices=("smoke", "validate", "record", "aspire", "vla-probe", "vla"),
        default="smoke",
    )
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--result-file", type=Path)
    parser.add_argument("--camera-view", choices=("top", "oblique"), default="top")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    args.scene, args.config, args.robot = (
        args.scene.resolve(),
        args.config.resolve(),
        args.robot.resolve(),
    )
    required_paths = (
        args.config,
        args.scene,
        args.robot,
        args.assets_root / "robots" / "so101_follower.usd",
        args.assets_root / "scenes" / "table_with_cube" / "scene.usd",
    )
    for path in required_paths:
        if not path.is_file():
            parser.error(f"Required file is missing: {path}")
    workcell = json.loads(args.config.read_text(encoding="utf-8-sig"))
    if args.camera_view != "top":
        presets = json.loads((ROOT / "configs/camera_views.json").read_text(encoding="utf-8"))
        workcell.update(presets[args.camera_view])
    workcell["camera_view"] = args.camera_view
    workcell.setdefault("camera_name", "top")
    if args.task in ("vla-probe", "vla"):
        setup = json.loads(args.vla_setup.read_text(encoding="utf-8-sig"))
        workcell.update(setup["overview"], control_hz=30, camera_fps=30, camera_view="oblique")
    physics_hz, control_hz = workcell["physics_hz"], workcell["control_hz"]
    if (
        not all(type(hz) is int and hz > 0 for hz in (physics_hz, control_hz))
        or physics_hz % control_hz
    ):
        parser.error(
            "physics_hz and control_hz must be positive integers, with physics_hz divisible by control_hz"
        )
    os.environ["LEISAAC_ASSETS_ROOT"] = args.assets_root.resolve().as_posix()

    try:
        from isaaclab.app import AppLauncher
    except ImportError as exc:
        parser.exit(1, f"Isaac Sim 5.1 / Isaac Lab 2.3 environment unavailable: {exc}\n")

    # D3D12 avoids the Isaac Sim 5.1 Vulkan startup crash on recent Windows drivers:
    # https://github.com/isaac-sim/IsaacSim/issues/912
    kit_args = (
        ""
        if args.graphics_api == "auto"
        else f"--/app/vulkan={'true' if args.graphics_api == 'vulkan' else 'false'}"
    )
    app = AppLauncher(
        headless=not args.gui,
        enable_cameras=True,
        device=args.device,
        rendering_mode=args.rendering_mode,
        multi_gpu=False,
        width=640,
        height=480,
        kit_args=kit_args,
    ).app
    try:
        import gymnasium as gym

        cfg, corners = make_env_config(args, workcell)
        if args.task in ("vla-probe", "vla"):
            from so101_vla_task import add_wrist, run_vla

            add_wrist(cfg, setup)
        env = gym.make(TASK_ID, cfg=cfg).unwrapped
        try:
            smoke_dir = run_smoke(env, args, workcell, corners)
            if args.task in ("vla-probe", "vla"):
                run_vla(env, args, workcell, corners, setup)
            elif args.task == "aspire":
                import sys

                sys.path.insert(0, str(ASPIRE_ROOT))
                from isaac_task import run_aspire

                run_aspire(env, args, workcell, corners)
            elif args.task != "smoke":
                from so101_sim_task import run_validation

                run_validation(env, args, workcell, corners)
            if args.result_file:
                args.result_file.write_text(
                    json.dumps(
                        {
                            "success": True,
                            "task": args.task,
                            "smoke_report": str(smoke_dir / "smoke.json"),
                        }
                    ),
                    encoding="utf-8",
                )
            while args.gui and app.is_running():
                app.update()
        finally:
            env.close()
    except Exception as exc:
        import traceback

        traceback.print_exc()
        if args.result_file:
            args.result_file.write_text(
                json.dumps({"success": False, "error": str(exc)}), encoding="utf-8"
            )
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
