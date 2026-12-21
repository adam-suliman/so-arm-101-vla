"""Открытый контур в Isaac Lab. По одной руке на запись, без камер и вымышленных поз кролика."""

from argparse import ArgumentParser
import json
import math
import os
from pathlib import Path
import tempfile
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "experiments/rabbit-motion-v1"
CACHE = ROOT / ".cache/rabbit-motion-v1"
PROFILE = ROOT / "experiments/rabbit-wrist-fit-v1/profile.json"


def policy_replay():
    """Одинаковые старые прогнозы с обработкой и без неё. Только на стенде без фигурки."""
    import sys
    import numpy as np

    sys.path.insert(0, str(ROOT))
    from src.rabbit_sim import MotionPlan

    ref = ROOT / "outputs/sim/vla-lk2qo6lp"
    base = json.loads((ref / "run.json").read_bytes())
    current = json.loads((DEST / "profile.json").read_bytes())
    q0, commands, labels = [], [], []
    for entry in base["runs"]:
        path = ref / entry["id"]
        logs = [json.loads(v) for v in (path / "trajectory.jsonl").read_bytes().splitlines()]
        k = entry["handoff"]
        chunks = json.loads((path / "inference.json").read_bytes())
        for tag, profile in [("raw", base["setup"]), ("smooth", current)]:
            plan = MotionPlan(profile, base["limits_rad"], logs[k - 1]["target_rad"])
            targets = np.array(
                [q for block in chunks for q, _, _ in plan.block(block["actions"], 10)]
            )
            if tag == "raw":
                np.testing.assert_allclose(targets, [r["target_rad"] for r in logs[k:]], atol=1e-7)
            q0.append(logs[k]["q_rad"])
            commands.append(targets)
            labels.append(entry["id"] + "-" + tag)
    return dict(
        initial=np.array(q0),
        commands=np.stack(commands),
        uid=np.array(labels),
        count=np.array([len(c) for c in commands]),
    )


def run(opts):
    import numpy as np
    import torch
    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg
    from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
    from isaaclab.utils import configclass
    from leisaac.assets.robots.lerobot import SO101_FOLLOWER_CFG
    from so101_kinematics import JOINTS

    src = policy_replay() if opts.policy else dict(np.load(CACHE / "motion.npz"))
    if opts.sweep:
        ids = np.flatnonzero(src["split"] == "train")
    elif opts.offsets:
        ids = np.flatnonzero(src["split"] != "test")
    else:
        ids = np.arange(len(src["count"]))
    if opts.pilot:
        ids = ids[:4]
    profile = json.loads(PROFILE.read_bytes())
    if opts.fresh:
        profile = json.loads((ROOT / "configs/sim_rabbit_vla_smooth.json").read_bytes())
    cell = json.loads((ROOT / "configs/sim_workcell.json").read_bytes())
    yaw = math.radians(cell["robot_yaw_deg"]) / 2
    base = tuple(cell["robot_base_xyz_m"])
    plane = cell["table_surface_z_m"]
    cfg = sim_utils.SimulationCfg(dt=1 / 120, device="cuda:0", render_interval=4)
    sim = sim_utils.SimulationContext(cfg)

    @configclass
    class Bench(InteractiveSceneCfg):
        robot = SO101_FOLLOWER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        robot.spawn.usd_path = str(ROOT / "sim/robot.usda")
        robot.init_state.pos = base
        robot.init_state.rot = (math.cos(yaw), 0.0, 0.0, math.sin(yaw))
        table = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/Table",
            init_state=AssetBaseCfg.InitialStateCfg(
                pos=(*cell["table_center_xy_m"], plane - 0.025)
            ),
            spawn=sim_utils.CuboidCfg(
                size=(*cell["table_size_xyz_m"][:2], 0.05),
                collision_props=sim_utils.CollisionPropertiesCfg(),
                physics_material=sim_utils.RigidBodyMaterialCfg(
                    static_friction=1.2, dynamic_friction=1.0
                ),
            ),
        )

    bench = Bench(num_envs=len(ids), env_spacing=2.0)
    if opts.fresh:
        for actuator in bench.robot.actuators.values():
            for attr, key in [
                ("stiffness", "stiffness"),
                ("damping", "damping"),
                ("velocity_limit_sim", "velocity"),
                ("effort_limit_sim", "effort"),
            ]:
                values = dict(zip(JOINTS, profile["drives"][key], strict=True))
                setattr(actuator, attr, {j: values[j] for j in actuator.joint_names_expr})
    scene = InteractiveScene(bench)
    sim.reset()
    robot = scene["robot"]
    assert list(robot.joint_names) == list(JOINTS)
    device = sim.device

    def tensor(x):
        return torch.as_tensor(x, dtype=torch.float32, device=device)

    def to_rad(v):
        out = v.copy()
        out[..., :5] += profile["sim_zero_deg"]
        lo, hi = profile["gripper_deg"]
        out[..., 5] = lo + out[..., 5] * (hi - lo) / 100
        return tensor(np.deg2rad(out))

    def from_rad(v):
        out = np.rad2deg(v.cpu().numpy())
        out[..., :5] -= profile["sim_zero_deg"]
        lo, hi = profile["gripper_deg"]
        out[..., 5] = np.clip((out[..., 5] - lo) * 100 / (hi - lo), 0, 100)
        return out

    lim = robot.data.soft_joint_pos_limits
    steps = min(80 if opts.pilot else 10000, int(src["count"][ids].max()))
    if opts.policy:
        init = tensor(src["initial"])
        u = tensor(src["commands"])
    else:
        init = to_rad(src["state"][ids, 0]).clamp(lim[:, :, 0], lim[:, :, 1])
        u = to_rad(src["action"][ids, :steps]).clamp(lim[:, None, :, 0], lim[:, None, :, 1])
    out = Path(tempfile.mkdtemp(prefix="drives-", dir=ROOT / "outputs/sim"))
    print("DRIVE_OUTPUT", out, len(ids), steps, flush=True)

    # k и d относятся к модели PhysX. Это не регистры Feetech.
    def gains(k, d):
        return dict(stiffness=[k] * 6, damping=[d] * 6, velocity=[10.0] * 6)

    grid = {"stock": gains(17.8, 0.60)}
    if opts.fresh:
        grid = {"offset": dict(profile["drives"], zero=profile["sim_zero_deg"])}
    elif opts.sweep:
        for k in (12.0, 17.8, 28.0):
            for ratio in (0.067, 0.092, 0.117, 0.142):
                grid[f"k{k:g}-t{ratio:g}"] = gains(k, round(k * ratio, 5))
    elif opts.offsets:
        variants = json.loads((DEST / "alignment.json").read_bytes())["offsets"]
        base_drives = json.loads((DEST / "soft.json").read_bytes())["drives"]
        grid = {
            k: dict(base_drives, zero=variants[k]["zero"]) for k in ("000", "010", "001", "011")
        }
    elif opts.confirm:
        for option in ("soft", "offset"):
            trial = json.loads((DEST / (option + ".json")).read_bytes())
            grid[option] = dict(trial["drives"], zero=trial["sim_zero_deg"])
    elif not opts.pilot:
        grid["fitted"] = json.loads((DEST / "profile.json").read_bytes())["drives"]
        grid["capped"] = json.loads((DEST / "capped.json").read_bytes())["drives"]
        grid["soft"] = json.loads((DEST / "soft.json").read_bytes())["drives"]
    (out / "grid.json").write_text(json.dumps(grid, indent=2) + "\n")
    for key, params in grid.items():
        tic = perf_counter()
        if "zero" in params:
            profile["sim_zero_deg"] = params["zero"]
            init = to_rad(src["state"][ids, 0]).clamp(lim[:, :, 0], lim[:, :, 1])
            u = to_rad(src["action"][ids, :steps]).clamp(lim[:, None, :, 0], lim[:, None, :, 1])

        def batch(vals):
            return tensor(vals).repeat(len(ids), 1)

        if not opts.fresh:
            robot.write_joint_stiffness_to_sim(batch(params["stiffness"]))
            robot.write_joint_damping_to_sim(batch(params["damping"]))
            robot.write_joint_velocity_limit_to_sim(batch(params["velocity"]))
            if "effort" in params:
                robot.write_joint_effort_limit_to_sim(batch(params["effort"]))
        for method, field in [
            ("get_dof_stiffnesses", "stiffness"),
            ("get_dof_dampings", "damping"),
            ("get_dof_max_velocities", "velocity"),
            ("get_dof_max_forces", "effort"),
        ]:
            actual = getattr(robot.root_physx_view, method)()
            expected = batch(params.get(field, [10.0] * 6))
            torch.testing.assert_close(actual.cpu(), expected.cpu(), atol=1e-5, rtol=1e-6)
        scene.reset()
        robot.write_joint_state_to_sim(init, torch.zeros_like(init))
        robot.set_joint_position_target(init)
        y = torch.empty_like(u)
        for i in range(steps):
            y[:, i] = robot.data.joint_pos
            robot.set_joint_position_target(u[:, i])
            for _ in range(4):
                scene.write_data_to_sim()
                sim.step(render=False)
                scene.update(1 / 120)
        if not torch.isfinite(y).all():
            raise ValueError("Non-finite simulation")
        result = from_rad(y)
        np.savez(out / (key + ".npz"), pred=result, ids=ids, uid=src["uid"][ids])
        print(
            "DRIVE", key, round(perf_counter() - tic, 1), "sec", result[0, -1].round(2), flush=True
        )
    print("DRIVE_COMPLETE", len(grid), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--sweep", action="store_true")
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--policy", action="store_true")
    mode.add_argument("--offsets", action="store_true")
    mode.add_argument("--confirm", action="store_true")
    mode.add_argument("--fresh", action="store_true")
    args = parser.parse_args()
    os.environ["LEISAAC_ASSETS_ROOT"] = (ROOT / "sim/vendor/leisaac/assets").as_posix()
    from isaaclab.app import AppLauncher

    launcher = AppLauncher(
        headless=True,
        enable_cameras=False,
        device="cuda:0",
        multi_gpu=False,
        kit_args="--/app/vulkan=false",
    )
    try:
        import torch

        with torch.inference_mode():
            run(args)
    finally:
        # No render targets or asynchronous capture. All NPZs are closed synchronously.
        launcher.app.close(skip_cleanup=True)
