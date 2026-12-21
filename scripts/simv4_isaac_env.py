"""Только внутренний процесс Kit. Запускать через scripts/simv4_isaac.py."""

from __future__ import annotations

import importlib.metadata as meta
import sys
from types import SimpleNamespace

from simv4_budget import ROOT

LINKS = ("gripper", "jaw")
MARKER = "/World/envs/env_0/Scene/TargetZone"
MATCHED = dict(
    solver_type=1,
    bounce_threshold_velocity=0.5,
    friction_offset_threshold=0.04,
    friction_correlation_distance=0.025,
    enable_stabilization=False,
)


def profile(cfg, name):
    p = cfg.sim.physx
    before = {key: getattr(p, key) for key in MATCHED}
    if name == "matched":
        for key, value in MATCHED.items():
            setattr(p, key, value)
    elif name != "native":
        raise ValueError(name)
    actual = {key: getattr(p, key) for key in MATCHED}
    return {"profile": name, "native": before, "configured": actual}


def camera_mode(a):
    return not (a.lean and a.mode == "replay")


def camera_config(cfg, a):
    if a.lean:
        # В паре с датчиком снимаем и зависимый термин политики LiftCube.
        cfg.scene.front = None
        cfg.observations.policy.front = None
        if not camera_mode(a):
            cfg.scene.wrist = None
            cfg.observations.policy.wrist = None
    else:
        cfg.scene.front.width, cfg.scene.front.height = 320, 240
        cfg.scene.front.spawn.vertical_aperture = cfg.scene.front.spawn.horizontal_aperture * 0.75


def config(a):
    import numpy as np
    from isaaclab.sensors import ContactSensorCfg
    from run_leisaac_pick_place import make_env_config
    from so101_vla_task import add_wrist
    from src.simv4_cases import SETUP, CELL, HZ, hull

    workcell = dict(CELL)
    workcell.update(SETUP["overview"], control_hz=HZ, camera_fps=HZ, camera_view="oblique")
    ns = SimpleNamespace(
        scene=ROOT / "sim/workcell.usda",
        robot=ROOT / "sim/robot.usda",
        device=a.device,
        task="vla",
        seed=a.seed,
        rendering_mode="performance",
    )
    cfg, corners = make_env_config(ns, workcell)
    np.testing.assert_allclose(np.asarray(corners), hull(), rtol=0.0, atol=1e-6)
    add_wrist(cfg, SETUP)
    camera_config(cfg, a)
    for link in LINKS:
        sensor = ContactSensorCfg(
            prim_path="{ENV_REGEX_NS}/Robot/" + link,
            update_period=0.0,
            history_length=0,
            filter_prim_paths_expr=[cfg.scene.cube.prim_path],
        )
        setattr(cfg.scene, "force_" + link, sensor)
    return cfg, profile(cfg, a.physics_profile)


class Sim:
    def __init__(self, env, a, physics, directory):
        import numpy as np
        import omni.usd
        import torch
        from so101_kinematics import JOINTS
        from src.simv4_cases import HZ

        self.torch = torch
        self.np = np
        self.env = env
        self.args = a
        self.stop = directory / "STOP"
        self.stage = omni.usd.get_context().get_stage()
        self.arm = env.scene["robot"]
        self.cube = env.scene["cube"]
        self.force = [env.scene["force_" + name] for name in LINKS]
        self.overview = None
        if bool(env.sim.has_rtx_sensors()) != camera_mode(a) or env.num_envs != 1:
            raise RuntimeError("Неверное число сред или режим RTX-сенсора")
        if list(self.arm.joint_names) != list(JOINTS) or env.action_manager.total_action_dim != 6:
            raise RuntimeError(("Unexpected joints", self.arm.joint_names))
        if (
            abs(env.step_dt - 1 / HZ) > 1e-8
            or env.cfg.decimation != 4
            or abs(env.physics_dt - 1 / 120) > 1e-8
        ):
            raise RuntimeError(("Unexpected timing", env.step_dt, env.cfg.decimation))
        if any(s.num_bodies != 1 or s.contact_physx_view.filter_count != 1 for s in self.force):
            raise RuntimeError("Ожидается по одной паре палец–фигурка")
        from run_leisaac_pick_place import TASK_ID
        from pxr import PhysxSchema
        from src.simv4_cases import SETUP

        scene = PhysxSchema.PhysxSceneAPI(self.stage.GetPrimAtPath(env.scene.physics_scene_path))
        physics["stage"] = {
            k: getattr(scene, "Get" + k + "Attr")().Get()
            for k in (
                "SolverType",
                "BounceThreshold",
                "FrictionOffsetThreshold",
                "FrictionCorrelationDistance",
                "EnableStabilization",
                "EnableGPUDynamics",
            )
        }
        drive = self.arm.root_physx_view
        actual = {
            "stiffness": drive.get_dof_stiffnesses()[0].tolist(),
            "damping": drive.get_dof_dampings()[0].tolist(),
            "velocity": drive.get_dof_max_velocities()[0].tolist(),
            "effort": drive.get_dof_max_forces()[0].tolist(),
        }
        for key, values in actual.items():
            np.testing.assert_allclose(values, SETUP["drives"][key], atol=1e-5, rtol=0)
        physics["drives"] = actual
        versions = {p: meta.version(p) for p in ("leisaac", "isaaclab", "torch", "numpy", "scipy")}
        versions["python"] = sys.version.split()[0]
        sim_version = ROOT / ".cache/isaac/sim/VERSION"
        versions["isaacsim"] = (
            sim_version.read_text("utf8").strip() if sim_version.exists() else None
        )
        self.metadata = dict(
            task=TASK_ID,
            physics=physics,
            device=str(env.device),
            rendering="performance",
            graphics_api="d3d12",
            rtx=camera_mode(a),
            wrist=[640, 480] if camera_mode(a) else None,
            overview=None if a.lean else [320, 240],
            contact_filters=[s.cfg.filter_prim_paths_expr for s in self.force],
            contact_links=list(LINKS),
            joints=list(JOINTS),
            dt=env.physics_dt,
            decimation=env.cfg.decimation,
            versions=versions,
        )
        print("ISAAC_READY", self.metadata, flush=True)

    def reset(self, pose, home, goal):
        from pxr import Gf, Usd
        from so101_vla_task import reset_joints

        np, torch = self.np, self.torch
        self.env.reset()
        self.overview = None
        # Единственная смена положения цели. Изменяем слой сеанса в памяти, не исходный USD.
        marker = self.stage.GetPrimAtPath(MARKER)
        if not marker:
            raise RuntimeError("Нет белого квадрата " + MARKER)
        attr = marker.GetAttribute("xformOp:translate")
        with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
            ok = attr.Set(Gf.Vec3d(float(goal[0]), float(goal[1]), attr.Get()[2]))
        if not ok:
            raise RuntimeError("Не удалось задать цель")
        np.testing.assert_allclose(np.asarray(attr.Get())[:2], goal, rtol=0, atol=1e-8)
        p = self.cube.data.root_state_w.new_tensor(pose[None])
        p[:, :3] += self.env.scene.env_origins
        self.cube.write_root_pose_to_sim(p)
        self.cube.write_root_velocity_to_sim(torch.zeros((1, 6), device=self.env.device))
        reset_joints(self.env, home)
        # Как в simv4_physx.Sim.reset. После сброса изменяются только уставки приводов.
        return self.step(np.tile(home, (30, 1)))[-1]

    def _step(self, commands, ends=()):
        from so101_vla_task import physics_only, wrist_rgb

        env, np, torch = self.env, self.np, self.torch
        commands = np.ascontiguousarray(commands, dtype=np.float32)
        if (
            commands.shape != (len(commands), 6)
            or not np.isfinite(commands).all()
            or not len(commands)
        ):
            raise ValueError("Некорректные команды")
        q = torch.as_tensor(commands, device=env.device)
        track = torch.empty((len(commands), 21), dtype=torch.float32, device=env.device)
        render = np.zeros(len(commands), dtype=bool)
        take = set(map(int, ends))
        for end in take:
            n = self.args.render_tail
            render[max(0, end - n) if n else 0 : end] = True
        images = []
        for i, cmd in enumerate(q):
            if i % 24 == 0 and self.stop.exists():
                raise InterruptedError("Остановлено по STOP")
            if render[i]:
                _, _, terminated, truncated, _ = env.step(cmd[None])
                if terminated.any() or truncated.any():
                    raise RuntimeError("Неожиданный автосброс LeIsaac")
            else:
                physics_only(env, cmd)
            # Постсостояние на четвёртом подшаге, включая обе фильтрованные силы, в Н.
            track[i, :6] = self.arm.data.joint_pos[0]
            track[i, 6:19] = self.cube.data.root_state_w[0, :13]
            track[i, 6:9] -= env.scene.env_origins[0]
            for j, sensor in enumerate(self.force):
                matrix = sensor.data.force_matrix_w
                if matrix is None or tuple(matrix.shape) != (1, 1, 1, 3):
                    raise RuntimeError("Нет фильтрованной силы контакта пальца")
                track[i, 19 + j] = torch.linalg.vector_norm(matrix[0, 0, 0])
            if i + 1 in take:
                images.append(wrist_rgb(env))
                if not self.args.lean and self.overview is None:
                    self.overview = (
                        env.scene["front"].data.output["rgb"][0].detach().cpu().numpy().copy()
                    )
        targets = self.arm.data.joint_pos_target[0].detach().cpu().numpy()
        np.testing.assert_allclose(targets, commands[-1], atol=2e-6, rtol=0)
        recorded = track.detach().cpu().numpy().copy()
        if not np.isfinite(recorded).all():
            raise RuntimeError("Нечисловое состояние PhysX")
        return recorded, images

    def scan(self, commands, ends):
        track, images = self._step(commands, ends)
        return track, self.np.stack(images)

    def step(self, commands):
        return self._step(commands)[0]


def run(a, base):
    from isaaclab.app import AppLauncher

    options = "--/app/vulkan=false"
    if a.lean and camera_mode(a):
        options += (
            " --/rtx-transient/resourcemanager/texturestreaming/enabled=true"
            " --/rtx-transient/resourcemanager/texturestreaming/memoryBudget=0.12"
        )
    app = AppLauncher(
        headless=True,
        enable_cameras=camera_mode(a),
        device=a.device,
        rendering_mode="performance",
        multi_gpu=False,
        width=640,
        height=480,
        kit_args=options,
    ).app
    try:
        if (base / a.run / "STOP").exists():
            raise InterruptedError("Остановлено после старта Kit")
        import gymnasium as gym
        import torch
        from run_leisaac_pick_place import TASK_ID
        from simv4_isaac_eval import evaluate

        cfg, physics = config(a)
        env = gym.make(TASK_ID, cfg=cfg).unwrapped
        try:
            with torch.inference_mode():
                evaluate(Sim(env, a, physics, base / a.run), a, base)
        finally:
            env.close()
    except BaseException:
        # В части сборок Kit close() завершает процесс, минуя внешние обработчики.
        import traceback

        (base / a.run / "error.txt").write_text(traceback.format_exc(), "utf8")
        traceback.print_exc()
        raise
    finally:
        app.close()
