"""Ускоренные физические эксперименты на USD сцены без рендера и доступа к оборудованию."""

import argparse
import os
import sys
from pathlib import Path
from simv4_budget import ROOT, SIM, OUT, kit, check

sys.path.insert(0, str(ROOT))


def boot():
    import carb
    import omni.kit.app

    kit_dir = str(SIM / "kit")
    framework = carb.get_framework()
    framework.load_plugins(
        loaded_file_wildcards=["omni.kit.app.plugin"],
        search_paths=[str(SIM / "kit/kernel/plugins")],
    )
    app = omni.kit.app.get_app()
    opts = [
        __file__,
        str(SIM / "kit/apps/omni.app.empty.kit"),
        "--no-window",
        "--/app/window/enabled=false",
        "--/app/vulkan=false",
        "--/app/file/ignoreUnsavedOnExit=true",
        "--/app/fastShutdown=true",
        "--/app/extensions/registryEnabled=false",
        "--/app/settings/persistent=false",
        "--/app/renderer/skipWhileMinimized=true",
        "--/app/renderer/visible=false",
        "--/persistent/physics/numThreads=1",
        "--/plugins/carb.tasking.plugin/threadCount=4",
        "--/physics/updateToUsd=false",
        "--/physics/updateVelocitiesToUsd=false",
        "--ext-folder",
        str(SIM / "extscache"),
        "--ext-folder",
        str(SIM / "exts"),
        "--enable",
        "omni.physx.tensors",
    ]
    app.startup("simv4_cpu", kit_dir, opts)
    app.update()
    return app


class Sim:
    def __init__(self, debug=False):
        import numpy as np
        import omni.physx
        from pxr import Usd, UsdUtils, UsdPhysics, PhysxSchema
        import omni.physics.tensors as tensors
        from src.simv4_cases import SETUP

        scene = Usd.Stage.Open(str(ROOT / "sim/so101_pick_place.usda"))
        scene.SetEditTarget(scene.GetSessionLayer())
        self.scene = scene
        phys = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrimAtPath("/World/PhysicsScene"))
        phys.CreateEnableGPUDynamicsAttr(False)
        phys.CreateBroadphaseTypeAttr("MBP")
        phys.CreateSolverTypeAttr("TGS")
        phys.CreateBounceThresholdAttr(0.5)
        phys.CreateFrictionOffsetThresholdAttr(0.04)
        phys.CreateFrictionCorrelationDistanceAttr(0.025)
        phys.CreateEnableStabilizationAttr(False)
        # Isaac Lab 2.3 sim/schemas/schemas.py::modify_articulation_root_properties.
        # The world joint must be in the reduced-coordinate articulation (6 rather than 12 DOF).
        root = scene.GetPrimAtPath("/World/Robot")
        base = scene.GetPrimAtPath("/World/Robot/base")
        UsdPhysics.ArticulationRootAPI.Apply(root)
        art = PhysxSchema.PhysxArticulationAPI.Apply(root)
        for attr in PhysxSchema.PhysxArticulationAPI.GetSchemaAttributeNames():
            if base.GetAttribute(attr).HasAuthoredValueOpinion():
                root.GetAttribute(attr).Set(base.GetAttribute(attr).Get())
        base.RemoveAPI(UsdPhysics.ArticulationRootAPI)
        base.RemoveAPI(PhysxSchema.PhysxArticulationAPI)
        art.CreateEnabledSelfCollisionsAttr(True)
        art.CreateSolverPositionIterationCountAttr(4)
        art.CreateSolverVelocityIterationCountAttr(4)
        for name in (
            ("gripper", "jaw", "wrist", "base", "upper_arm", "lower_arm", "shoulder")
            if debug
            else ("gripper", "jaw")
        ):
            report = PhysxSchema.PhysxContactReportAPI.Apply(
                scene.GetPrimAtPath("/World/Robot/" + name)
            )
            report.CreateThresholdAttr(0.0)
        self.cache = UsdUtils.StageCache.Get()
        stage_id = self.cache.Insert(scene).ToLongInt()
        sim = self.sim = omni.physx.get_physx_simulation_interface()
        self.hits = set()
        if debug:
            from pxr import PhysicsSchemaTools

            def contact_fn(hs, ds):
                for h in hs:
                    if h.num_contact_data:
                        self.hits.add(
                            (
                                str(PhysicsSchemaTools.intToSdfPath(h.actor0)),
                                str(PhysicsSchemaTools.intToSdfPath(h.actor1)),
                            )
                        )

            self.sub = sim.subscribe_contact_report_events(contact_fn)
        sim.attach_stage(stage_id)
        sim.simulate(1 / 120.0, 0.0)
        sim.fetch_results()
        world = self.world = tensors.create_simulation_view("numpy", stage_id)
        arm = self.arm = world.create_articulation_view("/World/Robot")
        path = "/World/Workcell/cube/cube"
        self.obj = world.create_rigid_body_view(path)
        self.contact = world.create_rigid_contact_view(
            path, ["/World/Robot/gripper", "/World/Robot/jaw"]
        )
        assert arm.count == self.obj.count == 1
        self.idx = np.array([0], dtype=np.int32)
        self.time = 1 / 120
        self.debug = False
        from so101_kinematics import JOINTS

        assert list(JOINTS) == arm.shared_metatype.dof_names
        assert arm.shared_metatype.fixed_base and arm.get_gravity_compensation_forces().shape == (
            1,
            6,
        )
        for prop, k in [
            ("stiffnesses", "stiffness"),
            ("dampings", "damping"),
            ("max_forces", "effort"),
            ("max_velocities", "velocity"),
        ]:
            data = np.asarray([SETUP["drives"][k]], np.float32)
            getattr(arm, "set_dof_" + prop)(data, self.idx)
            np.testing.assert_allclose(getattr(arm, "get_dof_" + prop)(), data, atol=1e-6)
        print(
            "CPU_READY",
            arm.shared_metatype.dof_names,
            self.contact.sensor_count,
            self.contact.filter_count,
            flush=True,
        )

    def close(self):
        self.sim.detach_stage()
        self.cache.Erase(self.scene)

    def reset(self, pose, home, goal):
        import numpy as np
        from pxr import Gf

        # Camera marker is visual and noncolliding. No writes to the body during rollout.
        marker = self.scene.GetPrimAtPath("/World/Workcell/TargetZone").GetAttribute(
            "xformOp:translate"
        )
        marker.Set(Gf.Vec3d(float(goal[0]), float(goal[1]), marker.Get()[2]))
        self.arm.set_dof_positions(np.array([home], np.float32), self.idx)
        self.arm.set_dof_velocities(np.zeros((1, 6), np.float32), self.idx)
        self.obj.set_transforms(np.asarray([pose[[0, 1, 2, 4, 5, 6, 3]]], np.float32), self.idx)
        self.obj.set_velocities(np.zeros((1, 6), np.float32), self.idx)
        return self.step(np.tile(home, (30, 1)))[-1]

    def step(self, commands):
        import numpy as np

        sim = self.sim
        setq = self.arm.set_dof_position_targets
        commands = np.ascontiguousarray(commands, dtype=np.float32).reshape(-1, 1, 6)
        assert np.isfinite(commands).all()
        data = np.empty((len(commands), 21), np.float32)
        for i, q in enumerate(commands):
            setq(q, self.idx)
            for _ in range(4):
                sim.simulate(1 / 120.0, self.time)
                sim.fetch_results()
                self.time += 1 / 120.0
            data[i, :6] = self.arm.get_dof_positions()[0]
            obj = self.obj.get_transforms()[0]
            data[i, 6:13] = obj[[0, 1, 2, 6, 3, 4, 5]]
            data[i, 13:19] = self.obj.get_velocities()[0]
            force = self.contact.get_contact_force_matrix(1 / 120.0)
            data[i, 19:] = np.linalg.norm(force[0], axis=1)
            if self.debug and (i % 20 == 0 or i == len(commands) - 1):
                print("HITS", i, sorted(self.hits), flush=True)
                self.hits.clear()
                tx = self.arm.get_link_transforms()[0]
                g = self.arm.get_gravity_compensation_forces()[0]
                print(
                    "TRACE",
                    i,
                    "q",
                    np.rad2deg(data[i, :6]).round(1),
                    "err",
                    np.rad2deg(data[i, :6] - q[0]).round(1),
                    "dg",
                    np.rad2deg(g / self.arm.get_dof_stiffnesses()[0]).round(2),
                    "base",
                    tx[0].round(3),
                    "grip",
                    tx[-2, :3].round(3),
                    "targets",
                    self.arm.get_dof_position_targets()[0].round(2),
                    "vel",
                    self.arm.get_dof_velocities()[0].round(2),
                    flush=True,
                )
        return data


def run(args):
    sim = Sim(args.debug)
    sim.debug = args.debug
    try:
        if args.mode == "native":
            from simv4_native import native_series as evaluate
        elif args.mode == "feedback":
            from simv4_feedback_run import evaluate
        else:
            from simv4_run import evaluate
        evaluate(sim, args)
    finally:
        sim.close()


def main():
    os.environ["SIMV4_RTX_WHITE"] = (
        "0"  # Локальный растеризатор, отдельный профиль яркости для RTX.
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kit", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--split", default="dev")
    parser.add_argument(
        "--scene",
        nargs=5,
        type=float,
        metavar=("X_MM", "Y_MM", "YAW_DEG", "GOAL_X_MM", "GOAL_Y_MM"),
    )
    parser.add_argument("--begin", type=int, default=0)
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--run", default="pilot")
    parser.add_argument("--mode", default="teacher")
    parser.add_argument("--handoff", default="sector24")
    parser.add_argument("--checkpoint")
    from simv4_budget import VISION

    parser.add_argument("--vision", choices=VISION, default=os.environ.get("SIMV4_VISION", "wrist"))
    parser.add_argument("--predictions")
    parser.add_argument("--snapshots", type=int, default=0)
    parser.add_argument("--params", default="{}")
    parser.add_argument("--save-tracks", action="store_true")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument(
        "--slip",
        action="store_true",
        help="Тест раскрытия захвата во время переноса в режиме feedback.",
    )
    args = parser.parse_args()
    os.environ["SIMV4_VISION"] = args.vision
    if not args.kit:
        if args.slip and args.mode != "feedback":
            parser.error("Use --slip only with --mode feedback")
        if args.mode in ("learned", "native", "feedback"):
            if args.mode in ("learned", "feedback") and not args.checkpoint:
                parser.error("Missing --checkpoint")
            if args.mode in ("learned", "feedback") and "SIMV4_PIPE" in os.environ:
                check(2450, 1050, 1024, commit=1220)
            else:
                check(5200, 3650, 1024, commit=5320)
        else:
            check(2500, 0, 512, commit=1000)
        code = kit(Path(__file__).resolve(), sys.argv[1:])
        if not (OUT / args.run / "result.json").exists():
            raise RuntimeError("Missing simulation output")
        raise SystemExit(code)
    app = boot()
    try:
        run(args)
    except BaseException:
        import traceback

        traceback.print_exc()
        raise
    finally:
        app.shutdown()


if __name__ == "__main__":
    main()
