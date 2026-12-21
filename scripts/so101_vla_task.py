"""Запястная камера и воспроизведение поиска в LeIsaac без физического оборудования."""

from pathlib import Path
from hashlib import sha256
import os
import subprocess
from time import perf_counter
import json
import math
import sys
import tempfile

import numpy as np
from PIL import Image
import torch
from so101_kinematics import ROOT, JOINTS, SO101Kinematics
from so101_sim_task import Episode

sys.path.insert(0, str(ROOT))
from src.rabbit_search import Detection, Search


class LocalModel:
    """Дочерний процесс без окружения Kit. Один заголовок JSON и один кадр RGB на запрос."""

    def __init__(self, kind, folder, vla_setup=None):
        self.kind = kind
        env = os.environ.copy()
        for key in list(env):
            if key.upper().startswith(("PYTHON", "CARB_", "ISAAC_", "OMNI_", "PXR_", "USD_")):
                env.pop(key)
        env["PATH"] = os.pathsep.join(
            x
            for x in env["PATH"].split(os.pathsep)
            if ".cache/isaac" not in x.lower().replace(chr(92), "/")
        )
        cmd = [
            ROOT / f".cache/{kind}-env/Scripts/python.exe",
            "-X",
            "utf8",
            "-u",
            ROOT / "scripts/sim_rabbit_worker.py",
            kind,
        ]
        if kind == "policy" and vla_setup is not None:
            cmd += ["--vla-setup", vla_setup]
        self.log = (folder / f"{kind}.log").open("wb")
        self.process = subprocess.Popen(
            cmd,
            cwd=ROOT,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.log,
            env=env,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )

    def read(self):
        while line := self.process.stdout.readline():
            if line.startswith(b"VLA_REPLY "):
                return json.loads(line[10:])
            self.log.write(line)
            self.log.flush()
        raise RuntimeError(f"{self.kind} exited {self.process.poll()}, see {self.log.name}")

    def ready(self):
        meta = self.read()
        if meta["ready"] != self.kind:
            raise ValueError(meta)
        print("VLA_LOADED", meta, flush=True)
        return meta["sha256"]

    def infer(self, rgb, **message):
        if rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8:
            raise ValueError("Формат RGB")
        data = rgb.tobytes()
        self.process.stdin.write(json.dumps(message, allow_nan=False).encode() + b"\n")
        self.process.stdin.write(data)
        self.process.stdin.flush()
        reply = self.read()
        if sha256(data).hexdigest() != reply["rgb_sha256"]:
            raise ValueError("Нарушена синхронизация кадра")
        return reply

    def close(self):
        if self.process.poll() is None:
            self.process.stdin.close()
            try:
                self.process.wait(20)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                self.process.wait(10)
        self.log.close()


def add_wrist(cfg, setup):
    if "drives" in setup:
        for actuator in cfg.scene.robot.actuators.values():
            for prop, key in (
                ("stiffness", "stiffness"),
                ("damping", "damping"),
                ("velocity_limit_sim", "velocity"),
            ):
                values = dict(zip(JOINTS, setup["drives"][key], strict=True))
                setattr(actuator, prop, {j: values[j] for j in actuator.joint_names_expr})
        if "effort" in setup["drives"]:
            limits = dict(zip(JOINTS, setup["drives"]["effort"], strict=True))
            for actuator in cfg.scene.robot.actuators.values():
                actuator.effort_limit_sim = {j: limits[j] for j in actuator.joint_names_expr}
    cfg.scene.light.spawn.intensity = setup["light_intensity"]
    cam = cfg.scene.front.copy()
    cfg.scene.wrist = cam
    cam.prim_path = "{ENV_REGEX_NS}/Robot/gripper/wrist_camera"
    wrist = setup["wrist"]
    cam.offset.pos = tuple(wrist["position"])
    cam.offset.rot = tuple(wrist["rotation_opengl_wxyz"])
    cam.offset.convention = "opengl"
    cam.width, cam.height = 640, 480
    cam.update_period = 1 / 30
    cam.spawn.focal_length = cam.spawn.horizontal_aperture / (
        2 * math.tan(math.radians(wrist["horizontal_fov_deg"]) / 2)
    )
    cam.spawn.vertical_aperture = cam.spawn.horizontal_aperture * 0.75


def wrist_rgb(env):
    return env.scene["wrist"].data.output["rgb"][0].detach().cpu().numpy().copy()


def reset_joints(env, q):
    robot = env.scene["robot"]
    if list(robot.joint_names) != list(JOINTS):
        raise ValueError(robot.joint_names)
    pos = torch.tensor(q[None], device=env.device, dtype=torch.float32)
    robot.write_joint_state_to_sim(pos, torch.zeros_like(pos))
    robot.set_joint_position_target(pos)


def reset_for_search(ep, workcell, setup, index):
    from isaaclab.utils.math import quat_mul

    env = ep.env
    env.reset()
    cube = env.scene["cube"]
    x, y, yaw = setup["reset_xy_yaw"][index]
    pose = cube.data.root_state_w[:, :7].clone()
    pose[:, 0] += x - workcell["figure_center_xyz_m"][0]
    pose[:, 1] += y - workcell["figure_center_xyz_m"][1]
    rot = pose.new_tensor([[np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]])
    pose[:, 3:] = quat_mul(rot, pose[:, 3:])
    cube.write_root_pose_to_sim(pose)
    cube.write_root_velocity_to_sim(torch.zeros((1, 6), device=env.device))
    home = np.deg2rad([setup["scan_pan_deg"][0], *setup["scan_remaining_deg"]])
    reset_joints(env, home)
    for _ in range(40):
        ep.step(home, record=False)
    return home


def probe(env, folder, workcell, setup):
    ep = Episode(env, folder, workcell["task_instruction"])
    report = []
    for index in range(len(setup["reset_xy_yaw"])):
        reset_for_search(ep, workcell, setup, index)
        for i, pan in enumerate(setup["scan_pan_deg"]):
            q = np.deg2rad([pan, *setup["scan_remaining_deg"]])
            reset_joints(env, q)
            for _ in range(7):
                ep.step(q, record=False)
            frame = wrist_rgb(env)
            Image.fromarray(frame).save(folder / f"wrist-{index}-{i}.png")
            Image.fromarray(ep.frame()).save(folder / f"side-{index}-{i}.png")
            report.append([index, i, ep.state().tolist()])
            print("VLA_PROBE", index, i, np.rad2deg(ep.state()).round(1), flush=True)
    (folder / "probe.json").write_text(json.dumps(report), encoding="utf8")


def dump(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


def measure(env, corners, workcell, *, footprint=False):
    # Данные привилегированного наблюдателя используются только для отчёта и критерия завершения.
    from run_leisaac_pick_place import cube_corners_in_env, cube_placed

    p = cube_corners_in_env(env, corners)[0].cpu().numpy()
    goal = workcell["goal_center_xy_m"]
    table = workcell["table_surface_z_m"]
    placed = cube_placed(env, corners, goal, workcell["goal_size_xy_m"], table)
    center = (p.min(0) + p.max(0)) / 2
    if not np.isfinite(p).all():
        raise ValueError("Повреждённое состояние объекта")
    extra = {}
    if footprint:
        from src.rabbit_placement import overlap
        from run_leisaac_pick_place import HEIGHT_TOLERANCE_M

        body = env.scene["cube"].data
        resting = (
            abs(float(p[:, 2].min()) - table) <= HEIGHT_TOLERANCE_M
            and float(body.root_lin_vel_w[0].norm()) < 0.025
            and float(body.root_ang_vel_w[0].norm()) < 0.5
        )
        extra = dict(overlap_mm2=overlap(p, goal, workcell["goal_size_xy_m"]), resting=resting)
    return dict(
        placed=bool(placed[0].item()),
        center_m=center.tolist(),
        **extra,
        bottom_mm=round((float(p[:, 2].min()) - table) * 1000, 3),
        distance_mm=round(float(np.linalg.norm(center[:2] - goal)) * 1000, 3),
    )


def physics_only(env, target):
    """Профилировочный прогон между наблюдениями. Те же четыре подшага и приводы без рендера."""
    action = torch.as_tensor(target[None], device=env.device, dtype=torch.float32)
    env.action_manager.process_action(action)
    for _ in range(env.cfg.decimation):
        env._sim_step_counter += 1
        env.action_manager.apply_action()
        env.scene.write_data_to_sim()
        env.sim.step(render=False)
        env.scene.update(dt=env.physics_dt)
    env.episode_length_buf += 1
    env.common_step_counter += 1


def run_one(env, workcell, corners, setup, config, directory, index, seed, detector, policy, model):
    from src.rabbit_sim import state_for_policy, MotionPlan, stations

    directory.mkdir()
    ep = Episode(env, directory, workcell["task_instruction"])
    command = reset_for_search(ep, workcell, setup, index)
    poses = stations(setup)
    gate = Search(config, poses, 0.0)
    step_count = 0
    stable = 0
    verdict = "timeout"
    decision = None
    yolo_calls, queries = [], []
    actions = []
    samples = []
    start = perf_counter()
    fps = config["policy"]["control_hz"]
    horizon = config["policy"]["actions_per_replan"]
    limits = model.limits
    assist = setup.get("assist")
    fast = bool(assist and assist.get("fast"))
    correction = {}
    if not math.isclose(1 / env.step_dt, fps):
        raise ValueError("Частота модели и симулятора различна")
    print("VLA_START", directory.name, seed, flush=True)
    with (
        (directory / "wrist.rgb").open("wb") as wf,
        (directory / "side.rgb").open("wb") as sf,
        (directory / "trajectory.jsonl").open("w", encoding="utf8") as log,
    ):

        def capture():
            rgb, side = wrist_rgb(env), ep.frame()
            w, h = workcell["camera_resolution"]
            if (
                side.shape != (h, w, 3)
                or rgb.shape != (480, 640, 3)
                or side.dtype != np.uint8
                or rgb.dtype != np.uint8
            ):
                raise ValueError("Неверная форма кадра")
            return rgb, side, ep.state()

        def advance(obs, target, phase, **detail):
            rgb, side, state = obs
            frame = len(samples)
            measure_now = measure(env, corners, workcell, footprint=phase == "retreat")
            item = dict(
                frame=frame,
                t=frame / fps,
                phase=phase,
                q_rad=state.tolist(),
                target_rad=target.tolist(),
                state=state_for_policy(state, setup).tolist(),
                **detail,
                **measure_now,
            )
            if rgb is not None:
                wf.write(rgb.tobytes())
                sf.write(side.tobytes())
            log.write(json.dumps(item, allow_nan=False, separators=(",", ":")) + "\n")
            samples.append(item)
            if frame % 60 == 0:
                log.flush()
                print(
                    "VLA_FRAME",
                    index + 1,
                    frame,
                    phase,
                    np.round(item["state"], 1).tolist(),
                    "bottom_mm",
                    item["bottom_mm"],
                    flush=True,
                )
            if rgb is None:
                physics_only(env, target)
            else:
                ep.step(target, record=False)
            return measure_now["placed"]

        def scan(target, phase):
            obs = capture()
            now = len(samples) * 1000 / fps
            pred = detector.infer(obs[0])
            yolo_calls.append(pred["ms"])
            hits = [Detection("flora_rabbit", float(b[4]), tuple(b[:4])) for b in pred["boxes"]]
            idx = gate.index
            if phase == "verify":
                pose_ok = bool(np.max(np.abs(np.rad2deg(obs[2] - target))) < 4)
                gate.observe(now, now, now, hits, image_size=(640, 480), pose_ok=pose_ok)
            else:
                gate.tick(now)
            info = dict(
                station=idx,
                boxes=pred["boxes"],
                confirmations=len(gate.history),
                yolo_ms=pred["ms"],
                yolo_rgb_sha256=pred["rgb_sha256"],
            )
            if gate.phase == "HANDOFF":
                return obs, info
            advance(obs, target, phase, **info)
            return None

        for station, at in enumerate(poses):
            if gate.phase != "MOVE" or station != gate.index:
                break
            steps = max(1, math.ceil(np.max(np.abs(np.rad2deg(at - command))) / 0.70))
            if station:
                for alpha in np.linspace(0.0, 1.0, steps + 1)[1:]:
                    smooth = alpha * alpha * (3 - 2 * alpha)
                    scan(command + smooth * (at - command), "move")
            command = at
            for _ in range(6):
                scan(command, "settle")
            if gate.phase == "STOP":
                break
            gate.settled(station, (len(samples) - 1) * 1000 / fps)
            while gate.phase == "VERIFY":
                decision = scan(command, "verify")
            print("VLA_SCAN", index + 1, station, gate.phase, gate.reason, flush=True)
            if gate.phase in ("STOP", "HANDOFF"):
                break

        handoff = None
        if decision is None:
            verdict = gate.reason or "no_handoff"
        else:
            handoff = len(samples)
            obs, info = decision
            plan = MotionPlan(setup, limits, command)
            print("VLA_HANDOFF", index + 1, handoff, info["boxes"], flush=True)
            approach = assist["vla_steps"] if assist else setup["policy_steps"]
            while step_count < approach:
                if step_count:
                    obs, info = capture(), {}
                if not actions:
                    request = {"state": state_for_policy(obs[2], setup).tolist()}
                    if not queries:
                        request["seed"] = seed
                    reply = policy.infer(obs[0], **request)
                    if step_count == 0 and reply["rgb_sha256"] != info["yolo_rgb_sha256"]:
                        raise ValueError("VLA получила другой кадр при переключении")
                    actions = list(
                        zip(reply["actions"][:horizon], plan.block(reply["actions"], horizon))
                    )
                    queries.append({"frame": len(samples), **request, **reply})
                raw, (command, clipped, limited) = actions.pop(0)
                placed = advance(
                    obs,
                    command,
                    "policy",
                    raw_action=raw,
                    chunk=len(queries) - 1,
                    clipped=clipped,
                    limited=limited,
                    **info,
                )
                step_count += 1
                stable = stable + 1 if placed else 0
                if not assist and stable >= setup["stable_placement_steps"]:
                    verdict = "placed"
                    break
            if assist:
                from src.rabbit_placement import estimate, waypoints, trajectory

                view, details = decision
                box = max(details["boxes"], key=lambda b: b[4])
                try:
                    pose = estimate(
                        model, view[2], view[0], box, setup["wrist"], workcell["table_surface_z_m"]
                    )
                    correction["estimate"] = pose
                    phases = waypoints(
                        model,
                        command,
                        pose,
                        workcell["table_surface_z_m"],
                        workcell["goal_center_xy_m"],
                        assist,
                    )
                except ValueError as exc:
                    verdict = "planner_error"
                    correction["error"] = str(exc)
                else:
                    planned = list(
                        trajectory(
                            command,
                            phases,
                            setup["motion"]["speed_deg"],
                            setup["motion"]["acceleration_deg"],
                        )
                    )
                    for i, (phase, target) in enumerate(planned):
                        if len(samples) - handoff >= setup["policy_steps"]:
                            break
                        if not (
                            np.isfinite(target).all()
                            and (target >= limits[:, 0]).all()
                            and (target <= limits[:, 1]).all()
                        ):
                            raise ValueError("Команда за пределами симулятора")
                        cmd_obs = (None, None, ep.state()) if fast else capture()
                        advance(cmd_obs, target, phase)
                        if i + 1 == len(planned) or planned[i + 1][0] != phase:
                            print(
                                "PLACE_PHASE",
                                index + 1,
                                phase,
                                np.round(samples[-1]["center_m"], 4),
                                samples[-1]["bottom_mm"],
                                round(float(cmd_obs[2][-1]), 3),
                                flush=True,
                            )
                    correction["completed"] = len(samples) - handoff == len(planned) + step_count
        final = measure(env, corners, workcell, footprint=bool(assist))
        if assist and correction.get("completed"):
            tail = samples[-setup["stable_placement_steps"] :] + [final]
            withdrew = (
                all(s["phase"] == "retreat" and s["q_rad"][5] > 0.8 for s in tail[:-1])
                and ep.state()[5] > 0.8
                and model.tcp(ep.state())[2] > workcell["table_surface_z_m"] + 0.055
            )
            lifted = max(t["bottom_mm"] for t in samples if t["phase"] in ("lift", "transfer")) > 10
            stationary = all(t["resting"] for t in tail)
            strict = bool(withdrew and lifted and all(t["placed"] for t in tail))
            partial = bool(
                withdrew and lifted and stationary and all(t["overlap_mm2"] > 1e-6 for t in tail)
            )
            correction.update(
                released=bool(withdrew), transport_lift=lifted, strict=strict, intersection=partial
            )
            verdict = (
                "placed"
                if strict
                else "overlap"
                if partial
                else "no_lift"
                if not lifted
                else "not_released"
                if not withdrew
                else "unstable"
                if not stationary
                else "miss"
            )
        if verdict == "placed" and not final["placed"]:
            verdict = "unstable"
        print("VLA_END", index + 1, verdict, flush=True)
    dump(directory / "inference.json", queries)

    def med(v):
        return [round(float(x), 2) for x in np.percentile(v, [50, 95])] if v else None

    model_step = config["policy"].get("step", 7500)
    controller = f"YOLO26s -> SmolVLA {model_step}" + (" -> wrist RGB + IK" if assist else "")
    result = dict(
        id=directory.name,
        seed=seed,
        source="sim",
        controller=controller,
        task=workcell["task_instruction"],
        frames=len(samples),
        fps=fps,
        handoff=handoff,
        outcome=verdict,
        success=verdict in ("placed", "overlap"),
        search_reason=gate.reason,
        reset=setup["reset_xy_yaw"][index],
        duration_s=len(samples) / fps,
        initial=samples[0]["center_m"],
        final=final,
        max_bottom_mm=max(s["bottom_mm"] for s in samples),
        lifted_10mm=any(s["bottom_mm"] > 10 for s in samples),
        yolo_calls=len(yolo_calls),
        model_calls=len(queries),
        policy_steps=step_count,
        clipped_steps=sum(s.get("clipped", False) for s in samples),
        limited_steps=sum(s.get("limited", False) for s in samples),
        yolo_p50_p95_ms=med(yolo_calls[2:]),
        policy_p50_p95_ms=med([r["ms"] for r in queries[1:]]),
        wall_s=round(perf_counter() - start, 2),
    )
    if assist:
        result.update(correction=correction, full_video=not fast)
    dump(directory / "result.json", result)
    print("VLA_RESULT", json.dumps(result), flush=True)
    return result


def rollouts(env, args, workcell, corners, setup, folder):
    from contextlib import ExitStack

    config = json.loads((ROOT / "configs/rabbit_search.json").read_bytes())
    bundle = setup.get("policy_bundle")
    if bundle:
        config["policy"].update(
            checkpoint=bundle["checkpoint"], step=bundle["step"], variant=bundle["variant"]
        )
    if args.episodes > len(setup["reset_xy_yaw"]):
        raise ValueError("Не хватает начальных поз")
    model = SO101Kinematics()
    limits = model.limits
    with ExitStack() as stack:
        workers = {}
        for name in ("yolo", "policy"):
            workers[name] = LocalModel(name, folder, args.vla_setup if bundle else None)
            stack.callback(workers[name].close)
        hashes = {name: worker.ready() for name, worker in workers.items()}
        if bundle and hashes["policy"] != bundle["sha256"]:
            raise ValueError("Контрольная сумма политики отличается от профиля")
        manifest = dict(
            config=config,
            setup=setup,
            scene=workcell,
            model_sha256=hashes,
            joint_names=JOINTS,
            limits_rad=limits.tolist(),
            runs=[],
        )
        dump(folder / "run.json", manifest)
        for i in range(args.episodes):
            result = run_one(
                env,
                workcell,
                corners,
                setup,
                config,
                folder / f"episode-{i + 1:02d}",
                i,
                args.seed + i,
                workers["yolo"],
                workers["policy"],
                model,
            )
            manifest["runs"].append(result)
            dump(folder / "run.json", manifest)


@torch.inference_mode()
def run_vla(env, args, workcell, corners, setup):
    if "drives" in setup:
        robot = env.scene["robot"]
        for key, tensor in (
            ("stiffness", robot.data.joint_stiffness),
            ("damping", robot.data.joint_damping),
            ("velocity", robot.data.joint_vel_limits),
        ):
            np.testing.assert_allclose(tensor[0].cpu().numpy(), setup["drives"][key], atol=1e-5)
        if "effort" in setup["drives"]:
            np.testing.assert_allclose(
                robot.data.joint_effort_limits[0].cpu().numpy(),
                setup["drives"]["effort"],
                atol=1e-5,
            )
    folder = Path(tempfile.mkdtemp(prefix=args.task + "-", dir=ROOT / "outputs/sim"))
    print("VLA_OUTPUT", folder, flush=True)
    if args.task == "vla-probe":
        probe(env, folder, workcell, setup)
    else:
        rollouts(env, args, workcell, corners, setup, folder)
