"""Передача от реальной YOLO26s к SmolVLA. Вызывается только из real_ik_area --vla --run."""

from concurrent.futures import ThreadPoolExecutor
from copy import copy
from hashlib import sha256
import json
import subprocess
from time import perf_counter as clock, sleep

import cv2
import numpy as np

from real_ik_pilot import (
    ROOT,
    JOINTS,
    CELL,
    read,
    dump,
    insist,
    pose_check,
    action_for_sim,
    state_for_policy,
    limits_for_motion,
    motor_limits,
    check_tracking,
)
from real_rabbit_detect import reply
from src.rabbit_sim import MotionPlan

SETUP = "experiments/rabbit-real-v3-sim-v1/setup.json"
HZ = 30
HORIZON = 10


def check_drive_load(arm):
    # Follower.get проверяет величины по профилю всех шести осей на текущей шине.
    loads = abs(arm.get("Present_Load", False))
    flags = arm.get("Status", False)
    insist(not np.any(flags), f"Аварийный статус STS {flags}")
    return loads


class Policy:
    def __init__(self, stack, root):
        self.setup = read(SETUP)
        bundle = self.setup["policy_bundle"]
        self.pool = stack.enter_context(ThreadPoolExecutor(max_workers=1))
        log = stack.enter_context((root / "policy.log").open("xb"))
        cmd = [
            ROOT / ".cache/policy-env/Scripts/python.exe",
            "-B",
            "-X",
            "utf8",
            "-u",
            ROOT / "scripts/sim_rabbit_worker.py",
            "policy",
            "--vla-setup",
            ROOT / SETUP,
        ]
        print("LOADING SmolVLA", bundle["variant"], bundle["step"], flush=True)
        self.proc = subprocess.Popen(
            cmd,
            cwd=ROOT,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=log,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        stack.callback(self.close)
        insist(
            reply(self.proc) == dict(ready="policy", sha256=bundle["sha256"]),
            "Другая версия SmolVLA",
        )
        # Первая инициализация CUDA до подключения руки. На кадре передачи сбрасываем seed.
        self.infer(np.zeros((480, 640, 3), np.uint8), np.zeros(6), seed=0)
        dump(
            root / "policy.json",
            dict(
                source="real",
                profile=SETUP,
                model=bundle,
                task=CELL["task_instruction"],
                joints=list(JOINTS),
                hz=HZ,
                horizon=HORIZON,
                policy_steps=self.setup["policy_steps"],
                clock="perf_counter",
            ),
        )
        print("SMOLVLA_READY", bundle["step"], flush=True)

    def close(self):
        if self.proc.poll() is None:
            self.proc.terminate()
        self.proc.wait(timeout=10)
        self.proc.stdin.close()
        self.proc.stdout.close()

    def infer(self, bgr, state, seed=None):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).tobytes()
        msg = dict(state=state.tolist())
        if seed is not None:
            msg["seed"] = seed
        self.proc.stdin.write(json.dumps(msg, allow_nan=False).encode() + b"\n")
        self.proc.stdin.write(rgb)
        self.proc.stdin.flush()
        out = reply(self.proc)
        insist(out["rgb_sha256"] == sha256(rgb).hexdigest(), "Нарушена синхронизация RGB")
        actions = np.asarray(out["actions"], dtype=float)
        insist(
            actions.shape == (50, 6) and np.isfinite(actions).all(), "Некорректный ответ SmolVLA"
        )
        return out

    def run(self, s, image, handoff):
        arm, win = s.arm, s.win
        model = copy(s.m)
        model.limits = motor_limits(s.cal, self.setup)

        def geom(u):
            return action_for_sim(u, self.setup)

        total = self.setup["policy_steps"]
        seed = self.setup["sampling"]["seed"]
        s.log(
            "vla_load_limits",
            joints=list(JOINTS),
            source="Overload_Torque",
            present_load_raw=arm.thermal_profile["load_raw"],
            checked_joints=list(JOINTS),
        )
        previous = arm.get("Goal_Position")
        smoother = MotionPlan(self.setup, model.limits, geom(previous))
        last_frame, last_command, last_check = -1, 0.0, 0.0
        step = query = 0
        first = True
        queue = []
        started = clock()
        print("VLA_HANDOFF", handoff["index"], flush=True)
        with (
            (s.root / "queries.jsonl").open("x", encoding="utf8", buffering=1) as queries,
            (s.root / "steps.jsonl").open("x", encoding="utf8", buffering=1) as steps,
            (s.root / "wrist.bgr").open("xb") as video,
        ):
            while step < total:
                i, stamp, img = s.cam.sample
                now = clock()
                insist(now - stamp < 0.14, "Устарел кадр")
                insist(now - started < 900.0, "Тайм-аут оператора")
                held = win.show(img, f"SmolVLA  ·  {step}/{total}")
                if now - last_check > 0.25:
                    arm.inspect()
                    last_check = clock()
                if not held:
                    # Не продолжать старый прогноз после паузы.
                    queue.clear()
                    smoother = None
                    sleep(0.005)
                    continue
                if i == last_frame or now - last_command < 1 / HZ - 0.010:
                    sleep(0.001)
                    continue
                if smoother is None:
                    previous = arm.get("Goal_Position")
                    smoother = MotionPlan(self.setup, model.limits, geom(previous))
                if not queue:
                    if first:
                        idx, frame, x = handoff["index"], image, np.array(handoff["state"])
                        insist(
                            now - handoff["observed_at"] < 0.5,
                            "Кадр передачи устарел, повторите поиск",
                        )
                    else:
                        idx, frame, x = i, img, arm.get()
                    request = self.pool.submit(self.infer, frame, x, seed if first else None)
                    pending = clock()
                    paused = False
                    while not request.done():
                        _, ts, current = s.cam.sample
                        insist(clock() - ts < 0.14, "Камера не обновляется")
                        insist(clock() - pending < 5.0, "Нет ответа SmolVLA")
                        if not win.show(current, f"SmolVLA  ·  прогноз {query + 1}"):
                            paused = True
                        sleep(0.003)
                    out = request.result()
                    if first:
                        insist(
                            out["rgb_sha256"] == handoff["rgb_sha256"],
                            "Кадры YOLO и SmolVLA различаются",
                        )
                    first = False
                    query += 1
                    queries.write(
                        json.dumps(
                            dict(
                                query=query,
                                frame=idx,
                                step=step,
                                state=x.tolist(),
                                paused=paused,
                                **out,
                            ),
                            allow_nan=False,
                        )
                        + "\n"
                    )
                    if paused or not win.held():
                        smoother = None
                        continue
                    insist(clock() - pending < 0.5, "Прогноз SmolVLA устарел")
                    targets = smoother.block(out["actions"], min(HORIZON, total - step))
                    queue = list(zip(out["actions"], targets))
                    continue
                x = arm.get()
                raw, (q, clipped, smoothed) = queue[0]
                u = state_for_policy(q, self.setup)
                x = check_tracking(arm, x, previous, limits_for_motion(True))
                pose_check(model, geom(x), 0.010, measured=True)
                pose_check(model, q, 0.010)
                pose_check(model, geom(x + (u - previous)), 0.010, measured=True)
                loads = check_drive_load(arm)
                delay = last_command + 1 / HZ - clock()
                if delay > 0:
                    sleep(delay)
                if not win.held():
                    queue.clear()
                    smoother = None
                    continue
                t = clock()
                insist(t - stamp < 0.09, "Задержка камеры")
                arm.bus.sync_write("Goal_Position", dict(zip(JOINTS, u.tolist(), strict=True)))
                last_frame, last_command, previous = i, t, u
                queue.pop(0)
                video.write(img.tobytes())
                steps.write(
                    json.dumps(
                        dict(
                            step=step,
                            query=query,
                            time=t - started,
                            cam_time=stamp - started,
                            cam_index=i,
                            state=x.tolist(),
                            raw_action=raw,
                            action=u.tolist(),
                            clipped=clipped,
                            smoothed=smoothed,
                            loads=loads.tolist(),
                        ),
                        allow_nan=False,
                    )
                    + "\n"
                )
                step += 1
                if step % 30 == 0:
                    print("VLA", step, "of", total, flush=True)
        cv2.imwrite(str(s.root / "after.png"), s.cam.sample[2])
        return f"SmolVLA · выполнено {step} команд"
