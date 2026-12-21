"""Ручная привязка leader к уже удерживаемой позе follower без скачка при старте."""

import argparse
from contextlib import ExitStack
from time import monotonic, sleep
import hashlib
import json
import numpy as np
from real_ik_pilot import Follower, JOINTS, ROOT, OUT, read, insist, calibration_bounds
from src.real_ik_health import check_calibrated
import tempfile
from pathlib import Path


def step(goal, previous, leader, bounds, dt):
    change = leader - previous
    insist(np.isfinite(change).all() and max(abs(change)) < 12, "Скачок показания ведущей руки")
    speed = np.array([22.0, 15.0, 20.0, 25.0, 32.0, 35.0]) * min(dt, 0.035)
    return np.clip(goal + np.clip(change, -speed, speed), *bounds)


def enable_here(arm, bounds, confirmed):
    arm.inspect(expect_torque=False)
    insist(np.all(arm.get("Status", False) == 0), "Ошибка привода")
    x = arm.get()
    insist(np.all((x >= bounds[0]) & (x <= bounds[1])), "Поза за границами телеуправления")
    raw = arm.get("Present_Position", False)
    sleep(0.06)
    insist(
        max(abs(arm.get("Present_Position", False) - raw)) <= 2 and confirmed(),
        "Проверьте неподвижность руки",
    )
    arm.bus.sync_write(
        "Goal_Position", dict(zip(JOINTS, raw.astype(int).tolist(), strict=True)), normalize=False
    )
    # На этом стенде запись Goal_Position сама включает удержание.
    arm.inspect()
    insist(
        np.array_equal(arm.get("Goal_Position", False), raw)
        and max(abs(arm.get("Present_Position", False) - raw)) <= 2,
        "Цели не совпали",
    )
    print("HOLD", arm.get(), flush=True)


def run():
    import tkinter as tk
    from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig
    from serial.tools import list_ports

    c = read("configs/hardware.local.json")["leader"]
    d = ROOT / "outputs/calibration/leader"
    insist(
        any(
            p.device == c["port"] and p.serial_number == "5B42134644" for p in list_ports.comports()
        ),
        "Порт leader",
    )
    insist(
        hashlib.sha256((d / (c["id"] + ".json")).read_bytes()).hexdigest()
        == read("configs/sim_real_alignment.json")["real_calibrations"]["leader"][
            "calibration_sha256"
        ],
        "Калибровка leader",
    )
    leader = SO101Leader(
        SO101LeaderConfig(port=c["port"], id=c["id"], calibration_dir=d, use_degrees=True)
    )
    root = Path(tempfile.mkdtemp(prefix="teleop-relative-", dir=OUT))
    print("OUTPUT", root, flush=True)
    with ExitStack() as stack:
        leader.bus.connect()
        stack.callback(leader.bus.disconnect, disable_torque=False)
        check_calibrated(leader.bus, JOINTS, leader.calibration)
        insist(
            tuple(leader.bus.motors) == JOINTS
            and not any(leader.bus.sync_read("Torque_Enable", normalize=False).values()),
            "Проверьте leader",
        )

        def sample():
            obs = leader.bus.sync_read("Present_Position", num_retry=1)
            return np.array([obs[j] for j in JOINTS], float)

        arm = Follower(monitor=root / "health.jsonl")
        arm.bus.connect()
        stack.callback(arm.bus.disconnect, disable_torque=False)
        arm.connect_monitor()
        holding = bool(np.all(arm.get("Torque_Enable", False) == 1))
        arm.inspect(expect_torque=holding)
        log = stack.enter_context((root / "steps.jsonl").open("x", encoding="utf8", buffering=1))
        cal = arm.robot.calibration
        bounds = calibration_bounds(cal, JOINTS)
        w = tk.Tk()
        stack.callback(w.destroy)
        w.title("SO-101 / TELEOP")
        w.attributes("-topmost", True)
        w.configure(bg="#102033", padx=16, pady=16)
        active = closed = False
        previous = None

        def toggle():
            nonlocal active, previous
            active = not active
            previous = None

        def pause(*_):
            nonlocal active, previous
            active = False
            previous = None

        def finish(*_):
            nonlocal closed
            closed = True
            pause()

        w.protocol("WM_DELETE_WINDOW", finish)
        w.bind("<Escape>", finish)
        w.bind("<space>", pause)
        label = tk.Label(w, bg="#102033", fg="white", font=("Segoe UI", 15, "bold"))
        label.pack()
        tk.Label(
            w,
            text="Возьмите ведущую руку и нажмите Старт.\nДвижения от текущей позы. Пауза для смены хвата.\nПробел — пауза. Esc — выход с удержанием.",
            bg="#102033",
            fg="#98ebdc",
            font=("Segoe UI", 12),
        ).pack(pady=12)
        button = tk.Button(
            w, command=toggle, takefocus=False, font=("Segoe UI", 15, "bold"), width=36
        )
        button.pack(fill="x")
        w.update()
        w.lift()
        w.focus_force()
        t = check = display = 0.0
        mode = None
        goal = arm.get("Goal_Position")
        print("READY", goal, sample(), flush=True)
        while not closed:
            w.update()
            if closed:
                break
            now = monotonic()
            if active and (
                w.focus_displayof() is None or (previous is not None and now - t > 0.15)
            ):
                pause()
            if now - check > (0.35 if active else 1.0):
                temp, volts = arm.inspect(expect_torque=holding)
                check = now
            if mode != active or now - display > 0.2:
                if mode != active:
                    print("ACTIVE" if active else "PAUSED", flush=True)
                    button.config(
                        text="ПАУЗА"
                        if active
                        else (
                            "СТАРТ  ·  Зона свободна"
                            if holding
                            else "Зона свободна · Удержание и старт"
                        ),
                        bg="#ff987e" if active else "#66e4bc",
                    )
                label.config(
                    text=("TELEOP  ·  управление" if active else "TELEOP  ·  пауза")
                    + f"    {int(temp[1])} °C"
                )
                display = now
                mode = active
            if not active:
                sleep(0.012)
                continue
            if now - t < 0.016:
                sleep(0.001)
                continue
            pos = sample()
            x = arm.get()
            if previous is None:
                if not holding:

                    def confirmed():
                        w.update()
                        return active and not closed and w.focus_displayof() is not None

                    enable_here(arm, bounds, confirmed)
                    holding = True
                    pos = sample()
                goal = arm.get("Goal_Position")
                previous = pos
                t = monotonic()
                print("BOUND", goal, previous, flush=True)
                continue
            loads = abs(arm.get("Present_Load", False))
            u = step(goal, previous, pos, bounds, now - t)
            if (loads[5] >= 180 or x[5] - goal[5] > 2.5) and u[5] < goal[5]:
                u[5] = goal[5]
            previous = pos
            t = now
            error = abs(u - x)
            if np.any(error > [6, 9.8, 6, 6, 6, 15]):
                x = arm.health.sample("Present_Position", True, recheck_pose=True)
                error = abs(u - x)
            if np.any(error > [6, 9.8, 6, 6, 6, 15]):
                print("PAUSE", error, loads, flush=True)
                pause()
                continue
            w.update()
            if (
                not active
                or closed
                or previous is None
                or w.focus_displayof() is None
                or monotonic() - now > 0.08
            ):
                pause()
                continue
            cmd = {k: float(u[i]) for i, k in enumerate(JOINTS) if abs(goal[i] - u[i]) > 1.0e-5}
            if cmd:
                arm.bus.sync_write("Goal_Position", cmd)
                goal = u
            log.write(
                json.dumps(
                    dict(
                        t=now,
                        leader=pos.tolist(),
                        state=x.tolist(),
                        action=goal.tolist(),
                        loads=loads.tolist(),
                        sent=list(cmd),
                    )
                )
                + "\n"
            )
        print("HELD", arm.get(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true")
    if parser.parse_args().run:
        try:
            run()
        except (RuntimeError, OSError, ValueError) as exc:
            raise SystemExit(f"Телеоп остановлен · {exc}") from None
