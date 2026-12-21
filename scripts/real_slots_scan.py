"""Подготовка и обзор девяти ракурсов внутри единого запуска real_slots.py."""

import json
import subprocess
from time import perf_counter as clock, sleep
from types import SimpleNamespace

import cv2
import numpy as np
import real_ik_area as a
from real_ik_pilot import calibration_bounds, check_view_links
from real_slots_plan import station_path
from teleop_relative import enable_here
from src.simv4_wrist import stations


def fresh_session(stack, root, *, idle=False):
    arm = a.Follower(monitor=root / "health.jsonl")
    arm.bus.connect()
    stack.callback(arm.bus.disconnect, disable_torque=False)
    arm.connect_monitor()
    enabled = arm.get("Torque_Enable", False)
    a.insist(
        np.all(enabled == 1) or (idle and np.all(enabled == 0)),
        "Нужно однородное удержание всех осей",
    )
    held = bool(np.all(enabled == 1))
    arm.inspect(expect_torque=held)
    cal = arm.robot.calibration
    m = a.bind_motor_limits(a.SO101Kinematics(), cal)
    cam = stack.enter_context(a.Camera())
    win = a.Window("space")
    stack.callback(win.win.destroy)
    win.win.title("SO-101 / slots-4")

    def log(event, **kwargs):
        with (root / "events.jsonl").open("a", encoding="utf8") as f:
            f.write(
                json.dumps(
                    dict(t=clock(), event=event, trial=1, **kwargs),
                    allow_nan=False,
                    ensure_ascii=False,
                )
                + "\n"
            )

    s = SimpleNamespace(
        m=m,
        cam=cam,
        win=win,
        arm=arm,
        root=root,
        log=log,
        n=1,
        label="slots-4 · ",
        cal=cal,
        auto_once=False,
        return_button=False,
        pilot=False,
        held=held,
    )
    log("connected", holding=held, profile=arm.thermal_profile, calibration=arm.digest)
    return s


def permission(s, button, title):
    s.win.checkpoint(button)
    t0 = clock()
    check = 0.0
    while True:
        _, t, img = s.cam.sample
        a.insist(0 <= clock() - t < 0.14 and clock() - t0 < 300, "Истекло время или нет камеры")
        if clock() - check > 0.4:
            s.arm.inspect(expect_torque=s.held)
            check = clock()
        if s.win.show(img, title):
            return
        sleep(0.007)


def prepare(s):
    arm = s.arm
    x = arm.get()
    initial = arm.get("Goal_Position") if s.held else x.copy()
    a.insist(abs(arm.get("Present_Load", False)[5]) < 150, "Проверьте, что захват пуст")
    a.plan_view(s.m, initial, x, s.cal)
    permission(
        s,
        "Захват пуст · Начать обзор и перенос"
        if s.held
        else "Зона свободна · Удержание здесь, обзор и перенос",
        "slots-4  ·  Старт из текущей позы",
    )
    if not s.held:

        def confirmed():
            s.win.win.update()
            return (
                s.win.held()
                and clock() - s.cam.sample[1] < 0.12
                and max(abs(arm.get() - x)) < 0.4
                and s.win.held()
            )

        a.insist(max(abs(arm.get() - x)) < 0.4 and s.win.held(), "Поза изменилась перед включением")
        enable_here(arm, calibration_bounds(s.cal, a.JOINTS), confirmed)
        s.held = True
        s.log("hold_here", measured=arm.get().tolist(), goal=arm.get("Goal_Position").tolist())
    arm.inspect()
    g = arm.get("Goal_Position")
    measured = arm.get()
    a.insist(
        max(abs(measured - x)) < 1.5 and abs(arm.get("Present_Load", False)[5]) < 150,
        "Положение изменилось до старта",
    )
    ph, path = a.plan_view(s.m, g, measured, s.cal)
    if path:
        a.play(s, "overview", g, ph, path, view_start=measured)


def detector(stack, root):
    cmd = [
        a.ROOT / ".cache/yolo-env/Scripts/python.exe",
        "-B",
        "-X",
        "utf8",
        "-u",
        a.ROOT / "scripts/sim_rabbit_worker.py",
        "yolo",
    ]
    log = stack.enter_context((root / "yolo.log").open("xb"))
    p = stack.enter_context(
        subprocess.Popen(
            cmd,
            cwd=a.ROOT,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=log,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
    )
    stack.callback(p.stdin.close)
    sha = a.read(a.CFG["detector"]["inference_profile"])["sha256"]
    a.insist(a.reply(p) == dict(ready="yolo", sha256=sha), "Другая версия YOLO")
    a.detect(p, np.zeros((480, 640, 3), np.uint8))
    return p, sha


def scan(s, proc, sha):
    seen = []
    s.square = None
    for i in range(len(stations())):
        s.label = f"slots-4 · {i + 1}/9 · "
        g = s.arm.get("Goal_Position")
        ph, path, info = station_path(s.m, g, i, s.cal)
        a.play(s, "scan", g, ph, path)
        folder = s.root / f"station-{i + 1:02}"
        folder.mkdir()
        obs, hint = a.observe(s.m, s.arm, s.cam, proc, folder, s.win, s.label, sha)
        if i == 4:
            _, t, img = s.cam.sample
            x = s.arm.get()
            a.insist(clock() - t < 0.12, "Устарел ракурс квадрата")
            s.square = (img.copy(), x)
        s.log(
            "seen",
            folder=folder.name,
            obs=obs,
            station=info,
            hint=None if hint is None else hint.tolist(),
        )
        if obs:
            seen.append(dict(station=i + 1, **obs))
    x = s.arm.get()
    s.arm.inspect()
    target = a.act(stations()[-1])
    a.insist(
        max(abs(s.arm.get("Goal_Position") - target)) < 0.16 and max(abs(x - target)) < 4.5,
        "Последняя станция не подтверждена",
    )
    check_view_links(s.m, a.geom(x))
    idx, t, img = s.cam.sample
    a.insist(clock() - t < 0.12, "Кадр устарел")
    a.insist(cv2.imwrite(str(s.root / "handoff.png"), img), "Не удалось сохранить кадр передачи")
    info = dict(
        schema=1,
        source="real",
        checkpoint="slots-4",
        joints=list(a.JOINTS),
        calibration=s.arm.digest,
        vision="real_yolo_and_contour",
        goal_mm=a.IK["measured_goal_mm"],
        observations=seen,
        detector=sha,
        frame=idx,
        observed=t,
        actual=x.tolist(),
        target=target.tolist(),
    )
    s.handoff = img.copy()
    a.dump(s.root / "scan.json", info)
    s.log("scan_complete", observations=len(seen))
    print("SCAN_COMPLETE", len(seen), s.root, flush=True)
    return info
