"""Три попытки с общей камерой, YOLO и окном. Без --run только расчёт."""

import argparse
from contextlib import ExitStack
import subprocess
import tempfile
from types import SimpleNamespace
from time import perf_counter as monotonic, sleep
from pathlib import Path
import json
import cv2
import numpy as np
from scipy.optimize import least_squares
from real_ik_pilot import (
    OUT,
    ROOT,
    PROFILE,
    CELL,
    VIEW,
    PICK_VIEW,
    IK,
    TABLE,
    JOINTS,
    bind_motor_limits,
    SO101Kinematics,
    ViewRequested,
    MAT,
    MAT_CENTER,
    MAT_AXES,
    MAT_HALF,
    execute,
    build,
    pose_check,
    edges,
    Camera,
    Follower,
    Window,
    read,
    dump,
    insist,
    waypoints,
    action_for_sim,
    state_for_policy,
    short_return,
    miss_phases,
    verified_return,
    limits_for_motion,
    motion_settings,
)
from real_rabbit_detect import CFG, reply, detect, Detection, Search
from src.real_rabbit_pose import white_rabbit, ground
from check_far_ik import fixed_wrist
from real_ik_slide import slide
from real_ik_return import (
    plan_view,
    at_view,
    check_start,
    view_start_model,
    check_unfold,
    LiftOff,
    ElbowLift,
)

CAM = PROFILE["wrist"]
# Передача SmolVLA требует центра кадра. Для IK восстанавливаем координаты
# по всей калиброванной картинке, включая левую часть при пределе поворота обзора.
IK_SEARCH = dict(CFG, gate=dict(CFG["gate"], roi_xyxy=[0, 0, *CFG["gate"]["image_size"]]))


def rad(v):
    return np.deg2rad(v)


def act(q):
    return state_for_policy(q, PROFILE)


def geom(u):
    return action_for_sim(u, PROFILE)


# Сначала две основные дуги, затем дальняя. Все переходы проверяются по дискретным командам.
VIEWS = [[-14, -12, -4, 91, 0, 28]]
VIEWS += [[-32, -7, -12, 89, 0, 28]]
VIEWS += [[p, -12, -4, 91, 0, 28] for p in (-27, -4, 10, 24)]
VIEWS += [[37, -42, 30, 89, 0, 28]]
VIEWS += [[p, -36, 24, 90, 0, 28] for p in (29, 10, -9, -28, -43)]
OUTER = [[p, 2, -29, 83, 0, 28] for p in (9, 20, 0, -11, -21)]
VIEWS += OUTER


def survey(m, goal, q, cal):
    insist(
        abs(q[0]) <= rad(46)
        and -49 <= np.rad2deg(q[1]) <= 6
        and abs(q[4]) < 0.01
        and rad(23) <= q[5] <= rad(29),
        "Вне области обзора",
    )
    phases = [("Обзор", q, 26, 10)]
    plan = build(m, goal, phases, cal)
    for _, u, p in plan:
        insist(p[:, 2].min() > 0.067, "Низкий обзор")
        pose_check(m, geom(u) + rad([0, 4, 2.5, 0, 0, 0]), 0.053, True)
    return phases, plan


def aim(m, xy):
    # Наводим левее пальцев с запасом к границе ROI.
    def solve(z):
        pan, a, b = z
        return rad([pan, a, b - a, 89, 0, 28])

    def err(z):
        offset = ground(m, solve(z), CAM, [[241, 239]], TABLE + 0.019)[0] - xy
        return np.r_[offset * 1000, (z[2] + 16) * 0.25, (z[1] + 14) * 0.05]

    sol = least_squares(err, [-10, -14, -16], bounds=([-45, -46, -24], [30, 4, -9]))
    initial = solve(sol.x)
    if np.linalg.norm(sol.fun[:2]) < 8:
        return initial

    def far_q(z):
        pan, a, b, wrist = z
        return rad([pan, a, b - a, wrist, 0, 28])

    def far_error(z):
        offset = ground(m, far_q(z), CAM, [[241, 239]], TABLE + 0.019)[0] - xy
        return np.r_[offset * 1000, (z[2] + 20) * 0.15, (z[1] + 4) * 0.08, (z[3] - 86) * 0.15]

    f = least_squares(far_error, [*sol.x, 89], bounds=([-46, -46, -30, 80], [38, 4, -9, 92]))
    return far_q(f.x) if np.linalg.norm(f.fun[:2]) < np.linalg.norm(sol.fun[:2]) else initial


def mat_center_ok(xy):
    return bool(np.all(np.abs(MAT_AXES @ (xy - MAT_CENTER)) <= MAT_HALF + 1e-8))


def pickup_center_ok(xy, *, area="mat"):
    """Область поиска и захвата. Пределы стенда проверяются отдельно для каждой позы."""
    point = np.asarray(xy, dtype=float)
    if point.shape != (2,) or not np.isfinite(point).all():
        return False
    return area == "visible" or (area == "mat" and mat_center_ok(point))


def at_goal(xy):
    return bool(
        np.all(
            np.abs(np.subtract(xy, np.array(IK["measured_goal_mm"]) * 0.001))
            <= np.array(CELL["goal_size_xy_m"]) * 0.5
        )
    )


def reframe(m, goal, row):
    """Повернуть камеру по азимуту, когда лапки близки к пальцу даже в ROI."""
    if (
        row.get("reject") != "possible_finger_occlusion"
        or row["status"] != "HANDOFF"
        or len(row["boxes"]) != 1
    ):
        return None
    x0, y0, x1, y1, conf, _ = row["boxes"][0]
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    if conf < 0.70 or not 238 <= cx <= 360 or x1 - x0 > 265:
        return None
    try:
        old, new = ground(m, geom(row["state"]), CAM, [[cx, cy], [232.0, cy]], TABLE + 0.019)
    except ValueError:
        return None
    delta = np.arctan2(new[1], new[0]) - np.arctan2(old[1], old[0])
    q = geom(goal)
    if not rad(0.5) < delta < rad(14) or abs(q[0] + delta) > rad(46):
        return None
    q[0] += delta
    return q


def capture(m, goal, obs, cal, *, area="mat"):
    insist(
        pickup_center_ok(obs["xy"], area=area),
        "Центр за пределами коврика"
        if area == "mat"
        else "Недопустимая область или координаты захвата",
    )
    insist(not at_goal(obs["xy"]), "Уже у квадрата")
    try:
        return vertical(m, goal, obs, cal)
    except (ValueError, RuntimeError) as primary:
        errors = [str(primary)]
        for flex, height in (
            (89.0, 29),
            (92.0, 29),
            (85.0, 29),
            (92.0, 31),
            (89.0, 31),
            (78.0, 29),
            (70.0, 29),
            (64.0, 29),
            (55.0, 29),
        ):
            try:
                return angled(m, goal, obs, cal, flex, errors, height)
            except (ValueError, RuntimeError) as e:
                errors.append(str(e))
        raise ValueError("Не прошла проверка IK. " + " / ".join(errors)) from primary


def angled(m, goal, obs, cal, flex, errors, height=29):
    ref = read("configs/real_drop_reference.json")
    insist(
        ref["config"] == IK
        and tuple(ref["joints"]) == JOINTS
        and ref["calibration_sha256"]
        == read("configs/sim_real_alignment.json")["real_calibrations"]["follower"][
            "calibration_sha256"
        ],
        "Изменилась калибровка укладки",
    )
    a = obs["angle"]
    xy = np.array(obs["xy"])
    axis = np.array([np.cos(a), np.sin(a)])
    point = xy + np.array(IK["pickup_offset_mm"]) * 0.001 + IK["assist"]["cross_mm"] * 0.001 * axis
    above = fixed_wrist(m, geom(goal), point, a, 0.078, flex)
    pre = fixed_wrist(m, above, point, a, (height + 10) * 0.001, flex)
    low = fixed_wrist(m, pre, point, a, height * 0.001, flex)
    tilted = [
        float(np.rad2deg(np.arccos(np.clip(m.forward(q)["gripper"][2, 2], -1, 1))))
        for q in (above, pre, low)
    ]
    # При контакте в реальных проходах получали раскрытие 11–13% и высоту краёв 11–17 мм.
    # Контролируем высоту обоих краёв на самой фигурке вместо ограничения вылета или наклона.
    contact = edges(m, geom(np.r_[act(low)[:5], 12.0]))[[0, 3]]
    insist(contact[:, 2].max() <= 0.020, "Слишком высокий палец при смыкании")
    dest = dict(ref["endpoints"])
    closed = IK["assist"]["close_rad"]

    def jaw(q, v):
        return np.r_[q[:5], v]

    for opened in (0.55, 0.60, 0.66, 0.72, 0.76):
        p = edges(m, jaw(low, opened))
        lo, hi = (p[[0, 3], :2] - xy) @ axis
        margin = min(hi, -lo) * 1000 - obs["size_mm"][0] / 2
        if margin >= 3.0:
            break
    insist(margin >= 3.0, "Недостаточный зазор у фигурки")
    insist(p[[0, 3], 2].max() < 0.040, "Раскрытый палец выше фигурки")
    delta = edges(m, jaw(pre, opened)) - p
    insist(
        abs(delta[:, :2]).max() < 0.003 and 0.006 < delta[:, 2].min() and delta[:, 2].max() < 0.014,
        "Смещение при снижении",
    )
    phases = [
        ("align", jaw(above, opened), 92, 10),
        ("pregrasp", jaw(pre, opened), 90, 10),
        ("descend", jaw(low, opened), 55, 12),
        ("close", jaw(low, closed), 65, 11),
        ("lift", jaw(above, closed), 136, 10),
    ]
    # У дальней границы ограничиваем скорость подъёма плеча при повороте к квадрату.
    # По журналу pick-nge93bze / finish-e81sp4yj ориентир 18.4° за 245 тактов.
    transfer_ticks = max(164, int(np.ceil(abs(act(above)[1] - dest["transfer"][1]) * 245 / 18.4)))
    for n, t, h in [
        ("transfer", transfer_ticks, 12),
        ("lower", 40, 8),
        ("release", 28, 12),
        ("retreat", 99, 30),
    ]:
        phases.append((n, geom(dest[n]), t, h))
    plan = build(m, goal, phases, cal)
    recovery = build(m, act(phases[3][1]), miss_phases(phases), cal)
    insist(
        min(p[:, 2].min() for n, _, p in plan if n in ("align", "transfer")) > 0.048,
        "Низкий перенос",
    )
    opts = dict(
        IK["assist"],
        approach="tilted",
        wrist_deg=flex,
        tilt_deg=tilted,
        open_rad=opened,
        grasp_mm=height,
        margin_mm=float(margin),
        transfer_ticks=transfer_ticks,
        earlier_rejections=errors.copy(),
        drop_reference=ref["ref"],
    )
    return phases, plan, recovery, opts


def vertical(m, goal, obs, cal):
    center = np.array(obs["xy"]) + np.array(IK["pickup_offset_mm"]) * 0.001
    drop = np.array(IK["drop_mm"]) * 0.001
    insist(max(abs(drop * 1000 - IK["measured_goal_mm"])) < 32, "Вне цели")
    for height in (25, 27, 29):
        opts = dict(IK["assist"], grasp_mm=height)

        def path(z):
            return waypoints(
                m, geom(goal), dict(obs, xy=center), TABLE, drop, dict(opts, grasp_mm=z)
            )

        ph = path(height)
        grip = edges(m, ph[1][1])
        axis = grip[3, :2] - grip[0, :2]
        a = obs["angle"]
        insist(axis @ [np.cos(a), np.sin(a)] > np.linalg.norm(axis) * 0.985, "Не совпала ось")
        pre = path(height + 10)[1][1]
        down = edges(m, pre) - grip
        insist(
            abs(down[:, :2]).max() < 0.003
            and 0.006 < down[:, 2].min()
            and down[:, 2].max() < 0.014,
            "Подход не вертикален",
        )
        dwell = {"lift": 108, "transfer": 164, "retreat": 99}
        phases = [
            ph[0],
            ("pregrasp", pre, 45, 10),
            ("descend", ph[1][1], 55, 12),
            *((n, q, max(t, dwell.get(n, 0)), h) for n, q, t, h in ph[2:]),
        ]
        try:
            plan = build(m, goal, phases, cal)
            closed = act(ph[2][1])
            recovery = build(m, closed, miss_phases(phases), cal)
            insist(
                min(p[:, 2].min() for n, _, p in plan if n in ("align", "transfer")) > 0.048,
                "Низкая траектория",
            )
            insist(
                max(abs(act(phases[-1][1]) - [31.7, 27.3, -28.2, 98.1, 37.7, 42.17])) < 0.3,
                "Изменение позы отвода",
            )
            return phases, plan, recovery, opts
        except RuntimeError as e:
            if height >= 29 or "Границы пальцев" not in str(e):
                raise


def observe(m, arm, cam, proc, root, win, label, digest, *, for_vla=False):
    arm.inspect()
    goal = arm.get("Goal_Position")
    start = monotonic() * 1000
    gate = Search(IK_SEARCH, [0], start)
    gate.settled(0, start)
    prev = cam.sample[0]
    history = []
    poses = []
    hints = []
    while gate.tick(monotonic() * 1000) == "VERIFY":
        i, t, img = cam.sample
        if i == prev:
            win.show(img, label + "Поиск YOLO")
            sleep(0.002)
            continue
        prev = i
        x = arm.get()
        tx = monotonic()
        det = detect(proc, img)
        now = monotonic()
        boxes = det["boxes"]
        candidates = [Detection(gate.label, b[4], tuple(b[:4])) for b in boxes if b[5] == 0]
        insist(max(abs(goal - x)) < 4.5, "Отклонение в обзоре")
        status = gate.observe(
            now * 1000,
            t * 1000,
            tx * 1000,
            candidates,
            image_size=img.shape[:2][::-1],
            pose_ok=True,
        )
        row = dict(index=i, cam=t, state_time=tx, time=now, state=x.tolist(), status=status, **det)
        history.append(row)
        preview = img.copy()
        b = gate.cfg["border_px"]
        cv2.rectangle(preview, (b, b), (img.shape[1] - b, img.shape[0] - b), (40, 190, 255), 1)
        if len(boxes) == 1 and boxes[0][4] >= 0.55 and now - t <= 0.10:
            box = boxes[0]
            x0, y0, x1, y1 = box[:4]
            cv2.rectangle(preview, (int(x0), int(y0)), (int(x1), int(y1)), (50, 255, 110), 2)
            try:
                q = geom(x)
                xy = ground(m, q, CAM, [[(x0 + x1) / 2, (y0 + y1) / 2]], TABLE + 0.019)[0]
                hints.append(xy)
                if not for_vla:
                    pose = white_rabbit(m, q, CAM, img[:, :, ::-1], box, TABLE)
                    row["pose"] = pose
                    poses.append((i, pose))
            except ValueError as e:
                row["reject"] = str(e)
        win.show(preview, label + "Поиск YOLO")
    insist(history, "Нет свежих кадров")
    dump(root / "detections.json", dict(model=digest, history=history, reason=gate.reason))
    cv2.imwrite(str(root / "detected.png"), img)
    cv2.imwrite(str(root / "display.png"), preview)
    print(
        "DETECT",
        root.name,
        status,
        np.round(boxes, 2).tolist(),
        history[-1].get("reject", ""),
        flush=True,
    )
    n = gate.cfg["min_frames"]
    if for_vla and gate.phase == "HANDOFF":
        # Не размеченное превью, а тот же исходный кадр и отсчёт суставов, что у YOLO.
        return dict(
            frame=img,
            index=i,
            state=x.tolist(),
            observed_at=t,
            rgb_sha256=det["rgb_sha256"],
            boxes=boxes,
        ), None
    if (
        status == "HANDOFF"
        and len(poses) >= n
        and [r[0] for r in poses[-n:]] == [r["index"] for r in history[-n:]]
    ):
        obs = poses[-1][1]
        if all(
            np.linalg.norm(np.subtract(p["xy"], obs["xy"])) < 0.004
            and abs(np.sin(p["angle"] - obs["angle"])) < 0.12
            for _, p in poses[-n:]
        ):
            return dict(obs, box=boxes[0], sha256=digest, observed_at=t), None
    if len(hints) >= 2 and np.linalg.norm(hints[-1] - hints[-2]) < 0.012:
        return None, np.median(hints, axis=0)
    return None, None


SIDE = [-32, -32, 19, 90, 0, 28]


def args_for(stage, source=None):
    return SimpleNamespace(stage=stage, source=source, control="space", pilot=False, run=True)


def fresh(prefix):
    return Path(tempfile.mkdtemp(prefix=prefix + "-", dir=OUT))


def play(
    s,
    stage,
    goal,
    phases,
    plan,
    obs=None,
    recovery=None,
    opts=None,
    src=None,
    view_start=None,
    lift_off=None,
):
    r = fresh(stage)
    print("PLAY", s.n, r.name, len(plan), flush=True)
    s.log("play", run=r.name, stage=stage)
    arm = s.arm
    a = args_for(stage, src)
    if getattr(s, "auto_once", False):
        a.control = "auto_once"
    if getattr(s, "return_button", False):
        insist(stage in ("overview", "view_relief"), "Только возврат")
        a.control = "return_button"
        a.elbow_first = getattr(s, "elbow_first", False)
        a.current_watch = getattr(s, "current_watch", False)
    a.pilot = bool(stage in ("pick", "finish", "slide") and s.pilot)
    x = arm.get()
    if stage in ("overview", "view_relief"):
        insist(
            view_start is not None and max(abs(x - view_start)) < 0.7,
            "Изменилась поза перед возвратом",
        )
        if stage == "view_relief":
            insist(isinstance(lift_off, LiftOff) and src is not None, "Не подтверждён отрыв")
            a.lift_off = lift_off
        else:
            a.start_model = view_start_model(s.m, goal, view_start, s.cal)
            check_start(a.start_model, goal, x)
            if a.start_model is not s.m:
                check_unfold(s.m, goal, plan)
                s.log("unfold", shoulder_goal_deg=float(goal[1]), shoulder_actual_deg=float(x[1]))
        a.view_start = view_start
    insist(
        max(abs(arm.get("Goal_Position") - goal)) < 0.1
        and np.all(
            abs(x[:5] - goal[:5])
            < limits_for_motion(
                stage == "overview" or isinstance(lift_off, ElbowLift), stage == "finish"
            )
        )
        and abs(x[5] - goal[5]) < 4.5,
        "Поза изменилась",
    )
    arm.inspect()
    if stage == "ready":
        insist(
            verified_return(a)
            and max(abs(np.delete(x - goal, 1))) < 3
            and x[-1] > 29
            and edges(s.m, geom(x))[:, 2].min() > 0.039,
            "Проверьте позу при отходе",
        )
        for _ in range(10):
            sleep(0.05)
            insist(max(abs(arm.get() - x)) < 0.28, "Нестабильное удержание")
    settings = motion_settings(a)
    ratio = 2 if getattr(s.win, "servo_substeps", 1) == 2 else 1
    if ratio == 2:
        settings.update(
            ik_hz=settings["control_hz"],
            ik_ticks=len(plan),
            control_hz=settings["control_hz"] * ratio,
            interpolation="clamped_cubic_half_steps",
        )
    thermal = dict(stop_temp_c=None, thermal_profile=vars(arm).get("thermal_profile"))
    dump(
        r / "plan.json",
        dict(
            schema=1,
            source="real",
            task=CELL["task_instruction"],
            joints=JOINTS,
            stage=stage,
            **settings,
            index=s.n,
            series=s.root.name,
            previous=src,
            armed=True,
            control=a.control,
            pilot=a.pilot,
            observation=obs,
            calibration_sha256=arm.digest,
            config=dict(IK, assist=opts or IK["assist"]),
            start=x.tolist(),
            initial=goal.tolist(),
            count=len(plan) * ratio,
            endpoints=[(n, act(q).tolist()) for n, q, _, _ in phases],
            **thermal,
            relief_axis=JOINTS[lift_off.axis] if lift_off is not None else None,
            after_vla=bool(lift_off is not None and lift_off.vla_descent),
            current_watch=bool(getattr(a, "current_watch", False)),
            joint_error_limit_deg=limits_for_motion(
                verified_return(a) or stage == "overview" or isinstance(lift_off, ElbowLift)
            ).tolist(),
            empty_reset_limit_deg=limits_for_motion(True).tolist() if stage == "pick" else None,
            lift_through_retreat_limit_deg=limits_for_motion(False, True).tolist(),
        ),
    )
    cv2.imwrite(str(r / "before.png"), s.cam.sample[2])
    try:
        tilted = phases if stage == "pick" and opts and opts.get("approach") == "tilted" else None
        result = execute(
            arm,
            s.cam,
            s.m,
            r,
            plan,
            goal,
            a,
            obs,
            recovery,
            window=s.win,
            title=s.label,
            tilted_phases=tilted,
        )
        x = arm.get()
        end = arm.get("Goal_Position")
        if stage == "view_relief":
            sleep(0.25)
            x = arm.get()
            end = arm.get("Goal_Position")
            loads = abs(arm.get("Present_Load", False))
            measured_z = edges(s.m, geom(x))[:, 2].min()
            s.log(
                "relief_settled",
                run=r.name,
                axis=JOINTS[lift_off.axis],
                actual=x.tolist(),
                goal=end.tolist(),
                loads=loads.tolist(),
                edge_z_mm=float(measured_z * 1000),
            )
            print(
                "VIEW_MEASURED",
                JOINTS[lift_off.axis],
                f"{x[lift_off.axis] - view_start[lift_off.axis]:+.3f} deg, край {measured_z * 1000:.2f} мм",
                flush=True,
            )
            z = lift_off.finish(x, end, loads, plan[-1][1])
            s.log("relief_done", run=r.name, edge_z_mm=float(z * 1000))
        if stage == "overview":
            insist(at_view(end, x), "Не подтверждена обзорная поза")
            arm.inspect()
            sleep(0.3)
            insist(
                max(abs(arm.get() - x)) < 0.32 and at_view(arm.get("Goal_Position"), arm.get()),
                "Рука не стабилизировалась в обзоре",
            )
        dump(r / "done.json", dict(final=x.tolist(), goal=end.tolist(), result=result))
        s.log("end", run=r.name, result=result)
        print("END", r.name, result, x.round(1), flush=True)
        return r, result
    except BaseException as e:
        cv2.imwrite(str(r / "stopped.png"), s.cam.sample[2])
        dump(r / "failure.json", dict(error=str(e)))
        raise


def move(s, q):
    goal = s.arm.get("Goal_Position")
    if max(abs(goal - act(q))) < 0.15:
        return
    phases, plan = survey(s.m, goal, q, s.cal)
    play(s, "scan", goal, phases, plan)


def _view_pose(s):
    w = s.win
    w.allow_view(False)
    w.ready = w.released = False
    w.button.config(text="Проверяю путь к обзору", state="disabled")
    w.show(s.cam.sample[2], "Расчёт возврата по текущим углам")
    arm = s.arm
    arm.inspect()
    goal = arm.get("Goal_Position")
    actual = arm.get()
    # После прерывания дать приводам закончить последнюю команду.
    stable = 0
    for _ in range(40):
        sleep(0.05)
        w.show(s.cam.sample[2], "Проверка неподвижности")
        measured = arm.get()
        stable = stable + 1 if max(abs(measured - actual)) < 0.3 else 0
        if not stable:
            actual = measured
        if stable >= 6:
            break
    insist(
        stable >= 6 and max(abs(arm.get("Goal_Position") - goal)) < 0.1,
        "Положение продолжает меняться",
    )
    loads = abs(arm.get("Present_Load", False))
    source = getattr(s, "resume_lift", None)
    s.elbow_first = False
    s.current_watch = False
    if source and source.startswith("overview-") and Path(source).name == source:
        folder = OUT / source
        last = json.loads((folder / "steps.jsonl").read_bytes().splitlines()[-1])
        s.current_watch = (
            source == "overview-t3pfnyui"
            and last["phase"] == "view_lift"
            and max(abs(measured - last["state"])) < 2.5
            and max(abs(goal - last["action"])) < 0.15
            and max(abs(goal - [-7.08, 63.25, -91.96, 93.01, 82.15, 35.09])) < 0.12
            and measured[1] < 69.8
            and max(abs(measured - [-7.25, 69.49, -90.55, 92.84, 81.71, 34.62])) < 2.0
            and loads[1] < 336
            and loads[2] < 160
            and loads[3] < 100
            and loads[5] < 90
            and 0 < abs(arm.get("Present_Current", False)[1]) < 50
            and edges(s.m, geom(measured))[:, 2].min() > 0.037
        )
        s.elbow_first = (
            read(folder / "failure.json")["error"].startswith("Нагрузка плеча ")
            and last["phase"] == "view_lift"
            and max(abs(measured - last["state"])) < 1.0
            and max(abs(goal - last["action"])) < 0.15
            and 260 <= loads[1] < 276
            and loads[2] < 150
            and loads[3] < 120
            and loads[5] < 100
            and edges(s.m, geom(measured))[:, 2].min() > 0.024
        )
    # Нагрузка проверена для всех приводов в Follower.get. Это проверка пустоты.
    insist(loads[5] < 150, "Проверьте пустой захват перед возвратом")
    s.log("view_start", goal=goal.tolist(), actual=measured.tolist(), loads=loads.tolist())
    return goal, measured


def _vla_descent_source(model, goal, measured, digest, *, log=None):
    """Распознаём последний спуск SmolVLA с открытыми пальцами по записанным командам."""
    if log is None:
        log = max(OUT.glob("*/steps.jsonl"), key=lambda p: p.stat().st_mtime_ns, default=None)
    if log is None or not log.parent.name.startswith("vla-"):
        return None
    root = log.parent
    insist(
        (root / "failure.json").is_file()
        and read(root / "failure.json")["error"].startswith("Границы пальцев"),
        "Нет подтверждённой остановки SmolVLA по высоте",
    )
    meta = read(root / "series.json")
    policy = read(root / "policy.json")
    insist(
        meta["source"] == "real"
        and meta["controller"] == "smolvla"
        and meta["calibration_sha256"] == digest
        and policy["joints"] == list(JOINTS),
        "Другая калибровка или порядок суставов SmolVLA",
    )
    rows = [json.loads(line) for line in log.read_bytes().splitlines()[-3:]]
    insist(
        len(rows) == 3 and rows[-1]["step"] == rows[0]["step"] + 2, "Неполная запись спуска SmolVLA"
    )
    heights = [edges(model, geom(row["state"]))[:, 2].min() for row in rows]
    # Измерение в steps записано до отправки команды. За время остановки
    # привод может дойти от этого показания до своей последней цели.
    state = np.asarray(rows[-1]["state"])
    insist(
        heights[0] > heights[1] > heights[2] > edges(model, geom(measured))[:, 2].min()
        and all(min(row["state"][5], row["action"][5]) > 27 for row in rows)
        and max(abs(goal - rows[-1]["action"])) < 0.15
        and max(abs(measured - np.clip(measured, np.minimum(state, goal), np.maximum(state, goal))))
        < 0.7,
        "Поза не совпала с остановкой открытого захвата SmolVLA",
    )
    return root.name


def _descent_source(goal, measured, digest):
    """Распознаём остановленный спуск до смыкания, не произвольный упор."""
    log = max(OUT.glob("pick-*/steps.jsonl"), key=lambda p: p.stat().st_mtime_ns, default=None)
    insist(
        log is not None and (log.parent / "failure.json").is_file(),
        "Низкий захват. Нет подтверждённой остановки спуска",
    )
    meta = read(log.parent / "plan.json")
    error = read(log.parent / "failure.json")["error"]
    rows = [json.loads(line) for line in log.read_bytes().splitlines()]
    insist(
        meta["source"] == "real"
        and meta["armed"]
        and meta["stage"] == "pick"
        and meta["calibration_sha256"] == digest
        and meta["joints"] == list(JOINTS)
        and error.startswith(("Границы пальцев", "Малый зазор при наклонном захвате"))
        and rows
        and rows[-1]["phase"] == "descend"
        and all(v["phase"] in ("align", "pregrasp", "descend") for v in rows)
        and max(abs(goal - rows[-1]["action"])) < 0.15
        and max(abs(measured - rows[-1]["state"])) < 0.7,
        "Низкий захват. Положение не совпало с остановкой до смыкания",
    )
    return log.parent.name


def _resume_lift(source, goal, measured, digest, *, model=None, successor=None):
    insist(source.startswith("view_relief-") and Path(source).name == source, "Нужна запись отрыва")
    root = OUT / source
    meta = read(root / "plan.json")
    history = [json.loads(line) for line in (root / "steps.jsonl").read_bytes().splitlines()]
    start = np.array(meta["initial"])
    if meta["control"] == "return_button" and meta["count"] == 46:
        insist(
            meta["source"] == "real"
            and meta["stage"] == "view_relief"
            and meta["armed"]
            and meta["calibration_sha256"] == digest
            and meta["joints"] == list(JOINTS)
            and history
            and read(root / "failure.json")["error"] == "Нет подъёма по датчикам"
            and max(abs(goal - history[-1]["action"])) < 0.1
            and max(abs(measured - meta["start"])) < 0.15
            and max(abs((goal - start)[LiftOff.locked])) < 0.01
            and 0.5 < start[1] - goal[1] < 0.75,
            "Не подтверждена исходная поза для локтя",
        )
        prior = meta["previous"]
        insist(read(OUT / prior / "plan.json")["count"] == 190, "Нет записи выбора люфта")
        _resume_lift(prior, start, np.array(meta["start"]), digest)
        return source
    if meta["control"] == "return_button":
        # После выбора люфта был один отсчёт вверх. Разрешён только прежний
        # короткий участок с контролем отклика, повторная выборка люфта запрещена.
        insist(
            meta["stage"] == "view_relief"
            and meta["armed"]
            and meta["source"] == "real"
            and meta["calibration_sha256"] == digest
            and meta["joints"] == list(JOINTS)
            and meta["count"] == 190
            and history
            and read(root / "failure.json")["error"] == "Нет подъёма по датчикам"
            and all(e["phase"] == "view_lift" for e in history)
            and max(abs(goal - history[-1]["action"])) < 0.1
            and max(abs(measured - history[-1]["state"])) < 0.15
            and max(abs((goal - start)[LiftOff.locked])) < 0.01
            and 2.9 < start[1] - goal[1] < 3.1
            and 0.08 < meta["start"][1] - measured[1] < 0.25
            and history[-1]["edge_z_mm"] - history[0]["edge_z_mm"] > 0.4
            and 3.7 < measured[1] - goal[1] < 4.1,
            "Не подтверждено начало подъёма",
        )
        prior = meta["previous"]
        insist(read(OUT / prior / "plan.json")["control"] == "space", "Повторный отрыв запрещён")
        _resume_lift(prior, start, np.array(meta["start"]), digest)
        return source
    prior = meta.get("previous") or ""
    if model is not None and prior.startswith("vla-") and Path(prior).name == prior:
        insist(
            _pending_vla_lift() == (successor or source),
            "Уже была попытка продолжить подъём SmolVLA",
        )
        vla_log = OUT / prior / "steps.jsonl"
        insist(
            vla_log.is_file()
            and vla_log.stat().st_mtime_ns < (root / "steps.jsonl").stat().st_mtime_ns,
            "Не найден предшествующий спуск SmolVLA",
        )
        descent = _vla_descent_source(model, start, np.array(meta["start"]), digest, log=vla_log)
    else:
        descent = _descent_source(start, measured, digest)
    insist(
        meta["stage"] == "view_relief"
        and meta["source"] == "real"
        and meta["armed"]
        and meta["joints"] == list(JOINTS)
        and meta["calibration_sha256"] == digest
        and meta["count"] == 46
        and meta["control"] == "space"
        and read(root / "failure.json")["error"] == "Нет подъёма по датчикам"
        and history
        and all(e["phase"] == "view_lift" for e in history)
        and max(abs(goal - history[-1]["action"])) < 0.1
        and max(abs(measured - meta["start"])) < 0.25
        and max(abs((goal - start)[LiftOff.locked])) < 0.01
        and 0.5 < start[1] - goal[1] < 0.75
        and descent == prior,
        "Положение не совпадает с прерванным отрывом",
    )
    return source


def _vla_elbow_lift(model, source, goal, measured, digest):
    """Одиночный отрыв локтем только после измеренного неполного хода плеча."""
    root = OUT / source
    meta = read(root / "plan.json")
    prior = meta["previous"]
    insist(
        prior.startswith("view_relief-")
        and Path(prior).name == prior
        and meta["source"] == "real"
        and meta["stage"] == "view_relief"
        and meta["armed"]
        and meta["control"] == "space"
        and meta["joints"] == list(JOINTS)
        and meta["calibration_sha256"] == digest
        and (OUT / prior / "steps.jsonl").stat().st_mtime_ns
        < (root / "steps.jsonl").stat().st_mtime_ns,
        "Не подтверждена последовательность подъёмов",
    )
    start = np.asarray(meta["initial"])
    initial = np.asarray(meta["start"])
    _resume_lift(prior, start, initial, digest, model=model, successor=source)
    history = [json.loads(line) for line in (root / "steps.jsonl").read_bytes().splitlines()]
    z0 = edges(model, geom(initial))[:, 2].min()
    insist(
        len(history) == meta["count"]
        and len(history) > 1
        and all(
            v["phase"] == "view_lift"
            and v["frame"] == i
            and max(abs((np.array(v["action"]) - start)[LiftOff.locked])) < 0.01
            for i, v in enumerate(history)
        )
        and np.all(np.diff([v["action"][1] for v in history]) <= 1e-6)
        and 0.08 < initial[1] - measured[1] < 0.25
        and 0.5 < start[1] - goal[1] < 4.0
        and max(abs(goal - history[-1]["action"])) < 0.1
        and max(abs(measured - history[-1]["state"])) < 0.15
        and max(abs((goal - start)[LiftOff.locked])) < 0.01
        and 0.2 < history[-1]["edge_z_mm"] - history[0]["edge_z_mm"] < 1.0,
        "Нет измеренного хода плеча или поза изменилась. Повтор остановлен.",
    )
    return ElbowLift(model, goal, measured, vla_start_z=z0)


def _pending_vla_lift():
    """Различаем короткую пробу, единственную выборку люфта и завершённую попытку локтем."""
    last = max(OUT.glob("*/steps.jsonl"), key=lambda p: p.stat().st_mtime_ns, default=None)
    if last is None or not last.parent.name.startswith("view_relief-"):
        return None
    root = last.parent
    plan = read(root / "plan.json")
    insist(
        plan.get("relief_axis") != "elbow_flex" or not plan.get("after_vla"),
        "Отрыв локтем уже выполнялся. Повтор остановлен, проверьте стенд.",
    )
    prior = plan.get("previous") or ""
    if (
        prior.startswith("view_relief-")
        and Path(prior).name == prior
        and (OUT / prior / "plan.json").is_file()
    ):
        first = read(OUT / prior / "plan.json")
        if (first.get("previous") or "").startswith("vla-"):
            insist(
                plan["control"] == "space"
                and not (root / "done.json").exists()
                and (root / "failure.json").is_file()
                and read(root / "failure.json")["error"]
                == "Отрыв не подтверждён, возврат остановлен",
                "Подъём после SmolVLA уже выполнялся. Повтор остановлен, проверьте стенд.",
            )
            return root.name
    if not prior.startswith("vla-"):
        return None
    insist(
        plan["count"] == 46
        and plan["control"] == "space"
        and not (root / "done.json").exists()
        and (root / "failure.json").is_file()
        and read(root / "failure.json")["error"] == "Нет подъёма по датчикам",
        "Предыдущий подъём не подходит для продолжения. Нужен осмотр стенда.",
    )
    return root.name


def overview(s):
    """Новая команда оператора. Ранее рассчитанное движение не продолжаем."""
    w, arm = s.win, s.arm
    goal, measured = _view_pose(s)
    z = edges(s.m, geom(measured))[:, 2].min()
    resume = getattr(s, "resume_lift", None)
    if resume and resume.startswith("overview-"):
        insist(Path(resume).name == resume and z > 0.015, "Нужен свободный отвод")
        folder = OUT / resume
        stopped = read(folder / "plan.json")
        last = json.loads((folder / "steps.jsonl").read_bytes().splitlines()[-1])
        insist(
            stopped["stage"] == "overview"
            and stopped["source"] == "real"
            and stopped["calibration_sha256"] == arm.digest
            and stopped["armed"]
            and (
                read(folder / "failure.json")["error"].startswith(
                    ("Нагрузка плеча ", "Пауза по отставанию ")
                )
                or (
                    s.current_watch
                    and read(folder / "failure.json")["error"].startswith(
                        "Ток плеча или нагрузка при отводе "
                    )
                )
            )
            and max(abs(goal - last["action"])) < 0.15
            and measured[5] > 27.0,
            "Положение не совпадает с остановкой обзора",
        )
    elif resume:
        insist(z <= 0.006, "Поза изменилась. Повторный отрыв запрещён")
    if z <= 0.006:
        source = getattr(s, "resume_lift", None)
        if not source and not getattr(s, "auto_once", False):
            source = _pending_vla_lift()
        vla_source = None if source else _vla_descent_source(s.m, goal, measured, arm.digest)
        if source:
            insist(
                Path(source).name == source and source.startswith("view_relief-"),
                "Нужен журнал отрыва",
            )
        previous = read(OUT / source / "plan.json") if source else {}
        vla_resume = bool((previous.get("previous") or "").startswith("vla-"))
        vla_elbow = bool(
            previous.get("control") == "space"
            and (previous.get("previous") or "").startswith("view_relief-")
        )
        if vla_elbow:
            insist(
                s.view_only and not resume and not getattr(s, "auto_once", False),
                "Для отдельного подъёма локтем используйте rabbit-ik.cmd view",
            )
            src = source
            lift = _vla_elbow_lift(s.m, src, goal, measured, arm.digest)
        else:
            src = (
                _resume_lift(source, goal, measured, arm.digest, model=s.m)
                if source
                else vla_source or _descent_source(goal, measured, arm.digest)
            )
            if previous.get("control") == "return_button" and previous["count"] == 46:
                lift = ElbowLift(s.m, goal, measured)
            else:
                lift = LiftOff(
                    s.m,
                    goal,
                    measured,
                    feedback=previous.get("control") == "space",
                    vla_descent=vla_source is not None or vla_resume,
                )
        phases, plan = lift.plan(s.cal)
        s.log(
            "relief_plan",
            previous=src,
            edge_z_mm=float(z * 1000),
            steps=len(plan),
            axis=JOINTS[lift.axis],
            travel_deg=float(lift.travel),
            feedback=lift.feedback,
        )
        print(
            "VIEW_RELIEF",
            src,
            round(float(z * 1000), 2),
            "mm",
            JOINTS[lift.axis],
            f"{lift.travel:.3f} deg max",
            flush=True,
        )
        w.checkpoint(
            "Захват пуст, зацепа нет · Только локоть"
            if vla_elbow
            else "Захват пуст, зацепа нет · Подъём с обратной связью"
            if vla_resume
            else "Захват пуст, вверх свободно · Приподнять"
        )
        play(s, "view_relief", goal, phases, plan, src=src, view_start=measured, lift_off=lift)
        # Даже при удержании пробела следующая часть требует отдельного подтверждения.
        goal, measured = _view_pose(s)
        lift.finish(measured, goal, abs(arm.get("Present_Load", False)), plan[-1][1])
    if s.current_watch:
        from real_ik_return import raised_pose, _check_path

        check_start(s.m, goal, measured)
        phases = [
            ("view_lift", raised_pose(s.m, geom(goal), 0.109), 105, 10),
            ("view", rad(VIEW), 705, 24),
        ]
        plan = build(s.m, goal, phases, s.cal, fixed_timing=True)
        _check_path(s.m, geom(goal), plan)
        for n, u, _ in plan:
            pts = pose_check(
                s.m, geom(u + (measured - goal)), 0.010 if n == "view_lift" else 0.038, True
            )
            insist(pts[2:, 2].min() > (0.036 if n == "view_lift" else 0.050), "Зазор при просадке")
        s.log("current_watch", previous=resume)
    elif s.elbow_first:
        from real_ik_return import elbow_first_view

        phases, plan = elbow_first_view(s.m, goal, measured, s.cal)
        s.log("elbow_first", previous=resume)
    else:
        phases, plan = plan_view(s.m, goal, measured, s.cal)
    if plan and getattr(s, "return_button", False) and not (s.elbow_first or s.current_watch):
        from real_ik_return import _check_path

        slower = []
        u = goal
        for label, q, t, h in phases:
            dest = act(q)
            speed = 1.45 if label == "view_lift" else 3.4
            slower.append((label, q, max(t, int(np.ceil(abs(dest[1] - u[1]) * 45 / speed))), h))
            u = dest
        phases = slower
        plan = build(s.m, goal, phases, s.cal, fixed_timing=True)
        _check_path(s.m, geom(goal), plan)
    if plan:
        print("VIEW_PLAN", len(plan), "ticks", flush=True)
        w.checkpoint(
            "Пальцы свободны · Вернуться в обзор"
            if getattr(s, "return_button", False)
            else "Захват пуст, путь свободен · Вернуться в обзор"
        )
        play(s, "overview", goal, phases, plan, view_start=measured, src=resume)
    w.ready = w.released = False
    s.log("view_done", steps=len(plan), goal=arm.get("Goal_Position").tolist())
    print("VIEW_DONE", len(plan), flush=True)


def scan(s):
    sequence = [None] + [rad(v) for v in s.views]
    tries = 0
    idx = 0
    previous = None
    while sequence:
        q = sequence.pop(0)
        if q is not None:
            move(s, q)
        idx += 1
        folder = s.root / f"trial-{s.n}-view-{idx:02}"
        folder.mkdir()
        policy = getattr(s, "policy", None)
        obs, hint = observe(
            s.m, s.arm, s.cam, s.proc, folder, s.win, s.label, s.sha, for_vla=policy is not None
        )
        if policy is not None and obs is not None:
            frame = obs.pop("frame")
            s.log("handoff", folder=folder.name, **obs)
            s.win.allow_view(False)
            return policy.run(s, frame, obs)
        s.log("seen", folder=folder.name, obs=obs, hint=None if hint is None else hint.tolist())
        if obs:
            print(
                "RABBIT",
                np.round(np.array(obs["xy"]) * 1000, 1),
                round(np.rad2deg(obs["angle"]), 1),
                flush=True,
            )
            if previous is not None:
                change = np.subtract(obs["xy"], previous["xy"])
                s.log("recheck", shift_mm=(change * 1000).round(1).tolist(), folder=folder.name)
                print("RECHECK", np.round(change * 1000, 1), flush=True)
                if np.linalg.norm(change) > 0.140:
                    return "Проверьте новое положение"
            goal = s.arm.get("Goal_Position")
            try:
                ph, plan, reco, opts = capture(s.m, goal, obs, s.cal)
            except (ValueError, RuntimeError) as e:
                if at_goal(obs["xy"]):
                    return "На квадрате"
                s.log("unreachable", error=str(e))
                print("NO_PICK", str(e)[:100], flush=True)
                if not s.allow_slide or previous is not None or not mat_center_ok(obs["xy"]):
                    return "Захват отклонён"
                try:
                    ph, plan, opts = slide(s.m, goal, obs, s.cal, aim)
                    after = act(ph[-1][1])
                    survey(s.m, after, rad(SIDE), s.cal)
                    # Не начинаем контакт, если у ожидаемой новой точки нет плана захвата.
                    capture(s.m, after, dict(obs, xy=opts["predicted_xy"]), s.cal)
                except (ValueError, RuntimeError) as ex:
                    s.log("no_slide", error=str(ex))
                    print("NO_SLIDE", str(ex)[:180], flush=True)
                    return "Нет пути для сдвига"
                print("SLIDE", round(opts["slide_mm"], 1), "mm", flush=True)
                r, _ = play(s, "slide", goal, ph, plan, obs, opts=opts)
                previous = obs
                s.log("slid", run=r.name)
                # Новые измерения обязательны, прогноз используется только для наведения камеры.
                tries = 0
                sequence = [None, geom(goal)]
                continue
            build(s.m, act(ph[-1][1]), short_return(act(ph[-1][1])), s.cal)
            print(
                "IK", opts.get("approach", "vertical"), opts.get("margin_mm"), len(plan), flush=True
            )
            s.win.show(s.cam.sample[2], s.label + "Заяц найден · готов захват")
            r, result = play(s, "pick", goal, ph, plan, obs, reco, opts)
            if result == "empty":
                return "Пустой захват"
            end = s.arm.get("Goal_Position")
            insist(
                max(abs(end - [31.7, 27.3, -28.2, 98.1, 37.7, 42.17])) < 0.3
                and (r / "end-release.png").is_file(),
                "Не подтверждён отвод",
            )
            s.log("release_and_retreat", run=r.name)
            ret = short_return(end)
            play(s, "ready", end, ret, build(s.m, end, ret, s.cal), src=r.name)
            return "Перенос завершён"
        if hint is not None and tries < 3 and mat_center_ok(hint):
            goal = s.arm.get("Goal_Position")
            row = read(folder / "detections.json")["history"][-1]
            dest = reframe(s.m, goal, row)
            if dest is None:
                dest = aim(s.m, hint)
            else:
                s.log("reframe", folder=folder.name, pan_deg=float(np.rad2deg(dest[0])))
            try:
                if max(abs(act(dest) - goal)) < 0.5:
                    continue
                survey(s.m, goal, dest, s.cal)
            except RuntimeError as e:
                s.log("skip_view", error=str(e))
                continue
            tries += 1
            sequence.insert(0, dest)
    return "Нет точной позы"


def await_trial(s, n, count, last):
    win = s.win
    action = "Заяц на месте" if n == 1 else "Переложил зайца"
    win.checkpoint(f"{action}, я отошёл · Начать {n}/{count}")
    win.allow_view(True)
    print("WAIT_USER", n, last, flush=True)
    initial_time = monotonic()
    check = 0
    while True:
        _, t, img = s.cam.sample
        insist(monotonic() - t < 0.14 and monotonic() - initial_time < 480, "Тайм-аут")
        if monotonic() - check > 1:
            s.arm.inspect()
            check = monotonic()
        msg = last + " · Новая раскладка" if n > 1 else last + " · Обзор и захват"
        if win.show(img, s.label + msg):
            return
        sleep(0.01)


def begin_once(s, initial):
    """Только известная обзорная поза с раскрытым захватом. Никакого автодоведения."""
    arm, w = s.arm, s.win
    insist(
        w.auto_once
        and not w.ready
        and w.deadline == 0.0
        and not s.views
        and not s.pilot
        and not s.allow_slide
        and not getattr(s, "resume_lift", None),
        "Требуется одиночный локальный проход",
    )
    insist(
        any(max(abs(initial - act(rad(v)))) < 0.18 for v in (SIDE, VIEW, *VIEWS)),
        "Нужна известная обзорная поза",
    )
    start = monotonic()
    first = arm.get()
    last_check = 0.0
    while True:
        _, stamp, img = s.cam.sample
        now = monotonic()
        insist(0 <= now - stamp < 0.14, "Камера не обновляется перед стартом")
        left = 5.0 - (now - start)
        w.show(img, f"Автопроход · старт через {max(0, int(np.ceil(left)))} с")
        # Обработчик переключателя может сработать и на последнем кадре отсчёта.
        if getattr(w, "restart_countdown", False) is True:
            w.restart_countdown = False
            start = monotonic()
            left = 5.0
        if now - last_check > 0.5 or left <= 0:
            arm.inspect()
            x = arm.get()
            loads = abs(arm.get("Present_Load", False))
            insist(
                max(abs(arm.get("Goal_Position") - initial)) < 0.1
                and max(abs(x - first)) < 0.45
                and max(abs(x - initial)) < 4.0
                and x[5] > 23
                and abs(x[5] - initial[5]) < 2.0
                and loads[5] < 150,
                "Проверьте неподвижность и свободный захват",
            )
            insist(
                pose_check(s.m, geom(x), 0.053, True)[:, 2].min() > 0.050, "Низкая начальная поза"
            )
            last_check = now
        if left <= 0:
            break
        sleep(0.02)
    w.deadline = monotonic() + 120.0
    w.ready = True
    s.log("auto_once", pose=first.tolist(), deadline=w.deadline)
    print("AUTO_ONCE", flush=True)


def session(s, count, view_only=False):
    win = s.win
    s.view_only = view_only

    def log(event, **kw):
        with (s.root / "events.jsonl").open("a", encoding="utf8") as f:
            f.write(
                json.dumps(
                    dict(t=monotonic(), trial=s.n, event=event, **kw),
                    ensure_ascii=False,
                    allow_nan=False,
                )
                + "\n"
            )

    s.log = log
    s.arm.monitor = s.root / "health.jsonl"
    s.cal = s.arm.robot.calibration
    initial = s.arm.get("Goal_Position")
    s.arm.inspect()
    auto = getattr(s, "auto_once", False)
    dump(
        s.root / "series.json",
        dict(
            schema=1,
            source="real",
            start=initial.tolist(),
            n=count,
            views=s.views,
            allow_slide=s.allow_slide,
            auto_once=auto,
            view_only=view_only,
            config=IK,
            real_mat=MAT,
            gate=IK_SEARCH["gate"],
            sha256=s.sha,
            calibration_sha256=s.arm.digest,
            controller="smolvla" if getattr(s, "policy", None) is not None else "ik",
            stop_temp_c=None,
            thermal_profile=vars(s.arm).get("thermal_profile"),
        ),
    )
    last = "Зона свободна"
    known = any(max(abs(initial - act(rad(v)))) < 0.18 for v in (VIEW, PICK_VIEW, SIDE, *VIEWS))
    if auto:
        insist(count == 1 and not view_only, "Один проход без возврата из неизвестной позы")
        begin_once(s, initial)
    elif view_only or not known or max(abs(initial - s.arm.get())) >= 4.0:
        s.label = ""
        overview(s)
        last = "Рука в обзоре"
    if not view_only:
        for n in range(1, count + 1):
            s.n = n
            s.label = f"{n}/{count} · "
            while not auto:
                try:
                    await_trial(s, n, count, last)
                    break
                except ViewRequested:
                    overview(s)
                    last = "Рука в обзоре"
            s.log("start")
            try:
                last = scan(s)
                s.log("result", result=last)
                print("RESULT", n, last, flush=True)
                if getattr(s, "policy", None) is not None:
                    # Положение и содержимое захвата после политики заранее неизвестны.
                    break
                if not auto or last == "Перенос завершён":
                    move(s, rad(SIDE))
                win.ready = win.released = False
                s.arm.inspect()
                x = s.arm.get()
                sleep(0.35)
                insist(max(abs(s.arm.get() - x)) < 0.32, "Проверить неподвижность")
            except ViewRequested:
                if auto:
                    raise
                s.log("interrupted_for_view")
                overview(s)
                last = "Рука в обзоре"
    win.allow_view(False)
    print("FINISHED", flush=True)
    win.button.config(
        text="Завершено"
        if auto
        else "Возврат завершён"
        if getattr(s, "return_button", False)
        else "Завершено. Отпустите пробел.",
        state="disabled",
    )
    win.head.config(
        text=("Рука в обзорной позе" if view_only else f"{count}/{count} · {last}") + " · Стоп"
    )
    win.win.update()
    sleep(1.8)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", action="store_true")
    p.add_argument(
        "--vla", action="store_true", help="Одна попытка YOLO → SmolVLA без IK после детекции"
    )
    p.add_argument(
        "--auto-once",
        action="store_true",
        help="Один локальный автопроход. Esc и правый Shift останавливают",
    )
    p.add_argument(
        "--view-only", action="store_true", help="Вернуть пустую руку в обзор без поиска и YOLO"
    )
    p.add_argument(
        "--resume-lift", help="Папка прерванного отрыва для проверенного возврата в обзор"
    )
    p.add_argument(
        "--pilot", action="store_true", help="Осмотр оператором перед закрытием и переносом"
    )
    p.add_argument("--outer", action="store_true", help="Продолжить обзор только на дальней дуге")
    p.add_argument(
        "--local-only",
        action="store_true",
        help="Текущая область и до трёх наведений по новым детекциям",
    )
    p.add_argument(
        "--slide",
        action="store_true",
        help="Экспериментальный сдвиг с внешней стороны силуэта, только под наблюдением",
    )
    p.add_argument("--far-first", action="store_true", help="Начать с дальней правой части коврика")
    p.add_argument("--count", type=int, choices=range(1, 21), default=3)
    a = p.parse_args()
    if a.vla and (
        a.count != 1 or a.auto_once or a.slide or a.view_only or a.pilot or a.resume_lift
    ):
        p.error("--vla требует --count 1 без других режимов управления")
    if a.auto_once and (
        a.count != 1
        or not a.local_only
        or a.pilot
        or a.resume_lift
        or a.view_only
        or a.slide
        or a.far_first
        or a.outer
    ):
        p.error("--auto-once требует --local-only --count 1 без других режимов")
    if a.resume_lift and not a.view_only:
        p.error("--resume-lift только для --view-only")
    if a.view_only and (a.slide or a.local_only or a.outer or a.far_first):
        p.error("--view-only несовместим с параметрами поиска")
    if a.slide and a.run:
        insist(a.pilot, "Новая геометрия сдвига не проверена на стенде. Используйте --pilot.")
    model = SO101Kinematics()
    views = (
        OUTER
        if a.outer
        else ([OUTER[0]] + [v for v in VIEWS if v != OUTER[0]] if a.far_first else VIEWS)
    )
    if a.local_only:
        insist(not (a.slide or a.outer or a.far_first), "Локальная проверка без сдвига и обхода")
        views = []
    if a.view_only:
        views = []
        a.count = 0
    hw = read("configs/hardware.local.json")["follower"]
    cal = {
        k: SimpleNamespace(**v)
        for k, v in read("outputs/calibration/follower/" + hw["id"] + ".json").items()
    }
    if not a.run:
        bind_motor_limits(model, cal)
        for start in (
            SIDE,
            [-12.7, -99.91, 89.82, 44.54, -5.49, -8.9],
            [-6.6, -23.7, 50.1, 63.6, -2.5, 43.54],
        ):
            u = act(rad(start))
            plan_view(model, u, u, cal)
        # area-dunosk4c, реальные градусы приводов и проценты раскрытия.
        plan_view(
            model,
            [0.65934, -104.48352, 93.71429, 62.24176, 1.80220, 0.80972],
            [0.39560, -104.21978, 93.62637, 62.41758, 1.45055, 1.14710],
            cal,
        )
        print("VIEW_CHECKED", flush=True)
    if not a.view_only:
        for start in (VIEW, SIDE):
            goal = act(rad(start))
            for v in views + [SIDE]:
                survey(model, goal, rad(v), cal)
                goal = act(rad(v))
    if not a.run:
        print("CHECKED", flush=True)
        return
    if a.view_only:
        print("VIEW · расчёт пути после считывания положения руки", flush=True)
    else:
        print("SCAN_CHECKED", flush=True)
    root = fresh("vla" if a.vla else "overview-session" if a.view_only else "area")
    print("OUTPUT", root, flush=True)
    cmd = [
        ROOT / ".cache/yolo-env/Scripts/python.exe",
        "-B",
        "-X",
        "utf8",
        "-u",
        ROOT / "scripts/sim_rabbit_worker.py",
        "yolo",
    ]
    with ExitStack() as stack:
        sha = proc = None
        if not a.view_only:
            err = stack.enter_context((root / "yolo.log").open("xb"))
            proc = stack.enter_context(
                subprocess.Popen(
                    cmd,
                    cwd=ROOT,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=err,
                    creationflags=subprocess.CREATE_NO_WINDOW,
                )
            )
            stack.callback(proc.stdin.close)
            sha = read(CFG["detector"]["inference_profile"])["sha256"]
            insist(reply(proc) == {"ready": "yolo", "sha256": sha}, "Вес YOLO")
            for _ in range(2):
                detect(proc, np.zeros((480, 640, 3), np.uint8))
        policy = None
        if a.vla:
            from real_rabbit_vla import Policy

            policy = Policy(stack, root)
        arm = stack.enter_context(Follower(monitor=root / "health.jsonl"))
        bind_motor_limits(model, arm.robot.calibration)
        cam = stack.enter_context(Camera())
        win = Window("auto_once" if a.auto_once else "return_button" if a.resume_lift else "space")
        stack.callback(win.win.destroy)
        win.win.title(
            "SO-101 / YOLO + SmolVLA"
            if a.vla
            else "SO-101 / Обзор"
            if a.view_only
            else "SO-101 / YOLO + IK"
        )
        try:
            session(
                SimpleNamespace(
                    m=model,
                    cam=cam,
                    arm=arm,
                    win=win,
                    root=root,
                    proc=proc,
                    sha=sha,
                    n=0,
                    pilot=a.pilot,
                    views=views,
                    allow_slide=a.slide,
                    return_button=bool(a.resume_lift),
                    resume_lift=a.resume_lift,
                    auto_once=a.auto_once,
                    policy=policy,
                ),
                a.count,
                a.view_only,
            )
        except BaseException as e:
            cv2.imwrite(str(root / "stopped.png"), cam.sample[2])
            dump(root / "failure.json", dict(error=str(e)))
            raise


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError, ValueError) as exc:
        raise SystemExit(f"СТОП · {exc}") from None
