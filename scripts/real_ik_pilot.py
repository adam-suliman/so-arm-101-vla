"""SO-101 real. Режим по умолчанию только читает датчики и проверяет план."""

import argparse
import ctypes
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from time import perf_counter as monotonic, sleep
import threading

import cv2
import numpy as np
from so101_kinematics import SO101Kinematics, ROOT, JOINTS

sys.path.insert(0, str(ROOT))
from src.rabbit_sim import action_for_sim, state_for_policy
from src.rabbit_placement import waypoints
from src.real_ik_motion import HZ, PREVIOUS_HZ, PROFILE_ID, trajectory, half_steps
from src.real_ik_health import StsMonitor, calibration_bounds, describe
from src.real_rabbit_pose import white_rabbit
from real_rabbit_detect import locate

OUT = ROOT / "outputs/real-ik"


def read(path):
    return json.loads((ROOT / path).read_bytes())


def dump(path, obj):
    path.write_text(
        json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf8"
    )


PROFILE = read("configs/sim_rabbit_vla_smooth.json")
CELL = read("configs/sim_workcell.json")
TABLE = CELL["table_surface_z_m"]
VIEW = [-10, 4, -15, 82, 0, 24]  # геометрические углы в градусах
IK = read("configs/real_rabbit_ik.json")
MAT = read("configs/real_mat.json")
MAT_CENTER = np.array(MAT["center_mm"]) * 0.001
MAT_HALF = np.array(MAT["size_mm"]) * 0.0005
MAT_ANGLE = np.deg2rad(MAT["yaw_deg"])
MAT_AXES = np.array(
    [[np.cos(MAT_ANGLE), np.sin(MAT_ANGLE)], [-np.sin(MAT_ANGLE), np.cos(MAT_ANGLE)]]
)
FAR_EDGE = MAT_HALF[0] - MAT["max_abs_error_mm"] * 0.001
GOAL_VIEW = IK["goal_station"]
PICK_VIEW = IK["station"]
NEAR = {"pregrasp", "descend", "close", "lift", "lower", "release", "retreat", "reopen", "withdraw"}
PICK_LOW = {"pregrasp", "descend", "close", "lift", "reopen", "withdraw", "view_lift"}
NEAR.add("view_lift")
SLIDE = {"slide_lower", "slide_touch", "slide_in", "slide_clear"}
NEAR.update(SLIDE)
PICK_LOW.update(SLIDE)
TRANSPORT = {"close", "lift", "transfer", "lower", "release", "reopen"}
SPEED = np.array([16.0, 15.0, 15.0, 15.0, 20.0, 22.0])
ACCEL = np.array([38.0, 36.0, 36.0, 36.0, 48.0, 50.0])


def insist(value, msg):
    if not value:
        raise RuntimeError(msg)


class Follower:
    def __init__(self, *, monitor=None, device_thermal=True):
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
        from serial.tools import list_ports

        # Старые клиенты ASPIRE передают device_thermal=True. У всех входов один режим STS.
        self.health = None
        if monitor is not None:
            self.monitor = monitor
        hw = read("configs/hardware.local.json")["follower"]
        self.path = ROOT / "outputs/calibration/follower" / (hw["id"] + ".json")
        digest = hashlib.sha256(self.path.read_bytes()).hexdigest()
        insist(
            digest
            == read("configs/sim_real_alignment.json")["real_calibrations"]["follower"][
                "calibration_sha256"
            ],
            "Не совпадает хеш калибровки",
        )
        insist(
            any(
                d.device == hw["port"] and d.serial_number == "5B42133902"
                for d in list_ports.comports()
            ),
            "Проверьте порт follower",
        )
        self.robot = SO101Follower(
            SO101FollowerConfig(
                port=hw["port"], id=hw["id"], calibration_dir=self.path.parent, use_degrees=True
            )
        )
        self.bus = self.robot.bus
        self.digest = digest

    def connect_monitor(self):
        insist(tuple(self.bus.motors) == JOINTS, "Порядок моторов")
        self.health = StsMonitor(
            self.bus, JOINTS, self.robot.calibration, getattr(self, "monitor", None)
        )
        self.thermal_profile = self.health.profile
        print(describe(self.thermal_profile), flush=True)

    def __enter__(self):
        self.bus.connect()
        try:
            self.connect_monitor()
            self.inspect()
        except BaseException:
            self.__exit__()
            raise
        return self

    def get(self, reg="Present_Position", norm=True):
        return self.health.sample(reg, norm)

    def inspect(self, *, expect_torque=True):
        self.health.log = getattr(self, "monitor", None)
        temp, volts = self.health.inspect(expect_torque)
        return [temp.tolist(), volts.tolist()]

    def __exit__(self, *args):
        # При входе приводы уже удерживали позу. Не обесточивать руку на высоте.
        self.health = None
        self.bus.disconnect(disable_torque=False)


def check_tracking(arm, x, previous, limits, *, context=None):
    """Единичное несогласованное чтение не прерывает проход. Пока проверяем, целей нет."""

    def matches(values):
        return bool(np.all(np.abs(values[: len(limits)] - previous[: len(limits)]) < limits))

    if matches(x):
        return x
    if isinstance(getattr(arm, "health", None), StsMonitor):
        x = arm.health.sample("Present_Position", True, recheck_pose=True)
    error = abs(x[: len(limits)] - previous[: len(limits)])
    if not matches(x):
        i = int(np.argmax(error / np.asarray(limits)))
        unit = "%" if i == 5 else "°"
        if context is not None:
            root, phase, index, planned = context
            dump(
                root / "tracking-stop.json",
                dict(
                    phase=phase,
                    command_count=index,
                    reason="tracking",
                    joint=JOINTS[i],
                    error=float(error[i]),
                    limit=float(limits[i]),
                    unit=unit,
                    last_command=previous.tolist(),
                    measured=x.tolist(),
                    not_sent=planned.tolist(),
                ),
            )
        raise RuntimeError(
            f"Отставание {JOINTS[i]} · {error[i]:.4f}{unit}, допуск {limits[i]:.2f}{unit} · "
            f"цель {previous[i]:.2f}, измерение {x[i]:.2f}"
        )
    return x


def wait_for_tracking(to_view, phase, x, target, bounds):
    # Check the upcoming target against the active phase's limits before sending it.
    return (
        to_view
        or phase in ("survey", "withdraw", "reset", "retreat", "elbow_up", "away", "fold", "ready")
    ) and (np.any(abs(target[:5] - x[:5]) > bounds - 0.10))


def motor_limits(cal, setup):
    bounds = calibration_bounds(cal, JOINTS)
    return np.stack([action_for_sim(u, setup) for u in bounds], axis=1)


def bind_motor_limits(model, cal):
    # Только экземпляр физического контроллера. USD симулятора остаётся без изменений.
    model.limits = motor_limits(cal, PROFILE)
    return model


class Camera:
    def __enter__(self):
        from cv2_enumerate_cameras import enumerate_cameras

        c = next(iter(read("configs/hardware.local.json")["cameras"].values()))
        matches = [
            d.index for d in enumerate_cameras(cv2.CAP_DSHOW) if (d.vid, d.pid) == (0x1E45, 0x0209)
        ]
        insist(len(matches) == 1, "Требуется одна USB-камера запястья 1E45:0209")
        idx = matches[0]
        if idx != c["index_or_path"]:
            print("WRIST · DirectShow", idx, "· USB 1E45:0209", flush=True)
        self.cam = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        insist(self.cam.isOpened(), "Камера занята")
        for prop, val in [
            (cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG")),
            (3, 640),
            (4, 480),
            (cv2.CAP_PROP_FPS, 30),
        ]:
            self.cam.set(prop, val)
        self.sample = None
        self.stop = threading.Event()
        self.worker = threading.Thread(target=self._read, daemon=True)
        self.worker.start()
        for _ in range(500):
            if self.sample and self.sample[0] >= 12:
                return self
            sleep(0.01)
        self.__exit__()
        raise RuntimeError("Камера не отдала кадры")

    def _read(self):
        i = 0
        while not self.stop.is_set():
            ok, bgr = self.cam.read()
            if not ok or bgr.shape != (480, 640, 3):
                break
            i += 1
            self.sample = (i, monotonic(), bgr)

    def __exit__(self, *args):
        self.stop.set()
        self.worker.join(1.0)
        if not self.worker.is_alive():
            self.cam.release()


def tips(model, q):
    f = model.forward(q)
    return np.stack([(f["gripper"] @ model.fixed_tip)[:3], (f["jaw"] @ model.jaw_tip)[:3]]) - [
        0.0,
        0.0,
        TABLE,
    ]


def edges(model, q):
    # Крайние точки из scripts/fit_wrist_camera.py. Центры IK расположены выше видимых концов.
    f = model.forward(q)
    fixed = np.array([[-10, 1.5, -103.9], [-7.9, -5.24, -94.43], [-9.9, -6.54, -84.43]]) * 0.001
    jaw = np.array([[-10, -81.5, 17.5], [-12.3, -72, 23.82], [-10.3, -62, 25.1]]) * 0.001

    def apply(frame, vertices):
        return vertices @ frame[:3, :3].T + frame[:3, 3] - [0.0, 0.0, TABLE]

    return np.vstack([apply(f["gripper"], fixed), apply(f["jaw"], jaw)])


def workspace_vertices(model, q, floor, measured):
    """Общие пределы стенда. Минимальную высоту краёв дополнительно проверяет режим движения."""
    insist(np.isfinite(q).all() and q.shape == (6,), "Некорректные углы")
    tol = np.deg2rad([0, 0, 0, 1, 0, 0]) if measured else 0.0001
    insist(
        np.all(q >= model.limits[:, 0] - tol) and np.all(q <= model.limits[:, 1] + tol),
        f"За границами модели {np.rad2deg(q)}",
    )
    p = tips(model, q)
    insist(
        p[:, 2].min() >= floor
        and p[:, 2].max() <= 0.30
        and p[:, 0].min() > 0.042
        and abs(p[:, 1]).max() < 0.234,
        f"За границами стенда {p.round(4)}",
    )
    # Правый край стенда и шнур возле ноутбука. На малой высоте допускаем только внутреннюю часть цели.
    insist(
        p[:, 1].min() > -0.148
        and not np.any((p[:, 2] < 0.057) & (p[:, 1] < -0.065) & (p[:, 0] < 0.205)),
        f"Вне рабочей области у кабеля {p.round(4)}",
    )
    e = edges(model, q)
    insist(e[:, 1].min() > -0.150, f"Границы пальцев {e.round(4)}")
    vertices = np.vstack((p, e))
    # Подстраиваемся под проекцию дальней кромки реального коврика, за ней лежат провода.
    insist(
        np.max((vertices[:, :2] - MAT_CENTER) @ MAT_AXES[0]) < FAR_EDGE,
        "Палец у дальней кромки с проводами",
    )
    return vertices


def pose_check(model, q, floor, measured=False):
    vertices = workspace_vertices(model, q, floor, measured)
    e = vertices[2:]
    insist(e[:, 2].min() > (0.006 if measured else 0.010), f"Границы пальцев {e.round(4)}")
    return vertices


def check_view_links(model, q):
    # При нестандартном развороте запястье или камера могут оказаться ниже концов пальцев.
    frames = model.forward(q)
    frame = frames["gripper"]
    camera_z = frame[2, 3] + frame[2, :3] @ PROFILE["wrist"]["position"]
    insist(
        min(camera_z, *(frames[n][2, 3] for n in ("lower_arm", "wrist", "gripper", "jaw")))
        > TABLE + 0.065,
        "Низкое положение звена или камеры при возврате",
    )


def build(model, start, phases, cal, *, fixed_timing=False, lift_start=None):
    last = action_for_sim(start, PROFILE)
    low, high = calibration_bounds(cal, JOINTS)
    plan = []
    for label, q in trajectory(last, phases, SPEED, ACCEL, fixed_timing=fixed_timing):
        u = state_for_policy(q, PROFILE)
        insist(np.all(u >= low - 1e-9) and np.all(u <= high + 1e-9), "Границы привода")
        if lift_start is not None:
            insist(
                fixed_timing and label == "view_lift" and len(phases) == 1,
                "Начальная высота применима только к короткому отрыву",
            )
            p = pose_check(model, q, 0.010)
            insist(np.all(p[:2, 2] >= lift_start - 1e-8), "Снижение центра пальца при отрыве")
        else:
            p = pose_check(
                model, q, 0.018 if label in PICK_LOW else 0.024 if label in NEAR else 0.045
            )
        if label in SLIDE or label in {
            "align",
            "pregrasp",
            "descend",
            "close",
            "lift",
            "transfer",
            "lower",
            "release",
            "retreat",
            "survey",
        }:
            # В точке подбора измерено +0.29/-0.09/+0.25°. У дальней цели плечо проседает сильнее.
            delta = [0.4, 1.2, 0.3, 0.4, 0.5, -0.5] if label in PICK_LOW else [0, 3.2, 0.8, 0, 0, 0]
            pose_check(
                model, q + np.deg2rad(delta), 0.01 if label in NEAR else 0.038, measured=True
            )
        plan.append((label, u, p))
    insist(1 <= len(plan) <= 1800, "Длина плана")
    cmds = np.vstack([last, last] + [action_for_sim(u, PROFILE) for _, u, _ in plan])
    insist(np.all(np.abs(np.rad2deg(np.diff(cmds, axis=0))) * HZ <= SPEED + 1e-5), "Скорость")
    insist(
        np.all(np.abs(np.rad2deg(np.diff(cmds, n=2, axis=0))) * HZ**2 <= ACCEL + 1e-5), "Ускорение"
    )
    return plan


def pickup(model, goal, obs):
    start = action_for_sim(goal, PROFILE)
    insist(max(abs(np.rad2deg(start) - PICK_VIEW)) < 1.2, "Не в позиции наблюдения")
    x, y = obs["xy"]
    insist(0.182 < x < 0.26 and 0.025 < y < 0.115 and np.hypot(x, y) < 0.27, "Заяц вне зоны пробы")
    center = np.asarray(obs["xy"]) + np.asarray(IK["pickup_offset_mm"]) * 0.001
    drop = np.asarray(IK["drop_mm"]) * 0.001
    insist(max(abs(drop * 1000 - IK["measured_goal_mm"])) < 32, "Точка вне цели")
    phases = waypoints(model, start, dict(obs, xy=center), TABLE, drop, IK["assist"])
    phases.append(("survey", np.deg2rad(GOAL_VIEW), 65, 20))
    return phases


def collect_phases(model, goal, obs):
    x, y = obs["xy"]
    insist(
        abs(x - 0.2275) < 0.015 and abs(y - 0.080) < 0.014 and abs(obs["angle"] - 0.198) < 0.26,
        "Разложите зайца ближе к проверенной позе",
    )
    phases = pickup(model, goal, obs)
    center = np.asarray(obs["xy"]) + np.asarray(IK["pickup_offset_mm"]) * 0.001
    above = waypoints(
        model,
        action_for_sim(goal, PROFILE),
        dict(obs, xy=center),
        TABLE,
        np.asarray(IK["drop_mm"]) * 0.001,
        dict(IK["assist"], grasp_mm=35),
    )
    dwell = {"lift": 108, "transfer": 164, "retreat": 99}
    rest = [(n, q, max(t, dwell.get(n, 0)), h) for n, q, t, h in phases[2:] if n != "survey"]
    return [phases[0], ("pregrasp", above[1][1], 45, 10), ("descend", phases[1][1], 55, 12), *rest]


def verify_start(model, x, img, obs):
    q = action_for_sim(x, PROFILE)
    fresh = white_rabbit(model, q, PROFILE["wrist"], img[:, :, ::-1], obs["box"], TABLE)
    delta = np.linalg.norm(np.subtract(fresh["xy"], obs["xy"]))
    insist(
        monotonic() - obs["observed_at"] < 90
        and delta < 0.004
        and abs(np.sin(fresh["angle"] - obs["angle"])) < 0.12
        and abs(fresh["pixels"] / obs["pixels"] - 1) < 0.10,
        "Кадр устарел или положение объекта изменилось",
    )


def miss_phases(phases):
    poses = {n: q for n, q, _, _ in phases}
    return [
        ("reopen", poses["descend"], 45, 12),
        ("withdraw", poses["align"], 50, 12),
        ("reset", np.deg2rad(PICK_VIEW), 60, 20),
    ]


def paused_attempt(args, goal):
    insist(
        args.source
        and Path(args.source).name == args.source
        and args.source.startswith(("pick-", "deepen-")),
        "Укажите исходную попытку",
    )
    src = OUT / args.source
    meta = read(src / "plan.json")
    last = json.loads((src / "steps.jsonl").read_bytes().splitlines()[-1])
    poses = {n: np.array(x) for n, x in meta["endpoints"]}
    insist(
        meta["stage"] in ("pick", "deepen")
        and meta["armed"]
        and last["phase"] == "descend"
        and read(src / "failure.json")["error"] == "Стоп оператором"
        and max(abs(goal - poses["descend"])) < 0.15
        and max(abs(goal - last["action"])) < 0.15
        and goal[5] > 36,
        "Разрешено только из конца снижения",
    )
    return src, meta, poses


def same_scene(reference, frame):
    delta = cv2.absdiff(reference, frame)
    insist(delta.mean() < 9.0 and (delta > 45).mean() < 0.025, "Изменилась сцена перед снижением")


def return_source(args):
    insist(
        args.source == Path(args.source).name and args.source.startswith(("pick-", "ready-")),
        "Нужна запись",
    )
    src = OUT / args.source
    meta = read(src / "plan.json")
    last = json.loads((src / "steps.jsonl").read_bytes().splitlines()[-1])
    seen = set()
    while meta["stage"] == "ready":
        insist(src not in seen and len(seen) < 5, "Требуется осмотр возвращения")
        seen.add(src)
        prior = meta["previous"]
        insist(
            meta["armed"]
            and last["phase"] == "withdraw"
            and prior == Path(prior).name
            and prior.startswith(("pick-", "ready-"))
            and (src / "failure.json").is_file(),
            "Неизвестный отход",
        )
        src = OUT / prior
        meta = read(src / "plan.json")
    return src, meta, last


def short_return(goal):
    start = goal.copy()
    up = start.copy()
    up[2] = -35.0
    center = up.copy()
    center[0] = -3.0
    carry = center.copy()
    carry[2] = -24.0
    carry[4:] = [6.0, 32.0]
    return [
        ("elbow_up", action_for_sim(up, PROFILE), 65, 12),
        ("away", action_for_sim(center, PROFILE), 135, 10),
        ("fold", action_for_sim(carry, PROFILE), 113, 10),
        ("ready", np.deg2rad(PICK_VIEW), 290, 24),
    ]


def released(src):
    return (
        (src / "done.json").exists()
        and read(src / "done.json").get("result") == "complete"
        and (src / "end-release.png").is_file()
    )


def select(args, model, goal):
    if args.stage == "park":
        insist(verified_return(args), "Нужна завершённая укладка")
        done = read(OUT / args.source / "done.json")
        if args.resume_park:
            insist(
                Path(args.resume_park).name == args.resume_park
                and args.resume_park.startswith("park-"),
                "Укажите прерванную парковку",
            )
            prev = OUT / args.resume_park
            m = read(prev / "plan.json")
            last = json.loads((prev / "steps.jsonl").read_bytes().splitlines()[-1])
            insist(
                m["previous"] == args.source
                and m["origin"] == args.origin
                and m["stage"] == "park"
                and (prev / "failure.json").exists()
                and last["phase"] == "ready"
                and max(abs(goal - last["action"])) < 0.15
                and max(abs(goal - [-9.46, 6.56, -4.2, 92.29, 2.47, 30.93])) < 0.2,
                "Поза парковки изменилась",
            )
            prefix = []
        else:
            insist(
                max(abs(goal - done["goal"])) < 0.15
                and max(abs(goal - [31.7, 27.3, -28.2, 98.1, 37.7, 42.17])) < 0.3,
                "Нужна проверенная поза отвода",
            )
            prefix = short_return(goal)
        insist(
            args.origin
            and Path(args.origin).name == args.origin
            and args.origin.startswith("view-"),
            "Укажите журнал начального подъёма",
        )
        d = OUT / args.origin
        record = read(d / "plan.json")
        insist(
            (d / "done.json").exists()
            and record["stage"] == "view"
            and record["armed"]
            and record["joints"] == list(JOINTS)
            and record["calibration_sha256"]
            == read("configs/sim_real_alignment.json")["real_calibrations"]["follower"][
                "calibration_sha256"
            ],
            "Исходная поза не подтверждена",
        )
        saved = dict(record["endpoints"])
        view = action_for_sim(saved["view"], PROFILE)
        bend = action_for_sim(saved["check"], PROFILE)
        end = action_for_sim(record["initial"], PROFILE)
        insist(
            max(abs(np.rad2deg(view) - VIEW)) < 0.1
            and max(abs(np.rad2deg(bend) - [-12, -88, 77, 48, -4, -6])) < 0.1
            and max(abs(np.rad2deg(end) - [-12.7, -99.91, 89.82, 44.54, -5.49, -8.90])) < 0.1,
            "Изменились ориентиры парковки",
        )
        return prefix + [
            ("reverse_view", view, 66, 10),
            ("reverse_rise", bend, 390, 20),
            ("stow", end, 68, 22),
        ]
    if args.stage == "finish":
        insist(
            args.source
            and args.source.startswith("pick-")
            and args.source == Path(args.source).name,
            "Нужна исходная запись",
        )
        src = OUT / args.source
        m = read(src / "plan.json")
        last = json.loads((src / "steps.jsonl").read_bytes().splitlines()[-1])
        insist(
            last["phase"] == "transfer"
            and max(abs(goal - last["action"])) < 0.15
            and read(src / "failure.json")["error"].startswith("Температура")
            and m["stage"] == "pick"
            and 8 < goal[-1] < 18
            and m["config"] == IK,
            "Не совпала поза переноса",
        )
        endpoints = dict(m["endpoints"])
        ph = []
        for n, t, h in [
            ("transfer", 110, 12),
            ("lower", 48, 8),
            ("release", 95, 12),
            ("retreat", 99, 30),
        ]:
            v = np.array(endpoints[n])
            if n in ("transfer", "lower"):
                v[-1] = goal[-1]
            ph.append((n, action_for_sim(v, PROFILE), t, h))
        return ph
    if args.stage == "retry":
        insist(
            args.source
            and Path(args.source).name == args.source
            and args.source.startswith("pick-"),
            "Нет попытки",
        )
        src = OUT / args.source
        last = json.loads((src / "steps.jsonl").read_bytes().splitlines()[-1])
        insist(
            last["phase"] == "align"
            and max(abs(goal - last["action"])) < 0.15
            and (src / "failure.json").exists()
            and edges(model, action_for_sim(goal, PROFILE))[:, 2].min() > 0.064,
            "Повтор допускается из положения над фигуркой",
        )
        return [("ready", np.deg2rad(PICK_VIEW), 54, 14)]
    if args.stage == "center":
        insist(
            args.source
            and args.source.startswith("retract-")
            and args.source == Path(args.source).name,
            "Нужен источник над центром коврика",
        )
        src = OUT / args.source
        last = json.loads((src / "steps.jsonl").read_bytes().splitlines()[-1])
        insist(
            last["phase"] == "ready"
            and max(abs(goal - last["action"])) < 0.15
            and max(abs(goal - [1.55, 23.88, -17.39, 97.62, 7.74, 31.91])) < 0.2
            and (src / "failure.json").is_file(),
            "Не совпадает поза возврата",
        )
        middle = goal.copy()
        middle[[0, 2, 4]] = [-6, -16.6, 1]
        return [
            ("fold", action_for_sim(middle, PROFILE), 72, 9),
            ("ready", np.deg2rad(PICK_VIEW), 213, 24),
        ]
    if args.stage == "retract":
        insist(
            args.source
            and args.source.startswith("ready-")
            and args.source == Path(args.source).name,
            "Нужен остановленный отвод над пустым ковриком",
        )
        src = OUT / args.source
        last = json.loads((src / "steps.jsonl").read_bytes().splitlines()[-1])
        insist(
            last["phase"] == "ready"
            and max(abs(goal - last["action"])) < 0.15
            and max(abs(goal - [1.64, 24.1, -23.8, 97.7, 7.8, 32])) < 0.2
            and (src / "failure.json").is_file(),
            "Не совпадает поза над ковриком",
        )
        fold = goal.copy()
        fold[2] += 6.3
        return [
            ("fold", action_for_sim(fold, PROFILE), 72, 18),
            ("ready", np.deg2rad(PICK_VIEW), 340, 26),
        ]
    if args.stage == "unload":
        insist(
            args.source
            and Path(args.source).name == args.source
            and args.source.startswith("pick-"),
            "Нет записи",
        )
        src = OUT / args.source
        meta = read(src / "plan.json")
        last = json.loads((src / "steps.jsonl").read_bytes().splitlines()[-1])
        poses = {n: action_for_sim(x, PROFILE) for n, x in meta["endpoints"]}
        insist(
            meta["armed"]
            and meta["stage"] == "pick"
            and last["phase"] == "lift"
            and (src / "failure.json").exists()
            and max(abs(goal - last["action"])) < 0.15,
            "Неизвестное положение",
        )
        hold = action_for_sim(goal, PROFILE)
        come_down = poses["pregrasp"] * 0.8 + poses["align"] * 0.2
        insist(
            np.max(abs(come_down[:5] - hold[:5])) < 0.22
            and edges(model, come_down)[0, 2] < edges(model, hold)[0, 2],
            "Не совпала точка возврата",
        )
        return [
            ("lower", np.r_[come_down[:5], hold[-1]], 45, 10),
            ("reopen", come_down, 70, 12),
            ("withdraw", poses["align"], 70, 14),
            ("reset", np.deg2rad(PICK_VIEW), 60, 20),
        ]
    if args.stage == "back":
        src, meta, poses = paused_attempt(args, goal)
        high = action_for_sim(poses["align"] if "align" in poses else meta["aligned"], PROFILE)
        high[5] = action_for_sim(goal, PROFILE)[5]
        return [("withdraw", high, 65, 12), ("reset", np.deg2rad(PICK_VIEW), 60, 18)]
    if args.stage == "view":
        insist(
            np.max(abs(goal[:5] - np.array([-13, -100, 96, 47, -5]))) < 4 and goal[-1] < 5,
            "Нужна проверенная исходная поза",
        )
        return [
            ("check", np.deg2rad([-12, -88, 77, 48, -4, -6]), 45, 16),
            ("view", np.deg2rad(VIEW), 80, 24),
        ]
    if args.stage in ("target", "ready"):
        target = GOAL_VIEW if args.stage == "target" else PICK_VIEW
        expected = [VIEW, PICK_VIEW] if args.stage == "target" else [GOAL_VIEW, VIEW]
        if args.stage == "ready" and args.source:
            insist(
                Path(args.source).name == args.source
                and args.source.startswith(("finish-", "pick-", "ready-")),
                "Неверный источник",
            )
            src = OUT / args.source
            if returning_from_center(src):
                last = json.loads((src / "steps.jsonl").read_bytes().splitlines()[-1])
                insist(
                    last["phase"] == "ready"
                    and max(abs(goal - last["action"])) < 0.15
                    and max(abs(goal - [-3, 27, -24, 98, 6, 32])) < 0.6,
                    "Не совпадает поза в центре коврика",
                )
                return [("ready", np.deg2rad(PICK_VIEW), 290, 26)]
            if released(src):
                m = read(src / "plan.json")
                insist(
                    m["stage"] in ("finish", "pick")
                    and m["armed"]
                    and m["config"] == IK
                    and max(abs(goal - read(src / "done.json")["goal"])) < 0.15
                    and max(abs(goal - [31.7, 27.3, -28.2, 98.1, 37.7, 42.17])) < 0.3,
                    "Не совпадает поза над целью",
                )
                return short_return(goal)
            src, meta, last = return_source(args)
            insist(
                meta["armed"]
                and meta["stage"] == "pick"
                and last["phase"] in ("retreat", "survey", "withdraw")
                and (src / "end-release.png").is_file()
                and max(abs(goal - last["action"])) < 0.15
                and goal[-1] > 26
                and (
                    last["phase"] == "withdraw"
                    or edges(model, action_for_sim(goal, PROFILE))[:, 2].min() > 0.055
                )
                and abs(goal[0] - 32) < 1.5,
                "Неизвестная поза после укладки",
            )
            # Удаляемся без резкого изменения направления и без закрытия над фигуркой.
            stages = []
            if last["phase"] == "withdraw" and 23 < goal[1] < 25.5 and -30 < goal[2] < -27:
                # Сначала повернуться от ноутбука без дополнительного усилия в плече.
                middle = goal.copy()
                middle[0] = 2
                fold = middle.copy()
                fold[2] += 4.0
                fold[4:] = 8, 32
                return [
                    ("away", action_for_sim(middle, PROFILE), 132, 12),
                    ("fold", action_for_sim(fold, PROFILE), 96, 14),
                    ("ready", np.deg2rad(PICK_VIEW), 280, 26),
                ]
            if last["phase"] == "withdraw":
                high = goal.copy()
                high[1] = 22
                insist(
                    goal[1] > 25.5
                    and edges(model, action_for_sim(high, PROFILE))[:, 2].min() > 0.065,
                    "Проверка подъёма",
                )
                stages.append(("withdraw", action_for_sim(high, PROFILE), 138, 10))
            elif goal[1] > 25.5:
                stages.append(
                    ("withdraw", action_for_sim([31.5, 22, -27.5, 97, 36, 42], PROFILE), 138, 10)
                )
            return stages + [
                ("survey", np.deg2rad(GOAL_VIEW), 245, 14),
                ("ready", np.deg2rad(PICK_VIEW), 80, 26),
            ]
        insist(
            any(np.max(abs(np.rad2deg(action_for_sim(goal, PROFILE)) - a)) < 1.2 for a in expected),
            "Нужна предварительно проверенная поза",
        )
        return [(args.stage, np.deg2rad(target), 80, 26)]
    raise ValueError(args.stage)


class ViewRequested(Exception):
    """Оператор прервал текущий план, чтобы перейти в обзор."""


class Window:
    def __init__(self, control):
        import tkinter as tk

        self.api = ctypes.windll.user32
        self.api.GetForegroundWindow.restype = ctypes.c_void_p
        self.win = tk.Tk()
        self.win.title("SO-101   /   IK PILOT")
        self.win.attributes("-topmost", True)
        self.ready = False
        self.return_button = control == "return_button"
        self.auto_once = control == "auto_once"
        self.deadline = 0.0
        self.key, self.key_name = {
            "space": (0x20, "ПРОБЕЛ"),
            "rshift": (0xA1, "ПРАВЫЙ SHIFT"),
            "auto_once": (0xA1, "ПРАВЫЙ SHIFT"),
            "mouse": (0x01, "ЛКМ НА КАДРЕ"),
            "return_button": (0x20, "СТОП"),
        }[control]
        self.mouse_down_in_picture = False
        self.win.configure(bg="#0e1c2c")
        self.head = tk.Label(
            self.win, bg="#0e1c2c", fg="white", font=("Segoe UI", 16, "bold"), pady=8
        )
        self.head.pack()
        self.pic = tk.Label(self.win, bg="#0e1c2c")
        self.pic.pack()
        self.pic.bind("<ButtonPress-1>", self.press)
        self.pic.bind("<ButtonRelease-1>", self.release)
        self.pic.bind("<Leave>", self.release)
        help_text = (
            "Кнопка запускает один этап · Будьте у выключателя\nEsc, пробел или выход из окна — СТОП"
            if self.return_button
            else f"Держите {self.key_name} для движения  ·  Отпустите для паузы\nEsc — прекратить проход и удерживать позу"
        )
        if self.auto_once:
            help_text = "Один автоматический проход  ·  Не входите в рабочую зону\nEsc, правый Shift или кнопка СТОП — остановить"
            self.win.bind("<KeyPress-Shift_R>", self.abort)
        tk.Label(
            self.win, text=help_text, bg="#0e1c2c", fg="#7dfad6", font=("Segoe UI", 13), pady=10
        ).pack()
        self.cancel = False
        self.win.protocol("WM_DELETE_WINDOW", self.abort)
        self.win.bind("<Escape>", self.abort)
        actions = tk.Frame(self.win, bg="#0e1c2c")
        actions.pack(fill="x", padx=8, pady=6)
        self.view_requested = False
        self.view_button = tk.Button(
            actions,
            text="В обзор",
            command=self.request_view,
            bg="#9dc8ff",
            fg="#0e1c2c",
            font=("Segoe UI", 13, "bold"),
        )
        self.button = tk.Button(
            actions,
            text="Зона свободна  ·  Разрешить управление",
            command=self.accept,
            bg="#52edbe",
            fg="#0e1c2c",
            font=("Segoe UI", 13, "bold"),
        )
        self.button.pack(side="left", fill="x", expand=True)
        if self.auto_once:
            self.button.configure(text="СТОП", command=self.abort, bg="#ff857c")
            # Кнопка Tk по умолчанию также реагирует на пробел при фокусе.
            self.button.bind("<KeyPress-space>", lambda event: "break")
            self.button.bind("<KeyRelease-space>", lambda event: "break")
        self.blank = tk.PhotoImage(width=640, height=480)
        self.pic.configure(image=self.blank)
        self.win.geometry(
            f"680x704+{max(0, (self.api.GetSystemMetrics(0) - 680) // 2)}+{max(0, (self.api.GetSystemMetrics(1) - 704) // 2)}"
        )
        self.win.update()
        self.win.lift()
        self.hwnd = int(self.win.wm_frame(), 0)
        print("READY_WINDOW", self.hwnd, self.win.winfo_geometry(), flush=True)
        self.last = 0
        self.released = False

    def abort(self, *a):
        self.cancel = True

    def allow_view(self, enabled):
        if enabled:
            self.view_button.pack(side="right", padx=(8, 0))
        else:
            self.view_button.pack_forget()

    def request_view(self):
        self.ready = self.released = self.mouse_down_in_picture = False
        self.view_requested = True

    def checkpoint(self, label):
        if self.auto_once:
            self.abort()
            raise InterruptedError("Остановлен одиночный проход. " + label)
        self.ready = self.released = self.mouse_down_in_picture = False
        self.button.config(text=label, state="normal", command=self.accept, bg="#52edbe")
        self.win.focus_set()

    def press(self, event):
        self.mouse_down_in_picture = (
            self.released and self.ready and self.api.GetForegroundWindow() == self.hwnd
        )

    def release(self, event):
        self.mouse_down_in_picture = False

    def accept(self):
        if self.return_button:
            if (
                self.api.GetForegroundWindow() != self.hwnd
                or self.api.GetAsyncKeyState(0x20) & 0x8000
            ):
                return
            self.ready = True
            self.deadline = monotonic() + 40.0
            self.button.config(text="СТОП", command=self.abort, bg="#ff857c")
            self.win.focus_set()
            print("RETURN_CONFIRMED", self.hwnd, flush=True)
            return
        self.ready = True
        self.released = False
        self.button.config(text="Теперь удерживайте " + self.key_name, state="disabled")
        self.win.focus_set()
        print("OPERATOR_READY", self.hwnd, flush=True)

    def held(self):
        if self.auto_once:
            if self.api.GetAsyncKeyState(0x1B) & 0x8000:
                reason = "Esc"
            elif self.api.GetAsyncKeyState(0xA1) & 0x8000:
                reason = "правый Shift"
            elif self.cancel:
                reason = "кнопка или закрытие окна"
            elif not self.win.winfo_viewable():
                reason = "окно скрыто"
            elif self.ready and monotonic() >= self.deadline:
                reason = "истёк срок"
            else:
                return self.ready
            self.abort()
            raise InterruptedError("Остановлен одиночный проход · " + reason)
        if self.return_button:
            if not self.ready:
                return False
            if (
                self.cancel
                or self.api.GetForegroundWindow() != self.hwnd
                or monotonic() > self.deadline
                or any(self.api.GetAsyncKeyState(k) & 0x8000 for k in (0x1B, 0x20))
            ):
                self.abort()
                raise InterruptedError("Остановлен этап возврата")
            return True
        if self.api.GetForegroundWindow() != self.hwnd:
            self.released = False
            self.mouse_down_in_picture = False
        return (
            self.ready
            and self.released
            and not self.cancel
            and (self.key != 0x01 or self.mouse_down_in_picture)
            and bool(self.api.GetAsyncKeyState(self.key) & 0x8000)
            and not self.api.GetAsyncKeyState(0x1B) & 0x8000
        )

    def show(self, img, msg):
        from PIL import ImageTk, Image

        if monotonic() - self.last > getattr(self, "preview_period", 0.09):
            self.last = monotonic()
            self.photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
            self.pic.config(image=self.photo)
            self.head.config(text=msg)
        self.win.update()
        if self.auto_once:
            return self.held()
        if self.cancel or self.api.GetAsyncKeyState(0x1B) & 0x8000:
            raise InterruptedError("Стоп оператором")
        if self.view_requested:
            self.view_requested = False
            raise ViewRequested("Оператор запросил обзор")
        if not self.api.GetAsyncKeyState(self.key) & 0x8000:
            self.released = True
        return self.held()


def returning_from_center(src):
    if not src.name.startswith("ready-") or not (src / "failure.json").exists():
        return False
    prev = read(src / "plan.json").get("previous")
    return bool(
        prev
        and Path(prev).name == prev
        and prev.startswith(("pick-", "finish-"))
        and released(OUT / prev)
    )


def verified_return(args):
    if (
        args.stage not in ("ready", "park")
        or not args.source
        or args.source != Path(args.source).name
    ):
        return False
    src = OUT / args.source
    return (src.name.startswith(("pick-", "finish-")) and released(src)) or returning_from_center(
        src
    )


def limits_for_motion(empty_return, carrying=False):
    return np.array([4.5, 10.0 if empty_return or carrying else 4.5, 4.5, 4.5, 4.5])


def empty_reset(stage, phase, empty):
    # The low withdrawal still uses its own near-table profile.
    return stage == "pick" and phase == "reset" and empty


def guard_empty_reset(model, x, prev, loads):
    # Only the open, raised return after a miss can use the same profile as VIEW.
    insist(
        min(x[5], prev[5]) > 23 and abs(x[5] - prev[5]) < 1.8 and loads[5] < 150,
        "Захват не свободен при возврате после промаха",
    )
    q = action_for_sim(x, PROFILE)
    check_view_links(model, q)
    insist(edges(model, q)[:, 2].min() > 0.039, "Недостаточный зазор для возврата после промаха")


def fixed_timing(args):
    # Отдельные процедуры выхода из контакта и ручного восстановления не ускоряем.
    return args.control == "return_button" or args.stage not in {
        "overview",
        "scan",
        "pick",
        "ready",
        "view",
    }


def motion_settings(args):
    fixed = fixed_timing(args)
    return dict(
        motion_profile="cubic" if fixed else PROFILE_ID,
        control_hz=PREVIOUS_HZ if fixed else HZ,
        clock="perf_counter",
    )


def execute(
    arm,
    cam,
    model,
    root,
    plan,
    initial,
    args,
    obs,
    recovery,
    *,
    window=None,
    title="",
    tilted_phases=None,
):
    if tilted_phases is not None:
        from real_ik_clearance import adjust_descent, guard_step

        insist(args.stage == "pick" and obs is not None, "Нет наблюдения наклонного захвата")
    checked_at_pregrasp = None
    win = Window(args.control) if window is None else window
    # Локальный наблюдатель может остановить движение исключением до отправки.
    observe_motion = getattr(win, "observe_motion", None)
    # Включается явно для обычной IK. Специальные выходы из контакта не меняем.
    split = 2 if getattr(win, "servo_substeps", 1) == 2 else 1

    def expand(start, path):
        if split == 1:
            return path
        return half_steps(start, path, SPEED, ACCEL, np.ptp(PROFILE["gripper_deg"]))

    if split == 2:
        insist(
            args.control in ("auto_once", "aspire_view")
            and not fixed_timing(args)
            and args.stage in ("overview", "pick", "scan", "ready")
            and window is not None
            and window.auto_once,
            "Этап не поддерживает промежуточные команды",
        )
        plan = expand(initial, plan)
        if recovery is not None:
            recovery = expand(next(u for n, u, _ in reversed(plan) if n == "close"), recovery)
        dump(
            root / "motor.json",
            dict(
                control_hz=HZ * split,
                ik_hz=HZ,
                count=len(plan),
                interpolation="clamped_cubic_half_steps",
                camera_pair=True,
            ),
        )
    begin = monotonic()
    prev = initial
    k = 0
    period = 1.0 / (motion_settings(args)["control_hz"] * split)
    last_t = 0
    last_frame = -1
    last_check = 0
    phase = None
    returning = verified_return(args)
    lift_off = args.stage == "view_relief"
    to_view = args.stage == "overview" or lift_off
    empty_lift = getattr(args, "empty_lift", None)
    if empty_lift is not None:
        insist(
            args.stage == "overview"
            and args.control == "aspire_view"
            and split == 2
            and obs is None
            and recovery is None
            and plan
            and all(n == "view_lift" for n, _, _ in plan),
            "Отдельный подъём допускает только вертикальный отвод",
        )
    measured_model = getattr(args, "start_model", model) if args.stage == "overview" else model
    elbow_first = getattr(args, "elbow_first", False)
    current_watch = getattr(args, "current_watch", False)
    if current_watch:
        insist(
            args.stage == "overview"
            and args.control == "return_button"
            and args.source == "overview-t3pfnyui"
            and not elbow_first,
            "Только отвод после подъёма локтем",
        )
    if elbow_first:
        insist(
            args.stage == "overview"
            and args.control == "return_button"
            and all(
                n == "view_lift" and max(abs((u - initial)[[0, 1, 4, 5]])) < 1e-6
                for n, u, _ in plan[:100]
            ),
            "Неверный отвод локтем",
        )
    if args.control == "return_button":
        insist(
            to_view
            and window is not None
            and window.return_button
            and not obs
            and all(n in ("view_lift", "view_center", "view") for n, _, _ in plan),
            "По кнопке разрешён только возврат",
        )
    if args.control == "auto_once":
        insist(
            window is not None
            and window.auto_once
            and args.stage in ("pick", "scan", "ready")
            and not args.pilot
            and not current_watch
            and not elbow_first
            and (args.stage != "pick" or (obs is not None and recovery is not None)),
            "Недопустимый этап одиночного прохода",
        )
    if lift_off:
        insist(
            len(plan) == args.lift_off.ticks + args.lift_off.settle
            and all(n == "view_lift" for n, _, _ in plan)
            and obs is None
            and args.control in ("space", "return_button")
            and window is not None,
            "Для отрыва разрешён только отдельный короткий подъём",
        )
    bounds = limits_for_motion(returning)
    history = []
    waiting = None
    resumed = bool(args.stage == "finish" and plan[0][0] in ("lift", "transfer"))
    hold = float(initial[-1]) if resumed else None
    empty = False
    checks = (
        {
            "close": "Заяц между пальцами, зазор до стола есть  ·  Закрыть",
            "transfer": "Заяц поднят, путь и провод свободны  ·  Перенести",
        }
        if args.pilot
        else {}
    )
    if args.pilot and args.stage == "slide":
        checks = {
            "slide_lower": "Палец за фигуркой, проводов нет · Снизить",
            "slide_in": "Есть зазор до стола, путь свободен · Сдвинуть",
        }
    names = {
        "view_lift": "Подъём пустого захвата",
        "view_center": "К центру коврика",
        "slide_high": "Подход к сдвигу",
        "slide_lower": "Над фигуркой",
        "slide_touch": "Касание фигурки",
        "slide_in": "Сдвиг к основанию",
        "slide_clear": "Отход вверх",
        "slide_view": "Проверка YOLO",
        "check": "Проверка подъёма",
        "elbow_up": "Подъём пустого захвата",
        "view": "В обзорную позу",
        "target": "Осмотр белого квадрата",
        "reverse_view": "К исходному обзору",
        "reverse_rise": "Складывание пустой руки",
        "stow": "Исходная поза",
        "ready": "Осмотр зайца",
        "away": "Отход от квадрата",
        "fold": "Уменьшение вылета",
        "align": "Подход сверху",
        "pregrasp": "Подход к захвату",
        "descend": "Медленное снижение",
        "close": "Захват",
        "lift": "Подъём",
        "transfer": "Перенос",
        "lower": "Снижение у цели",
        "release": "Раскрытие",
        "retreat": "Отход вверх",
        "survey": "Осмотр результата",
        "reopen": "Нет захвата · раскрытие",
        "withdraw": "Отход вверх",
        "reset": "Возврат к обзору",
    }
    if lift_off:
        names["view_lift"] = "Отрыв от коврика · " + (
            "только локоть" if args.lift_off.axis == 2 else "только плечо"
        )
    with (
        (root / "steps.jsonl").open("x", encoding="utf8") as log,
        (root / "wrist.bgr").open("xb") as vid,
    ):
        while k < len(plan):
            i, stamp, img = cam.sample
            insist(monotonic() - stamp < 0.14, "Устарел кадр")
            insist(monotonic() - begin < 900, "Тайм-аут оператора")
            name, u, p = plan[k]
            if name != phase:
                if name == "lift" and (hold is None or arm.get()[-1] < 9.0):
                    insist(
                        not resumed and recovery is not None, "Перед продолжением захват потерян"
                    )
                    print("EMPTY_GRIP", k, flush=True)
                    plan = plan[:k] + recovery
                    empty = True
                    hold = None
                    name, u, p = plan[k]
                    win.checkpoint("Захват пуст · Отпустите кнопку и подтвердите отход")
                if name in checks:
                    win.checkpoint(checks[name])
                if phase is not None:
                    cv2.imwrite(str(root / ("end-" + phase + ".png")), img)
                print("PHASE", name, k, flush=True)
                phase = name
            held = win.show(img, f"{title}{names.get(name, name)}   ·   {k}/{len(plan)}")
            now = monotonic()
            # Большой опрос удобнее сразу после записи, пока ждём следующий кадр.
            early = period if held and now - last_t < 0.010 else 0.0
            if now - last_check > (0.25 - early if held else 1.0):
                arm.inspect()
                last_check = monotonic()
            # Начинаем чтение осей до срока отправки. После любой паузы не нагоняем
            # расписание. Каждая точка IK требует новый кадр. На обоих полутактах
            # отдельно читаем приводы, проверяем возраст кадра и доступность остановки.
            due = last_t + period
            if (
                not held
                or (k % split == 0 and i == last_frame)
                or monotonic() < due - (0.008 if split == 2 else 0.012)
            ):
                sleep(0.001)
                continue
            carrying = args.stage in ("pick", "finish") and name in (
                "lift",
                "transfer",
                "lower",
                "release",
                "retreat",
            )
            sliding = args.stage == "slide"
            reset = empty_reset(args.stage, name, empty)
            bounds = limits_for_motion(
                returning or to_view or reset, carrying or (sliding and name == "slide_view")
            )
            x = check_tracking(arm, arm.get(), prev, np.r_[bounds, 6.0], context=(root, name, k, u))
            state_t = monotonic()
            if name in ("survey", "away") and args.stage in ("ready", "park"):
                insist(
                    edges(model, action_for_sim(x, PROFILE))[:, 2].min() > 0.055,
                    "Недостаточный отрыв от коврика",
                )
            if tilted_phases is not None and name == "descend" and checked_at_pregrasp is None:
                # Рука неподвижна. После расчёта заново проверяем пробел, камеру и состояние.
                samples = [x]
                for _ in range(4):
                    sleep(0.034)
                    samples.append(arm.get())
                insist(
                    max(abs(arm.get("Goal_Position") - prev)) < 0.15,
                    "Изменилась цель перед снижением",
                )
                dump(
                    root / "pregrasp.json",
                    dict(frame=k, previous=prev.tolist(), samples=[s.tolist() for s in samples]),
                )
                report, remaining, alternative = adjust_descent(
                    model, tilted_phases, prev, samples, arm.robot.calibration, obs
                )
                if remaining is not None:
                    remaining = expand(prev, remaining)
                    plan = plan[:k] + remaining
                    recovery = expand(
                        next(u for n, u, _ in reversed(remaining) if n == "close"), alternative
                    )
                dump(root / "clearance.json", dict(report, frame=k, count=len(plan)))
                print(
                    "CLEARANCE", k, report["shortened_mm"], report["corrected_min_mm"], flush=True
                )
                checked_at_pregrasp = (k, samples[-1])
                continue
            if tilted_phases is not None and name in ("descend", "close"):
                insist(checked_at_pregrasp is not None, "Пропущена проверка высоты")
                if k == checked_at_pregrasp[0]:
                    insist(
                        max(abs(x - checked_at_pregrasp[1])) < 0.35
                        and max(abs(arm.get("Goal_Position") - prev)) < 0.15,
                        "Изменилась поза перед снижением",
                    )
            load = None
            if carrying or returning or sliding or to_view or reset:
                loads = abs(arm.get("Present_Load", False))
                load = loads[1]
                if reset:
                    guard_empty_reset(model, x, prev, loads)
                if empty_lift is not None:
                    try:
                        empty_lift(x, prev, u, loads)
                    except RuntimeError as exc:
                        dump(
                            root / "lift-stop.json",
                            dict(
                                command_count=k,
                                phase=name,
                                error=str(exc),
                                measured=x.tolist(),
                                loads_raw=loads.tolist(),
                                last_command=prev.tolist(),
                                not_sent=u.tolist(),
                                edge_mm=float(
                                    edges(model, action_for_sim(x, PROFILE))[:, 2].min() * 1000
                                ),
                            ),
                        )
                        raise
                if to_view:
                    check_view_links(model, action_for_sim(x, PROFILE))
                    if k == 0 or monotonic() - last_t > 0.20:
                        insist(loads[5] < 150, "Нагрузка захвата перед возвратом")
                        insist(
                            max(abs(arm.get("Goal_Position") - prev)) < 0.15,
                            "Цель привода изменилась",
                        )
                        if k == 0:
                            insist(
                                max(abs(x - args.view_start)) < 0.7,
                                "Поза изменилась после расчёта возврата",
                            )
                    insist(x[-1] - prev[-1] < 2.5, "Возможный контакт захвата при возврате")
                    fingers = edges(model, action_for_sim(x, PROFILE))
                    if name == "view_lift":
                        origin = edges(model, action_for_sim(args.view_start, PROFILE))
                        insist(
                            fingers[:, 2].min() > origin[:, 2].min() - 0.004,
                            "Захват опускается вместо подъёма",
                        )
                    else:
                        insist(
                            fingers[:, 2].min() > 0.050,
                            "Недостаточный подъём перед поворотом к обзору",
                        )
                if sliding:
                    measured = edges(model, action_for_sim(x, PROFILE))
                    insist(measured[:, 2].min() > 0.014, "Малый зазор при сдвиге")
                    if name in SLIDE:
                        insist(abs(x[1] - prev[1]) < 2.3, "Смещение плеча при сдвиге")
                        insist(abs(x[3] - prev[3]) < 2.5, "Смещение запястья при сдвиге")
                        if name == "slide_in":
                            insist(measured[:, 2].min() > 0.018, "Низкая траектория сдвига")
                    if name == "slide_view":
                        insist(measured[:, 2].min() > 0.039, "Низкий отход после сдвига")
                folding = args.stage == "park" and name in ("reverse_view", "reverse_rise", "stow")
                if current_watch:
                    current = abs(arm.get("Present_Current", False)[1])
                    if 50 <= current < 60:
                        for _ in range(2):
                            sleep(0.006)
                            current = abs(arm.get("Present_Current", False)[1])
                            if current >= 50:
                                break
                    insist(
                        current < 50 and loads[2] < 230 and loads[3] < 200 and loads[5] < 150,
                        f"Ток плеча или нагрузка при отводе {current}, {loads}",
                    )
                    insist(
                        load < 360 and abs(x[1] - prev[1]) < 7.45,
                        "Отставание при подъёме пустой руки",
                    )
                # Обычный порог перегрузки всех осей проверен в Follower.get по данным STS.
                if elbow_first:
                    insist(loads[3] < 220 and loads[5] < 150, "Нагрузка запястья или захвата")
                    if k <= 100:
                        insist(
                            abs(arm.get("Goal_Position")[1] - initial[1]) < 0.01, "Изменение плеча"
                        )
                    if k == 100:
                        insist(
                            fingers[:, 2].min() > origin[:, 2].min() + 0.008,
                            "Локоть не поднял захват",
                        )
                if returning:
                    insist(x[-1] > 27 or folding, "Раскрытие при возврате")
                    insist(
                        edges(model, action_for_sim(x, PROFILE))[:, 2].min() > 0.025,
                        "Низкий возврат",
                    )
                if carrying and name == "lift":
                    insist(x[-1] >= 8.5, "Пропал контакт при подъёме")
                if carrying and name == "transfer":
                    insist(
                        edges(model, action_for_sim(x, PROFILE))[:, 2].min() > 0.026,
                        "Малый отрыв перед переносом",
                    )
                history.append((float(x[1]), float(prev[1])))
                if len(history) > 1 + 16 * split:
                    history.pop(0)
                    old_x, old_cmd = history[0]
                    insist(
                        not (
                            abs(x[1] - prev[1]) > 4.5
                            and abs(old_cmd - prev[1]) > 0.85
                            and abs(x[1] - old_x) < 0.16
                        ),
                        "Нет отклика плеча",
                    )
            let_settle = current_watch and (
                load >= 348
                or abs(x[1] - u[1]) > 7.30
                or (initial[1] - u[1] >= 0.76 and args.view_start[1] - x[1] < 0.16)
            )
            if (
                let_settle
                or (elbow_first and load >= 292)
                or wait_for_tracking(to_view, name, x, u, bounds)
            ):
                if waiting is None:
                    print("WAIT_TRACKING", k, x.round(2), flush=True)
                    waiting = monotonic()
                    waiting_start = x.copy()
                elapsed = monotonic() - waiting
                if elapsed >= (1.5 if let_settle else 8.0):
                    dump(
                        root / "tracking-stop.json",
                        dict(
                            phase=name,
                            command_count=k,
                            reason="settle_timeout",
                            wait_s=elapsed,
                            start=waiting_start.tolist(),
                            measured=x.tolist(),
                            last_command=prev.tolist(),
                            not_sent=u.tolist(),
                            limits=bounds.tolist(),
                        ),
                    )
                    raise RuntimeError(f"Пауза по отставанию {x.round(2)}")
                sleep(0.01)
                continue
            waiting = None
            if k == 0 and args.stage == "deepen":
                same_scene(cv2.imread(str(OUT / args.source / "stopped.png")), img)
            elif k == 0 and obs is not None:
                verify_start(model, x, img, obs)
            if name == "close" and hold is None and x[-1] - prev[-1] >= 3.0:
                hold = prev[-1]
                print("CONTACT", k, round(float(x[-1]), 2), round(float(hold), 2), flush=True)
            if resumed and k == 0:
                insist(x[-1] - prev[-1] > 0.6, "Не подтверждено удержание при продолжении")
            if name in ("transfer", "lower"):
                insist(
                    x[-1] >= 8.5, f"Возможна потеря захвата на этапе {name}: раскрытие {x[-1]:.2f}%"
                )
            if hold is not None and name in TRANSPORT:
                u = u.copy()
                u[-1] = max(hold, u[-1])
            if name == "reopen" and u[-1] < prev[-1]:
                u = u.copy()
                u[-1] = prev[-1]
            floor = 0.010 if name in NEAR else 0.038
            if lift_off:
                # Проверка высоты на каждом такте, запись только в выбранный привод.
                edge_z = args.lift_off.check(x, arm.get("Goal_Position"), loads, prev, u)
                if (
                    k
                    and args.lift_off.feedback
                    and edge_z >= args.lift_off.z + args.lift_off.stop_rise
                ):
                    print("LIFT_MEASURED", k, round(edge_z * 1000, 2), flush=True)
                    del plan[k:]
                    break
            else:
                measured_q = action_for_sim(x, PROFILE)
                if measured_model is not model and measured_q[1] >= model.limits[1, 0] + np.deg2rad(
                    0.3
                ):
                    # Плечо вошло в штатный диапазон с запасом на шум энкодера.
                    measured_model = model
                pose_check(measured_model, measured_q, floor, measured=True)
            if obs is not None or split == 2:
                pose_check(
                    model,
                    action_for_sim(u, PROFILE),
                    0.018 if name in PICK_LOW else 0.024 if name in NEAR else 0.045,
                )
            if tilted_phases is not None and name in ("descend", "close"):
                guard_step(model, x, prev, u)
            delay = due - monotonic()
            if delay > 0:
                if split == 2 and callable(getattr(type(win), "wait_tick", None)):
                    win.wait_tick(due)
                else:
                    sleep(delay)
            if not win.held():
                continue
            if observe_motion is not None and k % split == 0:
                observe_motion(name, state_t, float(x[-1]), float(prev[-1]))
            if not win.held():
                continue
            t = monotonic()
            insist(np.max(abs(u - prev)) <= 0.68, "Скачок команды")
            if t - state_t >= 0.09:
                print("SKIP_STATE", i, round(t - state_t, 3), flush=True)
                continue
            if t - stamp >= 0.09:
                insist(t - stamp < 0.14 and cam.sample[0] != i, "Задержка камеры")
                print("SKIP_STALE", i, round(t - stamp, 3), flush=True)
                continue
            if lift_off:
                j = args.lift_off.axis
                arm.bus.write("Goal_Position", JOINTS[j], float(u[j]))
            elif elbow_first and k < 100:
                arm.bus.sync_write("Goal_Position", {JOINTS[j]: float(u[j]) for j in (2, 3)})
            elif (args.stage == "retract" and name == "fold") or name == "elbow_up":
                # Только локоть, предыдущие цели остальных пяти приводов не меняются.
                arm.bus.write("Goal_Position", JOINTS[2], float(u[2]))
            elif (
                args.stage in ("ready", "park")
                and name in ("away", "fold")
                and abs(u[1] - initial[1]) < 1e-6
            ):
                arm.bus.sync_write(
                    "Goal_Position",
                    {j: float(v) for j, v in zip(JOINTS, u, strict=True) if j != JOINTS[1]},
                )
            else:
                arm.bus.sync_write("Goal_Position", dict(zip(JOINTS, u.tolist(), strict=True)))
            last_t = t
            row = dict(
                frame=k,
                time=t - begin,
                state_time=state_t - begin,
                cam_time=stamp - begin,
                cam_index=i,
                phase=name,
                state=x.tolist(),
                action=u.tolist(),
            )
            if lift_off:
                row.update(edge_z_mm=float(edge_z * 1000), loads_raw=loads.tolist())
            if reset or empty_lift is not None:
                row["shoulder_tracking_limit_deg"] = float(bounds[1])
                row["loads_raw"] = loads.tolist()
            if load is not None:
                row.update(shoulder_load_raw=float(load))
            if current_watch:
                row.update(shoulder_current_raw=float(current))
            vid.write(img.tobytes())
            log.write(json.dumps(row, allow_nan=False) + "\n")
            if k % split == 0:
                last_frame = i
            prev = u
            k += 1
            if k % 30 == 0:
                log.flush()
                print("FRAME", k, x.round(1), flush=True)
        if window is not None:
            cv2.imwrite(str(root / "after.png"), cam.sample[2])
            return "empty" if empty else "complete"
        win.head.config(text="Этап выполнен. Отпустите " + win.key_name + ".")
        win.button.config(text="Движение остановлено. Окно закроется автоматически.")
        win.win.update()
    sleep(0.45)
    cv2.imwrite(str(root / "after.png"), cam.sample[-1])
    win.win.after(1800, win.win.destroy)
    win.win.mainloop()
    return "empty" if empty else "complete"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=[
            "view",
            "target",
            "ready",
            "pick",
            "back",
            "deepen",
            "unload",
            "retract",
            "center",
            "retry",
            "finish",
            "park",
        ],
        required=True,
    )
    parser.add_argument("--origin", help="Журнал первого подъёма для парковки")
    parser.add_argument("--resume-park", help="Журнал остановки перед складыванием")
    parser.add_argument("--source", help="Имя предыдущей попытки при отходе")
    parser.add_argument(
        "--pilot", action="store_true", help="Проверка оператором перед захватом и переносом"
    )
    parser.add_argument(
        "--run", action="store_true", help="Разрешить движение при удержании выбранной кнопки"
    )
    parser.add_argument("--control", choices=["space", "rshift", "mouse"], default="space")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix=args.stage + "-", dir=OUT))
    print("OUTPUT", root, flush=True)
    model = SO101Kinematics()
    with Follower(monitor=root / "health.jsonl") as arm, Camera() as cam:
        bind_motor_limits(model, arm.robot.calibration)
        arm.inspect()
        x = arm.get()
        goal = arm.get("Goal_Position")
        print("STATE", x.round(2), "GOAL", goal.round(2), flush=True)
        if verified_return(args):
            insist(
                max(abs(x - goal)) <= 4.5
                and max(abs(np.delete(x - goal, 1))) < 3.0
                and edges(model, action_for_sim(x, PROFILE))[:, 2].min() > 0.039
                and x[-1] > 29,
                "Проверьте пустой захват и высоту",
            )
            for _ in range(10):
                sleep(0.05)
                insist(max(abs(arm.get() - x)) < 0.28, "Ожидайте стабилизации руки")
        elif args.stage == "retract":
            insist(
                max(abs(x - goal)) <= 4.4
                and max(abs(np.delete(x - goal, 1))) < 1.5
                and edges(model, action_for_sim(x, PROFILE))[:, 2].min() > 0.045,
                "Проверка над свободным ковриком",
            )
            for _ in range(10):
                sleep(0.05)
                insist(max(abs(arm.get() - x)) < 0.26, "Нестабильная опора")
        else:
            insist(max(abs(x - goal)) < 4, "Стартовое отклонение")
        if (
            args.stage == "ready"
            and args.source
            and args.source.startswith("ready-")
            and not verified_return(args)
        ):
            insist(edges(model, action_for_sim(x, PROFILE))[:, 2].min() > 0.048, "Проверка высоты")
            for _ in range(10):
                sleep(0.05)
                insist(max(abs(arm.get() - x)) < 0.25, "Позу не удаётся удержать")
        cv2.imwrite(str(root / "before.png"), cam.sample[-1])
        if args.stage == "finish":
            insist(x[-1] > goal[-1] + 0.6, "Проверьте удержание")
            for _ in range(5):
                arm.inspect()
                sleep(0.04)
        obs = None
        if args.stage == "pick":
            obs = locate(model, cam, arm, goal, PROFILE, TABLE, root)
            dump(root / "pose.json", obs)
            print(
                "RABBIT mm",
                np.round(np.asarray(obs["xy"]) * 1000, 1),
                "axis",
                round(np.rad2deg(obs["angle"]), 1),
                flush=True,
            )
            phases = collect_phases(model, goal, obs)
        elif args.stage == "deepen":
            src, prior, poses = paused_attempt(args, goal)
            insist(
                args.pilot and prior["calibration_sha256"] == arm.digest,
                "Только проба с остановками",
            )
            same_scene(cv2.imread(str(src / "stopped.png")), cam.sample[2])
            obs = prior["observation"]
            all_phases = pickup(model, state_for_policy(np.deg2rad(PICK_VIEW), PROFILE), obs)
            q = all_phases[1][1]
            diff = edges(model, action_for_sim(goal, PROFILE)) - edges(model, q)
            insist(
                abs(diff[:, :2]).max() < 0.002
                and 0.001 < diff[:, 2].min()
                and diff[:, 2].max() < 0.011,
                "Не вертикальное снижение или шаг вне 1–11 мм",
            )
            phases = [("descend", q, 55, 12), *all_phases[2:]]
            print("DOWN mm", np.round(diff[0] * 1000, 2), flush=True)
        else:
            phases = select(args, model, goal)
        plan = build(model, goal, phases, arm.robot.calibration, fixed_timing=fixed_timing(args))
        recovery = None
        if obs is not None:
            closed = state_for_policy(next(q for n, q, _, _ in phases if n == "close"), PROFILE)
            recovery = build(
                model,
                closed,
                miss_phases(all_phases if args.stage == "deepen" else phases),
                arm.robot.calibration,
            )
        meta = dict(
            schema=1,
            stage=args.stage,
            armed=args.run,
            control=args.control,
            pilot=args.pilot,
            source="real",
            observation=obs,
            config=IK,
            previous=args.source,
            origin=args.origin,
            resume_park=args.resume_park,
            **motion_settings(args),
            start=x.tolist(),
            initial=goal.tolist(),
            joint_error_limit_deg=limits_for_motion(verified_return(args)).tolist(),
            aligned=state_for_policy(all_phases[0][1], PROFILE).tolist()
            if args.stage == "deepen"
            else None,
            joints=JOINTS,
            calibration_sha256=arm.digest,
            task=CELL["task_instruction"],
            count=len(plan),
            endpoints=[(n, state_for_policy(q, PROFILE).tolist()) for n, q, _, _ in phases],
        )
        dump(root / "plan.json", meta)
        print(
            "CHECKED",
            len(plan),
            "ticks, minimum tip height mm",
            round(min(p[:, 2].min() for _, _, p in plan) * 1000, 2),
            flush=True,
        )
        if args.run:
            try:
                result = execute(arm, cam, model, root, plan, goal, args, obs, recovery)
            except BaseException as error:
                cv2.imwrite(str(root / "stopped.png"), cam.sample[2])
                dump(root / "failure.json", dict(error=str(error)))
                raise
            final = arm.get()
            print("DONE", final.round(2), flush=True)
            dump(
                root / "done.json",
                dict(final=final.tolist(), goal=arm.get("Goal_Position").tolist(), result=result),
            )


if __name__ == "__main__":
    main()
