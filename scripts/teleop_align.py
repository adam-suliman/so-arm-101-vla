"""Сверка поз перед штатным циклом LeRobot. Чтение до явного выбора оператора."""

from contextlib import ExitStack
from time import monotonic, sleep
import math
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

AXES = {
    "shoulder_pan": "Основание",
    "shoulder_lift": "Плечо",
    "elbow_flex": "Локоть",
    "wrist_flex": "Наклон кисти",
    "wrist_roll": "Поворот кисти",
    "gripper": "Захват",
}


def differences(source, current, calibration):
    if set(source) != set(AXES) or set(current) != set(AXES):
        raise RuntimeError("Проверьте состав приводов")
    result = {}
    for key in AXES:
        delta = current[key] - source[key]
        if not math.isfinite(delta):
            raise RuntimeError("Ошибка чтения " + key)
        ok = abs(delta) <= (12 if key == "gripper" else 10)
        if key != "gripper":
            m = calibration[key]
            ok = ok and abs(source[key]) <= (m.range_max - m.range_min) * 180 / 4095
        result[key] = (delta, ok)
    return result


def sense(arm, name="Present_Position"):
    return arm.bus.sync_read(name, normalize=name == "Present_Position", num_retry=1)


def match_idle_targets(arm):
    """Вызывается только после явного запуска и повторной сверки обеих рук."""
    torque = sense(arm, "Torque_Enable")
    if all(torque.values()):
        return
    if (
        any(torque.values())
        or any(sense(arm, "Status").values())
        or any(sense(arm, "Operating_Mode").values())
    ):
        raise RuntimeError("Проверьте состояние приводов ведомой руки")

    def encoders():
        return arm.bus.sync_read("Present_Position", normalize=False, num_retry=1)

    old = encoders()
    sleep(0.08)
    raw = encoders()
    if set(raw) != set(AXES) or any(
        abs(raw[k] - old[k]) > 2
        or not (arm.calibration[k].range_min <= raw[k] <= arm.calibration[k].range_max)
        for k in AXES
    ):
        raise RuntimeError("Положение ведомой руки нестабильно или вне калибровки")
    if raw != sense(arm, "Goal_Position"):
        # При записи цели этот контроллер может сразу включить удержание.
        arm.bus.sync_write("Goal_Position", raw.copy(), normalize=False)
        if sense(arm, "Goal_Position") != raw:
            raise RuntimeError("Не удалось подтвердить текущую позу перед включением")


def release_supported(arm, confirmed):
    if not confirmed:
        return
    before = sense(arm)
    sleep(0.12)
    after = sense(arm)
    if max(abs(before[k] - after[k]) for k in AXES) > 0.35 or any(sense(arm, "Status").values()):
        raise RuntimeError("Рука движется или привод сообщает об ошибке. Удержание сохранено.")
    if max(map(abs, sense(arm, "Present_Load").values())) >= 150:
        raise RuntimeError("Приводы под нагрузкой. Удержание сохранено.")
    arm.bus.sync_write("Torque_Enable", dict.fromkeys(AXES, 0), normalize=False)
    if any(sense(arm, "Torque_Enable").values()):
        raise RuntimeError("Удержание снято не на всех осях. Проверьте опору.")
    print("Удержание снято по команде оператора.", flush=True)


def align(leader, follower):
    import tkinter as tk
    from tkinter import messagebox
    from src.real_ik_health import StsMonitor, check_calibrated, describe

    with ExitStack() as stack:
        for arm in (leader, follower):
            arm.bus.connect()
            stack.callback(arm.bus.disconnect, disable_torque=False)
        check_calibrated(leader.bus, tuple(AXES), leader.calibration)
        base = ROOT / "outputs/real-ik"
        base.mkdir(parents=True, exist_ok=True)
        folder = Path(tempfile.mkdtemp(prefix="teleop-align-", dir=base))
        print("OUTPUT", folder, flush=True)
        monitor = StsMonitor(
            follower.bus, tuple(AXES), follower.calibration, folder / "health.jsonl"
        )
        print(describe(monitor.profile), flush=True)
        w = tk.Tk()
        stack.callback(w.destroy)
        w.title("SO-101 / Штатный телеоп")
        w.attributes("-topmost", True)
        w.configure(bg="#122131", padx=20, pady=15)
        run = cancel = release = False

        def request_start():
            nonlocal run
            run = True

        def request_cancel(*_):
            nonlocal cancel
            cancel = True

        def request_release():
            nonlocal release
            release = True

        w.protocol("WM_DELETE_WINDOW", request_cancel)
        w.bind("<Escape>", request_cancel)

        def label(text, size=12, color="white"):
            return tk.Label(w, text=text, font=("Segoe UI", size), fg=color, bg="#122131", pady=3)

        header = label("Сверка поз", 15)
        header.grid(row=0, columnspan=4)
        label("Двигайте ведущую руку к значениям ведомой. Красным отмечены расхождения.", 11).grid(
            row=1, columnspan=4
        )
        for j, t in enumerate(("Сустав", "Ведущая", "Ведомая", "Изменить на")):
            label(t, 11, "#a4bfd6").grid(row=2, column=j, padx=8)
        cells = {}
        for i, (k, name) in enumerate(AXES.items(), 3):
            label(name).grid(row=i, column=0, sticky="w")
            cells[k] = [label("") for _ in range(3)]
            for j, cell in enumerate(cells[k], 1):
                cell.grid(row=i, column=j)
        label(
            "Рука должна быть на опоре, зона свободна. При старте удержание кратко отключается.",
            10,
            "#fdd59b",
        ).grid(row=9, columnspan=4, pady=7)
        start = tk.Button(
            w,
            text="Запустить LeRobot  ·  60 Гц",
            font=("Segoe UI", 13, "bold"),
            bg="#6de4ba",
            state="disabled",
            command=request_start,
        )
        start.grid(row=10, columnspan=4, sticky="ew", pady=5)
        free = tk.Button(
            w,
            text="Снять удержание на опоре…",
            font=("Segoe UI", 11),
            command=request_release,
            state="disabled",
        )
        free.grid(row=11, columnspan=3, sticky="ew", pady=4)
        tk.Button(w, text="Выход", font=("Segoe UI", 11), command=request_cancel).grid(
            row=11, column=3, sticky="ew", padx=4
        )
        health = -1.0
        while True:
            w.update()
            if cancel:
                return False
            if release:
                release = False
                accepted = messagebox.askyesno(
                    "Снять удержание?",
                    "Ведомая рука полностью лежит на устойчивой опоре, захват пуст, руки вне зоны движения? После отключения удержания рука может упасть.",
                    parent=w,
                    default="no",
                )
                try:
                    release_supported(follower, accepted)
                except RuntimeError as exc:
                    messagebox.showwarning("Проверка удержания", str(exc), parent=w)
                health = -1.0
                run = False
                continue
            if monotonic() - health > 0.5 or run:
                torque = sense(follower, "Torque_Enable")
                temp = max(monitor.inspect(expect_torque=None)[0])
                healthy = not any(sense(leader, "Torque_Enable").values())
                state = (
                    "Удержание включено"
                    if all(torque.values())
                    else ("Приводы свободны" if not any(torque.values()) else "Частичное удержание")
                )
                header.config(
                    text=f"{state}   ·   {temp:.0f} °C"
                    if healthy
                    else "Проверьте состояние приводов"
                )
                free.config(state="normal" if any(torque.values()) else "disabled")
                health = monotonic()
            src = sense(leader)
            cur = dict(zip(AXES, monitor.sample("Present_Position", True), strict=True))
            diff = differences(src, cur, follower.calibration)
            for k, (delta, ok) in diff.items():
                unit = "%" if k == "gripper" else "°"
                cells[k][0].config(text=f"{src[k]:.1f}{unit}")
                cells[k][1].config(text=f"{cur[k]:.1f}{unit}")
                cells[k][2].config(text=f"{delta:+.1f}{unit}", fg="#77e6c0" if ok else "#ff9082")
            ready = (
                healthy and len(set(torque.values())) == 1 and all(ok for _, ok in diff.values())
            )
            start.config(state="normal" if ready else "disabled")
            if run and ready:
                confirm = dict(zip(AXES, monitor.sample("Present_Position", True), strict=True))
                if all(
                    ok
                    for _, ok in differences(sense(leader), confirm, follower.calibration).values()
                ):
                    match_idle_targets(follower)
                    return True
            run = False
            sleep(0.065)
