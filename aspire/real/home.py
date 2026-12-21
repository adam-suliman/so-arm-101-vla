"""Проверяемый переход с пустым захватом из позы осмотра в VIEW."""

import time
from types import SimpleNamespace
from stand import RUNS, a, pilot, cv2, np, save, at_view
from real_ik_return import _check_path


class Console(a.Window):
    servo_substeps = 2
    preview_period = 0.031

    def __init__(self):
        super().__init__("auto_once")
        self.win.title("ASPIRE  /  SO-101  /  ESC или правый Shift — стоп")
        self.head.config(font=("Segoe UI", 11, "bold"))
        self.button.config(font=("Segoe UI", 11, "bold"))
        for widget in self.win.winfo_children():
            if widget.winfo_class() == "Label" and widget not in (self.head, self.pic):
                widget.config(
                    font=("Segoe UI", 9), text="Стоп — правый Shift, Esc или сворачивание окна"
                )
        self.win.geometry(f"420x426+{max(0, self.win.winfo_screenwidth() - 436)}+24")
        self.stop_file = RUNS / "STOP"

    @staticmethod
    def wait_tick(due):
        # Оставляем Windows основную часть интервала, последнюю долю мс сверяем с QPC.
        left = due - time.perf_counter()
        if left > 0.0007:
            time.sleep(left - 0.0007)
        while time.perf_counter() < due:
            pass

    def show(self, img, msg):
        # Меняется только превью. Инференс и запись получают исходные 640 × 480.
        if time.perf_counter() - self.last <= self.preview_period:
            self.win.update()
            return self.held()
        return super().show(cv2.resize(img, (360, 270), interpolation=cv2.INTER_AREA), msg)

    def held(self):
        a.insist(not self.stop_file.exists(), "Стоп из файла STOP")
        return super().held()


def unload_elbow(goal, x):
    """Для высокого пустого возврата с положительной статической ошибкой локтя."""
    return bool(
        x[2] - goal[2] >= 3.5
        and goal[2] > a.act(a.rad(a.VIEW))[2]
        and -20 <= goal[1] <= 0
        and -6 <= goal[2] <= 0
        and abs(goal[4]) < 1.0
    )


def validate(model, goal, x, cal):
    a.insist(min(goal[-1], x[-1]) > 23 and abs(goal[-1] - x[-1]) < 1.8, "Захват не свободен")
    a.insist(a.edges(model, a.geom(x))[:, 2].min() > 0.039, "Низко для свободного возврата")
    ph, p = a.plan_view(model, goal, x, cal)
    if ph and unload_elbow(goal, x):
        # Прямой путь сразу увеличивал ошибку неподвижного локтя. Сначала
        # выходим в проверенный ближний обзор, направляя цель к измерению.
        a.insist(
            [n for n, *_ in ph] == ["view"] and a.edges(model, a.geom(x))[:, 2].min() > 0.075,
            "Нет высокого пути для разгрузки локтя",
        )
        via = min(
            (a.rad(q) for q in a.VIEWS[:6] if tuple(q[1:4]) == (-12, -4, 91)),
            key=lambda q: abs(a.act(q)[0] - goal[0]),
        )
        a.insist(
            abs(a.act(via)[2] - x[2]) < abs(goal[2] - x[2]),
            "Промежуточный обзор увеличивает ошибку локтя",
        )
        ph = [("view_center", via, 60, 18), ("view", a.rad(a.VIEW), 85, 24)]
        p = a.build(model, goal, ph, cal)
        _check_path(model, a.geom(goal), p)
        a.insist(
            all(abs(u[2] - x[2]) <= abs(goal[2] - x[2]) for n, u, _ in p if n == "view_center"),
            "Начальный участок увеличивает ошибку локтя",
        )
    elif ph and goal[1] >= a.VIEW[1] - 0.15:
        # ASPIRE, исправление по измерениям 15:21 UTC. Завершаем по ходу силы тяжести.
        via = np.array(a.VIEW, dtype=float)
        via[1] -= 2.5
        ph = ph[:-1] + [
            ("view_center", a.rad(via), max(42, ph[-1][2] + 18), 14),
            ("view", a.rad(a.VIEW), 42, 24),
        ]
        if goal[1] > 16:
            # Снижаем темп раннего отвода с вылетом, сохраняя пределы и контроль плеча.
            ph = [(n, q, t * 2 if n != "view" else t, h) for n, q, t, h in ph]
        p = a.build(model, goal, ph, cal)
        _check_path(model, a.geom(goal), p)
    prev = goal
    for name, u, _vertices in p:
        a.insist(
            name in ("view", "view_center", "view_lift") and max(abs(u - prev)) <= 0.68,
            "Выход за план возврата",
        )
        qt = a.geom(u + (x - goal))
        pilot.check_view_links(model, qt)
        measured = a.pose_check(model, qt, 0.010 if name == "view_lift" else 0.038, True)
        a.insist(
            measured[2:, 2].min() > (0.035 if name == "view_lift" else 0.050),
            "Малый ожидаемый зазор",
        )
        prev = u
    return ph, p


def countdown(arm, cam, win, model, state, seconds=5, *, title="Автономный запуск"):
    goal = np.array(state["goal"])
    x = np.array(state["measured"])
    start = time.perf_counter()
    check = -1.0
    while True:
        _, stamp, img = cam.sample
        now = time.perf_counter()
        left = seconds - (now - start)
        a.insist(0 <= now - stamp < 0.14, "Камера не обновляется")
        win.show(img, f"{title} через {max(0, int(np.ceil(left)))} с")
        if getattr(win, "restart_countdown", False) is True:
            win.restart_countdown = False
            start = time.perf_counter()
            left = seconds
        if now - check >= 0.45 or left <= 0:
            arm.inspect()
            v = arm.get()
            loads = abs(arm.get("Present_Load", False))
            a.insist(
                max(abs(arm.get("Goal_Position") - goal)) < 0.1
                and max(abs(v - x)) < 0.45
                and loads[1] < 260
                and loads[2] < 300
                and loads[5] < 150
                and abs(v[-1] - goal[-1]) < 1.8
                and min(v[-1], goal[-1]) > 23
                and a.edges(model, a.geom(v))[:, 2].min() > 0.05,
                "Нестабильный старт или нагрузка",
            )
            check = now
        if left <= 0:
            break
        time.sleep(0.015)
    win.deadline = time.perf_counter() + 120
    win.ready = True
    a.insist(win.held(), "Стоп перед запуском")


def go_view(s, path):
    # Самостоятельный режим возврата ASPIRE, только после проверки пустоты.
    arm, m, cam, w = s.arm, s.m, s.cam, s.win
    a.insist(w.auto_once and w.held() and w.deadline > time.perf_counter(), "Автопроход не активен")
    arm.inspect()
    g = arm.get("Goal_Position")
    x = arm.get()
    loads = abs(arm.get("Present_Load", False))
    a.insist(loads[1] < 260 and loads[2] < 300 and loads[5] < 150, "Нагрузка перед возвратом")
    ph, p = validate(m, g, x, arm.robot.calibration)
    path.mkdir()
    save(
        path / "plan.json",
        dict(
            stage="overview",
            control="aspire_view",
            goal=g.tolist(),
            measured=x.tolist(),
            route="elbow_relief" if unload_elbow(g, x) else "standard",
            calibration=arm.digest,
            ik_ticks=len(p),
            ticks=len(p) * w.servo_substeps,
            control_hz=pilot.HZ * w.servo_substeps,
            endpoints=[(n, a.act(q).tolist()) for n, q, _, _ in ph],
        ),
    )
    if p:
        a.insist(
            w.held()
            and max(abs(arm.get() - x)) < 0.45
            and max(abs(arm.get("Goal_Position") - g)) < 0.1,
            "Поза изменилась",
        )
        opts = SimpleNamespace(
            stage="overview",
            control="aspire_view",
            pilot=False,
            source=None,
            view_start=x,
            start_model=m,
        )
        pilot.execute(arm, cam, m, path, p, g, opts, None, None, window=w, title="ASPIRE · ")
    v = arm.get()
    time.sleep(0.35)
    arm.inspect()
    x = arm.get()
    g = arm.get("Goal_Position")
    a.insist(max(abs(v - x)) < 0.32 and at_view(g, x) and w.held(), "Не подтверждён обзор")
    cv2.imwrite(str(path / "view.png"), cam.sample[2])
    save(path / "done.json", dict(goal=g.tolist(), final=x.tolist(), result="complete"))
    print("VIEW", x.round(2), flush=True)
