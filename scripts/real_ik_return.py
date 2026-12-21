"""Возврат пустой SO-101 в VIEW из текущей позы. Расчёт без доступа к шине."""

from copy import copy

import numpy as np
from scipy.optimize import least_squares

from real_ik_pilot import (
    VIEW,
    PICK_VIEW,
    PROFILE,
    action_for_sim,
    state_for_policy,
    build,
    check_view_links,
    edges,
    insist,
    limits_for_motion,
    pose_check,
    workspace_vertices,
    tips,
)

MAX_LIFT_DRIFT = 0.005
ENCODER_DEG = 360 / 4095


def at_view(goal, actual):
    target = state_for_policy(np.deg2rad(VIEW), PROFILE)
    return max(abs(goal - target)) < 0.18 and max(abs(actual - goal)) < 4.0


def view_start_model(model, goal, actual, cal):
    """Плечо сложенной руки может быть за нижней границей USD после телеопа."""
    for u in (goal, actual):
        insist(np.shape(u) == (6,) and np.isfinite(u).all(), "Нужны шесть показаний привода")
    poses = np.array([np.rad2deg(action_for_sim(u, PROFILE)) for u in (goal, actual)])
    lowest = poses[:, 1].min()
    if lowest >= np.rad2deg(model.limits[1, 0]):
        return model
    motor = cal["shoulder_lift"]
    # Нулевое смещение применяем один раз. Для модели стенда диапазон уже привязан.
    lower = PROFILE["sim_zero_deg"][1] - (motor.range_max - motor.range_min) * 180 / 4095
    insist(
        lowest >= lower - 1e-9, f"Плечо {lowest:.2f}° за рабочей границей калибровки {lower:.2f}°"
    )
    # Только сложенная рука возле основания. Остальные оси проверяются по USD.
    for pan, shoulder, elbow, wrist, roll, _ in poses:
        insist(
            shoulder < -95 and elbow > 55 and wrist > 30 and abs(pan) < 20 and abs(roll) < 15,
            "Плечо за нижней границей модели, сложенная поза не подтверждена",
        )
    local = copy(model)
    local.limits = model.limits.copy()
    # Запас на разброс энкодера при проверке неподвижности. Команды проверяем отдельно.
    local.limits[1, 0] = np.deg2rad(max(lower, lowest - 0.3))
    return local


def check_unfold(model, goal, plan):
    """Снаружи USD можно только сокращать отклонение, повторный выход запрещён."""
    lower = np.rad2deg(model.limits[1, 0]) - PROFILE["sim_zero_deg"][1]
    shoulder = np.array([goal[1]] + [u[1] for _, u, _ in plan])
    excess = np.maximum(lower - shoulder, 0.0)
    insist(
        excess[-1] == 0 and np.all(np.diff(excess) <= 1e-8),
        "При выходе из сложенной позы плечо уходит дальше за границу модели",
    )


def _check_hold(model, goal, actual, *, vla_descent=False):
    for u in (goal, actual):
        insist(u.shape == (6,) and np.isfinite(u).all(), "Нужны шесть показаний привода")
    insist(
        np.all(abs(goal[:5] - actual[:5]) < limits_for_motion(True)),
        "Рука не удерживает исходную позу",
    )
    insist(abs(actual[5] - goal[5]) < 2.0, "Возможен предмет в захвате. Проверьте его до возврата")
    insist(0 <= goal[5] <= 100, "Захват вне рабочего диапазона")
    # При выходе из VLA принимаем только её последнюю допустимую команду.
    # Вверх идём от фактической высоты, сохраняя проверку краёв пальцев.
    pose_check(model, action_for_sim(goal, PROFILE), 0.010 if vla_descent else 0.018)
    check_view_links(model, action_for_sim(goal, PROFILE))
    check_view_links(model, action_for_sim(actual, PROFILE))


def check_start(model, goal, actual):
    _check_hold(model, goal, actual)
    pose_check(model, action_for_sim(actual, PROFILE), 0.010, measured=True)


class LiftOff:
    """Один короткий ход плеча вверх после остановки открытого захвата на спуске."""

    locked = [0, 2, 3, 4, 5]
    axis = 1
    stop_rise = 0.0036
    ticks, settle = 36, 10
    travel = 8.75 * 360 / 4095  # Учитываем округление цели вниз до девяти отсчётов.

    def __init__(self, model, goal, actual, *, feedback=False, vla_descent=False):
        _check_hold(model, goal, actual, vla_descent=vla_descent)
        self.vla_descent = vla_descent
        insist(
            min(goal[5], actual[5]) > 27
            and abs(actual[5] - goal[5]) < 1.5
            and max(abs(actual[:5] - goal[:5])) < 4.5,
            "Для отрыва нужен открытый и свободный захват",
        )
        self.model = model
        self.goal = goal.copy()
        self.actual = actual.copy()
        self.feedback = feedback
        if feedback:
            # После реверса показания плеча на дальних стартах менялись при ошибке
            # 3,6–4,3°. Ограничиваем ошибку от текущих показаний и полный ход.
            insist(0.7 < actual[1] - goal[1] < 1.4, "Другая исходная нагрузка плеча")
            self.travel = 44.75 * 360 / 4095
            self.ticks = 180
        self.start = self.points(actual)
        self.z = self.start[:, 2].min()
        insist(0.0045 < self.z <= 0.006, "Нет допустимого старта для короткого отрыва")
        self.peak = self.z

    def points(self, x):
        q = action_for_sim(x, PROFILE)
        check_view_links(self.model, q)
        return workspace_vertices(self.model, q, 0.010, measured=True)[2:]

    def _fit_vla_lift(self, drift_limit=MAX_LIFT_DRIFT):
        """Длина дуги движущегося сустава в пределах XY из обеих исходных поз."""
        # В реальном регистре цель округляется вниз. Перебираем именно
        # достижимые отсчёты, включая последний, без переноса начала отсчёта XY.
        origins = np.stack([self.goal, self.actual])
        first = last = np.stack([self.points(u) for u in origins])
        allowed = 0
        for count in range(1, int(np.ceil(self.travel / ENCODER_DEG)) + 1):
            sample = origins.copy()
            sample[:, self.axis] -= count * ENCODER_DEG
            current = np.stack([self.points(u) for u in sample])
            drift = np.linalg.norm((current - first)[:, :, :2], axis=2)
            if drift.max() >= drift_limit or np.any(current[:, :, 2] <= last[:, :, 2]):
                break
            allowed = count
            last = current
        insist(allowed >= 9, "Для отрыва нет короткого пути вверх в пределах рабочей зоны")
        self.travel = (allowed - 0.25) * ENCODER_DEG
        self.ticks = 4 * allowed

    def plan(self, cal):
        if self.feedback and self.vla_descent:
            self._fit_vla_lift()
        dest = self.goal.copy()
        dest[1] -= self.travel
        phases = [("view_lift", action_for_sim(dest, PROFILE), self.ticks, self.settle)]
        # Только для подъёма после VLA. Ни один центр не должен опуститься
        # относительно исходного положения даже на первом такте.
        start = action_for_sim(self.goal, PROFILE)
        initial_tips = tips(self.model, start)[:, 2] if self.vla_descent else None
        path = build(self.model, self.goal, phases, cal, fixed_timing=True, lift_start=initial_tips)
        if self.feedback and not self.vla_descent:
            # Последний участок разрешён только после измеренного подъёма.
            split = next(i for i, (_, u, _) in enumerate(path) if self.goal[1] - u[1] >= 3.0)
            _check_path(self.model, action_for_sim(self.goal, PROFILE), path[:split])
            _check_path(self.model, action_for_sim(path[split - 1][1], PROFILE), path[split:])
        else:
            _check_path(self.model, action_for_sim(self.goal, PROFILE), path)
        # Проверить и номинальную геометрию, и сдвинутую по датчикам, включая округление шины.
        for initial in (self.goal, self.actual):
            origin = last = self.points(initial)
            for ticks in range(1, 10):
                sample = initial.copy()
                sample[1] -= ticks * 360 / 4095
                cur = self.points(sample)
                insist(
                    np.all(cur[:, 2] > last[:, 2])
                    and np.max(np.linalg.norm((cur - origin)[:, :2], axis=1)) < 0.002,
                    "Короткий отрыв не идёт вверх или уводит пальцы в сторону",
                )
                last = cur
            rise = (
                last[:, 2].min() - origin[:, 2].min()
                if self.vla_descent
                else np.min((last - origin)[:, 2])
            )
            insist(rise > 0.003, "Недостаточная высота отрыва")
        return phases, path

    def check(self, x, register, loads, previous, command):
        insist(
            max(abs(command[self.locked] - self.goal[self.locked])) < 1e-6
            and self.goal[1] - self.travel - 1e-6 <= command[1] <= previous[1] + 1e-6
            and previous[1] - command[1] < 0.04,
            "Недопустимая команда отрыва",
        )
        insist(
            max(abs(register[self.locked] - self.goal[self.locked])) < 0.01
            and abs(register[1] - previous[1]) < 0.1,
            "Изменилась цель при отрыве",
        )
        insist(loads[1] < 260 and loads[2] < 300 and loads[5] < 150, "Нагрузка при отрыве")
        insist(
            max(abs(x[self.locked] - self.actual[self.locked])) < 0.55
            and abs(x[1] - previous[1]) < 4.5
            and abs(x[5] - previous[5]) < 1.5,
            "Проверьте свободный захват и отклик при отрыве",
        )
        cur = self.points(x)
        z = cur[:, 2].min()
        insist(
            np.min((cur - self.start)[:, 2]) >= -1.0e-6
            and z >= self.peak - 0.00055
            and np.max(np.linalg.norm((cur - self.start)[:, :2], axis=1)) < 0.003,
            "Палец опускается или смещается в сторону при отрыве",
        )
        self.peak = max(self.peak, z)
        if self.feedback:
            insist(loads[1] < 220 and loads[2] < 200 and loads[5] < 100, "Нагрузка на отрыве")
            insist(
                x[1] - command[1] < 4.4 and x[1] - register[1] < 4.45,
                "Нет отклика плеча при отрыве",
            )
            insist(
                self.goal[1] - command[1] < 3.0 or z > self.z + 0.0005, "Нет подъёма по датчикам"
            )
            insist(self.goal[1] - command[1] < 3.6 or z > self.z + 0.0015, "Подъём остановился")
        else:
            insist(
                self.goal[1] - register[1] < 0.6 or z > self.z + 0.0005, "Нет подъёма по датчикам"
            )
        return z

    def finish(self, x, register, loads, last):
        z = self.check(x, register, loads, last, last)
        insist(z > 0.0075 and z > self.z + 0.002, "Отрыв не подтверждён, возврат остановлен")
        check_start(self.model, register, x)
        return z


class ElbowLift(LiftOff):
    """Разгрузка с неподвижной целью плеча, только из подтверждённой позы отрыва."""

    axis = 2
    locked = [0, 1, 3, 4, 5]
    ticks, settle = 85, 10
    travel = 20.75 * 360 / 4095
    stop_rise = 0.0026

    def __init__(self, model, goal, actual, *, vla_start_z=None):
        _check_hold(model, goal, actual)
        self.model = model
        self.goal = goal.copy()
        self.actual = actual.copy()
        self.start = self.points(actual)
        self.z = self.peak = self.start[:, 2].min()
        self.feedback = True
        self.vla_descent = vla_start_z is not None
        if self.vla_descent:
            # Измерение в начале непрерывного отрыва и перед сменой оси.
            # На этом участке плечу не посылаем даже прежнюю команду.
            insist(
                0.0045 < vla_start_z < self.z <= 0.006
                and 0.0002 < self.z - vla_start_z < 0.001
                and 0 < actual[1] - goal[1] < 4.4
                and 0 < actual[2] - goal[2] < 4.4
                and min(actual[5], goal[5]) > 30
                and abs(actual[5] - goal[5]) < 1.0,
                "Не подтверждена остановка открытого захвата после подъёма плечом",
            )
            self.z = vla_start_z
            self.stop_rise = max(0.002, 0.0075 - self.z) + 1e-6
            self._fit_vla_lift(drift_limit=0.004)
            insist(self.travel + actual[2] - goal[2] + ENCODER_DEG < 4.4, "Нет запаса хода локтя")
            return
        insist(
            0.0055 < self.z <= 0.006
            and 4.45 < actual[1] - goal[1] < 4.8
            and 2.0 < actual[2] - goal[2] < 2.5
            and min(actual[5], goal[5]) > 30
            and abs(actual[5] - goal[5]) < 1.0,
            "Положение для отрыва локтем не подтверждено",
        )

    def plan(self, cal):
        dest = self.goal.copy()
        dest[2] -= self.travel
        phases = [("view_lift", action_for_sim(dest, PROFILE), self.ticks, self.settle)]
        path = build(self.model, self.goal, phases, cal, fixed_timing=True)
        _check_path(self.model, action_for_sim(self.goal, PROFILE), path)
        for initial in (self.actual, self.goal):
            last = origin = self.points(initial)
            for step in range(1, int(np.ceil(self.travel / ENCODER_DEG)) + 1):
                x = initial.copy()
                x[2] -= step * 360 / 4095
                cur = self.points(x)
                insist(
                    np.all(cur[:, 2] > last[:, 2])
                    and np.linalg.norm((cur - origin)[:, :2], axis=1).max() < 0.004,
                    "Не подтверждено направление движения локтя",
                )
                last = cur
        return phases, path

    def check(self, x, register, loads, previous, command):
        insist(
            max(abs((command - self.goal)[self.locked])) < 1e-6
            and max(abs((register - self.goal)[self.locked])) < 0.01
            and abs(register[2] - previous[2]) < 0.10
            and self.goal[2] - self.travel - 1e-6 <= command[2] <= previous[2] + 1e-6
            and previous[2] - command[2] < 0.04,
            "Изменилась цель при отрыве локтем",
        )
        insist(
            loads[1] < 260
            and loads[2] < 210
            and loads[5] < 100
            and abs(x[2] - command[2]) < 4.4
            and max(abs((x - self.actual)[self.locked])) < 0.55,
            "Нагрузка или смещение при отрыве локтем",
        )
        cur = self.points(x)
        z = cur[:, 2].min()
        insist(
            (cur - self.start)[:, 2].min() >= -1.0e-6
            and z >= self.peak - 0.00055
            and np.linalg.norm((cur - self.start)[:, :2], axis=1).max() < 0.003,
            "Смещение пальцев при отрыве локтем",
        )
        self.peak = max(z, self.peak)
        insist(self.goal[2] - command[2] < 1.45 or z > self.z + 0.0005, "Нет отклика локтя")
        return z


def raised_pose(model, start, height):
    # Двигаются только плечо, локоть и наклон запястья. Удерживаем проекции обоих пальцев.
    target = edges(model, start)[[0, 3]]
    target[:, 2] += height - min(target[:, 2])

    def config(angles):
        q = start.copy()
        q[1:4] = angles
        return q

    def residual(angles):
        error = edges(model, config(angles))[[0, 3]] - target
        return np.r_[(error * [1.0, 1.0, 0.75]).ravel(), 0.002 * (angles - start[1:4])]

    solution = least_squares(residual, start[1:4], bounds=model.limits[1:4].T, gtol=1e-10)
    insist(solution.success, "Не удалось рассчитать подъём")
    return config(solution.x)


def _phase(name, start, dest, hold):
    # Плечо при подъёме под нагрузкой ведём медленнее. Остальные пределы задаёт build.
    rise = max(0.0, np.rad2deg(start[1] - dest[1]))
    ticks = max(30, int(np.ceil(1.5 * rise * 30 / 6.5)))
    return name, dest, ticks, hold


def _check_path(model, start, plan):
    fingers = edges(model, start)[[0, 3]]
    height = fingers[:, 2]
    for name, u, p in plan:
        check_view_links(model, action_for_sim(u, PROFILE))
        if name == "view_lift":
            # Первые две строки p — центры, затем по три точки для каждого пальца.
            cur = p[[2, 5]]
            insist(np.all(cur[:, 2] >= height - 1e-6), "Палец снижается на подъёме")
            insist(
                np.linalg.norm(cur[:, :2] - fingers[:, :2], axis=1).max() < MAX_LIFT_DRIFT,
                "Смещение пальцев при подъёме больше 5 мм",
            )
            height = cur[:, 2]
        else:
            insist(p[:, 2].min() > 0.067, "Малый зазор на пути к обзору")
            # Дополнительный расчёт, как при сканировании, с просадкой плеча и локтя.
            shifted = action_for_sim(u, PROFILE) + np.deg2rad([0, 4, 2.5, 0, 0, 0])
            pose_check(model, shifted, 0.053, measured=True)


def elbow_first_view(model, goal, actual, cal):
    """Отвод от дальнего края с поднятыми пальцами после остановки плеча."""
    check_start(model, goal, actual)
    start = action_for_sim(goal, PROFILE)
    z = edges(model, action_for_sim(actual, PROFILE))[:, 2].min()
    insist(
        0.024 < z < 0.038
        and 4.0 < actual[1] - goal[1] < 6.1
        and max(abs(goal - [-7.08, 65.10, -84.66, 88.97, 82.15, 35.09])) < 0.2
        and max(abs(actual - [-7.25, 70.81, -83.96, 88.88, 81.71, 34.62])) < 1.0,
        "Не подтверждена поза отвода локтем от дальней кромки",
    )
    above = start + np.deg2rad([0, 0, -7.25, 4.25, 0, 0])
    clear = raised_pose(model, above, 0.102)
    phases = [
        ("view_lift", above, 90, 10),
        ("view_lift", clear, 145, 10),
        ("view", np.deg2rad(VIEW), 675, 24),
    ]
    plan = build(model, goal, phases, cal, fixed_timing=True)
    _check_path(model, start, plan)
    # Повторяем проверку с измеренной просадкой и пустым захватом.
    for name, u, _ in plan:
        q = action_for_sim(u + (actual - goal), PROFILE)
        check_view_links(model, q)
        p = pose_check(model, q, 0.010 if name == "view_lift" else 0.038, measured=True)
        insist(p[2:, 2].min() > (0.023 if name == "view_lift" else 0.050), "Малый зазор на отводе")
    return phases, plan


def plan_view(model, goal, actual, cal):
    """Начинаем с текущего регистра цели без скачка. Реальные углы проверяем отдельно."""
    goal, actual = np.asarray(goal, dtype=float), np.asarray(actual, dtype=float)
    nominal = model
    model = view_start_model(nominal, goal, actual, cal)
    check_start(model, goal, actual)
    if at_view(goal, actual):
        return [], []
    start = action_for_sim(goal, PROFILE)
    measured = action_for_sim(actual, PROFILE)
    z = edges(model, start)[:, 2].min()
    target = np.deg2rad(VIEW)
    # При низком положении сначала отвести пальцы, даже если команда уже выше факта.
    clear = z >= 0.078 and edges(model, measured)[:, 2].min() > 0.055
    errors = []
    heights = ([None] if clear else []) + [h for h in (0.095, 0.083, 0.112) if h > z + 0.002]
    for height in heights:
        prefix = []
        q = start
        if height is not None:
            try:
                for h in ((z + height) / 2, height):
                    nxt = raised_pose(model, start, h)
                    prefix.append(_phase("view_lift", q, nxt, 8))
                    q = nxt
            except (ValueError, RuntimeError) as exc:
                errors.append(str(exc))
                continue
        # Для развёрнутого запястья у дальней кромки последний вариант уводит локоть к основанию.
        for via in (None, PICK_VIEW, [-10, -12, -4, 91, 0, 28], [-10, -40, 34, 80, 0, 24]):
            phases = prefix.copy()
            last = q
            if via is not None:
                last = np.deg2rad(via)
                phases.append(_phase("view_center", q, last, 8))
            phases.append(_phase("view", last, target, 24))
            try:
                plan = build(model, goal, phases, cal)
                if model is not nominal:
                    check_unfold(nominal, goal, plan)
                _check_path(model, start, plan)
                return phases, plan
            except (ValueError, RuntimeError) as exc:
                errors.append(str(exc))
    reason = errors[0] if errors else "расхождение высоты по команде и показаниям"
    raise RuntimeError("Нет проверенного пути в обзор. " + reason)
