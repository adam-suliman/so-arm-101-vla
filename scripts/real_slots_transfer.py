"""Контур переноса slots-4 с измерениями из текущего обзора. Вызывается только из real_slots.py."""

import json
from time import perf_counter as clock, sleep
import cv2
import numpy as np
import real_ik_area as a
from real_ik_pilot import check_tracking, SPEED
from real_slots_model import MotionPlan, STRIDE, STEPS, ENDS, stations
from real_slots_stream import Inference, MAX_AGE
from src.slots_rtc import MAX_PREFIX, OVERLAP


def memory(model, scan, square):
    a.insist(
        scan["source"] == "real"
        and scan["checkpoint"] == "slots-4"
        and scan["joints"] == list(a.JOINTS)
        and scan["detector"] == a.read(a.CFG["detector"]["inference_profile"])["sha256"],
        "Другой источник наблюдений",
    )
    observations = scan["observations"]
    a.insist(observations, "Нет подтверждённого силуэта на обзоре")
    obs = max(observations, key=lambda d: d["confidence"])
    a.insist(
        a.mat_center_ok(obs["xy"]) and obs["sha256"] == scan["detector"], "Проверьте наблюдение"
    )
    # Центр квадрата измеряем из отдельного кадра обзора по плоскости стола.
    a.insist(square is not None, "Нет изображения белого квадрата")
    img, x = square
    mask = (img.min(axis=2) > 198).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    points = []
    for contour in contours:
        poly = cv2.approxPolyDP(contour, 0.025 * cv2.arcLength(contour, True), True).reshape(-1, 2)
        if len(poly) != 4 or cv2.contourArea(contour) < 5000 or not cv2.isContourConvex(poly):
            continue
        xy = a.ground(model, a.geom(x), a.CAM, poly, a.TABLE)
        sides = np.linalg.norm(xy - np.roll(xy, 1, axis=0), axis=1)
        if np.all((sides > 0.061) & (sides < 0.102)):
            points.append(xy.mean(axis=0))
    a.insist(len(points) == 1, "Не определён квадрат по станции 5")
    center = points[0]
    a.insist(
        np.linalg.norm(center - np.asarray(a.IK["drop_mm"]) * 0.001) < 0.026, "Квадрат переместился"
    )
    goal = np.round(center + [0.0095, 0.030], 3)
    a.insist(np.max(abs(center - goal)) < 0.037, "Точка отпускания вне квадрата")
    # Поправка входа оценена по 11 реальным переносам. В системе захвата
    # медиана середины губок при одном и том же раскрытии 6° была (-21.48, 1.74) мм.
    # На первом объединённом проходе (-24.6, 7.9) мм при поправке (-14, 0) мм.
    angle = obs["angle"]
    across = np.array([np.cos(angle), np.sin(angle)])
    along = np.array([-across[1], across[0]])
    xy = np.asarray(obs["xy"]) - 0.011 * across - 0.006 * along
    return dict(xy=xy.tolist(), angle=angle, goal=goal.tolist()), center


def same(s, scan, img, ref):
    x = s.arm.get()
    g = s.arm.get("Goal_Position")
    a.insist(
        max(abs(g - a.act(stations()[-1]))) < 0.16
        and max(abs(x - scan["actual"])) < 2.0
        and max(abs(x - g)) < 4.5,
        "Изменилась последняя поза",
    )
    a.insist(
        ref is not None
        and img.shape == ref.shape
        and np.mean(cv2.absdiff(img, ref)) < 15
        and np.mean(cv2.absdiff(img[100:320, 270:440], ref[100:320, 270:440])) < 24,
        "Изменился вид сцены, повторите обзор",
    )
    a.insist(abs(s.arm.get("Present_Load", False)[5]) < 150, "Захват не свободен")
    return x, g


GRIP_ERROR = 3.05  # п.п. раскрытия, диапазон 0–100
GRIP_STEP = 0.44  # изменение цели за один такт, ограничено также общим профилем скорости


def close_under_load(hold, jaw, measured, previous, load, limit):
    if load >= 0.82 * limit or measured - previous >= GRIP_ERROR:
        return hold
    return min(hold, max(jaw, measured - GRIP_ERROR, previous - GRIP_STEP))


def contact(measured, goal, load):
    # Физическая преграда между пальцами, а не только величина раскрытия.
    return measured >= 8.5 and measured - goal >= 1.35 and load >= 80


def stage(tick):
    return [
        "Подход",
        "Снижение",
        "Захват",
        "Подъём",
        "Перенос",
        "К квадрату",
        "Отпускание",
        "Отход",
        "Завершение",
    ][int(np.searchsorted(ENDS, tick, side="right"))]


def clear_fingers(m, q):
    # При смыкании нижний край подвижного пальца проходит ниже его конечной точки.
    # Малый согласованный подъём двух звеньев без изменения наклона кисти.
    e = a.edges(m, q)
    if e[:, 2].min() >= 0.0106:
        return q
    correction = np.deg2rad([0.0, -0.5, -0.5, 1.0, 0.0, 0.0])
    z = float(e[:, 2].min())
    dz = float(a.edges(m, q + correction)[:, 2].min()) - z
    a.insist(dz > 0.00065, "Не найден локальный подъём при смыкании")
    step = (0.01065 - z) / dz
    a.insist(0 < step <= 1.25, "Большая коррекция высоты при смыкании")
    fixed = q + step * correction
    ref = a.edges(m, fixed)
    a.insist(
        np.linalg.norm(ref[:, :2] - e[:, :2], axis=1).max() < 0.0015
        and ref[:, 2].min() > 0.0103
        and np.max(abs(ref[:, 2] - e[:, 2])) < 0.003,
        "Проверьте точку смыкания",
    )
    return fixed


def block(m, plan, out, skip=0, count=None):
    raw = np.asarray(out["actions"])[skip:]
    seq = plan.block([a.act(q) for q in raw], STRIDE - skip if count is None else count)
    safe = []
    for offset, (q, _, _) in enumerate(seq, skip):
        if ENDS[0] <= out["tick"] + offset < ENDS[3]:
            q = clear_fingers(m, q)
        a.pose_check(m, q, 0.010)
        safe.append(a.act(q))
    return safe


def scale_for(target, prev):
    return max(1.0, float(np.max(abs(np.rad2deg(a.geom(target) - a.geom(prev))) * 30 / SPEED)))


def commit_prefix(m, plan, previous, prev, hold):
    """До четырёх шагов политики. Целимся в пять тактов шины с учётом удержания."""
    seq = []
    writes = 0
    for offset in range(MAX_PREFIX):
        (target,) = block(m, plan, previous, STRIDE + offset, 1)
        seq.append(target)
        # При удержании ткани запрос полного закрытия не исполняется.
        # Считать его в сроке инференса означало бы завысить доступное время.
        projected = target.copy()
        if hold is not None and previous["tick"] + STRIDE + offset < ENDS[6]:
            projected[5] = max(float(hold), projected[5])
        writes += int(np.ceil(scale_for(projected, prev)))
        if writes >= 5:
            break
        prev = projected
    return seq


def run(s, model, scan, loc):
    arm = s.arm
    ref = s.handoff
    a.insist(arm.digest == scan["calibration"], "Другая калибровка")
    x, g = same(s, scan, s.cam.sample[2], ref)
    first = model.query(s.cam.sample[2], a.geom(x), 0, loc)
    a.dump(s.root / "preview.json", first)
    delta = np.abs(np.rad2deg(first["actions"][0] - a.geom(x)))
    a.insist(max(delta) < 4.5, "Начало прогноза не согласовано с позой")
    block(s.m, MotionPlan(a.PROFILE, s.m.limits, a.geom(g)), first)
    print("PREVIEW", delta.round(2), flush=True)
    x, prev = same(s, scan, s.cam.sample[2], ref)
    drive(s, model, scan, loc, prev)


def drive(s, model, scan, loc, prev, *, start=0, hold=None):
    """Исполняем блоки прогноза и проверяем контакт перед подъёмом и отпусканием."""
    arm, w = s.arm, s.win
    plan = MotionPlan(a.PROFILE, s.m.limits, a.geom(prev))
    begin = clock()
    sent = check = 0.0
    frame = -1
    lost = 0
    settled = pauses = 0
    rtc = getattr(model, "rtc", False) is True and start == 0
    with (
        Inference(rtc, clock) as flight,
        (s.root / "queries.jsonl").open("x", encoding="utf8", buffering=1) as queries,
        (s.root / "steps.jsonl").open("x", encoding="utf8", buffering=1) as steps,
        (s.root / "wrist.bgr").open("xb") as video,
    ):

        def observe(tick):
            nonlocal check, pauses
            while True:
                flight.poll()
                i, t, img = s.cam.sample
                now = clock()
                a.insist(now - begin < 300 and 0 <= now - t < 0.14, "Камера или тайм-аут")
                active = w.show(img, f"slots-4 · {stage(tick)} · {tick}/{STEPS}")
                if not active:
                    pauses += 1
                if now - check > 0.24:
                    arm.inspect()
                    check = clock()
                if active and i != frame and now - sent >= 1 / 30 - 0.002 and now - t < 0.085:
                    return i, t, img
                sleep(0.002)

        def chunks():
            previous = None
            for tick in range(start // STRIDE * STRIDE, STEPS, STRIDE):
                i, t, img = observe(tick)
                x = arm.get()
                if tick == 0:
                    same(s, scan, img, s.handoff)
                ref = loc if tick == 0 else None
                skip = max(0, start - tick)
                if rtc:
                    seq = []
                    prefix = None
                    if previous is not None:
                        a.insist(previous["tick"] + STRIDE == tick, "Разрыв последовательности RTC")
                        seq = commit_prefix(s.m, plan, previous, prev, hold)
                        prefix = np.asarray(previous["actions"])[STRIDE : STRIDE + OVERLAP]
                    skip = len(seq)
                    # Часы slots-4 всегда 0, 10, ... 440. Пока CUDA готовит
                    # следующий блок, отправляем уже зафиксированное начало.
                    epoch = pauses
                    flight.start(model, img, a.geom(x), tick, ref, t, prefix=prefix, delay=skip)
                    if seq:
                        yield tick, seq
                    pred, timing = flight.take(lambda: observe(tick + skip))
                    refresh = epoch != pauses or clock() - t >= MAX_AGE
                    if refresh:
                        # После паузы получаем новое наблюдение. Уже выполненные
                        # цели учитываем в маске и никогда не посылаем повторно.
                        i, t, img = observe(tick + skip)
                        x = arm.get()
                        if tick == 0:
                            same(s, scan, img, s.handoff)
                        flight.start(model, img, a.geom(x), tick, ref, t, prefix=prefix, delay=skip)
                        pred, timing = flight.take(lambda: observe(tick + skip))
                    timing.update(refresh=refresh, prefix=skip)
                else:
                    then = clock()
                    pred = model.query(img, a.geom(x), tick, ref)
                    ms = round((clock() - then) * 1000, 3)
                    timing = dict(latency_ms=ms, wait_ms=ms, age_ms=round(1000 * (clock() - t), 3))
                a.insist(clock() - t < MAX_AGE, "Запоздал прогноз slots-4")
                if tick == 0:
                    a.insist(
                        max(abs(np.rad2deg(pred["actions"][0] - a.geom(x)))) < 4.5,
                        "Первый прогноз разошёлся",
                    )
                queries.write(
                    json.dumps(
                        dict(index=i, state=x.tolist(), timing=timing, **pred), allow_nan=False
                    )
                    + "\n"
                )
                previous = pred
                yield tick + skip, block(s.m, plan, pred, skip)

        for base, seq in chunks():
            for k, target in enumerate(seq, base):
                target = target.copy()
                jaw = float(target[5])
                within = 0
                while True:
                    i, t, img = observe(k)
                    bounds = a.limits_for_motion(True)
                    x = check_tracking(arm, arm.get(), prev, bounds)
                    loads = abs(arm.get("Present_Load", False))
                    arm.get("Status", False)
                    a.insist(np.all(arm.get("Torque_Enable", False) == 1), "Изменилось удержание")
                    a.insist(max(abs(arm.get("Goal_Position") - prev)) < 0.16, "Цель изменилась")
                    a.pose_check(s.m, a.geom(x), 0.010, True)
                    if ENDS[1] <= k < ENDS[5] and hold is None and x[5] - prev[5] >= 2.7:
                        hold = float(prev[5])
                        print("CONTACT", k, x[5], hold, flush=True)
                    if hold is not None and k < ENDS[5]:
                        # При усадке ткани поджимаем только до запроса сети.
                        hold = close_under_load(
                            hold, jaw, x[5], prev[5], loads[5], arm.thermal_profile["load_raw"][5]
                        )
                        target[5] = max(hold, jaw)
                    elif hold is not None and k < ENDS[6]:
                        target[5] = max(hold, jaw)
                    if ENDS[2] + 3 <= k < ENDS[5]:
                        lost = lost + 1 if x[5] - prev[5] < 0.95 and loads[5] < 80 else 0
                        a.insist(
                            x[5] >= 8.5 and hold is not None and lost < 4,
                            "Потеря контакта с зайцем",
                        )
                    if k >= ENDS[6] + 8:
                        a.insist(abs(x[5] - prev[5]) < 5, "Проверьте раскрытие")
                    if ENDS[0] <= k < ENDS[3]:
                        target = a.act(clear_fingers(s.m, a.geom(target)))
                    diff = target - prev
                    scale = scale_for(target, prev)
                    u = prev + diff / scale
                    q = a.geom(u)
                    a.pose_check(s.m, q, 0.010)
                    a.pose_check(s.m, a.geom(x + u - prev), 0.010, True)
                    a.insist(np.all(abs(u[:5] - x[:5]) < bounds), "Сустав отстаёт")
                    flight.poll()
                    if clock() - t > 0.09 or not w.held():
                        continue
                    arm.bus.sync_write(
                        "Goal_Position", dict(zip(a.JOINTS, u.tolist(), strict=True))
                    )
                    sent = clock()
                    frame = i
                    prev = u
                    steps.write(
                        json.dumps(
                            dict(
                                t=sent - begin,
                                frame=i,
                                tick=k,
                                phase=stage(k),
                                state=x.tolist(),
                                action=u.tolist(),
                                load=loads.tolist(),
                                hold=hold,
                            ),
                            allow_nan=False,
                        )
                        + "\n"
                    )
                    video.write(img.tobytes())
                    if k % 10 == 0 and scale == 1:
                        print("SLOTS", k, x.round(1), flush=True)
                    if scale == 1:
                        if k == ENDS[2] - 1:
                            # Удерживаем последнюю цель сети, не переходим к подъёму
                            # по одиночному касанию. Проверки и кнопка остаются активны.
                            within += 1
                            settled = settled + 1 if contact(x[5], prev[5], loads[5]) else 0
                            if within < 18 or settled < 5:
                                a.insist(within < 36, "Не подтверждено удержание перед подъёмом")
                                continue
                            # Подтверждённое удержание действительно и при ошибке 1.35–2.7 п.п.
                            hold = float(prev[5])
                            s.log(
                                "grip_settled",
                                readings=within,
                                opening=float(x[5]),
                                hold=hold,
                                error=float(x[5] - prev[5]),
                                load=float(loads[5]),
                            )
                        break
    print("POLICY_COMPLETE", flush=True)
    arm.inspect()
    a.insist(cv2.imwrite(str(s.root / "after.png"), s.cam.sample[2]), "Не сохранён кадр")
    g = arm.get("Goal_Position")
    x = arm.get()
    a.insist(
        x[5] > 25 and abs(x[5] - g[5]) < 2 and abs(arm.get("Present_Load", False)[5]) < 150,
        "Проверьте захват",
    )
    ph, path = a.plan_view(s.m, g, x, s.cal)
    if path:
        a.play(s, "overview", g, ph, path, view_start=x)
    a.dump(
        s.root / "done.json",
        dict(
            rtc=rtc,
            final=arm.get().tolist(),
            queries=(STEPS - start // STRIDE * STRIDE) // STRIDE,
            start=start,
        ),
    )
    print("RETURNED", flush=True)
