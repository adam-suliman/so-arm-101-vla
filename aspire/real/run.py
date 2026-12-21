"""Один эпизод ASPIRE. Без --run только живые измерения и расчёт."""

import argparse
from contextlib import ExitStack
import hashlib
import shutil
import sys
import traceback
from time import perf_counter, sleep
from types import SimpleNamespace
from stand import ARM, RUNS, HERE, a, pilot, cv2, np, at_view, uid, json, read, save, sample
from brain import Brain, Grip, APPROVED
from home import Console, countdown, go_view, validate
from vision import yolo
from session import instance_id
from experience import CAMERA_GAPS, VIEW_ERROR, learned, last_scan, matches_scan, previous_scan


class Monitor(Console):
    def __init__(self, b, arm, m, area):
        super().__init__()
        self.brain = b
        self.arm = arm
        self.model = m
        self.add_area_switch(area)
        self.reset_grip()

    def add_area_switch(self, area):
        import tkinter as tk

        self.area = tk.StringVar(self.win, value=area)
        self.restart_countdown = False
        self.area_switch = tk.Checkbutton(
            self.win,
            text="Весь обзор камеры, включая зону за ковриком",
            variable=self.area,
            onvalue="visible",
            offvalue="mat",
            takefocus=False,
            command=self.area_changed,
            font=("Segoe UI", 10),
            bg="#0e1c2c",
            fg="#7dfad6",
            activebackground="#0e1c2c",
            activeforeground="white",
            selectcolor="#193954",
            disabledforeground="#b2c7da",
            cursor="hand2",
        )
        self.area_switch.pack(before=self.pic, pady=(0, 4))
        self.area_switch.bind("<KeyPress-space>", lambda event: "break")
        self.area_switch.bind("<KeyRelease-space>", lambda event: "break")
        self.win.update_idletasks()
        width = max(420, self.area_switch.winfo_reqwidth() + 24)
        height = 426 + self.area_switch.winfo_reqheight() + 4
        self.win.geometry(
            f"{width}x{height}+{max(0, self.win.winfo_screenwidth() - width - 16)}+24"
        )

    def area_changed(self):
        self.restart_countdown = True

    def lock_area(self):
        self.area_switch.configure(state="disabled", cursor="")
        return self.area.get()

    def reset_grip(self):
        self.grip = Grip()
        self.last_stage = None
        self.last_jaw = None
        self.lower_signal = False

    def show(self, img, msg):
        observer = getattr(self, "observer", None)
        if observer is not None and perf_counter() - self.last > self.preview_period:
            img = observer.preview(img)
        return super().show(img, msg)

    def observe_motion(self, phase, t, jaw, previous):
        if getattr(self, "observer", None) is not None:
            self.observer.motion(phase, jaw, previous, self.s2_cam.sample)
        if getattr(self, "s2", None) is not None and self.s2.flight in ("scan", "pick", "reframe"):
            self.s2.motion(phase, t, self.s2_cam.sample)
        if phase in ("lift", "transfer", "lower"):
            alert = self.grip.update(t, jaw, previous)
            if alert or phase != self.last_stage:
                d = self.brain.decide(
                    "transit", safe=True, free=False, slip=bool(alert), lower=phase == "lower"
                )
                a.insist(d in ("continue", "inspect"), "Ослабление захвата в воздухе")
                if d == "inspect":
                    self.lower_signal = True
        self.last_stage = phase
        self.last_jaw = jaw

    def checkpoint(self, label):
        # Самостоятельный отвод только при пустом смыкании, по заранее построенному пути.
        if not label.startswith("Захват пуст") or self.last_stage != "close":
            return super().checkpoint(label)
        x = self.arm.get()
        g = self.arm.get("Goal_Position")
        loads = abs(self.arm.get("Present_Load", False))
        a.insist(
            self.held()
            and x[-1] < 9
            and self.last_jaw < 9
            and abs(x[-1] - g[-1]) < 1.5
            and loads[-1] < 150
            and loads[1] < 260
            and loads[2] < 300
            and a.edges(self.model, a.geom(x))[:, 2].min() > 0.0085,
            "Не подтверждена пустота при смыкании",
        )
        self.arm.inspect()


def write_event(s, event, **fields):
    with (s.root / "events.jsonl").open("a", encoding="utf-8") as f:
        f.write(
            json.dumps(
                dict(t=perf_counter(), trial=s.n, event=event, **fields),
                ensure_ascii=False,
                allow_nan=False,
            )
            + "\n"
        )


def clearance_sample(s):
    """Keep the same fresh readings for the decision, the operator and the log."""
    g = s.arm.get("Goal_Position")
    x = s.arm.get()
    loads = abs(s.arm.get("Present_Load", False))
    edge = float(a.edges(s.m, a.geom(x))[:, 2].min())
    jaw = float(x[-1])
    target = float(g[-1])
    if not np.isfinite([edge, jaw, target, loads[-1], loads[1], loads[2]]).all():
        raise RuntimeError("Нет достоверных показаний раскрытия, высоты или нагрузки")
    issues = {}
    if not min(jaw, target) > 23:
        issues["opening"] = f"Малое раскрытие захвата · факт {jaw:.2f} %, цель {target:.2f} %"
    if not abs(target - jaw) < 1.8:
        issues["jaw_tracking"] = f"Раскрытие отличается от цели на {abs(target - jaw):.2f} п. п."
    for i, axis, limit in ((5, "gripper", 150), (1, "shoulder_lift", 260), (2, "elbow_flex", 300)):
        if not loads[i] < limit:
            issues[axis + "_load"] = f"Нагрузка {axis} {loads[i]:.0f} при пороге {limit} (raw)"
    min_edge_m = 0.039
    if not edge > min_edge_m:
        issues["height"] = (
            f"Низкая поза · по кинематике край пальцев {edge * 1000:.2f} мм над столом, "
            f"для старта нужно выше {min_edge_m * 1000:.0f} мм"
        )
    return dict(
        ok=not issues,
        issues=issues,
        opening_pct=jaw,
        goal_pct=target,
        min_edge_mm=edge * 1000,
        loads_raw=loads.tolist(),
    )


def free(s):
    return clearance_sample(s)["ok"]


def clearance_message(sample):
    text = " · ".join(sample["issues"].values())
    if list(sample["issues"]) == ["height"]:
        text += f". Раскрытие {sample['opening_pct']:.1f} %, нагрузки в норме. Нужен возврат в VIEW под наблюдением."
    return text


def snapshot(s, name):
    state = sample(s.arm, s.m)
    state["frame"], stamp, frame = s.cam.sample
    state["age_s"] = perf_counter() - stamp
    save(s.root / (name + ".json"), state)
    cv2.imwrite(str(s.root / ("before.png" if name == "initial" else name + ".png")), frame)
    return state


def stable(state):
    return state["max_change"] < 0.32 and 0 <= state["age_s"] < 0.14


def load_review(s, state, *, before_countdown):
    """Astra can request a fresh sample without arming or resuming a path."""
    from system2 import online

    attempts = 0
    while stable(state):
        g, x = state["goal"], state["measured"]
        loads = state["loads_raw"]
        if not (
            min(g[5], x[5]) > 23
            and abs(g[5] - x[5]) < 1.8
            and state["min_edge_mm"] > 53
            and (loads[1] >= 260 or loads[2] >= 300 or loads[5] >= 150)
        ):
            break
        attempts += 1
        rule = learned(s.root, "load_check", state["calibration"])
        selected, _ = online(
            s,
            dict(
                phase="load_check",
                before_countdown=before_countdown,
                prior_lesson=rule["lesson"] if rule else None,
                allowed=["reobserve"],
                sample=attempts,
                last_load_raw=loads,
                motion_available=False,
            ),
        )
        if selected != "reobserve":
            raise RuntimeError("System 2 · остановка по нагрузке по решению агента")
        latest = snapshot(s, f"load-{s.n}-{attempts:02}")
        s.log("load_check", previous=loads, current=latest["loads_raw"], sample=attempts)
        a.insist(
            max(abs(np.array(latest["goal"]) - g)) < 0.1
            and max(abs(np.array(latest["measured"]) - x)) < 0.45,
            "Поза изменилась при проверке нагрузки",
        )
        state = latest
        clearance = clearance_sample(s)
        if not clearance["ok"]:
            raise RuntimeError("Повторное измерение · " + clearance_message(clearance))
    return state


def fresh_frames(s):
    """Ждём без команд приводу. Для возобновления нужны пять разных кадров подряд."""
    start = perf_counter()
    last, stamp, _ = s.cam.sample
    count = 0
    while perf_counter() - start < 1.5:
        i, t, img = s.cam.sample
        s.win.show(img, "Камера · жду свежие кадры")
        a.insist(s.win.held(), "Остановлено")
        if i > last:
            count = count + 1 if 0 < t - stamp <= 0.085 and 0 <= perf_counter() - t < 0.09 else 0
            if count >= 5:
                return
            last, stamp = i, t
        sleep(0.006)
    raise RuntimeError("Камера не восстановила стабильный поток")


def reobserve(s, exc):
    """Только задержка при пустом обзоре. Никогда не повторяем прерванные команды."""
    if (
        type(exc) is not RuntimeError
        or str(exc) not in CAMERA_GAPS
        or getattr(s, "camera_retry", False)
        or not s.win.held()
    ):
        return False
    rule = learned(s.root, "scan_camera", s.arm.digest)
    if not rule or rule["choice"] != "reobserve":
        return False
    scan = last_scan(s.root)
    if not scan or scan["failure"] != str(exc):
        return False
    s.camera_retry = True
    s.log(
        "learned_recovery",
        action="reobserve",
        lesson=rule["review"],
        error=str(exc),
        run=scan["folder"],
    )
    print("ASPIRE · Задержка камеры. Проверяю поток и позу без движения.", flush=True)
    fresh_frames(s)
    state = snapshot(s, "after-gap")
    a.insist(
        stable(state) and matches_scan(scan, state) and free(s) and s.win.held(),
        "После задержки не подтверждён свободный стабильный обзор",
    )
    a.pose_check(s.m, a.geom(state["measured"]), 0.053, True)
    s.log("camera_recovered", frame=state["frame"])
    return True


def recovery_plan(s, state):
    scan = previous_scan(s.root, state)
    if scan is None:
        # A separate high, empty recovery after an elbow tracking stop has its
        # own command/pose checks. The camera-interruption heuristic does not apply.
        from return_after_scan import prepare

        info = prepare(s.root, s.arm, s.m, state)
        save(s.root / "startup-plan.json", info)
        return info
    rule = learned(s.root, "start_view", state["calibration"])
    a.insist(
        not rule or rule["choice"] != "stop", "Предыдущий разбор запретил возврат после сбоя обзора"
    )
    if scan.get("legacy_spike"):
        # Только в новом запуске. Сверяем серию на месте, со старого пути ничего не отправляем.
        readings = [state["temperature"]]
        for _ in range(4):
            sleep(0.05)
            readings.append(s.arm.inspect()[0])
        save(s.root / "restart-health.json", dict(temperature=readings, source=scan["episode"]))
        a.insist(
            np.max(np.ptp(readings, axis=0)) <= 2
            and np.all(np.array(readings) < state["thermal_profile"]["limit_c"])
            and max(abs(s.arm.get("Goal_Position") - state["goal"])) < 0.1
            and max(abs(s.arm.get() - state["measured"])) < 0.45
            and free(s),
            "Не подтверждены стабильные показания после старой остановки",
        )
    g, x = np.array(state["goal"]), np.array(state["measured"])
    a.pose_check(s.m, a.geom(x), 0.053, True)
    _, plan = validate(s.m, g, x, s.cal)
    ticks = pilot.half_steps(g, plan, pilot.SPEED, pilot.ACCEL, np.ptp(a.PROFILE["gripper_deg"]))
    info = dict(
        source=scan["episode"],
        scan=scan["folder"],
        commands=len(ticks),
        lesson=rule["review"] if rule else "policy_v1",
        action="return_view",
    )
    save(s.root / "startup-plan.json", info)
    print("ASPIRE · Проверен возврат из обзора в VIEW, команд", len(ticks), flush=True)
    return info


def regular_release(s, folder):
    start = perf_counter()
    stamps = []
    for k in range(4):
        while perf_counter() - start < k * 0.37:
            s.win.show(s.cam.sample[2], "Осмотр квадрата после отвода")
            sleep(0.01)
        i, t, img = s.cam.sample
        a.insist(0 <= perf_counter() - t < 0.14 and s.win.held() and free(s), "Неустойчивый отвод")
        s.arm.inspect()
        stamps.append([i, t])
        if getattr(s, "observer", None) is not None:
            s.observer.motion(
                "verify", float(s.arm.get()[-1]), float(s.arm.get("Goal_Position")[-1]), (i, t, img)
            )
        cv2.imwrite(str(folder / f"goal-{k}.png"), img)
    return stamps


def watch_release(s, folder, square=None):
    a.insist(
        (folder / "end-release.png").exists()
        and (folder / "end-lift.png").exists()
        and (folder / "end-transfer.png").exists()
        and free(s),
        "Не подтверждён отвод",
    )
    a.insist(s.brain.decide("released", safe=True, free=True) == "verify", "Нет проверки")
    if getattr(s, "nv_session", False):
        from nv_support import sample_release

        stamps = sample_release(s, folder, free)
    else:
        stamps = regular_release(s, folder)
    a.insist(
        stamps[-1][1] - stamps[0][1] >= 1 and len({r[0] for r in stamps}) == 4, "Не хватает кадров"
    )
    s.log("goal_evidence", frames=stamps, folder=folder.name, lower_signal=s.win.lower_signal)
    s.release_folder = folder
    if getattr(s, "observer", None) is not None:
        s.observer.release(s, folder, stamps, square)


# В последних боковых ракурсах ближний край обрезает силуэт снизу.
# Продолжаем дугу ещё на один обзор до перехода к дальней части стола.
NEAR_VIEW = (-41, -47, 40, 94, 0, 28)


def scan_views(area):
    views = list(a.VIEWS)
    if area == "visible":
        views.insert(views.index(a.OUTER[0]), NEAR_VIEW)
    return [a.rad(v) for v in views]


def survey_route(goal, dest):
    """Split a long extension from a steep near view before reaching the outer arc."""
    start = a.geom(goal)
    if start[2] - dest[2] > a.rad(42) and start[1] < a.rad(-30) and dest[1] >= 0:
        pan = (start[0] + dest[0]) / 2
        mid = min((a.rad(v) for v in a.VIEWS[:6]), key=lambda p: abs(p[0] - pan))
        return [mid, dest]
    return [dest]


def survey_plan(model, goal, dest, cal, slow):
    phases, path = a.survey(model, goal, dest, cal)
    if not slow:
        return phases, path
    # Same high clearance as real_ik_area.survey, ~1.5x longer moving segment.
    name, q, _, hold = phases[0]
    phases = [(name, q, int(np.ceil((len(path) - hold) * 1.5)), hold)]
    path = a.build(model, goal, phases, cal)
    for _, u, vertices in path:
        a.insist(vertices[:, 2].min() > 0.067, "Низкий обзор")
        a.pose_check(model, a.geom(u) + a.rad([0, 4, 2.5, 0, 0, 0]), 0.053, True)
    return phases, path


def detection_summary(folder):
    if not (folder / "detections.json").exists():
        return {}
    log = read(folder / "detections.json")
    rows = log["history"]
    return dict(
        reason=log["reason"],
        samples=len(rows),
        max_ms=max((r.get("ms", 0) for r in rows), default=0),
        boxes=rows[-1]["boxes"][:2] if rows else [],
        reject=rows[-1].get("reject") if rows else None,
    )


def with_detector(info, folder, repeats):
    detector = detection_summary(folder)
    info = dict(info, detector=detector)
    if (
        detector.get("reason") == "station_timeout"
        and not info["search"]["pose"]
        and not info["search"]["hint"]
        and repeats < 2
    ):
        # Timeout is missing data. A stale box is never used as a grasp or motion target.
        info.pop("skill", None)
        info["allowed"] = ["reobserve"]
    elif repeats < 2 and not info["search"]["target"]:
        info["allowed"] = [*info["allowed"], "reobserve"]
    return info


def search_pass(s, actuate):
    from discovery import Sightings

    memory = Sightings()
    queue = dict(enumerate(scan_views(s.area)))
    planner = getattr(s, "s2", None)
    rejected = False
    refreshes = 0
    repeats = 0
    problem = None
    reframes = 0
    for idx in range(1, len(queue) + 5 + (6 if planner else 0)):
        if (
            planner
            and actuate
            and getattr(s, "nv_session", False)
            and (s.win.deadline - perf_counter() < 12 or planner.waited > 115)
        ):
            # No plan survives. Only the set of unvisited camera IDs is retained.
            from nv_support import renewal

            renewal(s, free)
            recheck_search(s, "Продолжение поиска после смены сеанса")
            planner = s.s2
            memory = Sightings()
            problem = None
            rejected = False
        if (
            planner
            and actuate
            and hasattr(s, "pause_planner")
            and (s.win.deadline - perf_counter() < 12 or planner.waited > 155)
        ):
            return "standby"
        segment = getattr(s, "segment", 1)
        prefix = f"trial-{s.n}" + (f"-pass-{segment:03}" if segment > 1 else "")
        obs_dir = s.root / f"{prefix}-view-{idx:02}"
        obs_dir.mkdir()
        before = None
        if planner and s.cam is not None:
            index, _, frame = s.cam.sample
            before = (index, frame)
        obs, hint = a.observe(s.m, s.arm, s.cam, s.proc, obs_dir, s.win, s.label, s.sha)
        goal = s.arm.get("Goal_Position")
        if planner:
            hint = memory.record(s.m, obs_dir, goal, obs, hint, before)
            save(obs_dir / "sightings.json", memory.info(queue))
            if (
                getattr(s, "nv_session", False)
                and memory.square
                and memory.square.get("folder") == obs_dir.name
            ):
                print(
                    "КВАДРАТ · оценка центра, мм",
                    memory.square["center_mm"],
                    "· штатная точка выпуска, мм",
                    a.IK["drop_mm"],
                    "·",
                    ("совместима с целью" if memory.ready else "нужен другой обзор"),
                    flush=True,
                )
        point = obs["xy"] if obs else hint
        on_mat = None if point is None else a.mat_center_ok(point)
        s.log(
            "seen",
            folder=obs_dir.name,
            obs=obs,
            hint=None if hint is None else hint.tolist(),
            pickup_area=s.area,
            on_mat=on_mat,
        )
        target = obs is not None and bool(a.at_goal(obs["xy"]))
        if planner and target:
            target = memory.ready and bool(
                np.all(
                    abs(np.array(obs["xy"]) * 1000 - memory.square["center_mm"])
                    <= np.array(a.CELL["goal_size_xy_m"]) * 500
                )
            )
        candidate = None
        if planner and obs and not memory.ready:
            rejection = "Ищу белый квадрат. До подтверждения цели захват недоступен."
        elif obs and not target:
            try:
                ph, path, exit_path, opts = a.capture(s.m, goal, obs, s.cal, area=s.area)
                # Планируем и обратный путь с учётом характерного отставания на отводе.
                end = a.act(ph[-1][1])
                validate(s.m, end, end + np.array([-0.4, 4.13, 2.5, -0.5, -0.3, -0.4]), s.cal)
                a.insist(ph[-1][0] == "retreat" and len(exit_path) > 0, "Не найден выход")
                candidate = (ph, path, exit_path, opts)
                save(
                    obs_dir / "candidate.json",
                    dict(
                        pickup_area=s.area,
                        on_mat=on_mat,
                        steps=len(path),
                        withdraw_steps=len(exit_path),
                        grasp=opts,
                        endpoints=[(n, a.act(q).tolist()) for n, q, _, _ in ph],
                    ),
                )
                print(
                    "IK",
                    opts.get("approach", "vertical"),
                    len(path),
                    "steps",
                    np.round(np.array(obs["xy"]) * 1000, 1),
                    flush=True,
                )
            except (ValueError, RuntimeError) as exc:
                rejection = str(exc)[:250]
                s.log("rejected", error=str(exc))
                print("REJECT", str(exc)[:250], flush=True)
        maybe_hint = bool(
            hint is not None and reframes < 3 and a.pickup_center_ok(hint, area=s.area)
        )
        clear = free(s)
        if planner and not clear:
            checked = load_review(s, snapshot(s, f"load-search-{idx:02}"), before_countdown=False)
            a.insist(
                stable(checked) and free(s),
                "Не подтверждён свободный захват после проверки нагрузки",
            )
            # Previous detection/IK was made before the load check. Start over with a new image.
            continue
        # No second, conflicting decision from the legacy policy during System 2 search.
        action = (
            None
            if planner
            else s.brain.decide(
                "search",
                safe=True,
                free=clear,
                pose=bool(obs),
                ik=candidate is not None,
                target=target,
                hint=maybe_hint,
                more=bool(queue),
            )
        )
        view = next(iter(queue), -1)
        if planner and clear:
            import skills
            from system2 import online

            q = a.geom(goal)
            state = skills.inputs(
                s.area,
                q,
                point,
                idx,
                reframes,
                obs is not None,
                candidate is not None,
                target,
                maybe_hint,
                bool(queue),
                rejected,
                feedback=(s.arm.get()[2], abs(s.arm.get("Present_Load", False)[2])),
            )
            info = skills.payload(s.skill, state, skills.features(s.m, queue, q), action)
            info["sightings"] = memory.info(queue)
            extra = memory.destinations(goal) if not candidate and not target else {}
            info["allowed"].extend(extra)
            if "widen" in extra:
                rule = learned(s.root, "search_edge", s.arm.digest)
                if rule:
                    info["prior_lesson"] = {
                        key: rule[key] for key in ("choice", "lesson", "episode")
                    }
            info = with_detector(info, obs_dir, repeats)
            if not info["allowed"]:
                return "standby" if actuate else "dry_standby"
            if problem:
                info["previous_refusal"] = problem
            if candidate:
                info["plan"] = dict(ticks=len(path), approach=opts.get("approach", "vertical"))
                if getattr(s, "nv_session", False) and getattr(s, "observer", None) is not None:
                    from grasp_evidence import from_detection

                    evidence = from_detection(s.m, obs_dir, ph)
                    if evidence:
                        info["plan"]["fabric_alignment"] = evidence
            elif obs and not target:
                info["ik_refusal"] = rejection
            action, view = online(s, info)
            a.insist(
                action in info["allowed"], "System 2 · нет допустимого решения, движение отменено"
            )
            rejected = False
            problem = None
            a.insist(
                free(s) and max(abs(s.arm.get("Goal_Position") - goal)) < 0.1,
                "Состояние изменилось после решения агента",
            )
            if action == "pick":
                measured = s.arm.get()
                _, stamp, frame = s.cam.sample
                outdated = not 0 <= perf_counter() - stamp < 0.14
                if outdated and (not getattr(s, "nv_session", False) or not actuate):
                    raise RuntimeError("Нет свежего кадра для захвата")
                try:
                    a.insist(not outdated, "Нет свежего кадра для захвата")
                    pilot.verify_start(s.m, measured, frame, obs)
                except (ValueError, RuntimeError) as exc:
                    if refreshes or not actuate or not s.win.held() or not free(s):
                        raise
                    refreshes += 1
                    rejected = True
                    problem = "Object check failed. Old plan discarded: " + str(exc)[:180]
                    s.log("discarded_pick", folder=obs_dir.name, error=str(exc)[:250])
                    if outdated:
                        fresh_frames(s)
                        a.insist(
                            free(s)
                            and s.win.held()
                            and max(abs(s.arm.get() - measured)) < 0.45
                            and max(abs(s.arm.get("Goal_Position") - goal)) < 0.1,
                            "Изменилась поза при обновлении изображения",
                        )
                    continue
        s.log("decision", action=action, folder=obs_dir.name)
        if not actuate:
            return "dry_" + action
        a.insist(s.win.held(), "Остановлено")
        if action == "reobserve":
            a.insist(planner and repeats < 2 and free(s), "Повтор наблюдения недоступен")
            repeats += 1
            s.log("repeat_detection", folder=obs_dir.name, detector=info["detector"])
            fresh_frames(s)
            continue
        if action == "pick":
            ph, path, exit_path, opts = candidate
            s.win.reset_grip()
            # verify_start повторно проверяет силуэт в свежем кадре прямо перед первой командой.
            folder, result = a.play(s, "pick", goal, ph, path, obs, exit_path, opts)
            if result == "empty":
                return "empty"
            a.insist(result == "complete", "Эпизод прерван")
            watch_release(s, folder, memory.square)
            return "released"
        if action in ("stop", "already"):
            return action
        route = None
        if action in ("reframe", "widen", "revisit"):
            try:
                if action == "reframe":
                    row = read(obs_dir / "detections.json")["history"][-1]
                    reframes += 1
                    dest = a.reframe(s.m, goal, row)
                    dest = a.aim(s.m, hint) if dest is None else dest
                else:
                    dest = extra[action]
                    if action == "widen":
                        memory.widened = True
                    else:
                        memory.deferred = None
                route = survey_route(goal, dest) if planner else [dest]
                start = goal
                for waypoint in route:
                    survey_plan(s.m, start, waypoint, s.cal, len(route) > 1)
                    start = a.act(waypoint)
                a.insist(max(abs(a.act(dest) - goal)) > 0.5, "Повтор текущего ракурса")
            except (ValueError, RuntimeError) as exc:
                s.log("skip_reframe", error=str(exc))
                rejected = True
                problem = str(exc)[:250]
                continue
        else:
            a.insist(action == "scan" and queue, "Неизвестный режим поиска")
            dest = queue.pop(view)
            if planner:
                try:
                    route = survey_route(goal, dest)
                    start = goal
                    for waypoint in route:
                        survey_plan(s.m, start, waypoint, s.cal, len(route) > 1)
                        start = a.act(waypoint)
                except (ValueError, RuntimeError) as exc:
                    s.log("skip_scan", view=view, error=str(exc))
                    rejected = True
                    problem = str(exc)[:250]
                    continue
        try:
            for waypoint in route or [dest]:
                if planner:
                    a.insist(s.win.held() and free(s), "Не подтверждён пустой обзор")
                if route and len(route) > 1:
                    start = s.arm.get("Goal_Position")
                    ph, plan = survey_plan(s.m, start, waypoint, s.cal, True)
                    _, status = a.play(s, "scan", start, ph, plan)
                    a.insist(status == "complete", "Прерван переход между дугами")
                else:
                    a.move(s, waypoint)
        except RuntimeError as exc:
            if not reobserve(s, exc):
                raise
            # Следующая итерация начинается с новой детекции, указатель старого пути потерян.
    return "standby" if planner else "no_pose"


def recheck_search(s, title):
    state = snapshot(s, f"awake-{s.segment:03}")
    a.insist(
        stable(state) and free(s) and max(abs(np.subtract(state["goal"], state["measured"]))) < 4.5,
        "Не подтверждено состояние после ожидания",
    )
    a.pose_check(s.m, a.geom(state["measured"]), 0.053, True)
    countdown(s.arm, s.cam, s.win, s.m, state, title=title)


def search(s, actuate):
    from discovery import wait_for_change

    while True:
        result = search_pass(s, actuate)
        if not actuate or result != "standby":
            return result
        wait_for_change(s, free)
        # No command, pose or detector result survives standby. The controller
        # remains disarmed through the new measurements and countdown.
        if getattr(s, "nv_session", False):
            s.resume_planner()
        recheck_search(s, "Новый поиск после появления объекта")
        if not getattr(s, "nv_session", False):
            s.resume_planner()


def check_startup(s, state, clearance):
    clear = clearance["ok"]
    recovery = None
    reason = None
    planner = bool(getattr(s, "s2", None))
    here = state["at_view"]
    unavailable = None
    ok = stable(state)
    low = bool(
        not state["at_view"]
        and state.get("min_edge_mm", float("inf")) <= 50.0
        and planner
        and getattr(s, "nv_session", False)
    )
    if not ok:
        reason = "Нестабильная поза или устаревший кадр перед запуском"
    elif not clear:
        reason = clearance_message(clearance)
    elif low:
        # Measured tips and lower finger edges are different. No low scan.
        # Offer an independently planned vertical exit, subject to local inspection.
        here = False
        try:
            from empty_lift import vertical_route

            _, proof, _ = vertical_route(s.m, s.cal, state)
            recovery = dict(action="return_view", reason="supervised_vertical", **proof)
            save(s.root / "startup-plan.json", recovery)
            here = True
        except (ValueError, RuntimeError) as exc:
            unavailable = reason = "Нет вертикального выхода · " + str(exc)
    elif not state["at_view"]:
        try:
            recovery = recovery_plan(s, state)
        except (ValueError, RuntimeError) as exc:
            unavailable = str(exc)
        if planner:
            # The provenance of an interrupted trajectory matters for its return.
            # A new observation uses the current measured pose and fresh frames.
            try:
                g, x = np.array(state["goal"]), np.array(state["measured"])
                a.insist(max(abs(g - x)) < 4.5, "Отклонение в обзоре")
                for v in (g, x):
                    a.pose_check(s.m, a.geom(v), 0.053, True)
                    pilot.check_view_links(s.m, a.geom(v))
                here = True
            except (ValueError, RuntimeError) as exc:
                reason = str(exc)
        if not (here or recovery):
            reason = reason or unavailable
    ready = bool(ok and clear and (here or recovery is not None))
    allowed = (["observe"] if ready and here else []) + (
        ["return_view"] if ready and recovery else []
    )
    check = dict(
        at_view=state["at_view"],
        stable=ok,
        free=clear,
        safe=ready,
        clearance=clearance,
        recovery=recovery,
        refusal=reason if not ready else None,
        system2=planner,
        return_unavailable=unavailable,
        allowed=allowed,
        vertical_first=low,
    )
    save(s.root / "start-check.json", check)
    if reason and not ready:
        print("START ·", reason, flush=True)
    return check


def episode(s, actuate):
    w = s.win
    state = snapshot(s, "initial")
    clearance = clearance_sample(s)
    if getattr(s, "s2", None) and not clearance["ok"]:
        state = load_review(s, state, before_countdown=True)
        clearance = clearance_sample(s)
    start = check_startup(s, state, clearance)
    clear = start["free"]
    recovery = start["recovery"]
    choose_start = start["system2"] and not state["at_view"]
    action = (
        None
        if choose_start
        else s.brain.decide("start", safe=start["safe"], free=clear, view=state["at_view"])
    )
    a.insist(start["stable"], "Нестабильная поза или устаревший кадр перед запуском")
    a.insist(clear, start["refusal"] or VIEW_ERROR)
    a.insist(start["safe"], VIEW_ERROR)
    low = start.get("vertical_first", False)
    if getattr(s, "require_inspection", False):
        a.insist(
            low
            and choose_start
            and recovery
            and recovery.get("reason") == "supervised_vertical"
            and not w.ready,
            "Поза изменилась. Запуск после осмотра отменён.",
        )
    if actuate and not low:
        if state["at_view"]:
            a.begin_once(s, s.arm.get("Goal_Position"))
        else:
            countdown(
                s.arm,
                s.cam,
                w,
                s.m,
                state,
                title="Выбор старта System 2" if choose_start else "Возврат в VIEW",
            )
        s.area = w.lock_area()
        manifest = s.root / "manifest.json"
        save(manifest, dict(read(manifest), pickup_area=s.area))
        s.log("area_locked", pickup_area=s.area)
        print("AREA LOCKED", s.area, flush=True)
    if choose_start:
        from system2 import online

        rule = learned(s.root, "start_position", state["calibration"])
        advice = {k: rule[k] for k in ("choice", "lesson", "episode")} if rule else None
        packet = dict(
            phase="start",
            allowed=start["allowed"],
            plan=recovery,
            prior_lesson=advice,
            clearance_mm=state["min_edge_mm"],
        )
        if low:
            if actuate:
                from empty_lift import inspect_low_start

                inspect_low_start(s, state)
            packet.update(
                before_countdown=True,
                vertical_first=True,
                operator_inspection_confirmed=bool(
                    actuate and getattr(s, "low_inspection", None) is state
                ),
                observation_only_at_rest=True,
                requires_operator_inspection=True,
            )
            print("ASPIRE · низкая поза · выбор агента до движения", start["allowed"], flush=True)
        action, _ = online(s, packet)
        if low and action == "observe":
            a.insist(
                free(s)
                and max(abs(s.arm.get("Goal_Position") - state["goal"])) < 0.1
                and max(abs(s.arm.get() - state["measured"])) < 0.32,
                "Поза изменилась при наблюдении",
            )
            action, _ = online(s, dict(packet, observed_again=True))
            if action == "observe":
                raise RuntimeError(
                    "Агент выбрал наблюдение после второго кадра. Подъём не запрошен."
                )
        s.log("start_choice", action=action, lesson=rule["review"] if rule else None)
        if action == "observe":
            a.insist(
                free(s)
                and max(abs(s.arm.get("Goal_Position") - state["goal"])) < 0.1
                and max(abs(s.arm.get() - state["measured"])) < 0.45,
                "Поза изменилась до наблюдения",
            )
            print("ASPIRE · наблюдение с текущей позиции без возврата в VIEW", flush=True)
    if action != "observe":
        if not actuate:
            print("RESULT dry_" + action, "· без движения", flush=True)
            return "dry_" + action
        a.insist(action == "return_view" and recovery, "System 2 · старт отклонён")
        if recovery:
            s.log("learned_recovery", **recovery)
            if recovery.get("reason") in ("interrupted_empty_scan", "interrupted_empty_return"):
                from return_after_scan import reference, check

                scan = reference(s.root.parent, current=s.root)
                now = snapshot(s, "before-return")
                a.insist(
                    scan["episode"] == recovery["source"] and stable(now) and w.held(),
                    "Изменились условия возврата",
                )
                check(s.m, s.cal, scan, now)
            armed = w.held()
            a.insist(
                (not armed and not w.ready if low else armed)
                and free(s)
                and max(abs(s.arm.get("Goal_Position") - state["goal"])) < 0.1
                and max(abs(s.arm.get() - state["measured"])) < 0.45,
                "Поза изменилась до возврата",
            )
            if low:
                from empty_lift import supervised_lift

                s.area = w.lock_area()
                manifest = s.root / "manifest.json"
                save(manifest, dict(read(manifest), pickup_area=s.area))
                s.log("area_locked", pickup_area=s.area)
                supervised_lift(s, state, recovery)
                a.insist(w.held() and free(s), "Не подтверждён свободный отвод")
            go_view(s, s.root / "startup-view")
            state = snapshot(s, "after-return")
            action = s.brain.decide(
                "start", safe=stable(state) and w.held(), free=free(s), view=state["at_view"]
            )
            a.insist(
                action == "observe" and state["at_view"], "Не подтверждён старт после возврата"
            )
            s.log("recovered", view=True)
    if getattr(s, "s2", None):
        from skills import champion, current_skill

        if getattr(s, "observer", None) is not None:
            from observer import LIBRARY

            s.skill = current_skill(s.area, s.root, LIBRARY)
        else:
            s.skill = champion(s.area, s.root)
        s.log("skill_loaded", sha256=s.skill.sha if s.skill else None)
    for n in (1, 2):
        s.n = n
        s.log("start")
        status = search(s, actuate)
        s.log("result", result=status)
        print("RESULT", status, flush=True)
        if not actuate:
            return status
        if status == "empty":
            if s.brain.decide("empty", safe=True, free=free(s), retries=n - 1) == "retry":
                if getattr(s, "s2", None):
                    from system2 import online

                    retry, _ = online(s, dict(phase="empty", allowed=["retry"], free=True))
                    a.insist(retry == "retry" and free(s), "System 2 · повтор отменён")
                s.log("new_search")
                continue
        if status in ("released", "empty", "already", "no_pose") and free(s):
            if not at_view(s.arm.get("Goal_Position"), s.arm.get()):
                a.insist(
                    s.brain.decide("home", safe=True, free=True) == "return_view", "Нет маршрута"
                )
                if getattr(s, "s2", None):
                    from system2 import online

                    pictures = None
                    if status == "released":
                        pictures = [
                            cv2.imread(str(s.release_folder / f"goal-{i}.png")) for i in (0, 3)
                        ]
                        a.insist(
                            all(img is not None for img in pictures),
                            "Нет двух снимков после выпуска",
                        )
                    selected, _ = online(
                        s,
                        dict(phase="verify", result=status, free=True, allowed=["return_view"]),
                        pictures,
                    )
                    a.insist(selected == "return_view" and free(s), "System 2 · возврат отменён")
                go_view(s, s.root / "overview")
            s.log("at_view", verified=bool(at_view(s.arm.get("Goal_Position"), s.arm.get())))
        return status
    raise RuntimeError("Не подтверждён исход последней попытки")


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def run_once(root, args):
    from session import profile_for

    settings = {
        stage: profile_for(
            stage, args.observer or (stage == "decision" and getattr(args, "nv_session", False))
        )
        for stage in ("decision", "review", "evolve")
    }
    files = (
        [
            HERE / name
            for name in (
                "workcell.py",
                "run.py",
                "brain.py",
                "stand.py",
                "vision.py",
                "home.py",
                "experience.py",
                "review.py",
                "return_after_scan.py",
                "scan_evidence.py",
                "session.py",
                "codex_profiles.py",
            )
        ]
        + [
            ARM / "scripts" / name
            for name in (
                "real_ik_area.py",
                "real_ik_pilot.py",
                "real_ik_return.py",
                "real_ik_clearance.py",
            )
        ]
        + [ARM / "src/real_ik_motion.py", ARM / "src/real_ik_health.py", HERE / "policy_v1.cap"]
    )
    if args.system2:
        files.extend(
            HERE / name for name in ("system2.py", "cap_bridge.py", "skills.py", "discovery.py")
        )
    if args.observer:
        files.extend(
            HERE / name
            for name in ("observer.py", "grana_live.py", "observer_replay.py", "evolve.py")
        )
    if getattr(args, "nv_session", False):
        files.extend(
            [
                HERE / "nv_support.py",
                HERE / "grasp_evidence.py",
                HERE / "empty_lift.py",
                HERE.parent / "bench_cap/release.py",
            ]
        )
    save(
        root / "manifest.json",
        dict(
            task=a.CELL["task_instruction"],
            source="real",
            actuate=args.run,
            system2=args.system2,
            decision_wait_cap_s=180 if args.system2 else 0,
            pickup_area=args.area,
            requested_area=args.area,
            thermal_control="sts",
            stop_temp_c=None,
            instance=instance_id(),
            **settings["decision" if args.system2 else "review"],
            codex_profiles=settings,
            policy=APPROVED,
            inputs=["wrist_bgr", "joint_deg_pct", "previous_action", "instruction"],
            max_retries=1,
            ik_hz=pilot.HZ,
            motor_hz=pilot.HZ * Monitor.servo_substeps,
            files={f.name: digest(f) for f in files},
            config=a.IK,
            detector=a.IK_SEARCH["gate"],
            timeout_s=120,
        ),
    )
    if args.observer:
        from session import OBSERVER_PROFILE

        manifest = read(root / "manifest.json")
        manifest.update(
            OBSERVER_PROFILE,
            pipeline="observer",
            overhead=args.overhead,
            grana_port=args.grana_port,
        )
        if args.overhead is not None:
            manifest["inputs"].append("overhead_bgr")
        save(root / "manifest.json", manifest)
    if getattr(args, "nv_session", False):
        from session import OBSERVER_PROFILE

        sys.path.append(str(HERE.parent))
        from bench_cap.contract import signatures
        from bench_cap.planner import Planner

        manifest = read(root / "manifest.json")
        manifest.update(
            OBSERVER_PROFILE,
            nv_session=True,
            nv_sources=signatures(),
            transport="nvlabs-so101-advice",
            destination="registered_drop",
        )
        save(root / "manifest.json", manifest)
    a.insist(not (RUNS / "STOP").exists(), "Установлен STOP")
    a.insist(shutil.disk_usage(root).free > 5 * 1024**3, "Недостаточно места для записи")
    # Журналы нового процесса хранятся рядом с эпизодом. Исходный архив остаётся неизменным.
    a.OUT = pilot.OUT = root
    with ExitStack() as stack:
        startup = None
        if args.run and getattr(args, "nv_session", False):
            from nv_support import StartupStop

            startup = stack.enter_context(StartupStop())
        if args.system2:
            from system2 import System2

            agents = stack.enter_context(ExitStack())
        worker, sha = yolo(stack, root)
        observer = None
        if args.observer:
            from observer import Observer

            observer = Observer(stack, root, args)
        if getattr(args, "nv_session", False):
            from nv_support import loaded_runtime

            stack.enter_context(loaded_runtime())
        if startup:
            startup.check()
        cam = stack.enter_context(a.Camera())
        if startup:
            startup.check()
        arm = stack.enter_context(a.Follower(device_thermal=True, monitor=root / "health.jsonl"))
        brain = Brain(root)
        model = a.SO101Kinematics()
        if args.run:
            w = Monitor(brain, arm, model, args.area)
            if args.observer:
                from session import PROFILE_LABEL

                w.win.title(f"ASPIRE · {PROFILE_LABEL} · SO-101 · Esc / правый Shift")
            stack.callback(w.win.destroy)
            if startup:
                startup.close()
                startup.check()
        else:
            w = SimpleNamespace(show=lambda *_: False)
        s = SimpleNamespace(
            root=root,
            arm=arm,
            win=w,
            cam=cam,
            sha=sha,
            proc=worker,
            pilot=False,
            views=[],
            allow_slide=False,
            auto_once=args.run,
            return_button=False,
            n=0,
            label="ASPIRE · ",
            m=model,
            cal=arm.robot.calibration,
            brain=brain,
            area=args.area,
            nv_session=bool(getattr(args, "nv_session", False)),
            require_inspection=bool(getattr(args, "require_inspection", False)),
        )
        s.log = lambda e, **kw: write_event(s, e, **kw)
        if observer is not None:
            s.observer = w.observer = observer
        if args.system2:
            s.segment = 0

            def resume_planner():
                s.segment += 1
                label = "one physical episode" if args.run else "plan only, no actuation"
                if getattr(args, "nv_session", False):
                    controller = Planner(
                        root,
                        label,
                        task=a.CELL["task_instruction"],
                        segment=s.segment,
                        observer=observer,
                    )
                else:
                    controller = System2(root, label, segment=s.segment, observer=observer)
                s.s2 = agents.enter_context(controller)
                w.s2, w.s2_cam = s.s2, cam

            s.pause_planner = agents.close
            s.resume_planner = resume_planner
            if s.nv_session and args.run:
                from nv_support import parked

                s.pause_planner = lambda: parked(s, agents.close, "Завершаю сеанс на месте")
                s.resume_planner = lambda: parked(s, resume_planner, "Подключаю ASPIRE на месте")
            s.resume_planner()
        start = perf_counter()
        try:
            result = episode(s, args.run)
            save(
                root / "outcome.json",
                dict(
                    result=result,
                    wall_s=perf_counter() - start,
                    view=bool(at_view(arm.get("Goal_Position"), arm.get())),
                    placement=observer.placement if observer else None,
                ),
            )
        except (Exception, KeyboardInterrupt):
            try:
                cv2.imwrite(str(root / "stopped.png"), cam.sample[2])
            except Exception:
                pass  # Сбой камеры не должен скрыть исходную причину остановки.
            raise


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", action="store_true")
    mode.add_argument(
        "--run",
        action="store_true",
        help="Один эпизод, при необходимости с проверенным возвратом в VIEW",
    )
    p.add_argument(
        "--no-learn", action="store_true", help="Пропустить поиск новых программ после разбора"
    )
    p.add_argument("--overhead", type=int)
    p.add_argument("--grana-port", type=int)
    args = p.parse_args()
    args.area = "visible"
    args.system2 = args.observer = args.nv_session = True
    args.require_inspection = False
    args.review = args.run
    from session import PROFILE_LABEL

    print("NVlabs CAP · Observer ·", PROFILE_LABEL, flush=True)
    root = RUNS / (("episode-" if args.run else "plan-") + uid())
    root.mkdir(parents=True)
    print("OUTPUT", root, flush=True)
    started = perf_counter()
    failure = None
    try:
        run_once(root, args)
    except (Exception, KeyboardInterrupt) as exc:
        failure = exc
        save(
            root / "failure.json",
            dict(
                error=str(exc) or type(exc).__name__,
                type=type(exc).__name__,
                operator_stop=isinstance(exc, (InterruptedError, KeyboardInterrupt))
                or (RUNS / "STOP").exists(),
                wall_s=perf_counter() - started,
            ),
        )
        (root / "traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
        print("Остановлено ·", str(exc) or type(exc).__name__, flush=True)
        if args.nv_session and "CLI завершился до решения" in str(exc):
            from nv_support import message_before_exit

            message = message_before_exit(root)
            if message:
                print("Последнее сообщение агента ·", message, flush=True)
    # Даже при сбое запуска нет открытого контура управления во время ответа модели.
    if args.nv_session and args.run and failure is None and (root / "outcome.json").is_file():
        from nv_support import describe_result

        detail = describe_result(read(root / "outcome.json"))
        print("Физическая часть завершена ·", detail, flush=True)
        print("Итог ·", root / "outcome.json", flush=True)
    before_search_failure = (
        failure is not None and args.nv_session and not any(root.glob("trial-*-view-*"))
    )
    operator_stop = (
        isinstance(failure, (InterruptedError, KeyboardInterrupt)) or (RUNS / "STOP").exists()
    )
    if args.review and operator_stop:
        save(
            root / "review-pending.json",
            dict(error="Остановлено оператором. Автоматический разбор отменён."),
        )
    elif args.review and before_search_failure:
        save(
            root / "review-pending.json",
            dict(error="Остановка на старте. Отложен разбор без эволюции поиска."),
        )
        print("ASPIRE · до поиска. Разбор сохранён для отдельного запуска.", flush=True)
    elif args.review:
        from review import review

        print("REVIEW", root.name, flush=True)
        try:
            review(root.name)
        except Exception as exc:
            save(root / "review-pending.json", dict(error=str(exc)[:600]))
            print(
                f"Разбор отложен. Повтор без движения — python launch.py --review {root.name}",
                flush=True,
            )
            if failure is None:
                if args.nv_session and (root / "outcome.json").is_file():
                    print(
                        "Физическая часть завершена ·",
                        read(root / "outcome.json")["result"],
                        "· не повторяйте движение ради разбора",
                        flush=True,
                    )
                    return
                raise
        else:
            if (
                args.system2
                and not args.no_learn
                and not isinstance(failure, (InterruptedError, KeyboardInterrupt))
                and not (RUNS / "STOP").exists()
                and (
                    (root / "initial.json").is_file()
                    or (root / "system2/decisions.jsonl").is_file()
                )
            ):
                from evolve import evolve

                try:
                    if args.observer:
                        evolve(
                            read(root / "manifest.json")["pickup_area"], episode=root, observer=True
                        )
                    else:
                        evolve(read(root / "manifest.json")["pickup_area"], episode=root)
                except Exception as exc:
                    save(root / "evolution-pending.json", dict(error=str(exc)[:600]))
                    print("Поиск программ отложен ·", str(exc)[:300], flush=True)
    if failure is not None:
        if str(failure) == VIEW_ERROR and (root / "start-check.json").is_file():
            reason = read(root / "start-check.json").get("refusal")
            if reason:
                raise RuntimeError("Возврат в VIEW не разрешён · " + reason) from failure
        raise failure


if __name__ == "__main__":
    try:
        main()
    except (Exception, KeyboardInterrupt) as exc:
        print("Эпизод завершён с остановкой ·", str(exc) or type(exc).__name__, file=sys.stderr)
        sys.exit(1)
