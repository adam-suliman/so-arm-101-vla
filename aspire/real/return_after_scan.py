"""Explicit return-only command after an unloaded scan tracking stop. Dry check by default."""

from time import perf_counter, sleep
from stand import a, pilot, read, save, np, json
from brain import APPROVED
from experience import last_scan, prior_episode, events
from home import validate, unload_elbow
from scan_evidence import tracking
from session import SID


def interrupted_return(folder, failure):
    """The last physical command now belongs to a return, not the preceding scan."""
    path = folder / "startup-view"
    error = failure.get("error", "")
    if (
        failure.get("operator_stop")
        or not error.startswith(("Пауза по отставанию [", "Отставание ["))
        or not all((path / name).is_file() for name in ("plan.json", "steps.jsonl", "motor.json"))
        or not (folder / "startup-plan.json").is_file()
        or (path / "done.json").exists()
        or (folder / "after-return.json").exists()
        or any(folder.glob("pick-*"))
        or any(p.parent != path for p in folder.glob("*/steps.jsonl"))
    ):
        return None
    plan = read(path / "plan.json")
    recorded = read(folder / "startup-plan.json")
    rows = list(map(json.loads, (path / "steps.jsonl").read_bytes().splitlines()))
    logs = events(folder)
    if not (
        plan["stage"] == "overview"
        and plan["control"] == "aspire_view"
        and recorded.get("action") == "return_view"
        and recorded.get("free") is True
        and any(
            r["event"] == "learned_recovery" and r.get("source") == recorded["source"] for r in logs
        )
        and not any(r["event"] in ("play", "start", "recovered") for r in logs)
        and 0 < len(rows) < plan["ticks"] == read(path / "motor.json")["count"]
        and all(
            r["frame"] == i and r["phase"] in ("view", "view_center") for i, r in enumerate(rows)
        )
    ):
        return None
    last = rows[-1]
    measured = np.fromstring(error.partition("[")[2].rstrip("]"), sep=" ")
    if measured.shape != (6,) or not np.isfinite(measured).all():
        return None
    deviation = measured - np.array(last["action"])
    if not (
        deviation[2] > 3.5
        and max(abs(deviation[[0, 1, 3, 4, 5]])) < 2
        and min(measured[5], last["action"][5]) > 23
    ):
        return None
    return dict(
        episode=folder.name,
        folder=path.name,
        calibration=plan["calibration"],
        failure=error,
        last=last,
        commands=len(rows),
        planned=plan["ticks"],
        interrupted_return=True,
        last_measurement=measured.tolist(),
    )


def reference(base, *, current=None):
    folder, skipped, reason = prior_episode(base, current=current)
    a.insist(folder is not None, reason or "Нет предыдущего эпизода")
    manifest = read(folder / "manifest.json")
    a.insist(
        manifest.get("source") == "real"
        and manifest.get("actuate") is True
        and manifest.get("policy") == APPROVED
        and manifest.get("instance") == SID.read_text().strip()
        and (folder / "failure.json").exists(),
        "Нет подтверждённого прерванного обзора в " + folder.name,
    )
    failure = read(folder / "failure.json")
    stopped = interrupted_return(folder, failure)
    if stopped:
        return dict(stopped, skipped=skipped)
    scan = last_scan(folder)
    evidence = tracking(folder)
    a.insist(
        not failure.get("operator_stop")
        and scan
        and evidence
        and scan["failure"] == failure.get("error")
        and evidence["possible_joints"] == ["elbow_flex"]
        and scan["commands"] < scan["planned"],
        "Нет подтверждённой остановки по локтю при пустом обзоре в " + folder.name,
    )
    return dict(scan, skipped=skipped)


def check(m, cal, scan, state):
    g, x = np.array(state["goal"]), np.array(state["measured"])
    loads = state["loads_raw"]
    phases = ("view", "view_center") if scan.get("interrupted_return") else ("Обзор",)
    a.insist(
        state["calibration"] == scan["calibration"] and scan["last"]["phase"] in phases,
        "Изменилась калибровка или фаза",
    )
    a.insist(
        max(abs(g - scan["last"]["action"])) < 0.15 and max(abs(x - scan["last"]["state"])) < 1.2,
        "Поза отличается от последнего прерванного обзора",
    )
    a.insist(
        state["max_change"] < 0.32 and state["min_edge_mm"] > 75 and not state["at_view"],
        "Нет устойчивой высокой позы вне VIEW",
    )
    a.insist(
        loads[1] < 260
        and loads[2] < 300
        and loads[5] < 150
        and abs(x[5] - g[5]) < 1.8
        and min(x[5], g[5]) > 23,
        "Изменилась нагрузка или захват занят",
    )
    a.insist(
        np.all(abs(g[:5] - x[:5]) < pilot.limits_for_motion(False)),
        "Отклонение сустава сохраняется за пределом слежения",
    )
    if scan.get("interrupted_return"):
        a.insist(
            max(abs(x - scan["last_measurement"])) < 0.5, "Изменилась поза после паузы возврата"
        )
    phases, path = validate(m, g, x, cal)
    expected = ["view_center", "view"] if unload_elbow(g, x) else ["view"]
    a.insist(path and [ph[0] for ph in phases] == expected, "Нет проверенного высокого возврата")
    ticks = pilot.half_steps(g, path, pilot.SPEED, pilot.ACCEL, np.ptp(a.PROFILE["gripper_deg"]))
    return len(ticks)


def prepare(root, arm, m, state):
    """One shared preflight for a new trial, plan or explicit return-only command."""
    scan = reference(root.parent, current=root)
    ticks = check(m, arm.robot.calibration, scan, state)
    history = []
    for _ in range(5):
        sleep(0.08)
        a.insist(not (root.parent / "STOP").exists(), "Установлен STOP")
        temps, _ = arm.inspect()
        goal = arm.get("Goal_Position")
        q = arm.get()
        loads = abs(arm.get("Present_Load", False))
        history.append(
            dict(
                t=perf_counter(),
                elbow_error_deg=float(q[2] - goal[2]),
                elbow_load=float(loads[2]),
                elbow_temp_c=float(temps[2]),
            )
        )
        save(root / "recovery-health.json", history)
        a.insist(
            max(abs(goal - state["goal"])) < 0.1 and max(abs(q - state["measured"])) < 0.32,
            "При повторном чтении поза изменилась",
        )
        a.insist(
            np.all(abs(goal[:5] - q[:5]) < pilot.limits_for_motion(False))
            and loads[1] < 260
            and loads[2] < 300
            and loads[5] < 150
            and abs(q[5] - goal[5]) < 1.8
            and min(q[5], goal[5]) > 23,
            "При повторном чтении изменились удержание или нагрузка",
        )
    info = dict(
        source=scan["episode"],
        scan=scan["folder"],
        skipped=scan["skipped"],
        commands=ticks,
        action="return_view",
        lesson="verified_scan_return",
        reason="interrupted_empty_return"
        if scan.get("interrupted_return")
        else "interrupted_empty_scan",
        route="elbow_relief"
        if unload_elbow(np.array(state["goal"]), np.array(state["measured"]))
        else "standard",
        fresh_checks=history,
        clearance_mm=state["min_edge_mm"],
        free=True,
    )
    print(
        "ASPIRE · источник возврата",
        scan["episode"],
        "· пропущено отказов до движения",
        len(scan["skipped"]),
        "· проверено команд",
        ticks,
        flush=True,
    )
    return info
