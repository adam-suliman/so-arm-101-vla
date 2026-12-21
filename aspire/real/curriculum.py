"""Search rollouts on the calibrated wrist camera plane. No camera, serial port or motor control."""

from functools import lru_cache
from collections import Counter
import random
from stand import a, np, cv2, calibration, pilot
from run import scan_views, survey_route, survey_plan
from skills import Skill, inputs, features

# An ellipse is a visibility proxy, not a YOLO detection or proof of a successful transfer.
SIZE = [41.5, 77.9]
HULL = (
    np.column_stack(
        [
            0.5 * SIZE[0] * np.cos(np.arange(0, 2 * np.pi, 0.1)),
            0.5 * SIZE[1] * np.sin(np.arange(0, 2 * np.pi, 0.1)),
        ]
    )
    * 0.001
)
CORNERS = np.float32([[160, 120], [320, 120], [320, 360], [160, 360]])


def splits(seed, area):
    rng = random.Random(seed)
    result = {}
    used = set()
    for split, n in [("train", 28), ("validation", 16), ("test", 20)]:
        group = []
        while len(group) < n:
            u, v = rng.randint(-146, 146), rng.randint(-204, 204)
            if area == "visible" and len(group) % 5 == 4:
                u = rng.choice([-1, 1]) * rng.randint(156, 179)
            if (u, v) in used:
                continue
            xy = a.MAT_CENTER + a.MAT_AXES.T @ np.array([u, v]) * 0.001
            if a.at_goal(xy):
                continue
            used.add((u, v))
            group.append(
                dict(id=f"{split}-{len(group):02}", offset_mm=[u, v], axis_deg=rng.randrange(180))
            )
        result[split] = group
    return result


def setup():
    global m, cal
    m = a.SO101Kinematics()
    cal = calibration()
    projection.cache_clear()
    aim.cache_clear()
    edge.cache_clear()
    menu.cache_clear()
    attempt.cache_clear()


@lru_cache(maxsize=512)
def projection(pose):
    ground = a.ground(m, np.array(pose), a.CAM, CORNERS, a.TABLE + 0.019)
    return cv2.getPerspectiveTransform(ground.astype(np.float32), CORNERS)


@lru_cache(maxsize=512)
def aim(xy):
    return a.aim(m, np.array(xy))


@lru_cache(maxsize=1024)
def menu(area, start):
    return features(m, dict(enumerate(scan_views(area))), np.array(start))


def motor(start, path):
    return len(
        pilot.half_steps(start, path, pilot.SPEED, pilot.ACCEL, np.ptp(a.PROFILE["gripper_deg"]))
    )


def restart_probe(skill, area, start):
    """Counterfactual first scan without detection. Keep just the elbow fixed
    for the recorded window to test setpoint direction, not servo response.
    """
    incident = start.get("interrupted_return")
    if not incident:
        return None
    goal, x = np.array(start["goal"]), np.array(start["measured"])
    q = a.geom(goal)
    state = inputs(
        area,
        q,
        None,
        1,
        0,
        False,
        False,
        False,
        False,
        True,
        feedback=(x[2], start["loads_raw"][2]),
    )
    proposal = skill.propose(state, menu(area, tuple(q)))
    result = dict(source=incident["source"], view=proposal["view"], state=state, improves=False)
    try:
        route = survey_route(goal, scan_views(area)[proposal["view"]])
        _, path = survey_plan(m, goal, route[0], cal, len(route) > 1)
        steps = pilot.half_steps(
            goal, path, pilot.SPEED, pilot.ACCEL, np.ptp(a.PROFILE["gripper_deg"])
        )
        window = steps[: incident["commands"]]
        delta = [float(abs(step[1][2] - x[2])) for step in window]
        initial = float(abs(goal[2] - x[2]))
        result.update(
            samples=len(window),
            initial_deg=initial,
            peak_deg=max(delta),
            final_deg=delta[-1],
            improves=max(delta) <= initial + 1e-6 and delta[-1] < initial,
        )
    except (RuntimeError, ValueError) as exc:
        result["plan_error"] = str(exc)[:200]
    return result


def rank(item, selection=False):
    replay = item.get("restart_probe")
    train = item["train"]["stats"]["score"]
    return (
        bool(replay and replay["improves"]),
        item["validation"]["stats"]["score"] if selection else train,
        train,
    )


@lru_cache(maxsize=1024)
def edge(before, after):
    goal = a.act(np.array(before))
    ticks = 0
    route = survey_route(goal, np.array(after))
    for dest in route:
        _, path = survey_plan(m, goal, dest, cal, len(route) > 1)
        ticks += motor(goal, path)
        goal = a.act(dest)
    return ticks


def plan_pick(area, q, xy, axis):
    from home import validate

    start = a.act(q)
    ph, path, withdraw, _ = a.capture(
        m, start, dict(xy=xy.tolist(), size_mm=SIZE, angle=axis), cal, area=area
    )
    end = a.act(ph[-1][1])
    _, back = validate(m, end, end + np.array([-0.4, 4.13, 2.5, -0.5, -0.3, -0.4]), cal)
    a.insist(ph[-1][0] == "retreat" and len(withdraw) > 0, "No withdrawal")
    return dict(
        pick=motor(start, path), withdraw=motor(a.act(ph[3][1]), withdraw), home=motor(end, back)
    )


@lru_cache(maxsize=2048)
def attempt(area, pose, point, axis):
    """Reuse deterministic IK (including refusals) across candidates in one split."""
    try:
        return plan_pick(area, np.array(pose), np.array(point), axis), None
    except (RuntimeError, ValueError) as exc:
        return None, str(exc)[:160]


def roll(skill, case, area, kinematics=False):
    xy = a.MAT_CENTER + a.MAT_AXES.T @ np.array(case["offset_mm"]) * 0.001
    bearing = np.arctan2(xy[1], xy[0])
    axis = float((a.rad(case["axis_deg"]) - bearing + np.pi / 2) % np.pi - np.pi / 2 + bearing)
    c, b = np.cos(axis), np.sin(axis)
    points = HULL @ np.array([[c, b], [-b, c]]) + xy
    q = a.rad(a.VIEW)
    queue = dict(enumerate(scan_views(area)))
    reframes = 0
    travel = 0.0
    blocked = False
    decisions = []
    errors = []
    pose_seen = False
    ticks = 0
    status = "exhausted"
    planned = None
    for turn in range(1, len(queue) + 5):
        pix = cv2.perspectiveTransform(points[None], projection(tuple(q)))[0]
        left, top = pix.min(axis=0)
        right, bottom = pix.max(axis=0)
        full = bool(left > 8 and top > 8 and right < 365 and bottom < 472)
        pose_seen = pose_seen or full
        partial = not full and left < 570 and right > 35 and top < 450 and bottom > 30
        hint = bool(partial and reframes < 3)
        ik = full
        if kinematics and full:
            planned, reason = attempt(area, tuple(q), tuple(xy), axis)
            if reason is not None:
                errors.append("pick: " + reason)
                ik = False
        state = inputs(
            area,
            q,
            xy if full or partial else None,
            turn,
            reframes,
            full,
            ik,
            False,
            hint,
            bool(queue),
            blocked,
        )
        rows = [row for row in menu(area, tuple(q)) if row["id"] in queue]
        proposal = skill.propose(state, rows)
        action, view = proposal["action"], proposal["view"]
        decisions.append([action, view])
        if action in ("pick", "wait"):
            status = action
            break
        blocked = False
        try:
            if action == "scan":
                dest = queue.pop(view)
            else:
                reframes += 1
                dest = aim(tuple(xy))
                a.insist(max(abs(a.act(dest) - a.act(q))) > 0.5, "same view")
            if kinematics:
                ticks += edge(tuple(q), tuple(dest))
            travel += float(max(abs(np.rad2deg(dest[:4] - q[:4]))))
            q = dest
        except (ValueError, RuntimeError) as exc:
            blocked = True
            errors.append("view: " + str(exc)[:160])
    return dict(
        **case,
        status=status,
        seen=bool(pose_seen),
        steps=len(decisions),
        travel=round(travel, 1),
        decisions=decisions,
        errors=errors[:4],
        scan_ticks=ticks,
        planned=planned,
    )


def summarize(rows):
    n = len(rows)
    found = sum(row["status"] == "pick" for row in rows)
    cost = sum(r["steps"] + 0.014 * r["travel"] for r in rows)
    return dict(
        total=n,
        found=found,
        seen=sum(r["seen"] for r in rows),
        mean_steps=round(sum(r["steps"] for r in rows) / n, 3),
        mean_travel=round(sum(r["travel"] for r in rows) / n, 2),
        score=round(found - cost / (n * 100), 6),
        statuses=dict(Counter(r["status"] for r in rows)),
    )


def evaluate(skill, cases, area, *, kinematics=False):
    rows = [roll(skill, item, area, kinematics) for item in cases]
    return dict(stats=summarize(rows), rows=rows)


def check_contract(skill, area):
    start = a.rad(a.VIEW)
    menus = menu(area, tuple(start))
    for pose, ik, target, hint, more, expected in [
        (True, True, False, False, True, ("pick",)),
        (True, False, True, False, True, ("already",)),
        (True, False, False, False, False, ("wait",)),
        (False, False, False, False, False, ("wait",)),
        (True, False, False, False, True, ("scan",)),
        (False, False, False, True, False, ("reframe",)),
        (False, False, False, False, True, ("scan",)),
        (False, False, False, True, True, ("scan", "reframe")),
    ]:
        s = inputs(area, start, None, 1, 0, pose, ik, target, hint, more)
        proposal = skill.propose(s, menus if more else [])
        if proposal["action"] not in expected:
            raise ValueError(f"contract input={s} expected {expected}")


def heldout_job(job):
    item, area, frozen = job
    result = {}
    for kind, record in frozen.items():
        skill = Skill(record["name"], record["code"])
        if skill.sha != record["sha256"]:
            raise ValueError("frozen hash mismatch")
        result[kind] = roll(skill, item, area, True)
    return result
