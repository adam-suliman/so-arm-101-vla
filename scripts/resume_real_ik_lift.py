"""Продолжение подъёма или переноса по собственному журналу при сохранённом захвате."""

import argparse
import json
from time import perf_counter as monotonic, sleep
from types import SimpleNamespace

import cv2
import numpy as np
from real_ik_area import (
    OUT,
    IK,
    JOINTS,
    SIDE,
    Window,
    Camera,
    Follower,
    SO101Kinematics,
    read,
    geom,
    act,
    insist,
    fresh,
    build,
    play,
    short_return,
    move,
    rad,
    survey,
)
from real_ik_pilot import pose_check, limits_for_motion, dump, bind_motor_limits


def remaining(model, src, goal, cal, digest):
    m = read(src / "plan.json")
    last = json.loads((src / "steps.jsonl").read_bytes().splitlines()[-1])
    failure = read(src / "failure.json")["error"]
    # Старые журналы объединяли ошибку раскрытия и порог цвета. Перед
    # продолжением проверяем фактический захват, положение и цель привода.
    legacy_color_stop = (
        failure == "Пропал контакт или синяя одежда в захвате"
        and last["state"][-1] >= 8.5
        and last["state"][-1] - last["action"][-1] > 0.6
    )
    interrupted_transfer = last["phase"] == "transfer" and (
        failure.startswith("Нагрузка плеча ") or legacy_color_stop
    )
    interrupted_lift = last["phase"] == "lift" and failure.startswith("Отставание")
    insist(
        m["armed"]
        and m["stage"] == "pick"
        and m["source"] == "real"
        and (interrupted_transfer or interrupted_lift)
        and m["calibration_sha256"] == digest
        and m["joints"] == list(JOINTS)
        and m["config"]["drop_mm"] == IK["drop_mm"]
        and max(abs(goal - last["action"])) < 0.15
        and 6 < goal[-1] < 16,
        "Не подтверждена точка продолжения",
    )
    poses = dict(m["endpoints"])
    ref = read("configs/real_drop_reference.json")
    insist(all(np.allclose(poses[n], u, atol=0.1) for n, u in ref["endpoints"]), "Другая цель")
    phases = []
    approach = (
        [("transfer", 245, 16)]
        if interrupted_transfer
        else [("lift", 125, 18), ("transfer", 164, 9)]
    )
    for n, t, h in approach + [("lower", 45, 9), ("release", 95, 12), ("retreat", 110, 30)]:
        u = np.array(poses[n])
        if n in ("lift", "transfer", "lower"):
            u[-1] = goal[-1]
        phases.append((n, geom(u), t, h))
    plan = build(model, goal, phases, cal, fixed_timing=True)
    end = act(phases[-1][1])
    ret = short_return(end)
    build(model, end, ret, cal)
    survey(model, act(ret[-1][1]), rad(SIDE), cal)
    return phases, plan


def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True)
    p.add_argument("--run", action="store_true")
    a = p.parse_args()
    insist(
        a.source.startswith("pick-") and (OUT / a.source).name == a.source, "Нужен журнал захвата"
    )
    src = OUT / a.source
    model = SO101Kinematics()
    root = fresh("continue")
    print("OUTPUT", root, flush=True)
    with Follower(monitor=root / "health.jsonl") as arm, Camera() as cam:
        bind_motor_limits(model, arm.robot.calibration)
        arm.inspect()
        goal = arm.get("Goal_Position")
        cal = arm.robot.calibration
        ph, plan = remaining(model, src, goal, cal, arm.digest)
        x = arm.get()
        for _ in range(7):
            arm.get("Present_Load", False)  # проверка всех осей по текущему профилю STS
            y = arm.get()
            insist(
                max(abs(x - y)) < 0.35
                and np.all(abs(y[:5] - goal[:5]) < limits_for_motion(False, True))
                and 9 < y[-1] < 19
                and 0.6 < y[-1] - goal[-1] < 5,
                "Проверьте удержание, нагрузку и неподвижность руки",
            )
            pose_check(model, geom(y), 0.038 if ph[0][0] == "transfer" else 0.010, measured=True)
            sleep(0.04)
        print("CHECKED", len(plan), x, flush=True)
        if not a.run:
            return
        win = Window("space")

        def log(event, **kw):
            with (root / "events.jsonl").open("a", encoding="utf8") as f:
                f.write(
                    json.dumps(dict(t=monotonic(), trial=1, event=event, **kw), ensure_ascii=False)
                    + "\n"
                )

        s = SimpleNamespace(
            m=model,
            arm=arm,
            cam=cam,
            root=root,
            log=log,
            n=1,
            win=win,
            cal=cal,
            pilot=True,
            label="Продолжение · ",
        )
        try:
            log("start", previous=a.source)
            if ph[0][0] == "lift":
                win.checkpoint("Захват сохранён, зона свободна · Продолжить подъём")
            r, result = play(s, "finish", goal, ph, plan, src=a.source)
            insist(result == "complete", "Проверка результата")
            end = arm.get("Goal_Position")
            insist(
                max(abs(end - act(ph[-1][1]))) < 0.15 and (r / "end-release.png").exists(),
                "Проверка отвода",
            )
            ret = short_return(end)
            play(s, "ready", end, ret, build(model, end, ret, cal), src=r.name)
            move(s, rad(SIDE))
            print("FINISHED", flush=True)
            log("result", result="completed")
        except BaseException as e:
            dump(root / "failure.json", dict(error=str(e)))
            cv2.imwrite(str(root / "stopped.png"), cam.sample[2])
            raise
        finally:
            win.win.destroy()


if __name__ == "__main__":
    run()
