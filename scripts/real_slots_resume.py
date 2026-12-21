"""Продолжение двух диагностированных остановок на смыкании и при фиксации контакта."""

from contextlib import ExitStack
from pathlib import Path
import sys
import json
import cv2
import numpy as np
import real_slots as live
from real_slots import survey, transfer, a, SHA, Model
from real_slots_model import ENDS, STRIDE


def verify(s, last, ref, grasped):
    s.arm.inspect()
    for _ in range(4):
        x = s.arm.get()
        g = s.arm.get("Goal_Position")
        load = abs(s.arm.get("Present_Load", False)[5])
        a.insist(
            max(abs(g - last["action"])) < 0.16 and max(abs(x - last["state"])) < 1.5,
            "Рука сместилась после остановки",
        )
        if grasped:
            a.insist(transfer.contact(x[5], g[5], load), "Захват изменился")
        else:
            a.insist(
                22.0 < x[5] < 26.0 and abs(x[5] - g[5]) < 1.2 and load < 100, "Проверьте пальцы"
            )
        a.pose_check(s.m, a.geom(x), 0.010, True)
        survey.sleep(0.02)
    _, t, img = s.cam.sample
    a.insist(
        0 <= survey.clock() - t < 0.12
        and ref is not None
        and cv2.absdiff(img, ref).mean() < 18
        and cv2.absdiff(img, ref)[140:370, 300:565].mean() < 20,
        "Изменилась сцена или не готова камера",
    )
    return g


def main(src):
    src = src.resolve()
    a.insist(
        src.parent == a.OUT.resolve() and src.name.startswith("slots-live-"), "Нужен исходный сеанс"
    )
    scan = a.read(src / "scan.json")
    data = a.read(src / "source.json")
    last = json.loads((src / "steps.jsonl").read_bytes().splitlines()[-1])
    failure = a.read(src / "failure.json")["error"]
    grasped = (
        last["tick"] == int(ENDS[2]) + 2
        and failure == "Потеря контакта с зайцем"
        and any(
            json.loads(r)["event"] == "grip_settled"
            for r in (src / "events.jsonl").read_bytes().splitlines()
        )
    )
    closing = (
        last["tick"] == 149
        and failure.startswith("Границы пальцев")
        and src.name == "slots-live-ek6hf884"
    )
    start = last["tick"] + 1
    tick = start // STRIDE * STRIDE
    a.insist(
        data["sha256"] == SHA
        and scan["source"] == "real"
        and last["hold"] is None
        and (grasped or closing),
        "Другой тип остановки",
    )
    ref = cv2.imread(str(src / "stopped.png"))
    root = a.fresh("slots-live")
    print("OUTPUT", root, flush=True)
    a.dump(root / "source.json", dict(data, continuous=False, resumed_from=src.name, start=start))
    try:
        with ExitStack() as stack:
            model = Model(stack, root)
            # Подготовить ту же память без подключения к двигателям.
            frame = cv2.imread(str(src / "handoff.png"))
            for k in range(0, tick, STRIDE):
                pred = model.query(
                    frame, a.geom(scan["actual"]), k, data["loc"] if k == 0 else None
                )
            old = json.loads((src / "queries.jsonl").read_bytes().splitlines()[-1])
            a.insist(
                old["tick"] in (tick - STRIDE, tick)
                and np.allclose(pred["features"], old["features"]),
                "Другая память",
            )
            s = survey.fresh_session(stack, root)
            s.win.win.title("SO-101 / slots-4 / RESUME")
            live.continuous_video(stack, s)
            try:
                a.insist(s.arm.digest == scan["calibration"], "Калибровка изменилась")
                survey.sleep(0.35)
                verify(s, last, ref, grasped)
                print("HELD" if grasped else "CLOSE", start, flush=True)
                label = (
                    "Заяц в захвате · Продолжить перенос"
                    if grasped
                    else "Путь свободен · Закрыть и перенести"
                )
                survey.permission(s, label, "slots-4 · Продолжение с шага " + str(start))
                g = verify(s, last, ref, grasped)
                s.log("resumed", start=start, source=src.name, goal=g.tolist())
                transfer.drive(
                    s,
                    model,
                    scan,
                    data["loc"],
                    g,
                    start=start,
                    hold=float(g[5]) if grasped else None,
                )
            except BaseException:
                cv2.imwrite(str(root / "stopped.png"), s.cam.sample[2])
                raise
    except BaseException as e:
        a.dump(root / "failure.json", dict(error=str(e)))
        raise


if __name__ == "__main__":
    main(Path(sys.argv[1]))
