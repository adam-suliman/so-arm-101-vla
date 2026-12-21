"""Continuous ASPIRE sensing at rest. No trajectories, torque or target commands."""

import argparse
from contextlib import ExitStack
import time
from types import SimpleNamespace

from stand import RUNS, a, at_view, cv2, json, save, uid
from cap_harness.registry import ToolRegistry
from cap_harness.runtime import ProgramExecutor
from discovery import watch_frame
from home import Console
from nv_support import StartupStop, loaded_runtime, stop_pressed
from vision import yolo
from watch_io import publish

PROGRAM = """s = sense()
if not s["stationary"]:
    result = "pose_changed"
elif not s["view"]:
    result = "observe_at_rest"
elif not s["rabbit"]:
    result = "look_for_figure"
elif not s["square"]:
    result = "look_for_square"
else:
    result = "both_visible"
"""


def watch(*, standby=None):
    root = RUNS / ("watch-" + uid())
    root.mkdir()
    print("ASPIRE · только наблюдение", root, flush=True)
    save(
        root / "manifest.json",
        dict(actuate=False, source="real", controller="local-cap", program=PROGRAM),
    )
    state = {}

    def sense():
        return state.copy()

    registry = ToolRegistry(shared_public_names=("sense",), public_extension_allowlist=())
    registry.register(sense, layer="shared_high_level", capability="so101", public=True)
    cap = ProgramExecutor(registry)
    with ExitStack() as stack:
        start = stack.enter_context(StartupStop())
        worker, _ = yolo(stack, root)
        m = a.SO101Kinematics()
        s = SimpleNamespace(m=m, proc=worker)
        stack.enter_context(loaded_runtime())
        start.check()
        cam = stack.enter_context(a.Camera())
        arm = stack.enter_context(a.Follower(device_thermal=True, monitor=root / "health.jsonl"))
        w = Console()
        stack.callback(w.win.destroy)
        w.win.title("ASPIRE · только наблюдение · без движения")
        for item in w.win.winfo_children():
            if item.winfo_class() == "Label" and item not in (w.pic, w.head):
                item.config(text="Только чтение · правый Shift, Esc или СТОП")
        if standby is not None:
            standby.attach(w)
        start.close()
        start.check()
        stream = stack.enter_context((root / "observations.jsonl").open("x", encoding="utf8"))
        base = arm.get()
        goal = arm.get("Goal_Position")
        title = "Камера и датчики"
        next_read = 0
        last_save = 0
        count = 0
        while not (root / "close").exists():
            if stop_pressed():
                raise InterruptedError("STOP")
            i, stamp, img = cam.sample
            now = time.perf_counter()
            a.insist(0 <= now - stamp < 0.30, "Задержка камеры")
            w.show(img, title)
            if now < next_read:
                time.sleep(0.015)
                continue
            temp, volts = arm.inspect()
            x = arm.get()
            g = arm.get("Goal_Position")
            load = abs(arm.get("Present_Load", False))
            observation = watch_frame(s, img, x)
            state.update(
                stationary=bool(max(abs(x - base)) < 0.45 and max(abs(goal - g)) < 0.1),
                view=bool(at_view(g, x)),
                rabbit=bool(observation["rabbit"]),
                square=bool(observation["square"]),
            )
            result = cap.execute_program(PROGRAM)
            a.insist(result.ok, str(result.error))
            row = dict(
                index=count,
                frame=i,
                t=now,
                phase=result.result,
                actuate=False,
                measured=x.tolist(),
                goal=g.tolist(),
                temperature=temp,
                volts=volts,
                load=load.tolist(),
                view=state["view"],
                observed=observation,
                edge_mm=round(float(a.edges(m, a.geom(x))[:, 2].min() * 1000), 2),
            )
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            title = f"Наблюдение · плечо {temp[1]:.0f} °C · {x[1] - g[1]:+.2f}°"
            if now - last_save >= 1.0 or not state["stationary"]:
                ok, buf = cv2.imencode(".jpg", img)
                a.insist(ok, "Ошибка кодирования снимка")
                if publish(root, row, buf.tobytes()):
                    last_save = now
            if not state["stationary"]:
                print("Поза изменилась, освобождаю порт", flush=True)
                break
            if standby is not None and standby.next_field(w, row):
                return "new_field"
            next_read = now + 0.4
            count += 1
    if (root / "close").exists() and not stop_pressed() and state.get("stationary"):
        save(root / "detached.json", dict(source=root.name, closed=True))


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, allow_abbrev=False).parse_args()
    try:
        watch()
    except (KeyboardInterrupt, InterruptedError):
        print("Наблюдение завершено оператором", flush=True)
