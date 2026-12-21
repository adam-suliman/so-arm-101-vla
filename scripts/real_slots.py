"""Один живой сеанс SO-101. Камера, серво, детектор и slots-4 подключаются один раз."""

import argparse
from contextlib import ExitStack
from threading import Thread, Event
import cv2
import numpy as np
import real_ik_area as a
import real_slots_scan as survey
import real_slots_transfer as transfer
from real_slots_model import Model, SHA, stations
from real_slots_plan import evaluate


def continuous_video(stack, s):
    stop = Event()
    writer = cv2.VideoWriter(
        str(s.root / "live.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 30, (640, 480)
    )
    a.insist(writer.isOpened(), "Запись непрерывного видео недоступна")
    stack.callback(writer.release)
    ledger = stack.enter_context((s.root / "live.csv").open("x", encoding="ascii"))
    ledger.write("frame,time_s\n")

    def record():
        prev = -1
        while not stop.is_set():
            i, t, img = s.cam.sample
            if prev != i:
                writer.write(img)
                ledger.write(f"{i},{t:.6f}\n")
                prev = i
            stop.wait(0.004)

    worker = Thread(target=record, daemon=True)
    worker.start()
    stack.callback(worker.join)
    stack.callback(stop.set)


def cycle(s, model, proc, sha):
    """Сначала собираем обзор, затем передаём его модели до завершения переноса."""
    survey.prepare(s)
    info = survey.scan(s, proc, sha)
    s.label = "slots-4 · "
    s.win.show(s.cam.sample[2], "slots-4 · Переход к захвату")
    loc, center = transfer.memory(s.m, info, s.square)
    s.log("memory", loc=loc, center=center.tolist(), source_frame=info["frame"])
    a.dump(
        s.root / "source.json",
        dict(
            checkpoint="slots-4",
            sha256=SHA,
            control="space",
            rtc=getattr(model, "rtc", False) is True,
            vision=info["vision"],
            loc=loc,
            center=center.tolist(),
            continuous=True,
            grip_error=transfer.GRIP_ERROR,
            grip_step=transfer.GRIP_STEP,
        ),
    )
    transfer.run(s, model, info, loc)


def finish_video(root):
    """Экспорт только по закрытым файлам, после освобождения порта и камеры."""
    try:
        from export_slots_live import export

        export(root, from_search=True)
        export(root)
    except Exception as exc:
        print("Ошибка экспорта MP4 · исходная запись в", root, "·", exc, flush=True)
        a.dump(root / "video-error.json", dict(error=str(exc)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--pilot", action="store_true")
    group.add_argument("--check", type=a.Path)
    p.add_argument("--sync", action="store_true", help="Исходный синхронный инференс без RTC")
    args = p.parse_args()
    if args.check:
        print("SLOTS_CHECKED", evaluate(a.read(args.check))["scan_steps"])
        return
    a.OUT.mkdir(exist_ok=True, parents=True)
    root = a.fresh("slots-live")
    print("OUTPUT", root, flush=True)
    try:
        with ExitStack() as stack:
            proc, sha = survey.detector(stack, root)
            model = Model(stack, root, rtc=not args.sync)
            # Прогрев только в памяти. При передаче реального кадра память обзора заменяется.
            model.query(
                np.zeros((480, 640, 3), np.uint8),
                stations()[-1],
                0,
                dict(xy=[0.213, 0.101], angle=0.0, goal=[0.247, -0.09]),
            )
            s = survey.fresh_session(stack, root, idle=True)
            s.win.win.title("SO-101 / slots-4 / " + ("SYNC" if args.sync else "RTC"))
            continuous_video(stack, s)
            try:
                cycle(s, model, proc, sha)
                s.win.head.config(text="Возврат завершён · Отпустите пробел")
                s.win.win.update()
                survey.sleep(0.6)
            except BaseException:
                cv2.imwrite(str(root / "stopped.png"), s.cam.sample[2])
                raise
    except BaseException as e:
        a.dump(root / "failure.json", dict(error=str(e)))
        raise
    finish_video(root)


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError) as e:
        raise SystemExit(f"СТОП · {e}") from None
