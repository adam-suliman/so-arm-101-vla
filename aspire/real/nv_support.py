"""Foreground checks for the optional NVlabs station. No motor writes."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import ctypes
import gc
import json
from threading import Event, Thread
from time import perf_counter, sleep
from stand import a, RUNS, cv2


@contextmanager
def loaded_runtime():
    """Keep imported objects out of full GC scans during the controller run.

    Called before opening devices. New objects are still collected normally.
    Never change a freeze made by the embedding process.
    """
    if gc.get_freeze_count():
        yield
        return
    gc.collect()
    gc.freeze()
    try:
        yield
    finally:
        gc.unfreeze()


def stop_pressed():
    return (RUNS / "STOP").exists() or any(
        ctypes.windll.user32.GetAsyncKeyState(k) & 0x8000 for k in (0x1B, 0xA1)
    )


def describe_result(outcome):
    """Separate release, assessment of the center and full visual placement."""
    result = outcome.get("result")
    if result == "already":
        return "Центр уже на цели по оценке обзора. Перенос не выполнялся."
    if result == "empty":
        return "Захват пуст. Перенос не подтверждён."
    if result != "released":
        return "Перенос не подтверждён."
    placement = outcome.get("placement") or {}
    region = {"inside": "внутри", "outside": "снаружи"}.get(placement.get("center"), "не определён")
    verdict = {
        "full": "по кадрам полностью внутри",
        "partial": "частичное попадание",
        "off": "мимо цели",
    }.get(placement.get("overlap"), "попадание не подтверждено")
    detail = f"Выпуск выполнен. Центр рамки {region}. Оценка агента — {verdict}."
    if placement.get("overlap") == "full" and (region != "внутри" or not placement.get("stable")):
        detail += " Центр не подтверждён, проверьте снимки."
    relative = placement.get("relative_release") or {}
    if relative.get("available"):
        detail += (
            f" Смещение центра рамки от центра квадрата, мм {relative.get('box_minus_marker_mm')}."
        )
    return detail


def message_before_exit(root):
    """Diagnostic only. Never use free text to drive the controller or to retry."""
    folder = root / "system2"
    current = max(
        (p for p in folder.glob("resume-*") if p.is_dir() and p.name[7:].isdigit()),
        key=lambda p: int(p.name[7:]),
        default=folder,
    )
    try:
        with (current / "events.jsonl").open("rb") as log:
            log.seek(0, 2)
            log.seek(max(0, log.tell() - 131072))
            lines = log.read().splitlines()
    except OSError:
        return None
    for line in reversed(lines):
        try:
            row = json.loads(line)
        except (ValueError, UnicodeError):
            continue
        if not isinstance(row, dict) or row.get("type") != "item.completed":
            continue
        item = row.get("item")
        if not isinstance(item, dict):
            continue
        if item.get("type") == "mcp_tool_call":
            return None
        if item.get("type") == "agent_message" and isinstance(item.get("text"), str):
            return "".join(c for c in " ".join(item["text"].split()) if c.isprintable())[:360]


class StartupStop:
    """Latch a brief abort while the detector, camera and Tk window are loading."""

    def __init__(self):
        self.closing = Event()
        self.stopped = Event()
        self.thread = Thread(target=self.listen, daemon=True, name="startup-stop")

    def listen(self):
        try:
            while not self.closing.is_set():
                if stop_pressed():
                    self.stopped.set()
                    return
                self.closing.wait(0.012)
        except Exception:
            self.stopped.set()

    def check(self):
        if self.stopped.is_set() or stop_pressed():
            raise InterruptedError("Остановлено во время подготовки руки")

    def __enter__(self):
        self.check()
        self.thread.start()
        return self

    def close(self):
        self.closing.set()
        self.thread.join()

    def __exit__(self, *exc):
        self.close()


def parked(s, fn, label):
    """Keep the stop controls and health polling live while CAP connects or closes."""
    w = s.win
    a.insist(not w.ready, "Сеанс CAP запускается только до отсчёта")
    goal = s.arm.get("Goal_Position")
    pose = s.arm.get()
    last = float("-inf")

    def check():
        nonlocal last
        _, stamp, img = s.cam.sample
        now = perf_counter()
        w.show(img, label)
        a.insist(
            not w.ready and not (RUNS / "STOP").exists() and 0 <= now - stamp < 0.25,
            "Остановка или задержка изображения при подключении агента",
        )
        if now - last >= 0.25:
            s.arm.inspect()
            a.insist(
                max(abs(s.arm.get("Goal_Position") - goal)) < 0.1
                and max(abs(s.arm.get() - pose)) < 0.8,
                "Смещение во время смены сеанса",
            )
            last = now

    check()
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="station") as pool:
        done = pool.submit(fn)
        while not done.done():
            check()
            sleep(0.015)
        done.result()
    check()


def renewal(s, free):
    a.insist(s.win.held() and free(s), "Стоп перед сменой сеанса")
    s.win.ready = False
    s.log("renew_agent", segment=s.segment, waited=s.s2.waited)
    print("ASPIRE · обновляю сеанс на месте · перед движением будет новый отсчёт", flush=True)
    s.pause_planner()
    s.resume_planner()


def sample_release(s, folder, free):
    """Await four *new* frames in the timestamp domain of the camera."""
    start = perf_counter()
    checked = float("-inf")
    stamps = []
    while len(stamps) < 4:
        index, t, img = s.cam.sample
        now = perf_counter()
        s.win.show(img, "Осмотр квадрата после отвода")
        a.insist(s.win.held() and not (RUNS / "STOP").exists(), "Стоп при проверке выпуска")
        a.insist(
            0 <= now - t < 0.25 and now - start < 3.0, "Нет потока свежих кадров после выпуска"
        )
        due = not stamps or (index > stamps[-1][0] and t >= stamps[0][1] + len(stamps) * 0.37)
        if due or now - checked > 0.2:
            s.arm.inspect()
            a.insist(free(s), "Захват или состояние изменились после выпуска")
            checked = now
        if due and t >= start and 0 <= perf_counter() - t < 0.14:
            k = len(stamps)
            a.insist(
                cv2.imwrite(str(folder / f"goal-{k}.png"), img), "Не удалось записать кадр выпуска"
            )
            stamps.append([index, t])
            if getattr(s, "observer", None) is not None:
                s.observer.motion(
                    "verify",
                    float(s.arm.get()[-1]),
                    float(s.arm.get("Goal_Position")[-1]),
                    (index, t, img),
                )
        sleep(0.01)
    return stamps
