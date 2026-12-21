"""Supervised physical sessions. Only astra.launch can start a checked trial."""

import time

from nv_support import StartupStop
from stand import RUNS, read, a
from watch_live import watch
from session import OBSERVER_PROFILE, PROFILE_LABEL, profiles


def finished(before):
    new = [p for p in RUNS.glob("episode-20*") if p.is_dir() and p not in before]
    if not new:  # The launcher can skip the trial only after a verified dry_already.
        return "already"
    a.insist(len(new) == 1, "Обнаружено несколько эпизодов")
    root = new[0]
    a.insist(not (root / "failure.json").exists(), "Ошибка во время эпизода")
    m = read(root / "manifest.json")
    state = read(root / "outcome.json")
    a.insist(
        m.get("source") == "real"
        and m.get("actuate") is True
        and m.get("nv_session") is True
        and m.get("system2") is True
        and m.get("pipeline") == "observer"
        and profiles.matches(m, OBSERVER_PROFILE)
        and m.get("pickup_area") == "visible"
        and state.get("view") is True
        and state.get("result") in ("released", "already", "empty"),
        "Не подтверждён конец эпизода с возвратом в VIEW",
    )
    return state["result"]


class NewField:
    """A person may reach into the cell to reset the figure. Stay disarmed until clear."""

    def __init__(self, latch):
        self.latch = latch
        self.requested = False

    def attach(self, w):
        import tkinter as tk

        w.win.title(f"ASPIRE · {PROFILE_LABEL} · ожидание новой раскладки")

        def confirm():
            if w.api.GetForegroundWindow() == w.hwnd and not w.cancel:
                self.requested = True

        btn = tk.Button(
            w.win,
            text="Поле свободно · новый перенос",
            command=confirm,
            font=("Segoe UI", 11, "bold"),
            bg="#65eacc",
            takefocus=False,
        )
        btn.pack(before=w.pic, pady=3)
        btn.bind("<KeyPress-space>", lambda event: "break")
        btn.bind("<KeyRelease-space>", lambda event: "break")
        w.win.geometry("420x478")

    def next_field(self, w, row):
        self.latch.check()
        if not self.requested:
            return False
        w.held()  # Stop keys, visibility, STOP file and window closure.
        a.insist(
            not w.ready
            and row.get("actuate") is False
            and row.get("phase") != "pose_changed"
            and 0 <= time.perf_counter() - row["t"] < 0.4,
            "Нет свежего измерения в ожидании",
        )
        return True


def run_series(launch, software, devices):
    print(
        "ASPIRE ·",
        PROFILE_LABEL,
        "/ NVlabs / Observer · серия · правый Shift, Esc, СТОП",
        flush=True,
    )
    with StartupStop() as latch:
        from live_panel import active, show

        existing = active()
        if existing:
            # Never start a second camera or bus owner. A passive session cannot
            # turn into a motion session merely because its data flow stopped.
            if not show(existing, latch, offer_start=True):
                return 0
            latch.check()
        while True:
            latch.check()
            before = set(RUNS.glob("episode-20*"))
            code = launch(True, latch=latch)
            latch.check()
            if code:
                return code
            result = finished(before)
            if result == "empty":
                print("ASPIRE · пустой захват · новая оценка с нуля после разбора", flush=True)
            else:
                print("ASPIRE ·", result, "· ожидание новой раскладки без движения", flush=True)
                if watch(standby=NewField(latch)) != "new_field":
                    raise InterruptedError("Наблюдение завершено")
            latch.check()
            software()
            a.insist(devices(), "Изменилось подключение стенда")
