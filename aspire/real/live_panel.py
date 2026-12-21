"""Attach to an existing read-only camera journal. No robot or camera imports."""

from pathlib import Path
import json
import time

RUNS = Path(__file__).resolve().parents[1] / "runs/real"


def read(path):
    return json.loads(path.read_bytes())


def sample(root):
    path = root / "latest.json"
    row = read(path)
    if (
        (RUNS / "STOP").exists()
        or (root / "close").exists()
        or row.get("actuate") is not False
        or row.get("phase") == "pose_changed"
        or not 0 <= time.perf_counter() - row["t"] < 3
        or abs(time.time() - path.stat().st_mtime) > 3
    ):
        raise InterruptedError("Остановлено или нет сигнала")
    return row


def active():
    root = max((p for p in RUNS.glob("watch-20*") if (p / "latest.json").is_file()), default=None)
    if root:
        try:
            sample(root)
            if read(root / "manifest.json").get("actuate") is False:
                return root
        except (OSError, KeyError, ValueError):
            pass
    return None


def show(root, latch, *, offer_start=False):
    import tkinter as tk

    win = tk.Tk()
    win.title("ASPIRE · Наблюдение  |  SO-101")
    win.configure(bg="#101d29")
    win.attributes("-topmost", True)
    win.geometry("+32+42")

    def label(text, size, color):
        v = tk.Label(
            win,
            text=text,
            bg="#101d29",
            fg=color,
            font=("Segoe UI", size),
            wraplength=394,
            justify="left",
            anchor="w",
        )
        v.pack(fill="x", padx=18, pady=5)
        return v

    label("NVIDIA ASPIRE    /    SO-101", 10, "#75e6cb")
    label("Наблюдение", 16, "white")
    if offer_start:
        from session import PROFILE_LABEL

        label("Профиль следующей серии · " + PROFILE_LABEL, 11, "#75e6cb")
    measured = label("Подключение к наблюдателю", 11, "#d3e5f5")
    reason = label("", 11, "white")
    state = label("Нет команд движения", 10, "#ffd09b")
    requested = False

    def ask():
        nonlocal requested
        if allowed() and not latch.stopped.is_set():
            requested = True
            win.quit()

    def allowed():
        return sample(root)["edge_mm"] > 50

    def stop():
        (RUNS / "STOP").touch(exist_ok=True)
        win.quit()

    def button(text, fn, color):
        b = tk.Button(
            win,
            text=text,
            bg=color,
            fg="#101d29",
            command=fn,
            takefocus=False,
            font=("Segoe UI", 11, "bold"),
            padx=12,
            pady=5,
        )
        b.pack(fill="x", padx=18, pady=6)
        b.bind("<KeyPress-space>", lambda _: "break")
        b.bind("<KeyRelease-space>", lambda _: "break")
        return b

    if offer_start:
        go = button("Поле и плечо проверены · начать серию", ask, "#75e6cb")
        go.config(state="disabled")
    button("СТОП   ·   правый Shift / Esc", stop, "#ff927f")
    label("Удержание приводов остаётся включённым", 9, "#adc6dd")
    win.protocol("WM_DELETE_WINDOW", win.quit)

    def tick():
        try:
            latch.check()
            row = sample(root)
            measured.config(
                text=f"Кадр {row['frame']}    •    Плечо {row['temperature'][1]:.0f} °C    •    Край {row['edge_mm']:.1f} мм"
            )
            text = "Нет оценки кадра"
            if (root / "astra-latest.json").is_file():
                answer = read(root / "astra-latest.json")
                text = f"{answer.get('model', 'Codex')} · оценка кадра {answer['frame']}\n{answer['reason']}"
            reason.config(text=text)
            ready = row["edge_mm"] > 50
            state.config(
                text=(
                    "Рука удерживает позу. Перед движением нужен осмотр плеча и кабеля."
                    if ready
                    else "Рука удерживает низкую позу. Для старта нужна высокая исходная поза после осмотра плеча и кабеля."
                )
            )
            if offer_start:
                go.config(state="normal" if ready else "disabled")
        except (OSError, KeyError, ValueError):
            win.quit()
            return
        win.after(300, tick)

    try:
        win.after(0, tick)
        win.mainloop()
    finally:
        win.destroy()
    if not requested or not offer_start:
        return False
    latch.check()
    if not allowed():
        return False
    (root / "close").touch(exist_ok=False)
    # Require clean shutdown from the owner, never infer clearance from silence.
    for _ in range(100):
        latch.check()
        if (root / "detached.json").is_file():
            return read(root / "detached.json") == dict(source=root.name, closed=True)
        time.sleep(0.05)
    raise InterruptedError("Порт не освобождён штатно")


if __name__ == "__main__":
    from nv_support import StartupStop

    folder = active()
    if not folder:
        raise SystemExit("Нет текущего наблюдения")
    with StartupStop() as latch:
        show(folder, latch)
