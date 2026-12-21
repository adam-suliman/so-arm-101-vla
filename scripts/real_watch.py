"""Окно реального запястья и YOLO. Только камера. Нет открытий COM и вызовов контроллера."""

import argparse
from datetime import datetime
import json
import os
import tempfile
from pathlib import Path
import subprocess
import time
import tkinter as tk

import cv2
from PIL import Image, ImageTk
from real_ik_pilot import Camera, ROOT, OUT
from real_rabbit_detect import detect, reply, CFG


def visibility(boxes):
    if not boxes:
        return "missing", "Нет подтверждённой рамки"
    if len(boxes) != 1:
        return "ambiguous", "В кадре несколько фигурок"
    x, y, u, v = boxes[0][:4]
    b = CFG["gate"]["border_px"]
    w, h = CFG["gate"]["image_size"]
    if x < b or y < b or u > w - b or v > h - b:
        return "truncated_box", "Фигурка у края кадра, для захвата нужен другой ракурс"
    return "in_frame", "Рамка целиком в кадре  ·  Поза захвата ещё не измерена"


def write_preview(folder, img, screen, data):
    # Обновлять только последний полный кадр. Временный файл лежит на том же томе.
    for name, frame in (("latest.jpg", screen), ("rgb.png", img)):
        dest = folder / name
        tmp = folder / ("next-" + name)
        if not cv2.imwrite(str(tmp), frame):
            raise OSError(f"Не удалось сохранить {tmp.name}")
        os.replace(tmp, dest)
    tmp = folder / "next.json"
    tmp.write_text(json.dumps(data, allow_nan=False, ensure_ascii=False), encoding="utf8")
    os.replace(tmp, folder / "frame.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?")
    parser.add_argument("--snapshot", type=Path, help="Показать ранее считанные настройки STS")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    folder = args.folder or Path(tempfile.mkdtemp(prefix="watch-", dir=OUT))
    folder.mkdir(exist_ok=True, parents=True)
    print("OUTPUT", folder, flush=True)
    note = "Камера и детектор  ·  Окно не подключается к моторам"
    if args.snapshot:
        d = json.loads(args.snapshot.read_bytes())
        if d.get("read_only") and len(d["enabled"]) == 6:
            when = datetime.fromtimestamp(args.snapshot.stat().st_mtime).strftime("%H:%M:%S")
            note = (
                f"Снимок STS в {when}  ·  Удержание {sum(d['enabled']):.0f}/6"
                f"  ·  Плечо {d['actual'][1]:+.1f}°  ·  Макс. {max(d['temperature']):.0f} °C"
            )
    window = tk.Tk()
    window.title("SO-101  /  Flora Rabbit  ·  YOLO26s  ·  LIVE")
    window.configure(bg="#101926")
    window.geometry("+70+55")
    window.attributes("-topmost", True)

    def label(text, fg, size):
        w = tk.Label(window, text=text, bg="#101926", fg=fg, font=("Segoe UI", size, "bold"))
        w.pack(padx=12, pady=6)
        return w

    title = label("SO-101   /   Запястье    ·    Запуск YOLO26s", "#ecf2f9", 15)
    photo = label("", "#ffffff", 11)
    state = label("Проверка видимости", "#edcb91", 12)
    label("slots-4  ·  Нужны 9 ракурсов  ·  Движение не запущено", "#60e3c1", 12)
    detail = label(note, "#adbed1", 10)
    done = False

    def close(*_):
        nonlocal done
        done = True

    tk.Button(
        window,
        text="Закрыть просмотр",
        bg="#cbddf2",
        fg="#102035",
        font=("Segoe UI", 11),
        command=close,
    ).pack(fill="x", padx=14, pady=8)
    window.protocol("WM_DELETE_WINDOW", close)
    window.bind("<Escape>", close)
    window.update()

    def draw(img):
        photo.image = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
        photo.configure(image=photo.image)
        window.update()

    cmd = [
        ROOT / ".cache/yolo-env/Scripts/python.exe",
        "-B",
        "-u",
        ROOT / "scripts/sim_rabbit_worker.py",
        "yolo",
    ]
    with Camera() as camera, (folder / "yolo.log").open("ab") as log:
        draw(camera.sample[2])
        p = subprocess.Popen(
            cmd,
            cwd=ROOT,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=log,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        try:
            if (
                reply(p).get("sha256")
                != json.loads((ROOT / CFG["detector"]["inference_profile"]).read_bytes())["sha256"]
            ):
                raise RuntimeError("Вес YOLO")
            last = -1
            saved = 0
            window.after(2400, lambda: window.attributes("-topmost", False))
            print("LIVE", window.winfo_id(), flush=True)
            while not done and not (folder / "close").exists():
                window.update()
                i, t, img = camera.sample
                if time.perf_counter() - t > 0.5:
                    raise RuntimeError("Камера не обновляется")
                if i == last:
                    time.sleep(0.007)
                    continue
                last = i
                out = detect(p, img)
                screen = img.copy()
                boxes = [
                    b
                    for b in out["boxes"]
                    if b[4] >= CFG["gate"]["min_confidence"] and int(b[5]) == 0
                ]
                reason, message = visibility(boxes)
                state.config(text=message, fg="#edcb91" if reason != "in_frame" else "#60e3c1")
                for x1, y1, x2, y2, score, _ in boxes:
                    cv2.rectangle(screen, (int(x1), int(y1)), (int(x2), int(y2)), (71, 235, 157), 2)
                    anchor = (
                        max(5, min(483, int(x1))),
                        int(y1) - 7 if y1 >= 33 else min(469, int(y2) + 26),
                    )
                    cv2.putText(
                        screen,
                        f"Rabbit {score:.0%}",
                        anchor,
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.64,
                        (10, 20, 29),
                        5,
                        cv2.LINE_AA,
                    )
                    cv2.putText(
                        screen,
                        f"Rabbit {score:.0%}",
                        anchor,
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.64,
                        (71, 235, 157),
                        2,
                        cv2.LINE_AA,
                    )
                seen = "Заяц в кадре" if boxes else "Нет подтверждённой рамки"
                title.configure(text=f"SO-101   /   {seen}    ·    YOLO26s   {out['ms']:.1f} мс")
                if time.perf_counter() - saved > 1:
                    saved = time.perf_counter()
                    try:
                        write_preview(
                            folder,
                            img,
                            screen,
                            dict(
                                frame=i,
                                cam=t,
                                boxes=boxes,
                                ms=out["ms"],
                                rgb_sha256=out["rgb_sha256"],
                                reason=reason,
                                motor_access=False,
                            ),
                        )
                    except OSError as exc:
                        print("PREVIEW", exc, flush=True)
                    if (folder / "note.txt").exists():
                        detail.configure(
                            text=(folder / "note.txt").read_text(encoding="utf8").strip()
                        )
                draw(screen)
        finally:
            p.stdin.close()
            try:
                p.wait(timeout=2)
            except subprocess.TimeoutExpired:
                p.terminate()
            window.destroy()


if __name__ == "__main__":
    main()
