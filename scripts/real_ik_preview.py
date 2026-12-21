"""Только видео для раскладки предмета. Нет подключения к шине SO-101."""

import time
import tkinter as tk

from PIL import Image, ImageTk
import cv2
from real_ik_pilot import Camera


def main(next_check=False):
    window = tk.Tk()
    window.title("SO-101   /   CAMERA ONLY")
    window.configure(bg="#101b2a")
    window.attributes("-topmost", True)
    tk.Label(
        window,
        text="Только камера  ·  Голова слева, лапки справа",
        fg="#f0f3ff",
        bg="#101b2a",
        font=("Segoe UI", 15, "bold"),
        pady=12,
    ).pack()
    disp = tk.Label(window, bg="#101b2a")
    disp.pack(padx=10)
    tk.Label(
        window,
        text="Центр в зелёной рамке. Заяц целиком левее линии. Отойдите.",
        fg="#98ffdb",
        bg="#101b2a",
        font=("Segoe UI", 13),
        pady=6,
    ).pack()
    done = False
    placed = False

    def close(*event):
        nonlocal done
        done = True

    def confirm():
        nonlocal placed
        placed = True
        close()

    message = (
        "Я отошёл   ·   Проверить YOLO и открыть отдельное окно IK"
        if next_check
        else "Закрыть камеру   ·   Движение не запускается"
    )
    tk.Button(
        window,
        text=message,
        command=confirm,
        bg="#72e9c5",
        fg="#101b2a",
        font=("Segoe UI", 13, "bold"),
    ).pack(fill="x", padx=10, pady=10)
    window.bind("<Escape>", close)
    window.protocol("WM_DELETE_WINDOW", close)
    window.geometry(
        f"+{max(0, (window.winfo_screenwidth() - 690) // 2)}+{max(0, (window.winfo_screenheight() - 670) // 2)}"
    )
    window.update()
    with Camera() as camera:
        start = time.perf_counter()
        while not done and time.perf_counter() - start < 300:
            i, t, img = camera.sample
            if time.perf_counter() - t > 0.25:
                raise RuntimeError("Потеря камеры")
            m = img.copy()
            cv2.rectangle(m, (230, 226), (252, 263), (0, 247, 104), 2, cv2.LINE_AA)
            cv2.drawMarker(m, (241, 244), (0, 247, 104), cv2.MARKER_CROSS, 14, 2)
            cv2.ellipse(m, (241, 244), (111, 68), 0, 0, 360, (0, 213, 199), 1, cv2.LINE_AA)
            cv2.line(m, (365, 0), (365, 480), (31, 170, 255), 1, cv2.LINE_AA)
            disp.image = ImageTk.PhotoImage(Image.fromarray(m[:, :, ::-1]))
            disp.config(image=disp.image)
            window.update()
            time.sleep(0.045)
    window.destroy()
    return placed


if __name__ == "__main__":
    main()
