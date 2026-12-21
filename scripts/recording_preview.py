"""Display the recorder's latest RGB frame in a separate Windows process."""

from contextlib import contextmanager
import logging
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
import struct
import subprocess
import sys
from time import monotonic


logger = logging.getLogger(__name__)
HEADER = struct.Struct("<QII")  # Frame sequence, width and height.
PREVIEW_FPS = 15


class PreviewFrames:
    def __init__(self, memory, viewer):
        self.memory = memory
        self.viewer = viewer
        self.sequence = 0
        self.next_frame_at = 0.0

    def publish(self, frame) -> None:
        now = monotonic()
        if frame.ndim != 3 or now < self.next_frame_at or self.viewer.poll() is not None:
            return
        self.next_frame_at = now + 1 / PREVIEW_FPS
        height, width, channels = frame.shape
        payload = frame.tobytes()
        end = HEADER.size + len(payload)
        if channels != 3 or len(payload) != width * height * channels or end > self.memory.size:
            return
        # An odd sequence tells the viewer to skip a frame being copied.
        HEADER.pack_into(self.memory.buf, 0, self.sequence + 1, width, height)
        self.memory.buf[HEADER.size : end] = payload
        self.sequence += 2
        struct.pack_into("<Q", self.memory.buf, 0, self.sequence)


@contextmanager
def open_preview(width: int, height: int):
    memory = None
    viewer = None
    try:
        try:
            memory = SharedMemory(create=True, size=HEADER.size + width * height * 3)
            viewer = subprocess.Popen(
                [sys._base_executable, "-B", str(Path(__file__).resolve()), memory.name],
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
        except OSError as error:
            logger.warning("Camera preview unavailable. Recording will continue. %s", error)
        yield PreviewFrames(memory, viewer) if viewer is not None else None
    finally:
        if viewer is not None:
            try:
                if viewer.poll() is None:
                    viewer.terminate()
                viewer.wait(timeout=2)
            except (OSError, subprocess.TimeoutExpired) as error:
                logger.warning("Could not close the camera preview. %s", error)
        if memory is not None:
            memory.close()
            memory.unlink()


def show_window(name: str) -> None:
    import tkinter as tk

    memory = SharedMemory(name=name)
    try:
        root = tk.Tk()
        root.title("SO-101 Wrist Camera")
        picture = tk.Label(root, text="Waiting for the wrist camera")
        picture.pack()
        tk.Label(root, text="Right: next   Left: retry   Esc: save and stop").pack()
        displayed = 0

        def refresh():
            nonlocal displayed
            sequence, width, height = HEADER.unpack_from(memory.buf)
            if sequence != displayed and sequence % 2 == 0:
                end = HEADER.size + width * height * 3
                pixels = bytes(memory.buf[HEADER.size : end])
                # Check the sequence again to avoid showing a partially copied frame.
                if struct.unpack_from("<Q", memory.buf)[0] == sequence:
                    ppm = f"P6\n{width} {height}\n255\n".encode("ascii") + pixels
                    photo = tk.PhotoImage(master=root, data=ppm, format="PPM")
                    picture.configure(image=photo, text="")
                    picture.image = photo
                    displayed = sequence
            root.after(50, refresh)

        root.after(0, refresh)
        root.mainloop()
    finally:
        memory.close()


if __name__ == "__main__":
    show_window(sys.argv[1])
