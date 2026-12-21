"""Use DirectShow in this LeRobot 0.4.3 teleoperation process on Windows."""

from functools import partial
from time import monotonic

import cv2
from numpy.typing import NDArray

from lerobot.cameras import opencv
from lerobot.cameras.opencv import camera_opencv
from lerobot.scripts import lerobot_teleoperate


class PreviewCamera(camera_opencv.OpenCVCamera):
    _last_preview_frame: tuple[NDArray, float] | None = None

    def async_read(self, timeout_ms: float = 200) -> NDArray:
        last_frame = self._last_preview_frame
        if (
            last_frame is not None
            and self.is_connected
            and self.thread is not None
            and self.thread.is_alive()
            and not self.new_frame_event.is_set()
        ):
            frame, read_at = last_frame
            if monotonic() - read_at < timeout_ms / 1000:
                return frame
            timeout_ms = 0

        frame = super().async_read(timeout_ms=timeout_ms)
        self._last_preview_frame = (frame, monotonic())
        return frame


def with_preview_timing(loop):
    def run(*args, **kwargs):
        from ctypes import windll

        timer = windll.winmm
        if timer.timeBeginPeriod(1) != 0:
            return loop(*args, **kwargs)

        original_sleep = lerobot_teleoperate.precise_sleep
        # Leave more time for the final spin to avoid oversleeping at 60 Hz.
        lerobot_teleoperate.precise_sleep = partial(original_sleep, sleep_margin=0.010)
        try:
            return loop(*args, **kwargs)
        finally:
            lerobot_teleoperate.precise_sleep = original_sleep
            timer.timeEndPeriod(1)

    return run


if __name__ == "__main__":
    # LeRobot 0.4.3 selects MSMF on Windows and does not expose a backend flag.
    camera_opencv.get_cv2_backend = lambda: cv2.CAP_DSHOW
    # This preview can reuse a recent frame while the faster control loop continues.
    opencv.OpenCVCamera = PreviewCamera
    # Keep the stock timing during the serial startup and cleanup.
    lerobot_teleoperate.teleop_loop = with_preview_timing(lerobot_teleoperate.teleop_loop)
    lerobot_teleoperate.main()
