"""Run LeRobot 0.6.2 with phase-aware keyboard controls on Windows."""

from contextlib import ExitStack
import logging
from threading import Lock

from lerobot.scripts import lerobot_record
from lerobot.utils.keyboard_input import apply_recording_control
from pynput import keyboard

from recording_preview import open_preview


logger = logging.getLogger(__name__)
KEY_ACTIONS = {
    "right": "right",
    "n": "right",
    "left": "left",
    "r": "left",
    "esc": "esc",
    "q": "esc",
}


class StopRecording(Exception):
    """Stop cleanly before there is an episode to save."""


class RecordingControls:
    def __init__(self, record_loop):
        self.record_loop = record_loop
        self.events = {"exit_early": False, "rerecord_episode": False, "stop_recording": False}
        self.lock = Lock()
        self.held_keys = set()
        self.active = False
        self.dataset = None

    @staticmethod
    def key_name(key) -> str:
        char = getattr(key, "char", None)
        return char.lower() if char else getattr(key, "name", "")

    def on_press(self, key) -> None:
        name = self.key_name(key)
        action = KEY_ACTIONS.get(name)
        if action is None:
            return
        with self.lock:
            if name in self.held_keys:
                return
            self.held_keys.add(name)
            if action != "esc":
                if not self.active or self.events["exit_early"]:
                    return
                if self.dataset is not None and not self.dataset.has_pending_frames():
                    return
            apply_recording_control(action, self.events)

    def on_release(self, key) -> None:
        with self.lock:
            self.held_keys.discard(self.key_name(key))

    def listen(self):
        listener = keyboard.Listener(on_press=self.on_press, on_release=self.on_release)
        listener.start()
        logger.info("Recording controls ready (Right/Left/Esc or n/r/q).")
        return listener, self.events

    def run_phase(self, *, dataset=None, **kwargs):
        with self.lock:
            if self.events["stop_recording"]:
                if dataset is not None:
                    raise StopRecording
                return
            self.events["exit_early"] = False
            self.active = True
            self.dataset = dataset
        try:
            self.record_loop(dataset=dataset, **kwargs)
        finally:
            with self.lock:
                self.active = False
                self.dataset = None

        if dataset is not None and not dataset.has_pending_frames():
            with self.lock:
                if self.events["stop_recording"]:
                    raise StopRecording
                self.events["rerecord_episode"] = True
            logger.warning("No frames captured. Retrying this episode.")


def main() -> None:
    controls = RecordingControls(lerobot_record.record_loop)
    make_robot = lerobot_record.make_robot_from_config
    with ExitStack() as previews:

        def make_recording_robot(config):
            robot = make_robot(config)
            camera = config.cameras.get("wrist")
            if camera is None or not camera.width or not camera.height:
                return robot
            preview = previews.enter_context(open_preview(camera.width, camera.height))
            if preview is None:
                return robot

            get_observation = robot.get_observation

            def observe_with_preview():
                observation = get_observation()
                if (frame := observation.get("wrist")) is not None:
                    preview.publish(frame)
                return observation

            robot.get_observation = observe_with_preview
            return robot

        lerobot_record.record_loop = controls.run_phase
        lerobot_record.init_keyboard_listener = controls.listen
        lerobot_record.make_robot_from_config = make_recording_robot
        try:
            lerobot_record.main()
        except StopRecording:
            pass


if __name__ == "__main__":
    main()
