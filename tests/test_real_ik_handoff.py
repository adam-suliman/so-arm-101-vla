"""Переход от YOLO к реальной IK. Без шины, камеры и окон."""

import io
import json
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
try:
    import cv2
    import numpy as np
    import pxr  # noqa: F401 - skip hardware tests without USD bindings
    import real_ik_area as area
    import real_ik_pilot as pilot
except ModuleNotFoundError as err:
    if err.name in {"numpy", "scipy", "cv2", "pxr"}:
        raise unittest.SkipTest("Нужна .cache/teleop/venv") from err
    raise


def detect_box(cfg, bounds, score=0.89):
    gate = area.Search(cfg, [0], 0)
    gate.settled(0, 0)
    hit = area.Detection(gate.label, score, bounds)
    return [
        gate.observe(t + 15, t, t + 3, [hit], image_size=(640, 480), pose_ok=True)
        for t in [33, 66, 99]
    ]


class Handoff(unittest.TestCase):
    def test_center_only_for_vla(self):
        box = (69.56, 169.25, 316.0, 291.25)
        self.assertEqual(detect_box(area.CFG, box)[-1], "VERIFY")
        self.assertEqual(detect_box(area.IK_SEARCH, box), ["VERIFY", "VERIFY", "HANDOFF"])
        self.assertEqual(detect_box(area.IK_SEARCH, box, 0.65)[-1], "VERIFY")
        clipped = (0.25, 205.0, 211.62, 366.0)
        self.assertEqual(detect_box(area.IK_SEARCH, clipped)[-1], "VERIFY")

    def test_real_images_and_plan(self):
        series = pilot.OUT / "area-ajlvcvv9"
        if not (series / "events.jsonl").exists():
            self.skipTest("Нет записи проверки")
        model = area.SO101Kinematics()
        fid = pilot.read("configs/hardware.local.json")["follower"]["id"]
        cal = {
            k: SimpleNamespace(**v)
            for k, v in pilot.read(f"outputs/calibration/follower/{fid}.json").items()
        }
        arm, win = Mock(), Mock()
        for index in [1, 2]:
            src = series / f"trial-1-view-{index:02}"
            sample = json.loads((src / "detections.json").read_bytes())["history"][-1]
            image = cv2.imread(str(src / "detected.png"))
            arm.get.return_value = np.array(sample["state"])

            class Frames:
                i = 0

                @property
                def sample(self):
                    self.i += 1
                    return self.i, self.i / 30, image

            cam = Frames()
            with (
                TemporaryDirectory() as folder,
                redirect_stdout(io.StringIO()),
                patch.object(area, "monotonic", lambda: cam.i / 30 + 0.004),
                patch.object(area, "detect", return_value=dict(boxes=sample["boxes"])),
            ):
                obs, hint = area.observe(model, arm, cam, None, Path(folder), win, "", "offline")
            if index == 1:
                self.assertIsNone(obs)
                self.assertIsNotNone(hint)
            else:
                self.assertIsNone(hint)
                np.testing.assert_allclose(obs["xy"], [0.13767, 0.16519], atol=0.001)
                goal = np.array(pilot.read(pilot.OUT / "pick-w5qvz7g7" / "plan.json")["initial"])
                _, plan, _, _ = area.capture(model, goal, obs, cal)
                self.assertEqual((plan[0][0], plan[-1][0]), ("align", "retreat"))
                self.assertIn("release", [p[0] for p in plan])
        arm.bus.sync_write.assert_not_called()

    def test_auto_once_cannot_start_a_series_or_slide(self):
        for flags in (
            [],
            ["--local-only"],
            ["--count", "1"],
            ["--count", "1", "--local-only", "--slide"],
        ):
            with (
                patch.object(sys, "argv", ["real_ik_area.py", "--auto-once", *flags]),
                patch.object(area, "Follower") as arm,
                redirect_stderr(io.StringIO()),
            ):
                with self.assertRaises(SystemExit):
                    area.main()
                arm.assert_not_called()

    def test_auto_once_no_motion_from_unknown_pose(self):
        s = SimpleNamespace(
            arm=Mock(),
            win=Mock(auto_once=True, ready=False, deadline=0.0),
            views=[],
            allow_slide=False,
            pilot=False,
        )
        with self.assertRaisesRegex(RuntimeError, "обзорная поза"):
            area.begin_once(s, np.zeros(6))
        s.arm.get.assert_not_called()

    def test_typing_in_auto(self):
        w = object.__new__(pilot.Window)
        w.api, w.win = Mock(), Mock()
        w.ready = w.auto_once = True
        w.cancel = False
        w.deadline = pilot.monotonic() + 10
        w.win.winfo_viewable.return_value = True
        w.api.GetAsyncKeyState.side_effect = lambda k: 0x8000 if k in (0x10, 0x20, 0xA0) else 0
        self.assertTrue(w.held())
        self.assertFalse(w.cancel)

    def test_automatic_stop_latches(self):
        for reason in ("Esc", "правый Shift", "окно скрыто", "истёк срок", "кнопка"):
            w = object.__new__(pilot.Window)
            w.api, w.win = Mock(), Mock()
            w.auto_once = True
            w.ready = True
            w.cancel = reason == "кнопка"
            w.deadline = 0.0 if reason == "истёк срок" else pilot.monotonic() + 10.0
            w.win.winfo_viewable.return_value = reason != "окно скрыто"
            key = {"Esc": 0x1B, "правый Shift": 0xA1}.get(reason)
            w.api.GetAsyncKeyState.side_effect = lambda k: 0x8000 if k == key else 0
            with self.assertRaisesRegex(InterruptedError, reason):
                w.held()
            self.assertTrue(w.cancel)
            key = None
            with self.assertRaises(InterruptedError):
                w.held()
