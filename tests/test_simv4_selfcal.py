"""Contract and replay of camera calibration from the observed SO-101 fingers."""

from pathlib import Path
import sys
import unittest
import json
import hashlib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.append(str(ROOT / ".cache/simv4-extra"))
from simv4_appearance_test import budget, PROC
import numpy as np
import cv2
from scipy.spatial.transform import Rotation
from src.simv4_cases import SETUP, cases, reset_pose
from src.simv4_balance import apply
from src.simv4_selfcal import calibrate, _offset
from src.simv4_appearance import sample, PerturbedRenderer, _camera_delta

cv2.setNumThreads(1)


class SelfCalTests(unittest.TestCase):
    def test_rejected(self):
        wrist = SETUP["wrist"]
        q = np.zeros(6)
        im = np.full((480, 640, 3), 34, np.uint8)
        for frames in ([], [(q, im)] * 2, [(q, im)] * 9):
            fitted, status = calibrate(frames, wrist)
            self.assertEqual(fitted, wrist)
            self.assertFalse(status["applied"])
        with self.assertRaises(ValueError):
            calibrate([(q[:5], im)], wrist)
        with self.assertRaises(ValueError):
            calibrate([(q, im[:, 1:])], wrist)

    def test_measured_angles(self):
        # Один прежний отладочный трек нужен лишь для девяти измеренных поз руки.
        from src.simv4_render import Renderer
        from simv4_rgb_data import Calibration

        with np.load(
            ROOT / "outputs/rabbit-sim-v4/scan01/vision-000000.npz", allow_pickle=False
        ) as old:
            qs = old["q"].copy()
        base = Renderer(Calibration(), SETUP, cache_views=0, fast=True)
        before = json.dumps(SETUP, sort_keys=True)
        for mode in ("clean", "combined"):
            for item in cases("dev_anywhere", 4, 138000):
                budget()
                params = sample(item["seed"], level="strong", mode=mode)
                cam = PerturbedRenderer(base, params)
                pose = reset_pose(item)
                pose[2] -= 0.001
                raw = [(q, cam.wrist(q, pose, item["goal"])) for q in qs]
                del cam
                for count in (3, 6, 9):
                    current = apply(raw[:count])
                    actual = hashlib.sha256()
                    for q, rgb in current:
                        actual.update(q)
                        actual.update(rgb)
                        rgb.flags.writeable = False
                    fitted, info = calibrate(current, SETUP["wrist"])
                    json.dumps(info, allow_nan=False)
                    checked = hashlib.sha256()
                    for q, rgb in current:
                        checked.update(q)
                        checked.update(rgb)
                    self.assertEqual(actual.hexdigest(), checked.hexdigest())
                    self.assertEqual(before, json.dumps(SETUP, sort_keys=True))
                    if mode == "clean":
                        self.assertFalse(info["applied"])
                        self.assertEqual(SETUP["wrist"], fitted)
                    else:
                        exp = _offset(SETUP["wrist"]) @ _camera_delta(params)
                        residual = np.linalg.inv(exp) @ _offset(fitted)
                        mm = np.linalg.norm(residual[:3, 3]) * 1000.0
                        deg = np.degrees(Rotation.from_matrix(residual[:3, :3]).magnitude())
                        self.assertTrue(info["applied"], info)
                        self.assertLess(mm, 0.3)
                        self.assertLess(deg, 0.18)
                    del current
                del raw
        print("CHECKED", budget(), flush=True)


if __name__ == "__main__":
    print("START", budget(True), flush=True)
    PROC.cpu_affinity(PROC.cpu_affinity()[:1])
    unittest.main()
