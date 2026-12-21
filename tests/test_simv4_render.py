"""Камера CPU SO-101. Нет обращений к Kit, GPU, приводам или внешним данным."""

from pathlib import Path
import os
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache/simv4-render"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.append(str(ROOT / ".cache/simv4-extra"))
os.environ.setdefault("PXR_WORK_THREAD_LIMIT", "2")
from src.simv4_render import LABELS, Renderer, rotation_wxyz


class QuaternionTests(unittest.TestCase):
    def test_active_world_rotation(self):
        np.testing.assert_allclose(
            rotation_wxyz([1.0, 0.0, 0.0, 1.0]) @ [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], atol=1.0e-10
        )
        np.testing.assert_allclose(
            rotation_wxyz([-1.0, 0.0, 0.0, -1.0]), rotation_wxyz([1.0, 0.0, 0.0, 1.0])
        )

    def test_zero_quaternion_rejected(self):
        with self.assertRaises(ValueError):
            rotation_wxyz([0.0, 0.0, 0.0, 0.0])


@unittest.skipUnless(
    all((CACHE / f).exists() for f in ("scene.npz", "raster.dll")), "Build the CPU renderer first"
)
class CameraTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from so101_kinematics import SO101Kinematics
        from simv4_render_validate import SETUP, GOAL, pose_for_center

        cls.renderer = Renderer(SO101Kinematics(), SETUP)
        cls.q = np.array(
            [0.1406072229, 0.058288049, 0.054933272, 1.43180525, -9.496e-6, 0.5235356688]
        )
        cls.pose = pose_for_center(
            cls.renderer.hull, [0.237287372, -0.003756646, 0.73678273], -0.163057
        )
        cls.goal = GOAL

    def test_projection(self):
        image, labels, depth = self.renderer.debug(self.q, self.pose, self.goal)
        self.assertEqual(image.shape, (480, 640, 3))
        self.assertEqual(image.dtype, np.uint8)
        self.assertTrue(np.isfinite(depth).all())
        self.assertTrue((depth[labels > 0] > 0).all())
        self.assertTrue(np.all(depth <= 100.01))
        y, x = np.where(labels == LABELS["rabbit"])
        self.assertGreater(len(y), 16000)
        self.assertLess(len(y), 39000)
        # Earlier RTX handoff bbox approximately [163,149,415,283].
        np.testing.assert_allclose(
            [x.min(), y.min(), x.max(), y.max()], [163, 149, 415, 283], atol=14
        )
        self.assertGreater((labels == LABELS["link"]).sum(), 46000)
        red, green, blue = (image[labels == LABELS["rabbit"]]).astype(int).T
        self.assertGreater(((red - blue > 14) & (green - blue > 10)).sum(), 2000)
        self.assertGreater((blue - red > 10).sum(), 1000)

    def test_top_goal_only_changes_target(self):
        q = np.deg2rad([105.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        old, labels, _ = self.renderer.debug(q, self.pose, self.goal, "top")
        new, other, _ = self.renderer.debug(q, self.pose, [0.15, 0.14], "top")
        self.assertEqual(old.shape, (512, 512, 3))
        self.assertTrue(np.any(new != old))
        affected = (labels == LABELS["goal"]) | (other == LABELS["goal"])
        self.assertTrue(np.array_equal(old[~affected], new[~affected]))
        self.assertGreater((labels == LABELS["goal"]).sum(), 2300)

    def test_repeat_and_quaternion_sign(self):
        a = self.renderer.wrist(self.q, self.pose, self.goal)
        pose = self.pose.copy()
        pose[3:] *= -1.0
        b = self.renderer.wrist(self.q, pose, self.goal)
        self.assertTrue(np.array_equal(a, b))
        self.assertFalse(np.shares_memory(a, b))

    def test_distinct_views(self):
        a = self.renderer.side(self.q, self.pose, self.goal)
        self.assertEqual(a.shape, (600, 800, 3))
        self.assertGreater(np.ptp(a), 100)

    def test_cache_isolates_changing_goal_and_rabbit(self):
        cam = self.renderer
        base = cam.wrist(self.q, self.pose, self.goal)
        changed = self.pose.copy()
        changed[1] += 0.048
        alt = cam.wrist(self.q, changed, [0.18, -0.02])
        self.assertGreater(np.count_nonzero(base != alt), 25000)
        cam._backgrounds.clear()
        self.assertTrue(np.array_equal(alt, cam.wrist(self.q, changed, [0.18, -0.02])))
        self.assertTrue(np.array_equal(base, cam.wrist(self.q, self.pose, self.goal)))

    @unittest.skipUnless((CACHE / "raster_fast.dll").exists(), "Optional AVX2 engine not built")
    def test_fast_cache_and_parity(self):
        from simv4_render_validate import SETUP

        try:
            fast = Renderer(self.renderer.model, SETUP, fast=True, cache_views=2)
        except RuntimeError as exc:
            if "AVX2" in str(exc):
                self.skipTest(str(exc))
            raise
        for step, roll in enumerate((0.0, 0.38, -0.64, 0.32, 0.0)):
            q = self.q.copy()
            q[4] = roll
            q[5] = 0.18 + 0.22 * step
            a, mask_a, _ = self.renderer.debug(q, self.pose, self.goal)
            b, mask_b, _ = fast.debug(q, self.pose, self.goal)
            self.assertLess(float(np.mean(np.abs(a.astype(np.float32) - b))), 0.1)
            self.assertLess(int(np.sum(mask_a != mask_b)), 300)
            self.assertTrue(np.array_equal(b, fast.wrist(q, self.pose, self.goal)))
        self.assertEqual(len(fast._backgrounds), 2)

    def test_observer_separate_from_policy(self):
        cam = self.renderer
        observation = cam.wrist(self.q, self.pose, self.goal)
        for view in ("side", "top"):
            video = cam.preview(self.q, self.pose, self.goal, view=view)
            raw = getattr(cam, view)(self.q, self.pose, self.goal)
            self.assertEqual(video.shape, raw.shape)
            self.assertEqual(video.dtype, np.uint8)
            self.assertGreater(np.count_nonzero(raw != video), 1000)
        self.assertTrue(np.array_equal(observation, cam.wrist(self.q, self.pose, self.goal)))

    def test_validation(self):
        for bad in (self.q[:5], self.q * np.nan):
            with self.assertRaises(ValueError):
                self.renderer.wrist(bad, self.pose, self.goal)
        with self.assertRaises(ValueError):
            self.renderer.wrist(self.q, self.pose, [0.0, np.inf])
        with self.assertRaises(ValueError):
            self.renderer.wrist(self.q, self.pose[:6], self.goal)


if __name__ == "__main__":
    unittest.main()
