"""Тесты повтора свободного падения. Нет рендера сцены, Kit или запуска политики."""

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import simv4_tumble_video as film
import numpy as np


class TestTumbleVideo(unittest.TestCase):
    def test_measured_ticks(self):
        scene = object.__new__(film.Scene)
        scene.still, scene.last = 27, 60
        for fps in (1, 12, 30):
            ticks = scene.samples(fps)
            self.assertEqual(ticks[0], 0)
            self.assertEqual(ticks[-1], scene.last)
            self.assertTrue(np.all(np.diff(ticks) >= 0))
            np.testing.assert_array_equal(
                ticks[(ticks > 0) & (ticks <= scene.still)], np.arange(1, 28)
            )

    def test_static_camera_projection(self):
        xyz = np.array(
            [[[0.18, -0.09, 0.72], [0.25, -0.08, 0.81]], [[0.17, -0.06, 0.74], [0.24, -0.05, 0.76]]]
        )
        mat, (w, h, focal) = film.detail_camera(xyz)
        local = (xyz - mat[:3, 3]) @ mat[:3, :3]
        uv = local[:, :, :2] * focal / local[:, :, 2:]
        self.assertTrue(np.all(local[:, :, 2] > 0.02))
        self.assertTrue(np.all(np.abs(uv) < np.array([w / 2, h / 2]) - 65))

    @unittest.skipUnless(
        all((film.v.RUNS / d / "result.json").exists() for d in ("tumble4pilot", "tumble4rest")),
        "Нужны обе части свободного падения dev",
    )
    def test_dev_replay(self):
        episodes = film.selection(["tumble4pilot", "tumble4rest"], [0, 1, 2, 42])
        frames = 0
        for scene in episodes:
            ep = scene.replay
            self.assertEqual(ep.uid, f"tumble_dev-{scene.index:06d}")
            self.assertAlmostEqual(scene.drift[0], 0.0)
            self.assertAlmostEqual(scene.angle[0], 0.0)
            self.assertAlmostEqual(scene.height[0], ep.case["clearance_m"] * 1000)
            self.assertTrue(ep.feedback.returned)
            samples = ep.sequence(12, 2.5)
            self.assertTrue(set(ep.detections).issubset(samples))
            frames += len(scene.samples(12)) + len(samples) + 24 + 10 * len(ep.detections)
        self.assertEqual(frames, 742)
        self.assertAlmostEqual(episodes[-1].drift[-1], 40.35, places=2)
        self.assertAlmostEqual(episodes[-1].angle[-1], 126.31, places=2)

        class Preview:
            def preview(self, q, pose, goal):
                return np.zeros((300, 400, 3), np.uint8)

        for tick in (0, 5, episodes[-1].last):
            image = film.draw_drop(Preview(), episodes[-1], tick, 12, 4, 4)
            self.assertEqual(image.size, film.v.SIZE)
            image.close()


if __name__ == "__main__":
    unittest.main()
