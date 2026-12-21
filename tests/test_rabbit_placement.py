"""Геометрия критерия, оценка из RGB и движение без симулятора и привода."""

import unittest

from scripts.prepare_rabbit_rollouts import read, starts

try:
    import numpy as np
    from src.rabbit_placement import estimate, overlap, trajectory
    from src.rabbit_sim import stations
except ModuleNotFoundError as exc:
    if exc.name not in ("numpy", "scipy"):
        raise
    raise unittest.SkipTest("Тесты переноса выполняются в ../nvidia-aspire/.venv") from exc


class RabbitPlacement(unittest.TestCase):
    def test_positive_area_only(self):
        center = np.array([0.22, -0.13])
        size = [0.08, 0.08]
        square = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * 0.01
        for dx, area in [(0, 400), (0.04, 200), (0.049, 20), (0.05, 0), (0.051, 0)]:
            points = square + center + [dx, 0]
            self.assertAlmostEqual(overlap(points, center, size), area, places=6)
        # У ромба габаритный прямоугольник заходит на цель, но сама фигура проходит мимо.
        diamond = center + 0.052 + np.array([[0, -1], [1, 0], [0, 1], [-1, 0]]) * 0.02
        self.assertEqual(overlap(diamond, center, size), 0)
        self.assertAlmostEqual(overlap(diamond - 0.005, center, size), 18, places=6)

    def test_calibrated_rgb(self):
        class Model:
            def forward(self, q):
                return {"gripper": np.eye(4)}

        camera = dict(
            position=[0, 0, 0.342], rotation_opengl_wxyz=[1, 0, 0, 0], horizontal_fov_deg=90
        )
        box = [305, 200, 335, 270, 0.9, 0]
        rgb = np.zeros((480, 640, 3), dtype=np.uint8)
        rgb[:100] = (200, 190, 130)
        rgb[206:231, 308:333] = (200, 190, 130)
        with self.assertRaisesRegex(ValueError, "color_missing"):
            estimate(Model(), None, rgb, box, camera, 0.0)
        rgb[243:268, 308:333] = (35, 60, 130)
        pose = estimate(Model(), None, rgb, box, camera, 0.0)
        np.testing.assert_allclose(pose["xy"], [0.0, 0.0], atol=0.0001)
        self.assertAlmostEqual(pose["angle"], 0)
        self.assertEqual(pose["pixels"], [625, 625])
        rgb[245:268, 308:333] = 0
        with self.assertRaisesRegex(ValueError, "unreliable_pose"):
            estimate(Model(), None, rgb, box, camera, 0.0)

    def test_phase_durations_and_limits(self):
        q = np.zeros(6)
        target = np.deg2rad([90, -80, 5, -10, 55, 60])
        motion = read("configs/sim_rabbit_vla_smooth.json")["motion"]
        v, a = motion["speed_deg"], motion["acceleration_deg"]
        series = list(trajectory(q, [("align", target, 2, 4), ("lift", q, 3, 6)], v, a))
        last = [t for label, t in series if label == "align"][-4:]
        np.testing.assert_allclose(last, [target] * 4)
        path = np.rad2deg([q, q] + [step for _, step in series])
        np.testing.assert_allclose(path[-6:], [q] * 6)
        self.assertTrue((np.abs(np.diff(path, axis=0)) <= np.array(v) + 1e-8).all())
        self.assertTrue((np.abs(np.diff(path, n=2, axis=0)) <= np.array(a) + 1e-8).all())

    def test_fixed_profile_and_unseen_starts(self):
        prior = read("experiments/rabbit-real-v3-sim-v1/setup.json")
        repeat = read("experiments/rabbit-placement-v1/paired.json")
        test = read("experiments/rabbit-placement-v1/test.json")
        self.assertEqual(prior["reset_xy_yaw"], repeat["reset_xy_yaw"])
        self.assertEqual(prior["policy_bundle"], test["policy_bundle"])
        self.assertEqual(
            starts(test["sampling"]["seed"], 20, read("configs/sim_workcell.json")),
            (test["reset_xy_yaw"], test["sampling"]),
        )
        self.assertFalse(any(pos in prior["reset_xy_yaw"] for pos in test["reset_xy_yaw"]))
        for key in repeat.keys() - {"sampling", "reset_xy_yaw"}:
            self.assertEqual(repeat[key], test[key])
        original = stations(prior)
        extended = stations(test)
        np.testing.assert_array_equal(extended[: len(original)], original)
        self.assertEqual(len(extended), 2 * len(original))
        self.assertFalse(test["assist"]["fast"])
