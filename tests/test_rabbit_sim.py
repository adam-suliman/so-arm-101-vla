import json
from pathlib import Path
import unittest

try:
    import numpy as np
except ModuleNotFoundError:
    raise unittest.SkipTest("Для теста преобразования суставов нужно окружение с NumPy")
from src.rabbit_sim import action_for_sim, limited_target, MotionPlan, state_for_policy, stations


class TestSimulationMapping(unittest.TestCase):
    def setUp(self):
        self.setup = json.loads(Path("configs/sim_rabbit_vla.json").read_bytes())

    def test_round_trip(self):
        for a in ([-34.9, 29.5, -7.0, 70.4, 28.0, 12.4], [0, 0, 0, 0, 0, 0], [1, 2, 3, 4, 5, 100]):
            q = action_for_sim(a, self.setup)
            np.testing.assert_allclose(state_for_policy(q, self.setup), a, atol=1e-6)
        np.testing.assert_allclose(
            np.rad2deg(action_for_sim(np.zeros(6), self.setup)), [0, 0, -5, 0, 0, -10]
        )

    def test_command_slew_limits(self):
        q = np.deg2rad([10, 2, -4, 0, 0, -10])
        limits = np.deg2rad([[-100.0, 100.0]] * 5 + [[-10, 100]])
        u, clipped, limited = limited_target([120.0, 2, 1, 0, 0, 50], q, limits, self.setup)
        self.assertTrue(clipped and limited)
        np.testing.assert_allclose(np.rad2deg(u), [13, 2, -4, 0, 0, -6])
        with self.assertRaises(ValueError):
            limited_target([float("nan")] * 6, q, limits, self.setup)

    def test_path_independent_of_prop(self):
        st = stations(self.setup)
        same = stations({**self.setup, "reset_xy_yaw": []})
        np.testing.assert_allclose(st, same)
        mid = len(st) // 2
        np.testing.assert_allclose(np.array(st)[:mid, 0], np.array(st)[: mid - 1 : -1, 0])
        self.assertFalse(np.allclose(st[mid], st[mid - 1]))

    def test_legacy_profile_unchanged(self):
        limits = np.deg2rad([[-95.0, 95.0]] * 5 + [[-10, 100]])
        target = np.zeros(6)
        plan = MotionPlan(self.setup, limits, target)
        for block in np.random.default_rng(13).normal(size=(3, 50, 6)) * 50:
            for row, (command, clipped, limited) in zip(block, plan.block(block, 10)):
                target, was_clipped, was_limited = limited_target(row, target, limits, self.setup)
                np.testing.assert_array_equal(command, target)
                self.assertEqual((was_clipped, was_limited), (clipped, limited))

    def test_smooth_mapping_and_drives(self):
        cfg = json.loads(Path("configs/sim_rabbit_vla_smooth.json").read_bytes())
        self.assertFalse(cfg["physical_alignment_validated"])
        for param in ("stiffness", "damping", "velocity", "effort"):
            settings = np.asarray(cfg["drives"][param])
            self.assertEqual(settings.shape, (6,))
            self.assertTrue(np.all(np.isfinite(settings) & (settings > 0)))
        for a in ([30, 15, -10, 75, 12, 32], [-10, -2, 4, 95, 10, 5]):
            np.testing.assert_allclose(state_for_policy(action_for_sim(a, cfg), cfg), a)

    def test_bounded_across_replans_and_reversals(self):
        cfg = json.loads(Path("configs/sim_rabbit_vla_smooth.json").read_bytes())
        limits = np.deg2rad([[-50.0, 50.0]] * 5 + [[-10, 100]])
        start = np.zeros(6)
        plan = MotionPlan(cfg, limits, start)
        trace = [start, start]
        for sign in [1] * 8 + [-1] * 10 + [1, -1] * 3:
            for q, _, _ in plan.block(np.full((50, 6), sign * 200), 10):
                trace.append(q)
        series = np.rad2deg(trace)
        self.assertTrue(np.all(series <= np.rad2deg(limits[:, 1]) + 1e-8))
        self.assertTrue(np.all(series >= np.rad2deg(limits[:, 0]) - 1e-8))
        self.assertTrue(
            np.all(np.abs(np.diff(series, axis=0)) <= np.array(cfg["motion"]["speed_deg"]) + 1e-8)
        )
        self.assertTrue(
            np.all(
                np.abs(np.diff(series, axis=0, n=2))
                <= np.array(cfg["motion"]["acceleration_deg"]) + 1e-8
            )
        )
        self.assertGreater(series[81, 0], 49)
        self.assertLess(series[181, 0], -49)
        with self.assertRaises(ValueError):
            plan.block(np.full((50, 6), np.nan), 10)
        with self.assertRaises(ValueError):
            plan.block(np.zeros((10, 6)), 10)
