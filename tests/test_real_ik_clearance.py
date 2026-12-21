"""Регрессия наклонного захвата pick-bryd32c5. Только модель, без устройств."""

from pathlib import Path
from types import SimpleNamespace
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
try:
    import numpy as np
    import real_ik_area as area
    from real_ik_clearance import adjust_descent, guard_step
    from real_ik_pilot import edges, pose_check
except ModuleNotFoundError as exc:
    if exc.name in ("numpy", "cv2", "scipy", "pxr"):
        raise unittest.SkipTest("Используйте .cache/teleop/venv") from exc
    raise


class TestDescent(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = area.SO101Kinematics()
        hw = area.read("configs/hardware.local.json")["follower"]
        raw = area.read(f"outputs/calibration/follower/{hw['id']}.json")
        cls.cal = {n: SimpleNamespace(**v) for n, v in raw.items()}
        cls.obs = dict(
            xy=[0.3502913022995266, 0.09016890971414915],
            angle=1.51627008159186,
            size_mm=[49.02370881970505, 97.23254056422864],
        )
        plan = area.angled(cls.model, area.act(area.rad(area.VIEW)), cls.obs, cls.cal, 85.0, [], 29)
        cls.phases = plan[0]
        cls.pre = area.act(cls.phases[1][1])
        cls.measured = np.array(
            [
                -7.5164835165,
                70.2857142857,
                -78.8571428571,
                88.8791208791,
                81.7142857143,
                34.6153846154,
            ]
        )

    def adjust(self, x):
        return adjust_descent(
            self.model, self.phases, self.pre, np.tile(x, (5, 1)), self.cal, self.obs
        )

    def test_stop_short_and_rebuild_both_paths(self):
        report, path, alternative = self.adjust(self.measured)
        self.assertAlmostEqual(report["predicted_min_mm"], 4.67, delta=0.03)
        self.assertEqual(report["shortened_mm"], 4.0)
        self.assertGreater(report["corrected_min_mm"], 8.5)
        self.assertEqual((path[0][0], path[-1][0]), ("descend", "retreat"))
        self.assertEqual((alternative[0][0], alternative[-1][0]), ("reopen", "reset"))
        new = dict(report["endpoints"])
        self.assertEqual(new["descend"][:5], new["close"][:5])
        np.testing.assert_allclose(path[-1][1], area.act(self.phases[-1][1]), atol=1.0e-6)
        np.testing.assert_allclose(alternative[0][1][:5], new["descend"][:5], atol=1.0e-6)
        previous = self.pre
        for name, cmd, _ in path:
            if name not in ("descend", "close"):
                break
            shifted = previous + report["bias_deg_pct"]
            guard_step(self.model, shifted, previous, cmd)
            self.assertLessEqual(abs(cmd - previous).max(), 0.68)
            previous = cmd

    def test_good_alignment_preserves_path(self):
        report, path, alternative = self.adjust(self.pre)
        self.assertEqual(report["shortened_mm"], 0.0)
        self.assertIsNone(path)
        self.assertIsNone(alternative)

    def test_reject_if_insufficient_room_or_unstable(self):
        x = self.measured.copy()
        x[2] += 0.6
        with self.assertRaisesRegex(RuntimeError, "Недостаточно зазора"):
            self.adjust(x)
        samples = np.tile(self.measured, (5, 1))
        samples[0, 1] += 0.5
        with self.assertRaisesRegex(RuntimeError, "не стабилизировалась"):
            adjust_descent(self.model, self.phases, self.pre, samples, self.cal, self.obs)

    def test_reject_low_measured_pose_without_closing(self):
        x = np.array([-7.51648, 74.59341, -82.98901, 88.87912, 81.71429, 34.61538])
        with self.assertRaisesRegex(RuntimeError, "Границы пальцев"):
            pose_check(self.model, area.geom(x), 0.010, measured=True)
        with self.assertRaisesRegex(RuntimeError, "Малый зазор"):
            guard_step(self.model, x, x, x)
        # Ещё до срабатывания прежнего порога. Оценка на последней записанной команде 6,4 мм.
        x[1] = 74.4175824
        self.assertGreater(edges(self.model, area.geom(x))[:, 2].min(), 0.006)
        with self.assertRaisesRegex(RuntimeError, "Малый зазор"):
            guard_step(self.model, x, x, x)


if __name__ == "__main__":
    unittest.main()
