"""Расчёты подготовки дополнительных демонстраций и сверки незнакомых начальных позиций."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from simv4_horizon_disturb import commands, disruption, STEPS
from src.simv4_wrist import stations
from src.simv4_action import LIMITS
from simv4_novelty import nearest, points, group


class Generation(unittest.TestCase):
    def test_no_change(self):
        pose = stations()[-1]
        raw = np.tile(pose, (STEPS, 1))
        perturb = disruption(9100, 0)
        np.testing.assert_array_equal(perturb, 0.0)
        cmd = commands(raw, perturb)
        np.testing.assert_allclose(cmd, raw, atol=1.0e-6, rtol=0.0)

    def test_displacement(self):
        base = disruption(727, 1.0)
        assert base.shape == (STEPS, 6)
        np.testing.assert_array_equal(base, disruption(727, 1.0))
        np.testing.assert_allclose(base, disruption(727, 0.5) * 2.0)
        np.testing.assert_array_equal(base[0], 0.0)
        self.assertGreater(abs(base - disruption(728, 1.0)).max(), 0.01)
        self.assertTrue(np.isfinite(base).all())
        self.assertLess(abs(np.degrees(np.diff(base, axis=0))).max(), 0.8)
        self.assertGreater(abs(base[82]).max(), abs(base[125]).max())
        self.assertGreater(abs(base[282]).max(), abs(base[333]).max())
        raw = np.tile(stations()[-1], (STEPS, 1))
        old = np.copy(raw)
        issued = commands(raw, base)
        np.testing.assert_array_equal(raw, old)
        self.assertTrue(
            (issued >= LIMITS[:, 0] - 1.0e-6).all() and (issued <= LIMITS[:, 1] + 1.0e-6).all()
        )

    def test_matched_pair(self):
        # Нельзя взять идеальный старт из первого примера и идеальную цель из второго.
        scenes = [
            dict(start=[0.0, 0.0], goal=[0.020, 0.0]),
            dict(start=[0.030, 0.0], goal=[0.100, 0.0]),
            dict(start=[0.006, 0.008], goal=[0.103, 0.004]),
        ]
        train = points(scenes)
        i, r, dist = nearest(train, np.array([[0.0, 0.0], [100.0, 0.0]]))
        self.assertEqual(i, 2)
        self.assertAlmostEqual(r, 10.0)
        np.testing.assert_allclose(dist, [10.0, 5.0])
        self.assertEqual(nearest(train, train[0])[1], 0.0)

    def test_inclusive_thresholds(self):
        rows = [dict(pair_mm=r, success=True, full=False) for r in [0.0, 5.0, 5.1, 10.0, 11.0]]
        stats = group(rows)
        self.assertEqual(stats["exact"], 1)
        self.assertEqual(stats["bands"]["within_5"]["n"], 2)
        self.assertEqual(stats["bands"]["over_10"]["n"], 1)
        self.assertEqual(stats["bands"]["over_20"]["n"], 0)


if __name__ == "__main__":
    unittest.main()
