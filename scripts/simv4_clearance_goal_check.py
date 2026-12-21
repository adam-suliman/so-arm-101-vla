"""Unit checks and exact rescoring of the isolated square correction on development and train only."""

from __future__ import annotations

import argparse
import os
import unittest

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

from simv4_clearance_plan import CENTER, HALF, GOAL
from simv4_clearance_goal import assess, projected, refine
from simv4_clearance_target import correct
from src.simv4_wrist import _target
import cv2
import numpy as np

CAMERA = np.array([210.0, 0.0, 500.6]), np.diag([1.0, -1.0, -1.0]), 500.0
X, Y = np.arange(640.0)[None, :] - 319.5 + 210.0, 239.5 - np.arange(480.0)[:, None]
CENTERS = [(x, y) for x in (100.0, 210.0, 320.0) for y in (-170.0, 0.0, 170.0)]


def masks(x, y, radius=0.0, phi=0.0):
    u, v = X - x, Y - y
    free = (u - 23.0 * np.cos(phi)) ** 2 + (v - 23.0 * np.sin(phi)) ** 2 > radius**2
    return [(((abs(u) < 40.0) & (abs(v) < 40.0) & free).astype(np.uint8), CAMERA)]


class Unit(unittest.TestCase):
    def test_projection(self):
        for x in np.arange(-0.050, 0.51, 0.037):
            for y in np.arange(-0.350, 0.36, 0.039):
                estimate = np.array([x, y])
                saved = estimate.copy()
                valid = projected(estimate)
                self.assertTrue((abs(valid - CENTER) + GOAL <= HALF + 1.0e-10).all())
                expected = np.asarray(CENTERS) * 0.001
                self.assertTrue(
                    np.all(
                        np.linalg.norm(expected - valid, axis=1)
                        <= np.linalg.norm(expected - estimate, axis=1) + 1.0e-10
                    )
                )
                np.testing.assert_array_equal(estimate, saved)
                np.testing.assert_array_equal(projected(valid), valid)

    def test_occluded(self):
        for x, y in CENTERS:
            for angle in range(0, 360, 30):
                gray = masks(x, y, 24.0, np.deg2rad(angle))
                before = gray[0][0].copy()
                baseline = _target(gray)[0]
                center, info = correct(gray)
                self.assertFalse(info["changed"])
                np.testing.assert_array_equal(baseline, center)
                final = projected(center * 0.001) * 1000.0
                self.assertLess(np.linalg.norm(final - [x, y]), 0.11)
                np.testing.assert_array_equal(gray[0][0], before)

    def test_shifted_seed(self):
        for x, y, dx, dy in (
            (320.0, -170.0, -15.0, 0.0),
            (100.0, 170.0, 15.0, 0.0),
            (210.0, 0.0, 0.0, 12.0),
        ):
            initial = np.array([x + dx, y + dy])
            center, result = correct(masks(x, y, 20.0, 0.0), initial)
            np.testing.assert_array_equal(initial, [x + dx, y + dy])
            self.assertTrue(result["changed"])
            self.assertLess(np.linalg.norm(center - [x, y]), 0.1)

    def test_absent(self):
        with self.assertRaisesRegex(ValueError, "target_missing"):
            correct([(np.zeros((480, 640), dtype=np.uint8), CAMERA)])

    def test_input(self):
        for value in ([np.nan, 0.2], [0.1, 0.3, 0.5], [None], [-np.inf, 0.1]):
            with self.assertRaises(ValueError):
                projected(value)
        with self.assertRaisesRegex(ValueError, "before calculating"):
            refine(None, [], None, dict(goal=[0.2, 0.0], aim_features=[]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assess", action="store_true")
    args = p.parse_args()
    if not __debug__:
        p.error("Проверки обязательны")
    cv2.setNumThreads(1)
    outcome = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(Unit)
    )
    if not outcome.wasSuccessful():
        raise SystemExit(1)
    if args.assess:
        assess()
