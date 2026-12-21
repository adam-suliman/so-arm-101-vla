"""Image-only relative diagnostics. Run using the teleop Python, no hardware."""

import math
import unittest

import cv2
import numpy as np

from bench_cap.release import fit, analyze, summarize


def sides(m=(182.0, -132.0), deg=0.0, size=80.0):
    yaw = np.deg2rad(deg)
    normals = np.stack(
        (np.cos(yaw + np.arange(4) * np.pi / 2), np.sin(yaw + np.arange(4) * np.pi / 2)), axis=1
    )
    return [(np.subtract(m, n * size / 2), n, 70.0) for n in normals]


class Metric(unittest.TestCase):
    def test_rotation_and_translation(self):
        for point in ((0.0, 0.0), (-65.0, 47.0), (145.0, 123.0), (320.0, -30.0)):
            for deg in (-91, -44, -7, 0, 4, 45, 52, 107, 176):
                with self.subTest(point=point, deg=deg):
                    row = fit(sides(point, deg)[:3], 80)
                    self.assertIsNotNone(row)
                    np.testing.assert_allclose(row["center_mm"], point, atol=0.002)
                    self.assertLess(abs(math.remainder(row["yaw_deg"] - deg, 90)), 0.002)

    def test_ambiguous(self):
        self.assertIsNone(fit(sides()[:2], 80))
        self.assertIsNone(fit(sides() + sides((130.0, 125.0), 41.0), 80))
        self.assertIsNone(fit(sides(size=108), 80))
        self.assertIsNone(fit(sides()[:2] * 4, 80))

    def test_blank_and_interrupt(self):
        im = np.zeros((480, 640, 3), np.uint8)

        def fn(v, z):
            return v

        boxes = [[10, 20, 60, 85, 0.8]] * 4
        self.assertFalse(analyze([im] * 4, boxes, fn)["available"])
        self.assertFalse(analyze([im] * 4, boxes[:3], fn)["available"])
        self.assertFalse(analyze([im] * 4, [None] * 4, fn)["available"])

        def stop():
            raise InterruptedError("operator")

        with self.assertRaises(InterruptedError):
            analyze([im] * 4, boxes, fn, guard=stop)

    def test_partial_obstruction(self):
        # A metric 80-mm square at a scale of 3 pixels/mm, behind a bounded object.
        im = np.zeros((480, 640, 3), np.uint8)
        cv2.rectangle(im, (80, 120), (320, 360), (246, 246, 246), -1)
        cv2.rectangle(im, (215, 100), (365, 230), (155, 130, 125), -1)
        img = [im] * 4
        boxes = [[215, 100, 365, 230, 0.82]] * 4

        def project(uv, z):
            return (uv - [200, 240]) / 3

        outcome = analyze(img, boxes, project)
        self.assertTrue(outcome["available"])
        self.assertFalse(outcome["footprint_verified"])
        np.testing.assert_allclose(outcome["box_minus_marker_mm"], [30, -25], atol=1.0)
        self.assertNotIn("marker_mm", summarize(outcome))
        drift = analyze(img, boxes[:3] + [[255, 100, 405, 230, 0.82]], project)
        self.assertFalse(drift["available"])
