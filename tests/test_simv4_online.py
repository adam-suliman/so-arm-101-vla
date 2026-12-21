"""Проверка управления на искусственных измерениях, без загрузки весов и Kit."""

import unittest
import numpy as np
from src.simv4_wrist import stations
from src.simv4_action import scan_motion
from src.simv4_online import execute


class OnlineTest(unittest.TestCase):
    def drive_case(self, minimum, fail=None, review=False, early=True):
        targets = stations()[:8].copy()
        targets[:, 5] = [1.15, 1.15, 0, 0, 0, 0, 1.15, 1.15]
        route, obs = scan_motion(stations())
        calls = []
        sizes = []
        before = 0

        def observe(command, stops):
            nonlocal before
            end = before + len(command)
            np.testing.assert_array_equal(command, route[before:end])
            expected = obs[(obs > before) & (obs <= end)]
            np.testing.assert_array_equal(stops + before, expected)
            before = end
            return list(expected)

        def query(frames):
            sizes.append(len(frames))
            np.testing.assert_array_equal(frames, obs[: len(frames)])
            if minimum > len(frames):
                return {"error": "target_missing"}
            return dict(
                actions=targets.tolist(),
                estimate=dict(
                    xy=[0.19, 0.1 if review else -0.05],
                    goal=[0.2, 0.1],
                    yolo_conf=0.55,
                    white_mm2=6300.0,
                    inliers=2,
                    side_score=0.97,
                ),
            )

        def drive(command, name):
            nonlocal before
            before = 0
            calls.append(name)
            if name == "home":
                self.assertGreaterEqual(len(command), 30)
                self.assertTrue((command[-30:, 5] > 0.8).all())
            measured = command.copy()
            if name in ("lift", "transfer", "lower") and (name != fail or calls.count("align") > 1):
                measured[:, 5] += 0.25
            return measured

        history = execute(drive, observe, query, early=early)
        return calls, sizes, [r["reason"] for r in history]

    def test_stops(self):
        for n in [3, 6, 9]:
            calls, sizes, reasons = self.drive_case(n)
            self.assertEqual(sizes, list(range(3, n + 1, 3)))
            self.assertEqual(calls[-1], "home")
            self.assertEqual(reasons, ["placed_command"])

    def test_missing(self):
        calls, sizes, reasons = self.drive_case(10)
        self.assertEqual(calls, ["back_from_scan", "home"])
        self.assertEqual(reasons, ["no_search"])

    def test_forced_full(self):
        self.assertEqual(self.drive_case(3, early=False)[1], [9])

    def test_loss_high(self):
        for phase, reason in [("transfer", "lost_in_transfer"), ("lift", "failed_lift")]:
            calls, sizes, reasons = self.drive_case(6, phase)
            self.assertEqual(sizes, [3, 6, 9])
            self.assertEqual(calls.count("align"), 2)
            self.assertEqual(calls.count("release"), 1)
            self.assertEqual(reasons, [reason, "placed_command"])

    def test_late_reacquire(self):
        calls, sizes, reasons = self.drive_case(3, "lower")
        self.assertEqual(sizes, [3, 9])
        self.assertEqual(reasons, ["lost_before_release", "placed_command"])
        self.assertEqual(calls.count("release"), 2)
        self.assertEqual(calls.count("retreat"), 2)

    def test_late_avoid_regrasp(self):
        calls, sizes, reasons = self.drive_case(3, "lower", True)
        self.assertEqual(reasons, ["lost_before_release", "reobserved_on_target"])
        self.assertEqual(calls.count("align"), 1)
        self.assertEqual(calls[-2:], ["back_from_scan", "home"])


if __name__ == "__main__":
    unittest.main()
