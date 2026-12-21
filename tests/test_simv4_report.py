"""Регрессии знаменателей в сводке. Только искусственные записи."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from simv4_report import combine, rate
from simv4_protocol import GROUPS, SETS, protocol


class Report(unittest.TestCase):
    def test_all_groups(self):
        config = protocol()
        keys = [k for group in GROUPS.values() for k in group]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertEqual(set(keys), set(SETS))
        self.assertEqual(1504, config["all"])
        self.assertEqual(640, sum(SETS[key][2] for key in GROUPS["ordinary"]))

    def test_retry_does_not_add_to_n(self):
        pred = dict(
            estimate=dict(yolo_bbox=[20, 30, 40, 50], frame=3, yolo_retry=True, yolo_attempted=11),
            vision_ms=10.0,
            policy_ms=20.0,
        )
        rows = [
            dict(success=False, full=False, outcome="reset_unstable"),
            dict(
                success=False,
                full=False,
                outcome="no_search",
                scans=1,
                total_steps=402,
                returned=True,
                actual_home_error_deg=[2.0, 0.0, 0.0, 0.0, 0.0],
                decisions=[dict(prediction=dict(error="yolo_missing"))],
            ),
            dict(
                success=True,
                full=False,
                outcome="partial",
                scans=2,
                total_steps=900,
                decisions=[dict(prediction=pred), dict(prediction=pred)],
                provoked_loss=True,
                intervention=[[340, 412]],
                returned=True,
                actual_home_error_deg=[0.4] * 5,
            ),
            dict(
                success=True,
                full=True,
                outcome="full",
                scans=1,
                total_steps=750,
                decisions=[dict(prediction=pred)],
                returned=False,
            ),
        ]
        result = combine(rows)
        self.assertEqual(result["n"], 4)
        self.assertEqual(result["success"], 2)
        self.assertEqual(result["detected"]["success"], 2)
        self.assertEqual(result["yolo_retry"], 2)
        self.assertEqual(result["yolo_confirmed"], 2)
        self.assertEqual(result["success_late_detection"], rate(2, 2))
        self.assertEqual(result["scanned"], 3)
        self.assertEqual(result["rates"]["full"], rate(1, 4))
        fb = result["feedback"]
        self.assertEqual(fb["first_success"], rate(1, 4))
        self.assertEqual(fb["success_and_return"], rate(1, 4))
        self.assertEqual(fb["returned"], rate(2, 4))
        self.assertEqual(fb["full_and_return"], rate(0, 4))
        self.assertEqual(fb["recovered_after_loss"], rate(1, 1))
        self.assertEqual(fb["full_after_loss"], rate(0, 1))

    def test_no_fake_rates(self):
        self.assertIsNone(rate(0, 0)["ci95"])
        self.assertIsNone(rate(0, 0)["percent"])
        self.assertLess(rate(24, 24)["ci95"][0], 90.0)
        self.assertGreater(rate(620, 640)["ci95"][0], 90.0)
