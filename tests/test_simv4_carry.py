"""Граничные проверки удержания предмета до фазы раскрытия."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import numpy as np
from simv4_carry import analyze, event, gap_length
from src.simv4_cases import reset_pose


class Carried(unittest.TestCase):
    goal = np.array([0.25, 0.03])

    def setUp(self):
        tr = np.zeros((52, 21))
        tr[:, 6:13] = reset_pose(dict(start=np.array([0.15, 0.03]), yaw=0.0))
        tr[:, 6] += np.clip((np.arange(len(tr)) - 8) / 15.0, 0, 1) * 0.1
        tr[5:22, 8] += 0.035
        tr[4:25, 19:21] = 0.05
        tr[:, 5] = 0.37
        tr[26:, 5] = 1.1
        self.tr = tr

    def check(self):
        return analyze(self.tr, self.goal, (25, 32))

    def test_handoff(self):
        s = self.check()
        self.assertTrue(s["carried"] and s["held_at_open"])
        self.assertEqual((s["lift_tick"], s["free_tick"], s["last_contact_tick"]), (5, 26, 24))
        self.assertAlmostEqual(s["carried_mm"], 100.0)
        self.assertAlmostEqual(s["progress_fraction"], 1.0)

    def test_short_contact_interruptions(self):
        self.tr[12:14, 19:] = 0.0
        self.assertTrue(self.check()["carried"])
        self.tr[14, 19:] = 0.0
        s = self.check()
        self.assertTrue(s["held_at_open"])
        self.assertFalse(s["carried"])
        self.assertEqual(s["contact_gap_ticks"], 3)

    def test_already_landed(self):
        self.tr[18:, 19:] = 0.0
        self.tr[18:, 5] = 1.0
        self.assertTrue(self.check()["off_early"])
        self.assertFalse(self.check()["held_at_open"])

    def test_short_lift(self):
        self.tr[10:22, 8] -= 0.035
        s = self.check()
        self.assertIsNone(s["lift_tick"])
        self.assertFalse(s["carried"])

    def test_no_stable_release(self):
        self.tr[26:, 5] = 0.3
        self.assertFalse(self.check()["carried"])

    def test_missing_last_contact(self):
        self.tr[20:25, 19] = 0.0
        self.assertFalse(self.check()["held_at_open"])
        self.tr[20, 19] = 0.05
        self.assertTrue(self.check()["held_at_open"])

    def test_no_known_opening(self):
        self.assertFalse(analyze(self.tr, self.goal, None)["carried"])

    def test_gaps(self):
        for x, y in [
            ([], 0),
            ([True], 1),
            ([False], 0),
            ([True, True, False, True], 2),
            ([False, True, True, True], 3),
        ]:
            self.assertEqual(gap_length(np.array(x, dtype=bool)), y)

    def test_repeated(self):
        names = ["align", "release", "scan", "align", "release", "home"]
        a = dict(
            events=[dict(phase=p, begin=t * 10, end=(t + 1) * 10) for t, p in enumerate(names)],
            eval_from=30,
        )
        self.assertEqual(event(a, 60), (30, (10, 20)))

    def test_invalid(self):
        self.tr[15, 7] = np.nan
        with self.assertRaises(ValueError):
            self.check()


if __name__ == "__main__":
    unittest.main()
