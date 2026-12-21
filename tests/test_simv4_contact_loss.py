"""Контроль задержки между размыканием контакта и фактическим раскрытием челюсти."""

from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from simv4_contact_loss import detect, pulse, consecutive
from src.simv4_cases import cases, reset_pose, vertices, TABLE


class ContactTiming(unittest.TestCase):
    def fixture(self, clearance=50.0, holding=True, fall=True, open_cmd=True):
        track = np.zeros((115, 21))
        init = reset_pose(cases("dev", 1)[0])
        track[:, 6:13] = init
        shift = TABLE - vertices(init)[0, :, 2].min()
        track[:, 8] += shift + clearance * 0.001
        if holding:
            track[:23, 19:21] = 2.0
        track[30:, 5] = 0.68
        if fall:
            track[27:, 8] -= clearance * 0.001
        command = np.zeros((115, 6), dtype="f")
        phase = [dict(phase="transfer", begin=12, end=76)]
        sent = command.copy()
        if open_cmd:
            sent[12:76] = pulse(sent[12:76], "transfer")
        return track, sent, command, phase, "transfer"

    def test_exact(self):
        row = detect(*self.fixture())
        self.assertEqual(row["contact_tick"], 23)
        self.assertAlmostEqual(row["at_contact_loss_mm"], 50.0)
        self.assertAlmostEqual(row["delay_ticks"], 7)
        self.assertTrue(row["fallen"])
        self.assertAlmostEqual(row["fall_time_s"], 4 / 30)

    def test_false_positives(self):
        for case in (
            dict(holding=False),
            dict(fall=False),
            dict(clearance=17.0),
            dict(open_cmd=False),
        ):
            with self.subTest(case=case):
                self.assertFalse(detect(*self.fixture(**case))["fallen"])

    def test_single_sample_noise(self):
        args = self.fixture()
        track = args[0]
        track[18, 19:21] = 0.0
        self.assertEqual(detect(*args)["contact_tick"], 23)
        self.assertFalse(len(consecutive([True, True], 3)))


if __name__ == "__main__":
    unittest.main()
