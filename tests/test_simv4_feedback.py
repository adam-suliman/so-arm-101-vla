"""Только логика повторного поиска и одного дополнительного захвата."""

import unittest
import numpy as np
from src.simv4_feedback import occupied, control, test_slip
from src.simv4_wrist import stations
from src.simv4_cases import requested_cases, cases
from types import SimpleNamespace


class Feedback(unittest.TestCase):
    def scenario(self, fail):
        calls = []
        count = 0

        def sense():
            nonlocal count
            count += 1
            return [("rgb", count)]

        def drive(command, name):
            calls.append(name)
            measured = command.copy()
            if name in ("lift", "transfer") and (name != fail or count > 1):
                measured[:, 5] += 0.25
            return measured

        def predict(frames):
            self.assertEqual(frames[0][1], count)
            targets = stations()[:8].copy()
            targets[:, 5] = [1.15, 1.15, 0, 0, 0, 0, 1.15, 1.15]
            return dict(actions=targets)

        result = control(sense, drive, predict)
        self.assertEqual(result[-1]["reason"], "placed_command")
        self.assertEqual(calls[-1], "home")
        self.assertEqual(count, 1 if not fail else 2)
        self.assertEqual(calls.count("release"), 1)
        return calls, result

    def test_clean(self):
        calls, _ = self.scenario(None)
        self.assertEqual(len(calls), 9)

    def test_empty(self):
        calls, r = self.scenario("lift")
        self.assertEqual(r[0]["reason"], "failed_lift")
        self.assertEqual(calls.count("transfer"), 1)

    def test_lost(self):
        calls, r = self.scenario("transfer")
        self.assertEqual(r[0]["reason"], "lost_in_transfer")
        self.assertEqual(calls.count("transfer"), 2)

    def test_dropout(self):
        seq = np.zeros((72, 6), dtype="f")
        edited = test_slip(seq)
        np.testing.assert_array_equal(edited[:, :5], seq[:, :5])
        self.assertEqual(edited[-1, -1], 0)
        self.assertGreater(edited[:, 5].max(), 0.6)
        self.assertFalse(occupied(edited, seq)[0])

    def test_new_demo(self):
        a = SimpleNamespace(scene=[215, 97, -60, 220, -130], split="demo", count=1, begin=121)
        c = requested_cases(a)[0]
        self.assertEqual(c["start"], [0.215, 0.097])
        self.assertAlmostEqual(c["yaw"], -np.pi / 3)
        a.scene = [215, 97, -60, 220, -180]
        with self.assertRaises(ValueError):
            requested_cases(a)
        a.scene = None
        self.assertEqual(requested_cases(a), cases("demo", 1, 121))

    def test_no_blind_motion(self):
        result = control(
            lambda: [],
            lambda *_: self.fail("Blind command"),
            lambda x: dict(error="object not found"),
        )
        self.assertEqual(result[0]["reason"], "no_search")

    def test_reverse_only_on_failed_scan(self):
        for fail in [dict(error="not seen"), dict(actions=np.full((8, 6), 20.0))]:
            calls = []
            result = control(
                lambda: [],
                lambda cmd, phase: calls.append((cmd, phase)),
                lambda x: fail,
                return_on_miss=True,
            )
            self.assertIn(result[0]["reason"], ("no_search", "unreachable"))
            self.assertEqual([phase for _, phase in calls], ["scan_ready"])
            np.testing.assert_allclose(calls[0][0][-1], stations()[0], atol=1e-6)
            np.testing.assert_allclose(calls[0][0][:, 5], stations()[0, 5], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
