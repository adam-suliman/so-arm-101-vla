"""Вычисление признаков, применение прогнозов и повторы на искусственных суставах."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from src.simv4_horizon import state, memory, start, move, XT, STEPS, ENDS, POSE_OFFSET
from src.simv4_wrist import stations
from simv4_horizon_run import controller


class TestHorizon(unittest.TestCase):
    def test_memory(self):
        pair = np.array([[0.184, 0.4, -0.6], [0.24, -0.4, 0.09]])
        q = np.broadcast_to(POSE_OFFSET, (2, len(XT), 6))
        feats = np.broadcast_to(pair, (2, 1, 2, 3))
        batch = state(q, feats, XT[None])
        self.assertEqual(batch.shape, (2, 45, 32))
        self.assertTrue(np.isfinite(batch).all())
        np.testing.assert_array_equal(batch[:, :, :6], 0.0)
        for j, k in enumerate(XT):
            np.testing.assert_array_equal(batch[0, j], state(POSE_OFFSET, pair, k))
            expected = min(np.searchsorted(ENDS, k, "right"), 7)
            np.testing.assert_array_equal(batch[1, j, 22:30], np.eye(8)[expected])
        self.assertRaises(ValueError, memory, pair, STEPS + 1)
        self.assertRaises(ValueError, memory, pair, -1)
        pair[1, 0] = np.nan
        self.assertRaises(ValueError, memory, pair, 0)

    def test_commands(self):
        plan = start()
        pose = stations()[-1]
        prediction = np.tile(pose, (50, 1))
        actual = move(plan, prediction)
        self.assertEqual(actual.shape, (10, 6))
        np.testing.assert_allclose(actual, prediction[:10], atol=2.0e-6)
        prediction[-1, -1] = np.inf
        self.assertRaises(ValueError, move, plan, prediction)
        self.assertRaises(ValueError, move, plan, prediction[:49])

    def run_case(self, gap, retry=False, miss=False):
        actions = []
        requests = []
        tick = -1
        poses = None

        def drive(cmd, name):
            nonlocal poses
            actions.append(name)
            poses = cmd.copy()
            if name == "predict":
                poses[:, 5] += np.deg2rad(gap if actions.count("scan") == 1 else 17.0)
            return poses.copy()

        def observe(idx):
            return [(q, b"image") for q in poses[idx]]

        def predict(frames):
            nonlocal tick
            requests.append(len(frames))
            if len(frames) == 9:
                tick = -10
                if miss:
                    return dict(error="not found")
                return {"estimate": {}}
            tick += 10
            return dict(tick=tick, actions=np.tile(stations()[-1], (50, 1)))

        decisions = controller(drive, observe, predict, 2 if retry else 1)
        self.assertEqual(actions[-1], "home")
        self.assertEqual(requests.count(9), len(decisions))
        return requests, actions, decisions

    def test_normal(self):
        requests, actions, state_info = self.run_case(18.0, True)
        self.assertEqual(requests, [9] + [1] * 45)
        self.assertEqual(state_info[0]["outcome"], "end")
        self.assertNotIn("retry", actions)

    def test_miss(self):
        requests, actions, decisions = self.run_case(0.0, True, True)
        self.assertEqual(actions, ["scan", "home"])
        self.assertEqual(requests, [9])
        self.assertEqual(decisions[0]["outcome"], "no_search")

    def test_repeat(self):
        requests, actions, decisions = self.run_case(0.0, True)
        self.assertEqual([d["outcome"] for d in decisions], ["retry", "end"])
        self.assertEqual(actions.count("retry"), 1)
        self.assertEqual(requests, [9] + [1] * 20 + [9] + [1] * 45)

    def test_only_one(self):
        requests, actions, decisions = self.run_case(0.0)
        self.assertEqual(requests, [9] + [1] * 45)
        self.assertEqual(len(decisions), 1)
        self.assertNotIn("retry", actions)


if __name__ == "__main__":
    unittest.main()
