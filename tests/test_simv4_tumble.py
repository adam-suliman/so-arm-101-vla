"""Проверки планирования и записи без Kit, оборудования и загрузки модели."""

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import simv4_tumble as t
import numpy as np
from simv4_tumble_audit import audit_drop, audit_episode
from simv4_feedback_run import Episode
from src.simv4_cases import CELL, TABLE, vertices
from src.simv4_wrist import stations


class FakeSim:
    def reset(self, pose, home, goal):
        self.calls += 1
        self.pose = pose.copy()
        self.pose[2] -= vertices(self.pose)[0, :, 2].min() - TABLE
        return self.step(np.tile(home, (30, 1)))[-1]

    def step(self, command):
        tr = np.zeros((len(command), 21), np.float32)
        tr[:, :6] = command
        tr[:, 6:13] = self.pose
        tr[: min(len(tr), self.moving), 13] = 0.1
        self.moving = max(0, self.moving - len(tr))
        return tr


class Recorder(t.DropLog, FakeSim):
    def __init__(self, moving):
        self.moving = moving
        self.calls = 0


class TestTumble(unittest.TestCase):
    def test_plan(self):
        cases = t.frozen("dev", 0, 64) + t.frozen("control", 0, 256)
        self.assertEqual(len(set(c["seed"] for c in cases)), 320)
        self.assertEqual(cases[:8], t.frozen("dev", 0, 8))
        with self.assertRaises(ValueError):
            t.frozen("dev", 63, 2)
        poses = np.array([t.release_pose(c) for c in cases])
        np.testing.assert_allclose(np.linalg.norm(poses[:, 3:], axis=1), 1.0, atol=2e-12, rtol=0.0)
        np.testing.assert_allclose(
            poses[:, 3:].T @ poses[:, 3:] / 320, 0.25 * np.eye(4), atol=0.045
        )
        xyz = vertices(poses)
        goal = np.array([c["goal"] for c in cases])
        center = (xyz.min(1) + xyz.max(1))[:, :2] / 2
        half, mat = np.array(CELL["mat_size_xy_m"]) / 2, CELL["mat_center_xy_m"]
        self.assertTrue(np.all(np.abs(center - mat) <= half - 0.045))
        self.assertTrue(np.all(np.abs(goal - mat) <= half - 0.040))
        self.assertTrue(np.all(np.linalg.norm(center - goal, axis=1) >= 0.085))
        height = xyz[:, :, 2].min(1) - TABLE
        self.assertTrue(np.all((height >= 0.010) & (height <= 0.035)))
        np.testing.assert_allclose(height, [c["clearance_m"] for c in cases], atol=1e-12)

    def simulate(self, x, moving=3):
        case = t.sequence("dev")[0]
        case["start"][0] = x
        sim = Recorder(moving)
        pose = t.release_pose(case)
        trace = sim.drop(pose, stations()[0], case["goal"])
        row = t.describe(case, trace)
        ok = audit_drop(case, row, pose, trace)
        self.assertEqual(sim.calls, 1)
        self.assertEqual(ok, "outcome" not in row)
        self.assertIsNone(sim.falling)
        return sim, case, row

    def test_drop_outcomes(self):
        _, _, inside = self.simulate(0.21)
        self.assertEqual(inside["drop_steps"], 45)
        _, _, edge = self.simulate(0.065)
        self.assertTrue(edge["reset_crossed_edge"] and not edge["reset_outside"])
        _, _, off = self.simulate(0.04)
        self.assertEqual(off["outcome"], "reset_outside")
        _, _, rolling = self.simulate(0.21, moving=181)
        self.assertEqual(rolling["drop_steps"], 180)
        self.assertEqual(rolling["outcome"], "reset_unstable")
        self.assertEqual(t.totals([off, rolling])["n"], 2)
        self.assertEqual(t.totals([off, rolling])["completed"], 0)

    def test_sensor_only_and_replay(self):
        sim, case, row = self.simulate(0.18)
        image = np.zeros((480, 640, 3), np.uint8)

        class Stub:
            def wrist(self, q, pose, goal):
                return image

            def predict(self, frames):
                assert len(frames) == 9
                assert all(q.shape == (6,) and rgb is image for q, rgb in frames)
                return dict(error="yolo_missing", rgb_sha256="0" * 64)

        ep = Episode(sim, Stub(), case, ROOT, False, False)
        row.update(ep.evaluate(Stub(), False))
        log = dict(
            track=np.vstack(ep.samples),
            commands=np.vstack(ep.commands),
            issued=np.vstack(ep.issued),
            observations=np.concatenate(ep.obs),
            ends=np.array([e["end"] for e in ep.events]),
        )
        self.assertEqual(row["outcome"], "no_search")
        self.assertTrue(row["returned"])
        audit_episode(case, row, log, ROOT)
        log["commands"][0, 1] += 0.001
        with self.assertRaises(AssertionError):
            audit_episode(case, row, log, ROOT)


if __name__ == "__main__":
    unittest.main()
