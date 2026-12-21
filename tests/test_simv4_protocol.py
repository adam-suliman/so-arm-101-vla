"""Контроль сцепления, исхода, независимости выборок и запрета доступа к учителю."""

import ast
import json
import unittest

import numpy as np
from src.simv4_cases import ROOT, EXP, CELL, cases, reset_pose, vertices, fingerprint, TABLE
from src.simv4_action import motion, scan_motion
from src.simv4_wrist import stations
from src.simv4_score import score
from scripts.simv4_audit import independent, interval


class Protocol(unittest.TestCase):
    def test_splits(self):
        fixed = json.loads((EXP / "benchmark.json").read_bytes())["splits"]
        wide = json.loads((EXP / "wide.json").read_bytes())
        seeds = set()
        for label, evidence in {**fixed, **wide}.items():
            samples = cases(label, evidence.get("count", evidence.get("n")))
            self.assertEqual(fingerprint(samples), evidence["sha256"])
            self.assertEqual({r["seed"] for r in samples} & seeds, set())
            seeds.update(r["seed"] for r in samples)
            pos = vertices(np.stack([reset_pose(x) for x in samples]))
            self.assertTrue(
                (
                    np.abs(pos[:, :, :2] - CELL["mat_center_xy_m"])
                    <= np.array(CELL["mat_size_xy_m"]) / 2 + 1e-7
                ).all()
            )
            self.assertTrue(
                (
                    np.abs(np.array([x["goal"] for x in samples]) - CELL["mat_center_xy_m"])
                    <= (np.array(CELL["mat_size_xy_m"]) - CELL["goal_size_xy_m"]) / 2 + 1e-7
                ).all()
            )
            np.testing.assert_allclose(pos[:, :, 2].min(1), TABLE + 0.001, atol=1e-8)
        for label in ("dev", "vision", "train", "dev_flush", "train_anywhere"):
            self.assertFalse(seeds & {r["seed"] for r in cases(label, 64)})

    def trace(self):
        q = np.zeros((70, 21))
        q[:, 5] = 1.1
        q[:10, 5] = 0.43
        q[:10, 19:] = 0.02
        q[:, 6:13] = reset_pose(dict(start=[0.22, -0.13], yaw=0.0))
        q[:, 8] -= 0.001
        q[:10, 8] += 0.04
        return q

    def verify(self, q, ok, full):
        goal = [0.22, -0.13]
        stats = score(q, goal)
        self.assertEqual(stats["success"], ok)
        self.assertEqual(stats["full"], full)
        again, _ = independent(q, goal)
        for k, v in again.items():
            self.assertEqual(stats[k], v)

    def test_true_release_and_partial(self):
        x = self.trace()
        self.verify(x, True, True)
        x[:, 6] += 0.04
        self.verify(x, True, False)
        x[:, 6] += 0.04
        self.verify(x, False, False)

    def test_no_static_shortcut(self):
        x = self.trace()
        x[:10, 8] -= 0.04
        self.verify(x, False, False)
        x = self.trace()
        x[:10, 20] = 0.0
        self.verify(x, False, False)
        x = self.trace()
        x[:5, 20] = 0.0
        self.verify(x, False, False)
        x = self.trace()
        x[-20, 5] = 0.3
        self.verify(x, False, False)
        x = self.trace()
        x[-30, 14] = 0.04
        self.verify(x, False, False)

    def test_motion(self):
        cmd, ends = scan_motion(stations())
        self.assertEqual(len(ends), 9)
        self.assertEqual(len(cmd), 201)
        np.testing.assert_allclose(cmd[ends - 1], stations(), atol=1e-6)
        keys = stations()[:8]
        q, e = motion(cmd[-1], keys)
        np.testing.assert_allclose(q[e - 1], keys, atol=1e-6)
        keys[0, 2] = 12.0
        with self.assertRaises(ValueError):
            motion(cmd[-1], keys)
        self.assertLessEqual(interval(96, 100)[0], 96)
        self.assertGreater(interval(96, 100)[1], 96)

    def test_rtx_goal_mask(self):
        from src.simv4_rgb import rtx_goal_mask

        img = np.array(
            [[[112, 112, 136], [112, 112, 137], [111, 111, 111], [140, 140, 140]]], np.uint8
        )
        mask = rtx_goal_mask(img, np.array([[2, 2, 2, 1]], dtype=np.uint8))
        np.testing.assert_array_equal(mask, [[1, 0, 0, 0]])

    def test_supports(self):
        ref = json.loads((EXP / "supports-protocol.json").read_bytes())
        for key, rec in ref["sets"].items():
            poses = cases(key, rec["n"])
            self.assertEqual(rec["sha256"], fingerprint(poses))
            side = np.bincount([r["side"] for r in poses])
            np.testing.assert_array_equal(side, [rec["n"] // 4] * 4)
            v = vertices(np.stack([reset_pose(c) for c in poses]))
            np.testing.assert_allclose(v[:, :, 2].min(1), TABLE + 0.001, atol=1.0e-8)
            self.assertTrue(
                (
                    np.abs(v[:, :, :2] - CELL["mat_center_xy_m"])
                    <= np.array(CELL["mat_size_xy_m"]) / 2 + 1.0e-7
                ).all()
            )

    def test_deployment_imports(self):
        for f in (
            "scripts/simv4_predict.py",
            "scripts/simv4_smol.py",
            "src/simv4_action.py",
            "src/simv4_wrist.py",
            "src/simv4_features.py",
            "src/simv4_feedback.py",
            "src/simv4_intent.py",
            "src/simv4_rgb.py",
            "src/simv4_multiface.py",
            "src/simv4_yolo.py",
            "src/simv4_yolo_torch.py",
            "src/simv4_yolo_retry.py",
            "src/simv4_aim.py",
            "src/simv4_inner.py",
            "scripts/simv4_marks_net.py",
        ):
            tree = ast.parse((ROOT / f).read_text("utf8"))
            names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
            pars = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
            forbidden = {
                "_inverse",
                "anchors",
                "plan_motion",
                "get_transforms",
                "get_dof_positions",
                "solve_ik",
                "reset_pose",
                "teacher_reference",
                "simv4_teacher",
            }
            self.assertFalse((names | pars) & forbidden)
            for n in ast.walk(tree):
                if isinstance(n, ast.ImportFrom):
                    self.assertNotIn(n.module, forbidden)


if __name__ == "__main__":
    unittest.main()
