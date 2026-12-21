"""CPU unit checks for the fresh paired comparison. No Kit, CUDA, PyTorch or ONNX required."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT), str(ROOT / ".cache/simv4-extra")]

import cv2
import numpy as np
import simv4_precision_plan as plan
import simv4_precision_local as local
import simv4_precision_audit as audit
from simv4_precision_service import Session
from simv4_precision_demo import explicit
from simv4_clearance_goal import projected
from src.simv4_features import observed_features

cv2.setNumThreads(1)


class TestScenes(unittest.TestCase):
    def test_prospective(self):
        rows, stats = plan.fresh()
        self.assertEqual(len(stats), 136)
        ids = {case["seed"] for part in rows.values() for case in part}
        self.assertEqual(ids, set(range(198000000, 198000008)) | set(range(199000000, 199000128)))
        self.assertTrue(ids.isdisjoint(c["seed"] for c in plan.known_examples()))
        for split, count in (("test", 32), ("pilot", 2)):
            self.assertEqual(
                Counter(c["stratum"] for c in rows[split]), {k: count for k in plan.GROUPS}
            )
            self.assertEqual(rows[split], [plan.fixture(split, i) for i in range(count * 4)])
        control = rows["test"]
        self.assertEqual(
            Counter(c["group"] for c in control if c["stratum"] == "near"),
            dict(gap=16, low=8, high=8),
        )
        self.assertEqual(
            Counter(c["group"] for c in control if c["stratum"] == "far"), dict(corner=16, inset=16)
        )
        self.assertEqual(
            Counter(c["target"] for c in control if c["stratum"] == "edge"),
            {s: 4 for s in plan.square.CORNERS + plan.square.SIDES},
        )
        self.assertTrue(
            all(r["square_min_mm"] >= 0.0 and r["figure_min_mm"] >= 0.0 for r in stats.values())
        )
        if plan.PLAN.is_file():
            self.assertEqual(rows, plan.read(plan.PLAN)["scenes"])

    def test_scene_coordinates_and_bounds(self):
        args = SimpleNamespace(
            scene=[305.0, 147.0, -168.0, 100.0, 170.0], count=1, begin=17, recover=True
        )
        settings, [case] = explicit(args)
        np.testing.assert_allclose(case["start"], [0.305, 0.147])
        np.testing.assert_allclose(case["goal"], [0.100, 0.170])
        self.assertAlmostEqual(np.rad2deg(case["yaw"]), -168.0)
        self.assertEqual(settings.attempts, 2)
        args.scene[3] = 99.999
        with self.assertRaises(ValueError):
            explicit(args)
        args.scene = None
        args.count = 3
        args.recover = False
        settings, rows = explicit(args)
        self.assertEqual(settings.attempts, 1)
        self.assertEqual(rows, plan.cases("demo_anywhere", 3, 17))
        args.begin = 999999
        with self.assertRaises(ValueError):
            explicit(args)

    def test_demo_paths(self):
        for bad in ("", "../../foo", "tempo-precision-demo-20261220-000001-23ed/..", "../"):
            with self.assertRaises(ValueError):
                plan.request_path(bad)
        valid = plan.request_path("tempo-precision-demo-20261220-000001-23ed")
        self.assertTrue(valid.is_relative_to(plan.DOC))


class TestEvidence(unittest.TestCase):
    def test_box_constraints_and_projection(self):
        for invalid in (
            [-1, 0, 5, 5],
            [1, 2, 0, 8],
            [1, 1, 1, 1],
            [5.0, 0.0, 641.0, 300.0],
            [0, 0, 1, np.nan],
        ):
            with self.assertRaises(AssertionError):
                local._rectangle(invalid)
        self.assertEqual(local._rectangle([0, 0, 640, 480]), [0.0, 0.0, 640.0, 480.0])
        np.testing.assert_array_equal(projected([0.36, -0.18]), [0.32, -0.17])
        np.testing.assert_array_equal(projected([0.09, 0.22]), [0.10, 0.17])
        np.testing.assert_array_equal(projected([0.18, 0.007]), [0.18, 0.007])
        with self.assertRaises(ValueError):
            projected([0.35, float("nan")])

    def test_affine_and_threshold(self):
        v = local.v
        rng = np.random.default_rng(19)
        original = rng.integers(0, 256, (480, 640, 3), dtype=np.uint8)
        source = hashlib.sha256(original).hexdigest()
        points = np.array([[52.0, 63.0], [157.0, 96.0], [137.0, 122.0], [50.0, 85.0]])
        center = np.mean(points, axis=0)
        view = v.old.View(0, center, points, 16.0, (46, 46, 46))
        frames = [(np.zeros(6), original)]
        self.assertGreater(len(local.PROBES), 0)
        self.assertEqual(len(local.PROBES) % 3, 0)
        self.assertEqual(len({v.spec(item)[0] for item in local.PROBES}), len(local.PROBES))
        for recipe in local.PROBES:
            raw = v.old.transform(view, v.spec(recipe))
            affine = raw.affine.copy()
            if recipe[-1]:
                affine[0] *= -1.0
                affine[0, 2] += 639.0
            pixels = v.old.apply(points, affine)
            roi = np.r_[pixels.min(0), pixels.max(0)]
            candidate = v.Proposal(raw.name, view, affine, roi, 1.0, recipe[-2])
            np.testing.assert_allclose(v.old.apply(center, affine), [319.5, 239.5], atol=1.0e-6)
            self.assertTrue(candidate.matches(roi))
            self.assertFalse(candidate.matches([0, 0, 80, 80]))
            rect, polygon = candidate.register(roi)
            self.assertTrue(np.all(rect[:2] <= center) and np.all(rect[2:] >= center))
            restored = v.old.apply(polygon, affine)
            np.testing.assert_allclose(np.r_[restored.min(0), restored.max(0)], roi, atol=1.0e-8)
            self.assertEqual(candidate.image(frames).shape, (480, 640, 3))
            with self.assertRaisesRegex(ValueError, "yolo_unmatched"):
                v.restored(
                    None,
                    frames,
                    None,
                    candidate,
                    dict(xyxy=roi.tolist(), score=0.25),
                    1,
                    "yolo_missing",
                )
            with self.assertRaisesRegex(ValueError, "yolo_unmatched"):
                v.restored(
                    None,
                    frames,
                    None,
                    candidate,
                    dict(xyxy=[0, 0, 80, 80], score=0.99),
                    1,
                    "yolo_missing",
                )
        self.assertEqual(hashlib.sha256(original).hexdigest(), source)
        with self.assertRaisesRegex(ValueError, "target_missing"):
            v.extra(None, frames, None, "target_missing")

    def test_diagnostic_has_no_action_effect(self):
        obs = dict(xy=[0.228, 0.003], angle=-1.8, goal=[0.300, 0.151])
        feats = observed_features(obs)
        enriched = dict(
            obs,
            yolo_extra=4,
            yolo_variant="illustrative",
            square_adjustment=dict(original=[0.295, 0.151], edge=True, projection_mm=0.0),
        )
        log = local.diagnostics(enriched)
        self.assertAlmostEqual(log["delta_mm"], 5.0)
        self.assertTrue(log["edge"] and log["extra_yolo"])
        self.assertFalse(log["projected"])
        np.testing.assert_array_equal(feats, observed_features(enriched))

    def test_paired_counts(self):
        left, right = (
            (dict(id="a", ok=False), dict(id="b", ok=False)),
            (dict(id="a", ok=True), dict(id="b", ok=True)),
        )
        stats = audit.discordant(list(zip(left, right)), "ok")
        self.assertEqual(stats["delta"], 2)
        self.assertEqual(stats["gained"], ["a", "b"])
        self.assertEqual(stats["mcnemar_two_sided"], 0.5)
        tied = audit.discordant(list(zip(right, right)), "ok")
        self.assertEqual(tied["delta"], 0)
        self.assertEqual(tied["mcnemar_two_sided"], 1.0)

    def test_missed_scan_remains_failure(self):
        scan = dict(error="yolo_missing", sha="a")
        row = dict(
            scans=[scan],
            distance_mm=None,
            max_scan_shift_mm=0.0,
            **{k: k == "returned" for k in audit.PAIRED},
        )
        report = audit.summarize([row])
        self.assertEqual(report["n"], 1)
        self.assertEqual(report["completed"], 0)
        self.assertEqual(report["found_scans"], 0)
        self.assertIsNone(report["goal_mm"])
        self.assertEqual(report["returned"], 1)


class TestService(unittest.TestCase):
    def test_session_start_reset_and_input_contract(self):
        q = np.zeros((9, 6), dtype="<f8")
        rgb = np.zeros((9, 480, 640, 3), dtype=np.uint8)
        calls = []
        expected = dict(xy=[0.23, 0.12], angle=0.3, goal=[0.15, -0.125])

        def estimate(model, frames, wrist):
            self.assertIs(model, self)
            self.assertEqual(len(frames), 9)
            if frames[0][0][0] == 1.0:
                raise ValueError("yolo_missing")
            if frames[0][0][0] == 2.0:
                raise ValueError("bad checkpoint")
            return expected

        def act(joints, image, features, index):
            np.testing.assert_array_equal(features, observed_features(expected))
            self.assertEqual(joints.shape, (6,))
            self.assertEqual(image.shape, (480, 640, 3))
            image.fill(1)
            calls.append(index)
            return dict(actions=[[0.0] * 6] * 50)

        session = Session(SimpleNamespace(act=act), self, estimate)
        with self.assertRaises(ValueError):
            session.answer(q[:1], rgb[:1])
        for bad_q, bad_rgb in (
            (q[:3], rgb[:3]),
            (q.astype("f"), rgb),
            (q, rgb[:1]),
            (q, rgb[..., 0]),
        ):
            with self.assertRaises(ValueError):
                session.answer(bad_q, bad_rgb)
        good = session.answer(q, rgb)
        self.assertEqual(set(good), {"rgb_sha256", "estimate", "features"})
        self.assertEqual(good["rgb_sha256"], hashlib.sha256(rgb).hexdigest())
        self.assertEqual(session.answer(q[:1], rgb[:1])["tick"], 0)
        self.assertEqual(session.answer(q[:1], rgb[:1])["tick"], 10)
        self.assertFalse(rgb[0].any())
        q[0, 0] = 1.0
        self.assertEqual(session.answer(q, rgb)["error"], "yolo_missing")
        with self.assertRaises(ValueError):
            session.answer(q[:1], rgb[:1])
        q[0, 0] = 2.0
        with self.assertRaisesRegex(ValueError, "bad checkpoint"):
            session.answer(q, rgb)
        q[0, 0] = 0.0
        session.answer(q, rgb)
        session.answer(q[:1], rgb[:1])
        self.assertEqual(calls, [0, 10, 0])
        json.dumps(good, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
