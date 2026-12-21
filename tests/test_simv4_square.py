"""Синтетические проверки протокола, без Kit, политики, GPU или контрольных поз."""

import sys
from collections import Counter
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT), str(ROOT / ".cache/simv4-extra")]

import cv2
import numpy as np
import simv4_square_run as runner
import simv4_square_audit as audit
from src.simv4_cases import reset_pose, OUT
from src.simv4_square import design, generate, sequence, SPLITS, CORNERS, SIDES, CLOSE, measure
from src.simv4_wrist import stations

cv2.setNumThreads(1)


class Design(unittest.TestCase):
    def test_disjoint_and_balanced(self):
        # Проверка схемы выборки без построения контрольных положений.
        blocks = [set(range(first, first + n)) for first, n in SPLITS.values()]
        self.assertEqual(len(set.union(*blocks)), 8 + 256 + 128)
        edge = [design("edge", i) for i in range(256)]
        near = [design("near", i) for i in range(128)]
        for label in CORNERS + SIDES:
            self.assertEqual(
                Counter(g for x, g, _ in edge if label == x), {"flush": 16, "interior": 16}
            )
            self.assertEqual(
                Counter(t for x, _, t in edge if label == x and t), {k: 4 for k in SIDES}
            )
        for label in CLOSE:
            self.assertEqual(
                Counter(x for x, g, _ in near if label == g),
                {"inside": 16, **{k: 2 for k in CORNERS + SIDES}},
            )

    def test_pilot(self):
        cases = sequence("pilot")
        self.assertEqual(cases, sequence("pilot"))
        self.assertEqual(len(cases), 8)
        self.assertTrue(set(CORNERS).issubset({c["target"] for c in cases}))
        for c in cases:
            audit.check_geometry(c)
        self.assertGreater(measure(reset_pose(cases[7]), cases[7]["goal"])["distance_mm"], 1)

    def test_extra_design_on_independent_dev(self):
        for suite, count in (("edge", 48), ("near", 64)):
            for i in range(count):
                seed = (175_000_000 if suite == "edge" else 175_100_000) + i
                scene = generate(seed, "scratch", *design(suite, i))
                audit.check_geometry(scene)

    def test_bad_goal_name(self):
        with self.assertRaises(ValueError):
            runner.folder("../square-not-allowed")
        with self.assertRaises(ValueError):
            runner.folder("unrelated")

    def test_reset_integrity(self):
        c = sequence("pilot")[0]
        state = np.zeros((45, 21), dtype=np.float32)
        pose = reset_pose(c)
        state[:, 6:13] = pose
        state[29, 14] = 0.027
        row = dict(initial=state[-1].tolist(), outcome="no_search", extra_settle_steps=15)
        audit.check_reset(row, c, pose, state)
        state[29, 14] = 0.001
        with self.assertRaises(AssertionError):
            audit.check_reset(row, c, pose, state)


class DummyWorld:
    """Синтетический сигнал для теста учёта. Числа не являются результатами физики."""

    def __init__(self, mode):
        self.mode = mode

    def reset(self, pose, home, goal):
        self.initial = pose.copy()
        self.prefix = [self.step(np.tile(home, (30, 1)))]
        return self.prefix[0][-1]

    def step(self, cmd):
        t = np.zeros((len(cmd), 21), dtype=np.float32)
        t[:, :6], t[:, 6:13] = cmd, self.initial
        closed = cmd[:, 5] < 0.30
        if self.mode == "unstable":
            t[:, 13] = 0.1
            if hasattr(self, "prefix"):
                self.prefix.append(t.copy())
        elif self.mode not in ("static", "missing"):
            t[closed, 5] = 0.39
            t[closed, 8] += 0.035
            t[closed, 19] = 0.011
            if self.mode != "one":
                t[closed, 20] = 0.012
        return t


class DummyRenderer:
    def wrist(self, q, pose, goal):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        frame[0, 0, 0] = np.uint8(int(abs(q[0]) * 30))
        return frame


class DummyPolicy:
    def __init__(self, mode):
        self.hashes = []
        self.mode = mode

    def predict(self, frames):
        self.hashes.append(runner.q_hash(frames))
        raw = hashlib.sha256()
        for _, image in frames:
            raw.update(image)
        result = dict(
            engine="graph4b", rgb_sha256=raw.hexdigest(), processed_sha256=raw.hexdigest()
        )
        if self.mode == "missing":
            return dict(**result, error="deliberate_dummy_failure")
        actions = np.tile(stations()[0], (8, 1))
        actions[:, 5] = [1.0, 1.0, 0.1, 0.1, 0.1, 0.1, 1.0, 1.0]
        estimate = dict(
            pose_model="rgb6-1",
            yolo_frame=0,
            frame=0,
            goal_frame=0,
            yolo_conf=0.9,
            white_mm2=6100.0,
            inliers=2,
            side_score=0.955,
        )
        return dict(**result, actions=actions.tolist(), estimate=estimate)


@contextmanager
def synthetic(mode):
    case = sequence("pilot")[4]  # Целиком внутри до первого осмотра.
    opts = runner.options("pilot", "square-cpu")
    with TemporaryDirectory(prefix="square-cpu-", dir=OUT) as temp:
        d = Path(temp)
        world, rgb, model = DummyWorld(mode), DummyRenderer(), DummyPolicy(mode)
        row = runner.ad.trial(world, rgb, model, case, d, opts, False)
        (d / "resets").mkdir()
        row["reset_sha256"] = runner.Recorder.save_reset(
            world, d / "resets" / (case["id"] + ".npz"), row
        )
        row["q_sha256"] = model.hashes
        row = json.loads(json.dumps(row, allow_nan=False))
        count = audit.verify_trial(d, opts, rgb, case, row)
        yield d, case, row, count


class Retention(unittest.TestCase):
    def test_missing_counted_on_full_start(self):
        with synthetic("missing") as (d, case, row, count):
            self.assertEqual(count, 9)
            r = audit.inspect(d, case, row)
            self.assertTrue(r["returned"] and r["no_search"])
            self.assertEqual(r["measured"]["initial_group"], "full")
            self.assertFalse(r["completed"])
            self.assertEqual(r["queries"], 3)
            self.assertEqual(r["attempts"], 0)
            row["q_sha256"][-1] = "corrupted"
            with self.assertRaises(AssertionError):
                audit.inspect(d, case, row)

    def test_static_retry_is_failure(self):
        with synthetic("static") as (d, case, row, count):
            self.assertEqual(count, 12)
            r = audit.inspect(d, case, row)
            self.assertEqual(r["attempts"], 2)
            self.assertFalse(r["completed"] or r["lift"] or r["controlled"])

    def test_one_sided_cannot_score(self):
        with synthetic("one") as (d, case, row, count):
            r = audit.inspect(d, case, row)
            self.assertEqual(count, 3)
            self.assertFalse(r["completed"] or r["lift"] or r["controlled"])
            row["release"] = True
            with self.assertRaises(AssertionError):
                audit.inspect(d, case, row)

    def test_bilateral_and_release(self):
        with synthetic("both") as (d, case, row, count):
            self.assertEqual(count, 3)
            r = audit.inspect(d, case, row)
            self.assertTrue(r["completed_full"] and r["controlled_full"])
            self.assertLess(r["lift_tick"], r["release_tick"])
            self.assertLessEqual(r["release_cmd_tick"], r["release_tick"])
            row["returned"] = False
            with self.assertRaises(AssertionError):
                audit.inspect(d, case, row)

    def test_unstable_retained(self):
        with synthetic("unstable") as (d, case, row, count):
            self.assertEqual(count, 0)
            r = audit.inspect(d, case, row)
            self.assertEqual(r["outcome"], "reset_unstable")
            self.assertFalse(r["completed"])
            summary = audit.reduce_group([r])
            self.assertEqual(summary["n"], 1)
            self.assertEqual(summary["no_attempt"], 1)
            self.assertEqual(summary["completed"], 0)
            summary = dict(
                name="square-cpu",
                all=summary,
                groups=audit.breakdown([r]),
                rgb_verified=0,
                queries=0,
            )
            self.assertIn("0/1", audit.markdown(summary))
            json.dumps(summary, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
