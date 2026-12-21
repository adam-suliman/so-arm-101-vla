"""Лёгкие тесты генератора и загрузчика. Не используют USD, Kit, torch или устройство."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import simv4_slots_teacher as teacher
import numpy as np


class Distribution(unittest.TestCase):
    def test_api(self):
        actual = teacher.signatures()
        self.assertEqual(actual["simulation"], ["sim", "case", "scan", "pilot"])
        self.assertEqual(actual["samples"], ["d", "validation", "pilot"])
        self.assertEqual(actual["load"], ["d", "row"])
        self.assertEqual(teacher.STOPS.tolist(), [21, 42, 67, 90, 111, 133, 154, 178, 201])

    def test_seed_ranges(self):
        disjoint = set()
        for k, mix in teacher.MIX.items():
            keys = set(range(teacher.SEED[k], teacher.SEED[k] + sum(mix)))
            self.assertTrue(keys.isdisjoint(disjoint))
            disjoint.update(keys)
        self.assertEqual(len(disjoint), 1536 + 96 + 16)
        self.assertTrue(set(range(181000000, 181001536)).issubset(disjoint))
        for first, num in teacher.sq.SPLITS.values():
            self.assertTrue(disjoint.isdisjoint(range(first, first + num)))
        self.assertEqual(
            [
                sum(teacher.stamp(k, i) for i in range(sum(teacher.MIX[k])))
                for k in ("pilot", "train", "edges", "val")
            ],
            [16, 19, 7, 3],
        )

    def test_strata(self):
        for k in ("pilot", "val"):
            cases = teacher.sequence(k)
            self.assertEqual(cases, teacher.sequence(k))
            for case in cases:
                teacher.check_scene(case)
            self.assertEqual(
                Counter(x["design"] for x in cases),
                Counter(dict(zip(teacher.NAMES, teacher.MIX[k], strict=True))),
            )
            n = teacher.MIX[k][1] // 4
            self.assertEqual(
                Counter(x["group"] for x in cases if x["design"] == "near"),
                Counter(dict.fromkeys(teacher.sq.CLOSE, n)),
            )
        self.assertEqual(
            sum(c["design"] == "rabbit" and c["target"] == "inside" for c in cases), 12
        )

    def test_exact_corners_and_separation(self):
        for j in range(48):
            scene = teacher.scene(175500000 + j, f"example-{j}", "rabbit", j)
            g = teacher.check_scene(scene)
            self.assertEqual(g["figure_min_mm"], 0.5)
            if scene["figure_edge"] in teacher.sq.CORNERS:
                self.assertEqual(list(g["figure_mat_mm"].values()).count(0.5), 2)
            self.assertGreaterEqual(g["center_mm"], 85)
        # Старый генератор не мог подобрать дальнюю цель у крайнего X при близком Y.
        challenge = teacher.scene(181001349, "independent", "rabbit", 13)
        self.assertEqual(challenge["figure_edge"], "x+")
        self.assertLess(challenge["start"][1] * challenge["goal"][1], 0)
        teacher.check_scene(challenge)

    def test_sliding_index(self):
        a = {
            "scan": np.arange(len(teacher.SCAN) * 21).reshape(-1, 21),
            "initial": np.full(21, -1),
            "track": np.arange(450 * 21).reshape(-1, 21),
        }
        scan, state = teacher.frame_states(a)
        np.testing.assert_array_equal(scan, a["scan"][teacher.STOPS - 1])
        np.testing.assert_array_equal(state[0], a["initial"])
        np.testing.assert_array_equal(state[1], a["track"][9])
        np.testing.assert_array_equal(state[-1], a["track"][439])
        self.assertEqual(state.shape, (45, 21))


class Contract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = teacher.OLD / "train.jsonl"
        if not path.is_file():
            raise unittest.SkipTest("Нужен один исходный horizon-1")
        with path.open("rb") as log:
            cls.row = json.loads(next(log))
        with np.load(teacher.OLD / cls.row["file"], allow_pickle=False) as a:
            cls.raw = {k: a[k] for k in a.files}

    def test_original_track(self):
        _, y = teacher.validate_arrays(self.raw, self.row["case"], self.row)
        self.assertEqual(y.shape, (45, 50, 6))
        np.testing.assert_array_equal(y[-1, -1], self.raw["raw"][-1])

    def test_tamper(self):
        changed = {k: v.copy() for k, v in self.raw.items()}
        changed["commands"][232, 1] += 0.001
        with self.assertRaises(AssertionError):
            teacher.validate_arrays(changed, self.row["case"], self.row)
        with self.assertRaises(AssertionError):
            teacher.validate_arrays(
                self.raw, self.row["case"], dict(self.row, lift=not self.row["lift"])
            )
        other = dict(self.raw, raw=self.raw["raw"].copy())
        other["raw"][42, 3] += 0.005
        self.assertNotEqual(teacher.pair_fingerprint(other), teacher.pair_fingerprint(self.raw))

    def test_official_loader_with_stub_rgb(self):
        # Только индексация и численные метки. При физическом сборе используется Renderer.wrist.
        class Camera:
            frame = np.zeros((480, 640, 3), np.uint8)

            def __init__(self):
                self.history = []

            def wrist(self, q, pose, goal):
                self.history.append(np.r_[q, pose, goal])
                return self.frame

        camera = Camera()
        stamped = teacher.stamp_frames(camera, self.raw, self.row["case"])
        scan_then_move = camera.history
        self.assertEqual(len(scan_then_move), 9 + 45)
        camera.history = []
        _, targets = teacher.validate_arrays(self.raw, self.row["case"], self.row)
        with patch.object(teacher.cache.TLS, "camera", camera, create=True):
            teacher.check_reader(teacher.OLD, dict(self.row, rgb=stamped), self.raw, targets)
        np.testing.assert_array_equal(scan_then_move[:9], camera.history[-9:])
        np.testing.assert_array_equal(scan_then_move[9:], camera.history[:45])


if __name__ == "__main__":
    unittest.main()
