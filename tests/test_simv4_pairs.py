"""Инварианты дополнительных сравнений. Без Kit или загрузки модели на GPU."""

import json
import sys
from pathlib import Path
import unittest
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "scripts"))


class Comparing(unittest.TestCase):
    def test_masks(self):
        from simv4_factor import N, pair

        def case(i):
            return dict(rgb=str(i), success=i % 4 != 0, full=i % 4 == 2)

        data = [case(i) for i in range(N)]
        same = pair(data, data)
        self.assertEqual(same["same_rgb"], N)
        self.assertEqual(same["success"]["both"], 3 * N // 4)
        self.assertEqual(same["full"]["both"], N // 4)
        shifted = pair(data, data[1:] + data[:1])
        self.assertEqual(shifted["same_rgb"], 0)
        for key in ("success", "full"):
            self.assertEqual(shifted[key]["first_only"], N // 4)
            self.assertEqual(shifted[key]["second_only"], N // 4)
            self.assertEqual(sum(shifted[key].values()), N)

    def test_falling(self):
        from simv4_six import sequence, PLAN, protocol
        from simv4_tumble import release_pose
        from src.simv4_cases import TABLE, vertices

        self.assertEqual(json.loads(PLAN.read_bytes()), protocol())
        dev, test = sequence("six_dev"), sequence("six_test")
        self.assertFalse({c["seed"] for c in dev} & {c["seed"] for c in test})
        for item in (dev + test)[::19]:
            p = release_pose(item)
            self.assertAlmostEqual(np.linalg.norm(p[3:7]), 1.0, places=10)
            self.assertAlmostEqual(
                vertices(p)[0, :, 2].min() - TABLE, item["clearance_m"], places=10
            )

    def test_drops_do_not_overlap_key_data(self):
        from simv4_six import GROUPS
        from simv4_tumble import SPLITS

        initials = {k for key, (first, n) in GROUPS.items() for k in range(first, first + n)}
        self.assertEqual(len(initials), 480)
        for name, (start, n) in SPLITS.items():
            if name not in GROUPS:
                self.assertTrue(initials.isdisjoint(range(start, start + n)))
        for start, count in [(76_000_000, 6144), (77_000_000, 768)]:
            self.assertTrue(initials.isdisjoint(range(start, start + count)))

    def test_count_all(self):
        from simv4_bench import totals

        a = dict(success=True, full=True, outcome="full", returned=True, scans=1)
        b = dict(success=True, full=True, outcome="full", returned=False, scans=2, recovered=True)
        c = dict(success=False, full=False, outcome="reset_unstable")
        t = totals([a, b, c])
        self.assertEqual((t["n"], t["success"], t["completed"], t["completed_full"]), (3, 2, 1, 1))
        self.assertEqual((t["retried"], t["recovered"], t["returned"]), (1, 1, 1))

    def test_bench_clean(self):
        from simv4_bench import render_for
        from types import SimpleNamespace

        parent = object()
        r, settings = render_for(parent, {}, SimpleNamespace(effect="clean"))
        self.assertIs(parent, r)
        self.assertFalse(settings)


if __name__ == "__main__":
    unittest.main()
