"""Проверки опубликованных манифестов real-v3 без GPU и крупных файлов."""

import hashlib
import json
from pathlib import Path
import unittest

PROJECT = Path(__file__).resolve().parents[1]
EXP = PROJECT / "experiments/rabbit-real-v3"


def read(name):
    return json.loads((EXP / name).read_bytes())


class TestRealV3(unittest.TestCase):
    def test_no_leakage(self):
        m = read("split.json")
        source = read("../rabbit-motion-v1/episodes.json")
        by_id = {r["uid"]: r["motion_sha256"] for r in source["used"]}
        seen = set()
        start = 0
        sessions = {}
        for i, r in enumerate(m["episodes"]):
            self.assertEqual((r["episode_index"], r["start"]), (i, start))
            self.assertEqual(r["motion_sha256"], by_id[r["uid"]])
            self.assertNotIn(r["motion_sha256"], seen)
            seen.add(r["motion_sha256"])
            start += r["frames"]
            self.assertEqual(sessions.setdefault(r["recording"], r["split"]), r["split"])
        self.assertEqual((start, len(seen), len(sessions)), (49557, 124, 15))
        self.assertEqual(m["normalization_basis"], "train_episode_indices")
        for part, abbr, n, nf in [
            ("train", "train", 85, 33277),
            ("validation", "val", 20, 8661),
            ("test", "test", 19, 7619),
        ]:
            rows = [r for r in m["episodes"] if r["split"] == abbr]
            self.assertEqual([r["episode_index"] for r in rows], m[part + "_episode_indices"])
            self.assertEqual((len(rows), sum(r["frames"] for r in rows)), (n, nf))

    def test_anchors_are_complete_and_disjoint(self):
        m = read("split.json")
        uids = set()
        for key, n in [("validation", 6), ("test", 12)]:
            rows = read(key + "-anchors.json")["frames"]
            episodes = m[key + "_episode_indices"]
            self.assertEqual(len(rows), len(episodes) * n)
            self.assertEqual(len({r["seed"] for r in rows}), len(rows))
            for ep in episodes:
                orig = m["episodes"][ep]
                frames = [r for r in rows if r["episode"] == ep]
                self.assertNotIn(orig["uid"], uids)
                uids.add(orig["uid"])
                self.assertEqual(len({r["frame"] for r in frames}), n)
                self.assertTrue(
                    all(
                        r["uid"] == orig["uid"] and 0 <= r["frame"] <= orig["frames"] - 30
                        for r in frames
                    )
                )

    def test_step_chosen_by_validation(self):
        frozen = read("selection.json")
        self.assertEqual(
            frozen["split"], hashlib.sha256((EXP / "split.json").read_bytes()).hexdigest()
        )
        self.assertEqual(
            frozen["validation_anchors"],
            hashlib.sha256((EXP / "validation-anchors.json").read_bytes()).hexdigest(),
        )
        for name, total in [("baseline", 10000), ("extended", 22000)]:
            run = read(name + ".json")
            self.assertTrue(run["finished"])
            self.assertEqual(
                (run["step"], run["mode"], run["batch_size"]), (total, "graph-sdpa", 8)
            )
            self.assertEqual(run["base_sha256"], read("vision.json")["base"])
            self.assertEqual(run["split_sha256"], frozen["split"])
            curve = read(name + "-validation.json")
            self.assertEqual([v["step"] for v in curve], list(range(500, total + 1, 500)))
            best = min(curve, key=lambda x: x["moving"])
            locked = frozen["candidates"][name]
            self.assertEqual(best["step"], locked["step"])
            self.assertAlmostEqual(best["moving"], locked["score"], places=5)
            self.assertEqual(read("test-" + name + ".json")["sha256"], locked["sha256"])
        self.assertEqual(
            frozen["winner"],
            min(frozen["candidates"], key=lambda k: frozen["candidates"][k]["score"]),
        )

    def test_apples_to_apples(self):
        for part, count in [("validation", 20), ("test", 19)]:
            reports = [
                read(part + "-" + name + ".json") for name in ["previous", "baseline", "extended"]
            ]
            self.assertEqual(len(reports[0]["episodes"]), count)
            for other in reports[1:]:
                self.assertEqual(other["episodes"].keys(), reports[0]["episodes"].keys())
                for horizon in ["1", "10", "30"]:
                    for key in [
                        "moving_fraction",
                        "hold_normalized_mae",
                        "moving_hold_normalized_mae",
                    ]:
                        self.assertEqual(
                            other["overall"][horizon][key], reports[0]["overall"][horizon][key]
                        )


if __name__ == "__main__":
    unittest.main()
