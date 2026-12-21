"""Уникальные кадры обзора и такты прогноза при ускоренном воспроизведении."""

from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from simv4_horizon_video import Story, Episode
from src.simv4_action import scan_motion
from src.simv4_wrist import stations


def story(counts):
    events = []
    decisions = []
    start = 0

    def add(kind, n):
        nonlocal start
        events.append(dict(begin=start, end=start + n, name=kind))
        start += n

    _, indices = scan_motion(stations())
    for i, n in enumerate(counts):
        add("scan", int(indices[-1]))
        d = dict(scan={}, blocks=[])
        decisions.append(d)
        if n:
            d["scan"]["estimate"] = dict(
                yolo_bbox=[100, 120, 130, 158], yolo_conf=0.95, yolo_frame=i
            )
        for j in range(n):
            add("predict", 10)
            d["blocks"].append(dict(tick=j * 10, rgb_sha256=str(j)))
        if i + 1 < len(counts):
            add("retry", 151)
    add("home", 106)
    return dict(
        events=events,
        returned=True,
        decisions=decisions,
        scans=len(counts),
        n_actions=sum(counts),
        completed=counts[-1] == 45,
    )


class HorizonReplayTests(unittest.TestCase):
    def test_simple(self):
        row = story([45])
        play = Story(row)
        self.assertEqual(len(play.queries), 45)
        self.assertEqual(len(play.timeline), 6)
        self.assertEqual(play.queries[0]["input_tick"], play.scans[0][-1])
        self.assertEqual(play.queries[0]["first_action"], play.scans[0][-1] + 1)
        self.assertEqual(play.label(1, play.scans[0][-1] + 1)[3], "Прогноз 1 из 45")
        self.assertIn("45", play.label(45, play.queries[-1]["first_action"])[3])
        self.assertFalse(play.recovered)
        self.assertEqual(play.label(46, play.timeline[-1][1] - 1)[3], "Рука в обзоре")

    def test_repeated(self):
        for counts in ([20, 45], [30, 45], [30, 0], [0]):
            with self.subTest(counts=counts):
                row = story(counts)
                play = Story(row)
                self.assertEqual(len(play.scans), len(counts))
                self.assertEqual(sum(n > 0 for n in counts), len(play.det))
                self.assertEqual(play.recovered, counts[-1] == 45)
                episode = Episode.__new__(Episode)
                episode.feedback = play
                episode.length = play.timeline[-1][1]
                episode.height = np.arange(episode.length)
                for fps, speed in ((1, 12), (15, 2), (30, 1)):
                    out = episode.sequence(fps, speed)
                    self.assertTrue(np.all(np.diff(out) >= 0))
                    self.assertEqual((out[0], out[-1]), (0, episode.length - 1))
                    self.assertTrue(set(play.det) <= set(out))
                    self.assertTrue(set(p["input_tick"] for p in play.queries) <= set(out))

    def test_misaligned(self):
        row = story([45])
        row["decisions"][0]["blocks"][1]["tick"] = 2
        with self.assertRaises(AssertionError):
            Story(row)


if __name__ == "__main__":
    unittest.main()
