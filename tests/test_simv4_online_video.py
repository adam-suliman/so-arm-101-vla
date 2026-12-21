"""Синтетические треки online-1 без загрузки Isaac, CUDA и весов политики."""

from pathlib import Path
import hashlib
import json
import sys
import tempfile
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from simv4_online_video import OnlineReplay, attach_times
from simv4_online_run import episode
from src.simv4_wrist import stations
import numpy as np


class Synthetic:
    """Сигналы для проверки интерфейса. Не моделируют динамику и не используются для оценки."""

    def __init__(self, count, review, jitter):
        self.count = count
        self.review = review
        self.first = True
        self.empty = False
        self.jitter = jitter
        self.corrupt = 0

    def reset(self, pose, home, goal):
        self.pose = pose.copy()
        self.goal = goal
        return np.r_[home, pose, np.zeros(8)]

    def step(self, cmd):
        x = np.zeros((len(cmd), 21), np.float32)
        x[:, :6] = cmd
        jaw = cmd[:, 5]
        grasp = (jaw < 0.30) & (not self.empty)
        if jaw[0] < 0.01 and jaw[-1] < 0.01 and np.max(jaw) > 0.65:
            grasp[np.flatnonzero(jaw > 0.65)[0] :] = False
            self.empty = True
        elif jaw[-1] > 0.8:
            self.empty = False
        if grasp.any():
            self.pose[:2] = self.goal
        x[:, 6:13] = self.pose
        x[grasp, 5] = 0.28
        x[grasp, 8] += 0.04
        x[grasp, 19:21] = 2.0
        if self.jitter and len(x) > 12 and np.max(jaw) < 0.01:
            x[-10, 5] += 0.24
            self.jitter = False
        return x

    def wrist(self, q, pose, goal):
        return np.full((3, 4, 3), int(q[0] * 30 + 128) + self.corrupt, np.uint8)

    def predict(self, views):
        n = len(views)
        sha = hashlib.sha256(np.stack([rgb for q, rgb in views]).tobytes()).hexdigest()
        if n < self.count:
            return dict(error="yolo_missing", rgb_sha256=sha)
        xy = self.goal if self.review and not self.first else [0.19, 0.03]
        self.first = False
        obs = dict(
            xy=xy,
            goal=self.goal,
            inliers=4,
            white_mm2=6300.0,
            side_score=0.98,
            yolo_conf=0.89,
            frame=0,
            goal_frame=n - 1,
            yolo_frame=1,
            yolo_bbox=[60, 90, 120, 140],
        )
        keys = np.tile(stations()[-1], (8, 1))
        keys[:, 5] = [1.15, 1.15, 0.0, 0.0, 0.0, 0.0, 1.15, 1.15]
        return dict(estimate=obs, actions=keys.tolist(), rgb_sha256=sha)


class TestOnlineVideo(unittest.TestCase):
    def build(self, count, pulse="none", review=False, full_scan=False, jitter=False):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        folder = Path(temp.name)
        options = SimpleNamespace(
            checkpoint="key4", attempts=2, full_scan=full_scan, scale=1.0, pulse=pulse
        )
        sim = Synthetic(count, review, jitter)
        case = dict(id="synthetic", yaw=0.1, start=[0.19, 0.03], goal=[0.29, 0.12])
        row = episode(sim, sim, sim, case, folder, options, False)
        run = dict(args=vars(options), cases=[case])
        clip = OnlineReplay(folder, run, 0, row)
        clip.verify_observations(sim)
        return clip, sim

    def test_query_timestamps(self):
        for n in (3, 6, 9):
            with self.subTest(n=n):
                clip, sim = self.build(n)
                queries = clip.feedback.scans[0]["queries"]
                self.assertEqual([item["count"] for item in queries], list(range(3, n + 1, 3)))
                self.assertEqual([item["tick"] for item in queries], clip.search[2::3].tolist())
                self.assertEqual(clip.feedback.eval_from, clip.search[-1])
                self.assertEqual(list(clip.detections), [clip.search[1] - 1])
                marked = clip.search[1] - 1
                self.assertIn(
                    f"после {n}-й станции", clip.feedback.label(clip.stage(marked), marked)[3]
                )
                samples = clip.sequence(10, 6.0)
                self.assertTrue(set(clip.search - 1).issubset(samples))
                self.assertTrue(np.all(np.diff(samples) >= 0))
                stage = dict(clip.info(), sample_ticks=(samples + 1).tolist(), frame_start=50)
                attach_times(stage)
                json.dumps(stage, allow_nan=False)
                for q in queries:
                    tick = q["tick"] - 1
                    self.assertEqual(samples[q["frame"] - 50], tick)
                    self.assertIn(
                        f"{q['count']} / {n}", clip.feedback.label(clip.stage(tick), tick)[1]
                    )
                sim.corrupt = 1
                with self.assertRaises(AssertionError):
                    clip.verify_observations(sim)

    def test_full_and_missing(self):
        full, _ = self.build(3, full_scan=True)
        self.assertEqual(len(full.feedback.query_ticks), 1)
        self.assertEqual(len(full.search), 9)
        miss, _ = self.build(10)
        self.assertEqual(miss.result["outcome"], "no_search")
        self.assertIsNone(miss.feedback.eval_from)
        self.assertTrue(miss.feedback.returned)

    def test_regrasp(self):
        for pulse in ("lift", "transfer", "late", "lower"):
            with self.subTest(pulse=pulse):
                clip, _ = self.build(6, pulse)
                fb = clip.feedback
                self.assertEqual([a["stations"] for a in fb.scans], [6, 9])
                self.assertEqual(len(fb.attempts), 2)
                self.assertEqual(len(clip.search), 15)
                self.assertEqual(list(clip.detections), [clip.search[1] - 1, clip.search[7] - 1])
                self.assertTrue(fb.recovered)
                self.assertEqual(fb.eval_from, clip.search[-1])
                self.assertTrue(set(fb.interesting.values()).issubset(clip.sequence(8, 5.0)))
                opened = fb.interesting["open"]
                self.assertEqual(
                    fb.label(clip.stage(opened), opened)[1], "Принудительное раскрытие"
                )
                self.assertIn("loss", fb.interesting)
                self.assertIn("regrasp", fb.interesting)

    def test_late_review_without_second_pick(self):
        clip, _ = self.build(3, pulse="lower", review=True)
        fb = clip.feedback
        self.assertTrue(fb.review)
        self.assertFalse(fb.recovered)
        self.assertEqual(len(fb.attempts), 1)
        self.assertEqual(len(fb.scans), 2)
        self.assertEqual(fb.eval_from, clip.search[2])
        self.assertEqual(fb.scans[-1]["reason"], "reobserved_on_target")
        label = fb.label(clip.stage(clip.length - 1), clip.length - 1)
        self.assertEqual(label[1], "Без перезахвата")
        self.assertTrue(fb.returned)
        self.assertTrue(clip.row["completed"])

    def test_last_moment_pulse(self):
        # Импульс до самого конца lower способен имитировать остаточный угол.
        # Повтор следует показывать только при наличии реального второго обзора.
        clip, _ = self.build(3, pulse="release", review=True)
        fb = clip.feedback
        self.assertTrue(clip.row["stress"]["physical_loss"])
        self.assertIn("loss", fb.interesting)
        self.assertFalse(fb.recovered)
        self.assertEqual(len(fb.attempts), 1)
        self.assertEqual(len(fb.scans), clip.row["scans"])
        self.assertTrue(fb.review)
        self.assertEqual(len(fb.scans), 2)
        self.assertTrue(fb.confirm_ticks)
        tick = max(fb.confirm_ticks)
        self.assertFalse(fb.confirm_ticks[tick]["held"])
        self.assertIn("не подтверждено", fb.label(clip.stage(tick), tick)[3])

    def test_confirmation_does_not_imply_loss(self):
        clip, _ = self.build(6, jitter=True)
        fb = clip.feedback
        self.assertEqual(len(fb.confirm_ticks), 1)
        tick = next(iter(fb.confirm_ticks))
        self.assertTrue(fb.confirm_ticks[tick]["held"])
        self.assertEqual(fb.events[clip.stage(tick)]["phase"], "confirm_lift")
        self.assertEqual(len(fb.scans), 1)
        self.assertFalse(fb.stress)
        part = dict(clip.info(), sample_ticks=(clip.sequence(10, 3.0) + 1).tolist(), frame_start=20)
        attach_times(part)
        check = part["online"]["scans"][0]["confirmations"][0]
        self.assertEqual(part["sample_ticks"][check["frame"] - 20], tick + 1)


if __name__ == "__main__":
    unittest.main()
