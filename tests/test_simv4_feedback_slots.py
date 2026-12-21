"""Парный тест RGB без Torch, Kit, запуска модели и записи файлов."""

from __future__ import annotations
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import simv4_feedback_slots as f
import simv4_feedback_slots_audit as review
from src.simv4_slot_clock import reference


class Sim:
    def reset(self, pose, home, goal):
        self.pose = pose
        return np.r_[home, pose, np.zeros(8)].astype("f")

    def step(self, cmd):
        x = np.pad(cmd, ((0, 0), (0, 15)))
        x[:, 6:13] = self.pose
        return x


class Camera:
    def __init__(self):
        self.index = 0

    def wrist(self, q, pose, goal):
        self.index += 1
        return np.full((1, 1, 3), self.index, "uint8")


class Client:
    def __init__(self, miss=False):
        self.sent = []
        self.miss = miss

    def step(self, frames):
        raw = f.sha(np.stack([im for q, im in frames]))
        if len(frames) == 9:
            if self.miss:
                return dict(error="rabbit_missing", rgb_sha256=raw)
            loc = dict(xy=[0.22, 0.09], goal=[0.18, -0.09], angle=0.5)
            self.features = f.h.observed_features(loc)
            return dict(estimate=loc, features=self.features.tolist(), rgb_sha256=raw)
        tick = len(self.sent) * 10
        q, image = frames[0]
        self.sent.append((q.copy(), int(image[0, 0, 0])))
        cmd = np.tile(f.h.stations()[-1], (50, 1))
        cmd[:, 0] += float(image[0, 0, 0]) * 0.005
        x = review.state(q.astype(float), self.features, tick)
        return dict(
            tick=tick,
            initial_sha=f.sha(reference(x, tick, "phase", 1.0)),
            rgb_sha256=raw,
            actions=cmd.tolist(),
            forecast=cmd.tolist(),
        )


class Memory:
    def __truediv__(self, name):
        return self

    def open(self, mode):
        assert mode == "rb"
        return io.BytesIO(self.content)


def replay(branch, case, miss=False):
    np_save = np.savez
    np_load = np.load

    def write(item, **data):
        buffer = io.BytesIO()
        np_save(buffer, **data)
        item.content = buffer.getvalue()

    def read(item, **args):
        return np_load(item.open("rb"), **args)

    a = f.options(branch)
    client = Client(miss)
    sensor = f.Input(client, branch)
    root = Memory()
    with patch.object(np, "savez", write), patch.object(np, "load", read):
        row = f.h.rollout(Sim(), case, a, Camera(), sensor, root)
        row.update(observations=sensor.frames, forecast_sha=sensor.forecast_sha)
        row = json.loads(json.dumps(row, allow_nan=False))
        checked = review.confirm(root, case, row, a, Camera(), dict(clock="phase", hint=1.0))
    return checked, client.sent


class FeedbackTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.case = f.scenes()[0]

    def test_design(self):
        seq = f.scenes()
        self.assertEqual([r["seed"] for r in seq], list(range(195800000, 195800064)))
        self.assertEqual(len(set((r["cell"], r["sector"]) for r in seq)), 64)
        self.assertEqual(len(set(tuple(r["goal"]) for r in seq)), 64)
        self.assertTrue(
            all(np.linalg.norm(np.subtract(r["start"], r["goal"])) >= 0.140 for r in seq)
        )

    def test_checkpoint_mask(self):
        self.assertEqual(f.projection()["nonzero_by_column"][:6], [0] * 6)
        with self.assertRaises(AssertionError):
            f.mask(np.ones((960, 32)))
        self.assertNotIn("torch", sys.modules)

    def test_pair_controls(self):
        a, fresh = replay("fresh", self.case)
        b, frozen = replay("frozen", self.case)
        result = review.pair(self.case, a, b)
        self.assertTrue(result["matched"])
        self.assertEqual([p for _, p in fresh], list(range(10, 55)))
        self.assertEqual([p for _, p in frozen], [10] * 45)
        self.assertEqual(result["replaced"], 44)
        self.assertEqual(result["changed_rgb"], 44)
        self.assertGreater(result["t10_forecast_max_deg"], 0)
        self.assertGreater(result["command_mae_deg"], 0)
        for i, (q, _) in enumerate(frozen):
            np.testing.assert_array_equal(q, b["track"][b["row"]["eval_from"] + 10 * i - 1, :6])
        self.assertFalse(np.array_equal(frozen[-1][0], fresh[-1][0]))
        self.assertTrue(review.channels(a) == review.channels(b))
        summary = review.summarize([result])
        self.assertEqual(summary["eligible"], 1)
        self.assertIn("RGB", review.markdown(summary))

    def test_invalid_pair(self):
        a, _ = replay("fresh", self.case)
        b, _ = replay("frozen", self.case)
        j = a["row"]["eval_from"]
        b["initial"][0] = np.nextafter(b["initial"][0], np.float32(1.0))
        b["track"][j + 9, 5] += 0.01
        b["commands"][j + 1, 0] += 0.01
        b["pred"][0, -1, 5] += 1e-5
        b["row"]["observations"][0]["raw"] = "different"
        result = review.pair(self.case, a, b)
        for key in (
            "initial",
            "scan_9",
            "first_forecast",
            "first_ten",
            "first_ten_q6",
            "first_ten_physics",
        ):
            self.assertFalse(result["match_" + key])
        self.assertFalse(result["matched"])
        self.assertEqual(review.summarize([result])["eligible"], 0)

    def test_unseen_kept(self):
        a, _ = replay("fresh", self.case, True)
        b, _ = replay("frozen", self.case, True)
        row = review.pair(self.case, a, b)
        summary = review.summarize([row])
        self.assertTrue(row["matched"])
        self.assertFalse(row["exposed"])
        self.assertEqual(summary["n"], 1)
        self.assertEqual(summary["outcomes"]["completed"]["neither"], 1)
        self.assertEqual(summary["ticks"], 0)


if __name__ == "__main__":
    unittest.main()
