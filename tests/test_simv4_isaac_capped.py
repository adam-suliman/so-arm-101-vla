"""Регрессии монитора и потокового NPZ на синтетических данных, без запуска Kit и GPU."""

import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock, Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from simv4_isaac_archive import guard

guard()
import numpy as np
import simv4_isaac_capped as m


def samples(values):
    return [dict(m.REQUIRED, commit=value) for value in values]


class TestCapped(unittest.TestCase):
    def setUp(self):
        guard()
        self.enterContext(patch.object(m.f, "stable", m.stable))
        self.enterContext(patch.object(m.f, "NEED", m.REQUIRED.copy()))

    def tearDown(self):
        guard()

    def test_stability(self):
        self.assertTrue(m.stable(samples([7520] * 7 + [7584])))
        self.assertFalse(m.stable(samples([7520] * 7 + [7585])))
        self.assertTrue(m.stable(samples([7600] * 4 + [7750])))
        self.assertFalse(m.stable(samples([7600] * 4 + [7751])))
        self.assertFalse(m.stable(samples([7519] * 8)))
        self.assertFalse(m.stable(samples([7520] * 7)))
        self.assertFalse(m.stable(samples([7600] * 4)))
        self.assertFalse(m.stable([dict(m.REQUIRED, vram=5949)] * 8))
        self.assertEqual(m.reserve(samples([7520] * 8))["max_job_mib"], 5270)
        self.assertEqual(m.reserve(samples([7613] * 5))["max_job_mib"], 5363)
        self.assertEqual(m.reserve(samples([9000] * 5))["max_job_mib"], 5500)

    def test_sliding_window(self):
        source = samples([7525, 7518] + [7526] * 8)
        with (
            patch.object(m.c, "free", side_effect=source),
            patch.object(m.time, "sleep"),
            patch("builtins.print"),
        ):
            self.assertEqual(m.preflight(), source[-8:])

    def test_guard_thresholds(self):
        for value in (2251, 2250, 2249, 1900, 1899):
            proc, done = Mock(), Mock()
            proc.poll.side_effect = [None, 0]
            done.is_set.return_value = False
            with (
                patch.object(m.c, "emergency_stop", return_value=777) as kill,
                patch.object(m.f, "save") as save,
                patch.object(m.f, "memory", return_value=(value, 8000)),
            ):
                m.f.guard(proc, MagicMock(), done)
                self.assertEqual(save.call_args.args[1]["minimum"], value)
                self.assertEqual(save.call_args.args[1]["stop"] == "commit", value < m.f.SOFT)
                self.assertEqual(kill.called, value < m.f.HARD)

    def test_stream(self):
        data = io.BytesIO()
        target = MagicMock()
        target.__truediv__.return_value = data
        q = np.arange(54, dtype=np.float32).reshape(9, 6)
        poses = np.ones((9, 7))
        stage = Mock()
        stage.count = 0

        def image(hold):
            stage.count += 1
            self.assertEqual(hold, 24 if stage.count == 1 else 5)
            image = np.full((480, 640, 3), stage.count, "u1")
            image[1, 1] = 0
            return image, "RGBA8_UNORM"

        stage.image.side_effect = image
        with (
            patch.object(m.c, "load_views", return_value=(q, poses)),
            patch.object(m.f, "ensure_budget"),
            patch.object(m, "file_sha", return_value="mock"),
            patch("builtins.print"),
        ):
            row = m.stream_views(
                stage, target, {"warmup": 24, "hold": 5}, {"id": "artificial", "goal": (0, 0)}, True
            )
        data.seek(0)
        with np.load(data, allow_pickle=False) as arr:
            self.assertEqual(set(arr.files), {"q_rad", "rgb"})
            x = arr["rgb"]
            self.assertEqual(x.shape, (9, 480, 640, 3))
            self.assertEqual(x.dtype, np.uint8)
            self.assertEqual(m.c.digest(x), row["rgb_sha256"])
            self.assertEqual([m.c.digest(im) for im in x], row["frame_sha256"])
            np.testing.assert_array_equal(arr["q_rad"], q)

    def test_missing_event(self):
        s = m.reserve(samples([7520] * 8))
        cap = s["max_job_mib"] * m.f.MIB
        ids = [f"synthetic-{i}" for i in range(m.N)]
        names = (
            ["attached", "boot", "usd", "texture_created", "first_drawable"]
            + ["aov_readback"] * 144
            + ["scene_saved_" + uid for uid in ids]
            + ["saved"]
        )
        journal = [
            dict(event=key, commit=2300, peak_job=cap - 1000, job_limit=cap) for key in names
        ]
        records = dict(
            gate=s,
            limit=dict(job_limit=cap),
            reserve=s,
            guard=dict(soft=2250, hard=1900, minimum=2300, stop=None, killed=None, peak_gap_ms=20),
            result=dict(
                peak_job=cap - 1000,
                peak_process=cap - 1000,
                job_limit=cap,
                episodes=[dict(id=uid) for uid in ids],
            ),
            resources=dict(engine=dict(compiler_limit_confirmed=True, registry_mismatch=[])),
        )

        def encode():
            return "\n".join(map(json.dumps, journal)).encode("utf8")

        with (
            patch.object(m, "file_sha", return_value="dummy"),
            patch.object(m, "read", side_effect=lambda d: records[d.stem]),
            patch.object(Path, "read_bytes", side_effect=encode),
            patch.object(Path, "exists", return_value=False),
        ):
            report = m.safety_audit(Path("synthetic"))
            self.assertEqual(report["readbacks"], 144)
            self.assertEqual(report["limit_mib"], 5270)
            journal.pop()
            self.assertRaises(ValueError, m.safety_audit, Path("synthetic"))


if __name__ == "__main__":
    unittest.main()
