"""Проверки просмотрщика физики без открытия портов, драйвера или запуска Kit."""

from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch
import tkinter as tk
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import simv4_review as r


class Frames(unittest.TestCase):
    def test_segments(self):
        self.assertEqual(r.runs([1, 1, 0, 1, 0, 1, 1]), [(0, 2), (3, 4), (5, 7)])
        self.assertEqual(r.runs([0, 0]), [])
        self.assertEqual(r.runs([]), [])

    def test_join_scans(self):
        a = [
            dict(phase=k, begin=i * 4, end=i * 4 + 4)
            for i, k in enumerate(["scan", "scan", "lift", "transfer", "home"])
        ]
        self.assertEqual(
            r.intervals(a)[0],
            [("scan", 0, 8), ("lift", 8, 12), ("transfer", 12, 16), ("home", 16, 20)],
        )
        a[-1]["begin"] += 1
        with self.assertRaises(ValueError):
            r.intervals(a)

    def test_clock(self):
        _, idx = r.scan_motion(r.stations())
        a = [dict(name="scan", begin=0, end=int(idx[-1]))]
        k = int(idx[-1])
        for i in range(45):
            a.append(dict(name="predict", begin=k + 10 * i, end=k + 10 * i + 10))
        phases, snap, infer = r.intervals(a)
        self.assertEqual(len(snap), 9)
        self.assertEqual(len(infer), 45)
        self.assertEqual(infer[0], snap[-1])
        self.assertEqual(infer[-1], k + 439)
        self.assertEqual([v[0] for v in phases], ["scan", *r.PHASES])

    def test_bad_name(self):
        for name in ("..", r"C:\output", "fo/o", r"foo\..\bad", "", "a.json"):
            with self.assertRaises(ValueError):
                r.find_run(name)

    def test_short_scan(self):
        _, idx = r.scan_motion(r.stations())
        a, b = map(int, (idx[2], idx[5]))
        events = [
            dict(name="scan", begin=0, end=a),
            dict(name="scan", begin=a, end=b),
            dict(name="bridge", begin=b, end=b + 24),
            dict(name="predict", begin=b + 24, end=b + 34),
        ]
        with self.assertRaises(ValueError):
            r.intervals(events)
        phases, obs, queries = r.intervals(events, early=True)
        self.assertEqual(obs, (idx[:6] - 1).tolist())
        self.assertEqual(phases[0], ("scan", 0, b))
        self.assertEqual(queries, [b + 23])
        events[0]["end"] = events[1]["begin"] = a + 1
        with self.assertRaises(ValueError):
            r.intervals(events, early=True)

    def test_record(self):
        name = "live-final-transfer"
        if not (r.OUT / name / "test_anywhere-091000.npz").exists():
            self.skipTest("Трек не поставляется")
        a = r.read_record(name, 0)
        self.assertEqual(a.case["id"], "test_anywhere-091000")
        self.assertEqual(a.n, a.row["total_steps"])
        self.assertEqual(len(a.frames), a.row["scan_views"] + 9)
        self.assertEqual(a.events[-1][0], "home")
        self.assertEqual(a.index, 0)
        self.assertTrue(a.both.any())
        self.assertGreater(float(a.height.max()), 20.0)
        self.assertIsNotNone(a.sha)
        b = r.read_record(name, a.case["id"])
        np.testing.assert_array_equal(a.measured, b.measured)
        for index in ("-1", "49", "bad-id"):
            with self.assertRaises(ValueError):
                r.find_run(name, index)

    def test_corrupt_input(self):
        rec = SimpleNamespace(
            row={"decisions": [dict(prediction={"rgb_sha256": "x"}, stations=1)]},
            frames={3: 0},
            calls={},
        )
        cam = r.Cameras.__new__(r.Cameras)
        cam.record = rec
        with patch.object(cam, "frames", return_value=(None, np.zeros((2, 3), dtype="u1"))):
            with self.assertRaises(ValueError):
                cam.verify()
            rec.row["decisions"][0]["prediction"]["rgb_sha256"] = r.hashlib.sha256(
                bytes(6)
            ).hexdigest()
            self.assertEqual(cam.verify(), 1)


class Window(unittest.TestCase):
    def test_cursor(self):
        try:
            root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(str(exc))
        root.withdraw()
        self.addCleanup(root.destroy)
        n = 100
        data = SimpleNamespace(
            case={"id": "dev-000000"},
            row={"outcome": "full", "success": True, "returned": True},
            measured=np.zeros((n, 21)),
            height=np.arange(n),
            both=np.arange(n) < 50,
            n=n,
            centers=np.zeros((n, 2)),
            goal=np.asarray([0.2, 0]),
            frames={4: 0},
            calls={44: 0},
            events=[("scan", 0, 40), ("lift", 40, 60), ("transfer", 60, n)],
            phase_ends=[40, 60, n],
        )

        def frames(i, top=False):
            return (
                np.zeros((90, 120, 3), np.uint8),
                np.zeros((90, 120, 3), np.uint8),
            )

        win = r.Review(root, data, SimpleNamespace(frames=frames))
        win.jump(4)
        self.assertIn("снимок", win.sensor_label.cget("text"))
        win.jump(44)
        self.assertIn("прогноз", win.sensor_label.cget("text"))
        win.step(1)
        self.assertEqual(win.i, 60)
        win.step(-1)
        self.assertEqual(win.i, 40)
        win.seek(SimpleNamespace(x=-8))
        self.assertEqual(win.i, 0)
        win.seek(SimpleNamespace(x=3400))
        self.assertEqual(win.i, n - 1)
        win.toggle()
        self.assertTrue(win.playing)
        win.pause()
        win.switch()
        self.assertTrue(win.top)
        win.speed()
        self.assertEqual(win.rate, 2.0)
        win.jump(-3)
        self.assertEqual(win.i, 0)
        root.update_idletasks()
        self.assertLess(root.winfo_reqwidth(), 1220)


if __name__ == "__main__":
    unittest.main()
