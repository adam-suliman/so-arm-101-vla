"""Проверки времени, имитации камеры и целостности adaptive-1 без рендера и весов."""

from pathlib import Path
import contextlib
import io
import json
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve()
sys.path[:0] = [str(HERE.parents[1] / "scripts"), str(HERE.parent)]
import simv4_adaptive_video as movie
from simv4_adaptive_video import Cameras, Adaptive, Clock, schedule, calibration_at, hash_images, v
from simv4_online_run import episode
from simv4_tumble import release_pose, describe
from test_simv4_online_video import Synthetic
from src.simv4_appearance import PerturbedRenderer, sample
from src.simv4_wrist import stations
import numpy as np


class Frames(Synthetic):
    """Значения кодируют индекс шума. Никаких вызовов рендера."""

    def __init__(self, count, review, altered, balance):
        super().__init__(count, review, False)
        self.altered, self.balance = altered, balance
        self.counter = 0
        self.calls = []

    def wrist(self, q, pose, goal, *, frame_id=None):
        if self.altered and frame_id is None:
            frame_id = self.counter
            self.counter += 1
        self.calls.append(frame_id)
        value = super().wrist(q, pose, goal)
        if self.balance:
            value = np.tile(value, (160, 160, 1))
        if frame_id is not None:
            value[0, 0, 0] = int(frame_id) % 251
        return value

    def preview(self, *args):
        raise AssertionError("Вызван рендер")

    def predict(self, frames):
        reply = super().predict(frames)
        if self.altered:
            reply["selfcal"] = dict(
                applied=len(frames) >= self.count, shift_mm=0.89, rotation_deg=0.21
            )
        if self.balance:
            from src.simv4_balance import apply

            reply["processed_sha256"] = hash_images(apply(frames))
        return reply


class TestAdaptiveVideo(unittest.TestCase):
    args = SimpleNamespace(fps=16, speed=2.0, highlight=0.85, hold=2.0)

    def setup_run(
        self,
        count=6,
        pulse="none",
        review=False,
        altered=True,
        balance=False,
        drop=True,
        outside=False,
    ):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        folder = Path(temp.name)
        opt = SimpleNamespace(
            checkpoint="key4",
            attempts=2,
            full_scan=False,
            scale=1.0,
            pulse=pulse,
            engine="cal",
            effect="combined" if altered else "clean",
            level="strong",
        )
        sim = Frames(count, review, altered, balance)
        case = dict(id="synthetic", yaw=0.1, start=[0.19, 0.03], goal=[0.29, 0.12], seed=3141)
        row = episode(sim, sim, sim, case, folder, opt, False)
        run = dict(args=vars(opt), cases=[case])
        policy = dict(
            checkpoint="key4", views=stations().tolist(), sha256="synthetic", engine="cal"
        )
        if drop:
            case.update(quaternion_wxyz=row["initial"][9:13], clearance_m=0.026)
            pose = release_pose(case)
            trace = np.tile(row["initial"], (45, 1))
            trace[:7, 8] += np.linspace(0.025, 0.001, 7)
            trace[:7, 15] = -0.1
            if outside:
                trace[:, 6] = 1.0
                np.savez(folder / "synthetic.npz", reset=trace[-1])
                row = dict(track_sha256=v.digest(folder / "synthetic.npz"))
            row.update(describe(case, trace))
            path = folder / "drops" / "synthetic.npz"
            path.parent.mkdir()
            np.savez(path, pose=pose, track=trace)
            row["drop_sha256"] = v.digest(path)
        row["conditions"] = sample(3141, level="strong").as_dict() if altered else {}
        scene = Adaptive(folder, run, policy, 0, row)
        with patch.object(movie, "PerturbedRenderer", return_value=sim) as constructor:
            cam = Cameras(sim, scene)
            self.assertEqual(constructor.call_count, int(altered))
        return scene, cam, sim, folder, run, policy

    def test_clock(self):
        t = Clock.make([1, 5, 6], 9)
        self.assertEqual([t.motion(k) for k in (0, 4, 5, 4)], [0, 1, 2, 1])
        self.assertEqual(t.motion(8), movie.MOVEMENT + 8)
        self.assertEqual(t.drop(8), movie.DROP + 8)
        for marks in ([0], [3, 3], [5, 2], [10], [1.5]):
            with self.assertRaises(ValueError):
                Clock.make(marks, 9)
        with self.assertRaises(ValueError):
            Clock.make(np.array([5, 4], dtype=np.uint32), 9)
        for bad in (-1, 9, 1.7):
            with self.assertRaises(ValueError):
                t.motion(bad)

    def test_timing(self):
        for n in (3, 6, 9):
            with self.subTest(stations=n):
                scene, cam, sim, *_ = self.setup_run(n)
                cam.verify()
                step = schedule(scene, self.args, serial=79)
                original = json.dumps(step, allow_nan=False)
                schedule(scene, self.args, serial=0)
                self.assertEqual(original, json.dumps(step, allow_nan=False))
                self.assertEqual(step["episode_start"], 79)
                self.assertEqual(step["frame_start"], 79 + len(step["drop_ticks"]))
                self.assertEqual(step["frame_end_exclusive"] - step["summary_start"], 32)
                self.assertAlmostEqual(step["drop"]["clearance_mm"], 26.0)
                self.assertEqual(step["drop_ticks"][-1], 45)
                self.assertTrue(set(range(9)).issubset(step["drop_ticks"]))
                self.assertEqual(step["observation_frame_ids"], list(range(n)))
                fb = scene.ep.feedback
                self.assertEqual(len(fb.scans), 1)
                for q in step["online"]["scans"][0]["queries"]:
                    self.assertEqual(
                        step["sample_ticks"][q["frame"] - step["frame_start"]], q["tick"]
                    )
                    self.assertIsNone(calibration_at(fb, q["tick"] - 2))
                    self.assertEqual(bool(calibration_at(fb, q["tick"] - 1)), q["count"] == n)
                self.assertTrue(calibration_at(fb, scene.ep.length - 1)["applied"])

    def test_regrasp_random_access(self):
        scene, cam, sim, *_ = self.setup_run(pulse="transfer")
        fb = scene.ep.feedback
        self.assertTrue(fb.recovered)
        self.assertEqual([s["stations"] for s in fb.scans], [6, 9])
        self.assertIsNone(calibration_at(fb, fb.scans[1]["begin"]))
        self.assertEqual(sim.counter, 15)
        cam.verify()
        self.assertEqual(sim.calls[-15:], list(range(15)))
        for at in (14, 1, 14, 7, 0):
            tick = int(scene.ep.search[at]) - 1
            state = scene.ep.track[tick]
            image = cam.frame(tick).wrist(state[:6], state[6:13], scene.goal)
            self.assertEqual(image[0, 0, 0], at)
        first = scene.drop.track[0]
        cam.frame(0, drop=True).wrist(first[:6], first[6:13], scene.goal)
        self.assertEqual(sim.calls[-1], movie.DROP)
        cam.frame(scene.ep.length - 1).wrist(first[:6], first[6:13], scene.goal)
        self.assertEqual(sim.calls[-1], movie.MOVEMENT + scene.ep.length - 1)
        self.assertEqual(sim.counter, 15)
        step = schedule(scene, self.args)
        self.assertEqual(len(step["detections"]), 2)
        for key in ("open", "loss", "regrasp"):
            self.assertIn(fb.interesting[key] + 1, step["sample_ticks"])
        sim.corrupt = 1
        with self.assertRaisesRegex(ValueError, "Кадр станции"):
            cam.frame(tick).wrist(state[:6], state[6:13], scene.goal)
        sim.corrupt = 0
        fb.scans[1]["queries"][0]["rgb_sha256"] = "corrupt"
        with self.assertRaisesRegex(ValueError, "исходные RGB"):
            cam.verify()
        self.assertEqual(cam.verified, {})

    def test_processed_hash(self):
        scene, cam, *_ = self.setup_run(3, balance=True)
        cam.verify()
        scene.ep.feedback.scans[0]["queries"][0]["processed_sha256"] = "corrupt"
        with self.assertRaisesRegex(ValueError, "скорректированные RGB"):
            cam.verify()

    def test_sensor_noise_without_geometry(self):
        # Настоящие фотометрия, счётчик и преобразование калибровки, но входом служит
        # плоское число. Здесь нет робота, сцены, загрузки растеризатора и модели.
        scene, _, sim, folder, run, policy = self.setup_run(3, drop=False)
        base = SimpleNamespace(
            _offset=np.eye(4),
            _mesh_scratch=np.zeros((3, 4), np.float32),
            wrist=lambda *_: np.full((480, 640, 3), 121, np.uint8),
            preview=sim.preview,
        )
        sim.first = True
        stream = PerturbedRenderer(base, scene.conditions)
        row = episode(sim, stream, sim, scene.case, folder, SimpleNamespace(**run["args"]), False)
        row["conditions"] = scene.conditions
        updated = Adaptive(folder, run, policy, 0, row)
        cam = Cameras(base, updated)
        self.assertEqual(stream.next_frame, 3)
        cam.verify()
        tick = int(updated.ep.search[2]) - 1
        state = updated.ep.track[tick]

        def frame(t, drop=False):
            return cam.frame(t, drop=drop).wrist(state[:6], state[6:13], updated.goal)

        exact = frame(tick)
        off = frame(0)
        self.assertNotIn(0, updated.clock.stations)
        self.assertFalse(np.array_equal(exact, off))
        self.assertFalse(np.array_equal(off, frame(0, True)))
        np.testing.assert_array_equal(exact, frame(tick))
        np.testing.assert_array_equal(off, frame(0))
        np.testing.assert_array_equal(base._offset, np.eye(4))
        self.assertEqual(cam.sensor.next_frame, 0)
        self.assertEqual(len(set(cam.verified.values())), 3)

    def test_clean_review_only(self):
        scene, cam, sim, *_ = self.setup_run(
            3, pulse="release", review=True, altered=False, drop=False
        )
        cam.verify()
        self.assertTrue(all(i is None for i in sim.calls))
        t = schedule(scene, self.args)
        self.assertEqual(t["drop_ticks"], [])
        self.assertEqual(t["episode_start"], t["frame_start"])
        self.assertTrue(t["online"]["reobserved_on_target"])
        self.assertIsNone(calibration_at(scene.ep.feedback, scene.ep.length - 1))

    def test_no_search(self):
        scene, cam, *_ = self.setup_run(10)
        cam.verify()
        t = schedule(scene, self.args)
        self.assertEqual(t["score"]["outcome"], "no_search")
        self.assertEqual(t["detections"], [])
        self.assertTrue(t["feedback"]["returned"])

    def test_reset_only(self):
        scene, cam, sim, folder, run, policy = self.setup_run(outside=True)
        cam.verify()
        t = schedule(scene, self.args)
        self.assertEqual(t["score"]["outcome"], "reset_outside")
        self.assertEqual(t["sample_ticks"], [])
        self.assertEqual(t["frame_start"], t["summary_start"])
        self.assertEqual(t["drop_ticks"][-1], 45)
        with self.assertRaisesRegex(ValueError, "хеш падения"):
            Adaptive(folder, run, policy, 0, dict(scene.row, drop_sha256="wrong"))

    def test_source(self):
        scene, cam, sim, folder, run, policy = self.setup_run()
        run.update(
            hz=movie.HZ,
            schema="adaptive-1",
            setup=movie.SETUP,
            cell=movie.CELL,
            hash=v.fingerprint(run["cases"]),
            files={"outputs/rabbit-sim-v4/key4/best.safetensors": "synthetic"},
        )
        log = folder / "episodes.jsonl"
        log.write_text(json.dumps(scene.row, allow_nan=False) + "\n", "utf8")
        for name, obj in (
            ("run", run),
            ("policy", policy),
            ("result", dict(rows_sha256=v.digest(log))),
        ):
            (folder / (name + ".json")).write_text(json.dumps(obj, allow_nan=False), "utf8")
        with patch.object(v, "RUNS", folder.parent):
            chosen = movie.source(folder.name, [0])
            self.assertEqual(next(iter(chosen)).uid, scene.uid)
            transport = folder / "transport.json"
            transport.write_text(json.dumps(dict(files="bad", logs=v.digest(log))), "utf8")
            with self.assertRaisesRegex(ValueError, "сервиса"):
                movie.source(folder.name, [0])
            transport.write_text(
                json.dumps(dict(files=v.digest(folder / "run.json"), logs=v.digest(log))), "utf8"
            )
            output = io.StringIO()
            cli = [
                "simv4_adaptive_video.py",
                "--run",
                folder.name,
                "--indices",
                "0",
                "--fps",
                "16",
                "--speed",
                "2",
                "--name",
                "unused",
                "--check-only",
            ]
            with (
                patch.object(sys, "argv", cli),
                patch.object(v, "Renderer", side_effect=AssertionError("рендер")),
            ):
                with contextlib.redirect_stdout(output):
                    movie.main()
            self.assertIn("CHECKED synthetic", output.getvalue())
            self.assertIn("rgb False", output.getvalue())
            with self.assertRaisesRegex(ValueError, "индекс"):
                movie.source(folder.name, [1])
            log.write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "исходный прогон"):
                movie.source(folder.name, [0])

    def test_parameter_validation(self):
        scene, cam, sim, folder, run, policy = self.setup_run()
        with self.assertRaisesRegex(ValueError, "Параметры камеры"):
            Adaptive(
                folder,
                run,
                policy,
                0,
                dict(scene.row, conditions=sample(3142, level="strong").as_dict()),
            )
        with self.assertRaisesRegex(ValueError, "длина сброса"):
            Adaptive(folder, run, policy, 0, dict(scene.row, drop_steps=44))


if __name__ == "__main__":
    unittest.main()
