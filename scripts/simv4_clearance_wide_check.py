"""Small, in-memory contract tests. No simulator, policy weights, physical robot or disk outputs."""

from __future__ import annotations

import hashlib
import io
import json
from types import SimpleNamespace
import unittest

import simv4_clearance_wide_plan as plan
import simv4_clearance_wide_track as trace
from src.simv4_features import observed_features
import numpy as np


class Archive(io.BytesIO):
    def open(self, mode="r", encoding=None):
        if mode == "r":
            return io.StringIO(self.getvalue().decode(encoding or "utf8"))
        if mode == "xb":
            assert not self.getvalue()
            return self
        assert mode == "rb"
        return io.BytesIO(self.getvalue())

    def close(self):
        self.seek(0)

    def read_bytes(self):
        return self.getvalue()

    def is_file(self):
        return bool(self.getvalue())


class Folder(dict):
    def __truediv__(self, name):
        archive = self.setdefault(name, Archive())
        if isinstance(archive, Archive):
            archive.seek(0)
        return archive


class Sensors:
    def reset(self, pose, home, goal):
        self.pose = pose
        self.issued = []
        return np.asarray([*home, *pose, *([0.0] * 8)], np.float32)

    def step(self, command):
        self.issued.append(command.copy())
        rows = np.zeros((len(command), 21), np.float32)
        rows[:, :6] = command
        rows[:, 6:13] = self.pose
        return rows


class Images:
    def wrist(self, q, pose, goal):
        return np.array(
            [np.frombuffer(hashlib.sha256(q.tobytes()).digest()[:3], np.uint8)[None, :]]
        )


class Answers:
    def __init__(self, miss):
        self.miss = miss

    def step(self, frames):
        sha = hashlib.sha256(np.stack([v for _, v in frames])).hexdigest()
        if len(frames) == 9:
            self.tick = 0
            if self.miss:
                return dict(error="yolo_missing", rgb_sha256=sha)
            estimate = dict(xy=[0.16, 0.01], angle=0.13, goal=[0.25, -0.08])
            return dict(
                rgb_sha256=sha, estimate=estimate, features=observed_features(estimate).tolist()
            )
        assert len(frames) == 1
        out = dict(rgb_sha256=sha, tick=self.tick, actions=np.zeros((50, 6)).tolist())
        out["forecast"] = out["actions"]
        self.tick += 10
        return out


class Wide(unittest.TestCase):
    def test_geometry(self):
        data = plan.plan()
        p = data["profiles"]
        self.assertEqual(p["angles"]["ends"], p["original"]["ends"])
        self.assertNotEqual(p["angles"]["scan_sha256"], p["shifted"]["scan_sha256"])
        for k, items in data["scenarios"].items():
            self.assertEqual(plan.COUNTS[k], len(items))
            for r in items:
                x = plan.placed(r, "shifted")
                self.assertEqual(x["yaw"], r["yaw"])
                np.testing.assert_allclose(
                    np.subtract(x["start"], r["start"]),
                    plan.LAYOUTS["shifted"],
                    rtol=0.0,
                    atol=1.0e-14,
                )

    def test_custom(self):
        name = plan.CUSTOM + "20261220-061540-f227"
        for point in (
            [270.0, 35.0, 15.0, 340.0, 190.7909],
            [270.0, 35.0, 15.0, 120.0, -149.2091],
            [150.0, 0.0, 0.0, 150.0, 0.0],
        ):
            item = plan.custom(name, 8, 1, point)
            self.assertEqual(item["cases"][0]["start"], (np.asarray(point[:2]) * 0.001).tolist())
        for point in (
            [270.0, 35.0, 15.0, 340.01, 190.7909],
            [60.0, 0.0, 0.0, 160.0, 0.0],
            [150.0, 0.0, 0.0, 160.0, float("nan")],
        ):
            with self.assertRaises(ValueError):
                plan.custom(name, 8, 1, point)
        with self.assertRaises(ValueError):
            plan.custom("../../invalid", 8, 1, None)
        x = plan.custom(name, 8, 4, None)
        y = plan.custom(name, 9, 1, None)
        self.assertEqual(x["cases"][1], y["cases"][0])

    def test_feedback(self):
        for miss, attempts in ((True, 2), (False, 1), (False, 2)):
            for profile in plan.PROFILES:
                with self.subTest(profile=profile, miss=miss, attempts=attempts):
                    self.roundtrip(profile, miss, attempts)

    def test_video_timeline(self):
        import simv4_clearance_video as video

        folder = Folder()
        args = SimpleNamespace(profile="angles", layout="shifted", attempts=2)
        case = plan.placed(plan.generated(5, "synthetic", 1), "shifted")
        spec = dict(route=plan.route_info(args.profile), args=vars(args), cases=[case])
        (folder / "run.json").write(json.dumps(spec).encode())
        row = trace.rollout(Sensors(), case, args, Images(), Answers(False), folder)
        folder["contacts"] = Folder()
        path = folder / "contacts" / (case["id"] + ".npy")
        points = np.array([[121.0, 1.0, 2.0, 2.0, 0.1, 0.09, -0.002, 0.071, 0.002, 0.748]])
        np.save(path, points, allow_pickle=False)
        row["contact_sha"] = plan.digest(path)
        (folder / "episodes.jsonl").write(json.dumps(row).encode())
        selected = video.Selected(folder, spec, args, args.profile, [0])
        (episode,) = selected
        episode.verify_observations(Images())
        ticks = episode.sequence(16, 2.0)
        self.assertIn(30, ticks)
        self.assertEqual(episode.info()["shoulder"]["peak"], 30)
        self.assertEqual(episode.feedback.label(0, 30)[3], "Касание плечом")
        self.assertEqual(len(episode.feedback.scans), 2)
        self.assertTrue(set(sum(episode.feedback.scans, [])) <= set(ticks))
        self.assertTrue({v["input_tick"] for v in episode.feedback.queries} <= set(ticks))
        for indices in ([], [-1], [1], [0, 0]):
            with self.assertRaises(ValueError):
                video.Selected(folder, spec, args, args.profile, indices)

    def roundtrip(self, profile, miss, attempts):
        from simv4_clearance_wide import checked_messages

        folder = Folder()
        args = SimpleNamespace(profile=profile, attempts=attempts)
        case = plan.placed(plan.generated(1, "unit", 7), plan.PROFILES[profile])
        (folder / "run.json").write(json.dumps(dict(route=plan.route_info(profile))).encode())
        sim = Sensors()
        row = trace.rollout(sim, case, args, Images(), Answers(miss), folder)
        messages = dict(args=dict(windows=1), route=plan.route_info(profile), cases=[case])
        (folder / "episodes.jsonl").write(json.dumps(row).encode())
        checked_messages(folder, messages)
        self.assertEqual(row["scans"], 1 if miss else attempts)
        self.assertEqual(row["outcome"], "no_search" if miss else "no_contact")
        record = folder / (case["id"] + ".npz")
        with np.load(record, allow_pickle=False) as arr:
            np.testing.assert_array_equal(arr["commands"], np.vstack(sim.issued))
            expected = plan.routine(profile)[1]
            for block in row["events"]:
                if block["name"] == "scan":
                    np.testing.assert_array_equal(
                        arr["commands"][block["begin"] : block["end"]], expected
                    )
        n = trace.replay(folder, case, row, Images(), args)
        self.assertEqual(n, row["scans"] * 9 + row["n_actions"])
        row["decisions"][0]["scan"]["rgb_sha256"] = "0" * 64
        with self.assertRaises(AssertionError):
            trace.replay(folder, case, row, Images(), args)

    def test_changed_scan_rejected(self):
        args = SimpleNamespace(profile="angles", attempts=1)
        folder = Folder()
        case = plan.placed(plan.generated(11, "unit", 3), "shifted")
        (folder / "run.json").write(json.dumps(dict(route=plan.route_info("angles"))).encode())
        row = trace.rollout(Sensors(), case, args, Images(), Answers(True), folder)
        filename = case["id"] + ".npz"
        with np.load(folder / filename, allow_pickle=False) as src:
            values = {k: src[k] for k in src.files}
        values["commands"][66, 0] += np.float32(0.01)
        folder[filename] = Archive()
        np.savez(folder / filename, **values)
        row["track_sha"] = plan.digest(folder / filename)
        with self.assertRaises(AssertionError):
            trace.replay(folder, case, row, Images(), args)


if __name__ == "__main__":
    unittest.main()
