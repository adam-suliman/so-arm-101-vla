"""Лёгкие проверки slots-live в памяти. Весов, Kit, GPU и записи файлов нет."""

from __future__ import annotations

from copy import deepcopy
import io
import json
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import simv4_slots_live_core as c
import simv4_slots_live_spec as s
import simv4_slots_live_audit as audit
import simv4_slots_live_report as report
import simv4_slots_live_video as video
from src.simv4_cases import TABLE, vertices
from src.simv4_slot_clock import reference
from src.simv4_temporal import Mixture


PARAMS = dict(clock="phase", hint=1.0)
SCENE = s.cases(s.design("pilot"))[0][0]


def memory_calibrate(frames):
    rgb = c.sha(np.stack([p for _, p in frames]))
    return (
        frames,
        c.h.SETUP["wrist"],
        dict(
            processed_sha256=rgb,
            wrist=c.h.SETUP["wrist"],
            selfcal=dict(applied=False, reason="mock"),
        ),
    )


class MockObserver:
    def __init__(self, stop):
        self.stop = stop
        self.seen = []

    def __call__(self, frames):
        n = len(frames)
        self.seen.append(n)
        log = memory_calibrate(frames)[2]
        if n < self.stop:
            return dict(log, error="target_missing")
        loc = dict(
            inliers=2,
            white_mm2=5600.0,
            yolo_conf=0.25,
            side_score=0.85,
            angle=0.35,
            goal=[0.25, -0.03],
            xy=[0.12 + 0.005 * n, 0.04],
            yolo_frame=n - 1,
            yolo_bbox=[90.0, 100.0, 315.0, 265.0],
            pose_model="rgb6-1",
            yolo_retry=False,
        )
        return dict(log, estimate=loc)


class MockPolicy:
    def __init__(self):
        self.records = []
        self.mix = Mixture(1, 0)

    def act(self, q, rgb, features, tick):
        self.records.append((q.copy(), tick, int(rgb[0, 0, 0]), features.copy()))
        target = np.broadcast_to(c.h.stations()[-1], (50, 6)).copy()
        target[:, 0] += 0.1
        target[:, 5] = 0.2
        x = c.state(q, features, tick)
        z = reference(x, tick, "phase", 1.0)
        return dict(
            initial_sha=c.sha(z),
            forecast=target.tolist(),
            actions=self.mix.apply(tick, target).tolist(),
        )


class Local:
    def __init__(self, stop):
        self.model, self.observer = MockPolicy(), MockObserver(stop)
        self.session = c.Session(self.model, self.observer)

    def step(self, frames):
        response = self.session.answer(*c.camera_arrays(frames))
        return json.loads(json.dumps(response, allow_nan=False))


class Camera:
    def __init__(self):
        self.index = 0

    def wrist(self, q, pose, goal):
        self.index += 1
        return np.full((480, 640, 3), self.index, np.uint8)


class Table:
    """Посторонние каналы остаются статичными даже при положительном сигнале на шестой оси."""

    def __init__(self, gap_after=None, unstable=False):
        self.failure = gap_after
        self.unstable = unstable
        self.reset_count = 0
        self.blocks = 0

    def reset(self, pose, initial, goal):
        self.pose = pose.copy()
        self.reset_count += 1
        return np.r_[initial, pose, np.zeros(8)].astype(np.float32)

    def drop(self, pose, initial, goal):
        adjusted = pose.copy()
        if not self.unstable:
            adjusted[2] += TABLE - vertices(adjusted)[0, :, 2].min()
        return np.tile(self.reset(adjusted, initial, goal), (30, 1))

    def step(self, cmd):
        track = np.pad(cmd.astype(np.float32), ((0, 0), (0, 15)))
        track[:, 6:13] = self.pose
        if len(cmd) == c.h.STRIDE:
            self.blocks += 1
            if self.failure != self.blocks * 10:
                track[:, 5] += 0.25
        return track


class Archive:
    def __init__(self, data=None, path=()):
        self.data = {} if data is None else data
        self.path = path

    def __truediv__(self, name):
        return Archive(self.data, (*self.path, name))

    @property
    def name(self):
        return self.path[-1]

    def open(self, mode):
        assert mode == "rb"
        return io.BytesIO(self.data[self.path])

    def arrays(self):
        with np.load(self.open("rb"), allow_pickle=False) as f:
            return {k: f[k] for k in f.files}


SAVE = np.savez


def store_npz(item, **arrays):
    out = io.BytesIO()
    SAVE(out, **arrays)
    assert item.path not in item.data
    item.data[item.path] = out.getvalue()


def sample(variant="direct", stop=3, gap_after=None, case=SCENE, unstable=False):
    camera, client, store = Camera(), Local(stop), Archive()
    sim = Table(gap_after, unstable)
    with patch.object(c.np, "savez", store_npz):
        row = c.trial(
            sim,
            case,
            SimpleNamespace(variant=variant, level="strong"),
            camera,
            client,
            store,
            "clean",
        )
    arrays = (store / (case["id"] + ".npz")).arrays()
    assert sim.reset_count == 1 and camera.index == len(row["captures"])
    return json.loads(json.dumps(row, allow_nan=False)), arrays, client


def replay(row, data, variant):
    return audit.audit_stream(
        SCENE,
        row,
        data,
        Camera(),
        variant,
        PARAMS,
        session=Local(row["decisions"][0]["stations"]).session,
        calibrator=memory_calibrate,
    )


class Search(unittest.TestCase):
    def test_transport_contract(self):
        with self.assertRaises(ValueError):
            c.check_arrays(np.zeros((1, 6)), np.empty((1, 640, 480, 3), np.uint8))
        with self.assertRaises(ValueError):
            c.check_arrays(np.zeros((2, 6)), np.empty((2, 480, 640, 3), np.uint8))
        with self.assertRaises(ValueError):
            c.check_arrays(np.full((1, 6), np.nan), np.empty((1, 480, 640, 3), np.uint8))
        session = Local(3)
        one = [(np.zeros(6), np.zeros((480, 640, 3), np.uint8))]
        with self.assertRaises(ValueError):
            session.step(one)
        session.step(one * 3)
        self.assertEqual(session.step(one)["tick"], 0)
        session.observer.stop = 10
        self.assertEqual(session.step(one * 9)["error"], "target_missing")
        with self.assertRaises(ValueError):
            session.step(one)
        session.observer.stop = 3
        session.step(one * 3)
        session.session.tick = c.h.STEPS
        with self.assertRaises(ValueError):
            session.step(one)

    def test_direct_contract(self):
        row, data, client = sample()
        self.assertEqual(client.observer.seen, [3])
        self.assertEqual(row["events"][0], dict(name="scan", begin=0, end=67))
        self.assertEqual(row["eval_from"], 67)
        self.assertEqual([e["row"] for e in row["captures"][:4]], [20, 41, 66, 66])
        self.assertNotEqual(row["captures"][2]["rgb"], row["captures"][3]["rgb"])
        self.assertEqual([r[1] for r in client.model.records], list(range(0, 450, 10)))
        for i, record in enumerate(client.model.records):
            tick = row["eval_from"] + i * 10 - 1
            np.testing.assert_array_equal(record[0], data["track"][tick, :6])
            self.assertEqual(record[2], 4 + i)
        self.assertFalse(row["success"])
        self.assertFalse(audit.outcome(data["track"], SCENE, row)["carried"])
        joints, err = replay(row, data, "direct")
        self.assertEqual(len(joints), 6)
        self.assertEqual(err, 0.0)
        self.assertLess(abs(joints[0]["command_delta_deg"]), 0.265)
        self.assertLess(max(abs(j["command_delta_deg"]) for j in joints), 0.74)
        self.assertLess(max(abs(j["command_peak_dps"]) for j in joints), 120.01)

    def test_direct_six(self):
        row, data, client = sample("direct", 6)
        self.assertEqual(client.observer.seen, [3, 6])
        self.assertEqual(row["eval_from"], 133)
        self.assertEqual(row["scan_images_sent"], 9)
        self.assertEqual(row["scan_captures"], 6)
        self.assertEqual(c.stats([c.brief(row)])["query_count"], 47)
        self.assertEqual(client.model.records[0][2], 7)
        self.assertEqual(replay(row, data, "direct")[1], 0.0)

    def test_bridge(self):
        for n, extra, first in ((3, 43, 110), (6, 24, 157)):
            row, data, client = sample("bridge", n)
            self.assertEqual(row["decisions"][0]["bridge_ticks"], extra)
            self.assertEqual(row["eval_from"], first)
            np.testing.assert_array_equal(client.model.records[0][0], data["track"][first - 1, :6])
            np.testing.assert_allclose(data["commands"][first - 1], c.h.stations()[-1], atol=1e-7)
            self.assertNotEqual(row["captures"][n - 1]["row"], row["captures"][n]["row"])
            self.assertEqual(replay(row, data, "bridge")[1], 0.0)

    def test_retry_on_gap_and_full_reacquisition(self):
        for tick in (200, 300):
            row, data, client = sample("direct", 3, tick)
            self.assertEqual(client.observer.seen, [3, 9])
            self.assertEqual(row["n_actions"], tick // 10 + 45)
            self.assertEqual(c.stats([c.brief(row)])["query_count"], 2 + row["n_actions"])
            self.assertEqual(row["decisions"][0]["outcome"], "retry")
            self.assertEqual(
                row["decisions"][0]["monitor"][-1], {"at": tick, "held": False, "gap": 0.0}
            )
            self.assertEqual(client.model.records[tick // 10][1], 0)
            self.assertFalse(
                np.array_equal(client.model.records[0][3], client.model.records[tick // 10][3])
            )
            self.assertEqual(data["outputs"].shape, (tick // 10 + 45, 50, 6))
            self.assertEqual(len(replay(row, data, "direct")[0]), 12)

    def test_rejection(self):
        row, data, client = sample("direct", 10)
        self.assertEqual(client.observer.seen, [3, 6, 9])
        self.assertEqual(row["outcome"], "no_search")
        self.assertEqual(row["events"][-1]["name"], "home")
        self.assertEqual(row["n_actions"], 0)
        self.assertEqual(data["outputs"].shape, (0, 50, 6))
        audit.audit_stream(
            SCENE, row, data, Camera(), "direct", PARAMS, calibrator=memory_calibrate
        )
        self.assertFalse(audit.outcome(data["track"], SCENE, row)["carried"])

    def test_full_scan_matches_original_control(self):
        row, data, client = sample("nine", 3)
        self.assertEqual(client.observer.seen, [9])
        self.assertEqual(row["eval_from"], 201)
        sim = Table()
        sim.reset(c.h.reset_pose(SCENE), c.h.stations()[0], SCENE["goal"])
        all_cmd, trace, camera, original = [], [], Camera(), Local(3)

        def drive(command, tag):
            all_cmd.append(command)
            trace.append(sim.step(command))
            return trace[-1][:, :6].copy()

        def observe(indices):
            return [
                (r[:6].copy(), camera.wrist(r[:6], r[6:13], SCENE["goal"]))
                for r in trace[-1][indices]
            ]

        h = c.h.controller(drive, observe, original.step, 2)
        self.assertEqual(h[0]["outcome"], "end")
        np.testing.assert_array_equal(np.vstack(all_cmd), data["commands"])
        np.testing.assert_array_equal(np.vstack(trace), data["track"])
        self.assertEqual(replay(row, data, "nine")[1], 0.0)
        row2, data2, client2 = sample("direct", 9)
        self.assertEqual(client2.observer.seen, [3, 6, 9])
        self.assertEqual(row2["eval_from"], 201)
        np.testing.assert_array_equal(data2["commands"], data["commands"])

    def test_drop_continues_without_reset(self):
        case = s.cases(s.design("pilot"))[0][2]
        row, data, _ = sample(case=case)
        self.assertEqual(row["drop_steps"], 30)
        self.assertEqual(row["scans"], 1)
        np.testing.assert_array_equal(data["initial"], row["initial"])
        rejected, data, _ = sample(case=case, unstable=True)
        self.assertEqual(rejected["outcome"], "reset_unstable")
        self.assertEqual(rejected["scans"], 0)
        self.assertEqual(set(data), {"initial"})
        combined = c.stats([c.brief(row), c.brief(rejected)])
        self.assertEqual(combined["n"], 2)
        self.assertEqual(combined["query_count"], 46)

    def test_tamper_checks(self):
        row, data, _ = sample("direct", 6)
        cases = []
        for key in ("q_sha256", "rgb_sha256", "state_sha256", "initial_sha"):
            altered = deepcopy(row)
            altered["decisions"][0]["blocks"][0][key] = "bad"
            cases.append(altered)
        altered = deepcopy(row)
        altered["decisions"][0]["earlier"][0]["processed_sha256"] = "bad"
        cases.append(altered)
        altered = deepcopy(row)
        altered["decisions"][0]["scan"]["estimate"]["inliers"] = 1
        cases.append(altered)
        for altered in cases:
            with self.assertRaises(AssertionError):
                replay(altered, data, "direct")
        for name, index in (("commands", (0, 1)), ("outputs", (0, 49, 5))):
            changed = {**data, name: data[name].copy()}
            changed[name][index] += 0.02
            with self.assertRaises(AssertionError):
                replay(row, changed, "direct")


class Protocol(unittest.TestCase):
    def test_pairs(self):
        dev = [s.cases(s.design("dev-" + v)) for v in c.VARIANTS]
        self.assertEqual(dev[0], dev[1])
        self.assertEqual(dev[0], dev[2])
        self.assertEqual(dev[0][1].count("combined"), 8)
        a, b = [s.cases(s.design(g, "direct")) for g in ("drop", "shifted")]
        self.assertEqual(a[0], b[0])
        self.assertEqual(len(a[0]), 128)
        self.assertNotEqual(a[1], b[1])
        self.assertEqual(len(s.cases(s.design("field", "bridge"))[0]), 256)
        self.assertRaises(ValueError, s.checked_name, "..\\wrong")
        with patch.object(s, "chosen_variant", return_value="bridge"):
            demo = s.demo(
                "tempo-slots-live-demo-test",
                "demo_anywhere",
                999,
                1,
                "camera",
                [210, 100, 30, 220, -130],
            )
            case = s.cases(demo)[0][0]
            self.assertEqual(case["start"], [0.21, 0.10])
            self.assertEqual(case["goal"], [0.22, -0.13])
            self.assertRaises(
                ValueError, s.demo, demo.run, "demo_drop", 999, 1, "camera", demo.scene
            )

    def test_rank_and_denominators(self):
        a = dict(
            completed=22,
            full_cycle=15,
            first_handoff_ticks=3000,
            max_first_jump_deg=0.4,
            variant="bridge",
        )
        self.assertGreater(s.rank(a), s.rank(dict(a, completed=21, full_cycle=21)))
        self.assertGreater(s.rank(a), s.rank(dict(a, full_cycle=14, first_handoff_ticks=500)))
        self.assertGreater(
            s.rank(a), s.rank(dict(a, first_handoff_ticks=3010, max_first_jump_deg=0.1))
        )
        self.assertGreater(s.rank(a), s.rank(dict(a, max_first_jump_deg=0.8)))
        x = dict(
            id="demo",
            seed=2,
            initial=[0.0] * 21,
            completed=True,
            strict=True,
            returned=True,
            first_predict=110,
            elapsed_s=21.0,
        )
        y = dict(x, completed=False, strict=False, first_predict=None, elapsed_s=14.0)
        result = report.compare_rows([x, y, x], [y, x, x])
        self.assertEqual(result["completed"]["gained"], 1)
        self.assertEqual(result["completed"]["lost"], 1)
        self.assertEqual(result["completed"]["both"], 1)
        self.assertEqual(result["first_motion_delta_s"]["n"], 1)
        self.assertEqual(result["cycle_delta_s"]["n"], 3)

    def test_exposure_timing(self):
        captures = [
            dict(row=2, rgb="a", frame_id=0),
            dict(row=2, rgb="b", frame_id=1),
            dict(row=3, rgb="c", frame_id=2),
            dict(row=3, rgb="c", frame_id=3),
        ]
        ticks, ids = video.exposures([31, 32, 33], captures, 30)
        np.testing.assert_array_equal(ticks, [31, 32, 32, 33])
        self.assertEqual(ids, [[], [0], [1], [2, 3]])
        ep = SimpleNamespace(samples=ticks, ids=ids)
        stage = dict(
            frame_start=10,
            detections=[dict(frame=11, frames=3)],
            sample_ticks=[32, 33, 33, 33, 33, 34],
            summary_start=16,
            requests=captures,
        )
        video.link_frames(stage, ep)
        self.assertEqual([r["video_frame"] for r in captures], [11, 14, 15, 15])

    def test_video_trial_tags(self):
        row, _, _ = sample("direct", 6, 200)
        scans, requests, detections = video.locate(row)
        self.assertEqual(list(map(len, scans)), [6, 9])
        self.assertEqual(requests[5]["row"], requests[6]["row"])
        self.assertEqual(requests[6]["role"], "predict")
        self.assertEqual(len(detections), 2)
        self.assertEqual(len(requests), 6 + 20 + 9 + 45)

    def test_handoff(self):
        x = np.zeros((12, 6))
        x[2:, 0] = np.deg2rad(1.0)
        y = audit.handoff(x, x, 2)
        self.assertAlmostEqual(y[0]["command_delta_deg"], 1.0)
        self.assertAlmostEqual(y[0]["command_dps"], 30.0)
        self.assertAlmostEqual(y[0]["command_peak_dv_dps"], 30.0)
        self.assertEqual(y[1]["measured_peak_dps"], 0.0)
        self.assertTrue(set(("torch", "omni", "pxr")).isdisjoint(sys.modules))

    def test_video_display(self):
        row, data, _ = sample("direct", 3)
        ui = SimpleNamespace(GOLD="gold", AQUA="green", CORAL="coral", PHASES=list("ABCDEFGH"))
        story = video.Story(row, 0, ui)
        source = Camera()
        source.preview = lambda *args: None
        source._meshes = []
        display = video.Display(source)
        ep = SimpleNamespace(track=data["track"], feedback=story, row=row)
        display.attach(ep)
        ticks = sorted({item["row"] for item in story.requests})
        frames, numbers = video.exposures(ticks, story.requests, 0)
        display.queue = iter(zip(frames, numbers, strict=True))
        highlighted = []
        for i, j in enumerate(frames):
            rgb = display.wrist(ep.track[j, :6], ep.track[j, 6:13], SCENE["goal"])
            self.assertEqual(rgb[0, 0, 0], i + 1)
            if j in ep.detections:
                highlighted.append(i)
        self.assertEqual(highlighted, [2])
        self.assertEqual(len(frames), 3 + 45)
        self.assertIsNone(next(display.queue, None))

    def test_three_probes_exactly_match_thresholds(self):
        good = dict(estimate=dict(inliers=2, white_mm2=5600.0, side_score=0.85, yolo_conf=0.25))
        self.assertTrue(c.can_finish(good))
        self.assertTrue(audit.eligible(good))
        for key, value in good["estimate"].items():
            altered = deepcopy(good)
            altered["estimate"][key] = value - 0.01
            self.assertFalse(c.can_finish(altered))
            self.assertFalse(audit.eligible(altered))


class PreviousRecords(unittest.TestCase):
    """Опциональная интеграционная сверка прошлых журналов. Повтор модели здесь не требуется."""

    @unittest.skipUnless(
        (s.OUT / "tempo-slots-space-pilot-v2/checked.json").exists()
        and (s.OUT / "tempo-slots-space-fall-v2/checked.json").exists(),
        "Нужны пилотные логи slots-space",
    )
    def test_saved_forecasts_and_commands(self):
        params = s.verify_model()
        for run in ("tempo-slots-space-pilot-v2", "tempo-slots-space-fall-v2"):
            folder = s.OUT / run
            spec = s.read(folder / "run.json")
            proof = s.read(folder / "checked.json")
            self.assertEqual(proof["spec"], s.digest(folder / "run.json"))
            self.assertEqual(proof["rows"], s.digest(folder / "episodes.jsonl"))
            self.assertEqual(spec["args"]["checkpoint"], "slots-1")
            with (folder / "episodes.jsonl").open(encoding="utf8") as stream:
                for line, case in zip(stream, spec["cases"], strict=True):
                    row = json.loads(line)
                    path = folder / (row["id"] + ".npz")
                    self.assertEqual(s.digest(path), row["track_sha"])
                    if not row["scans"]:
                        continue
                    with np.load(path, allow_pickle=False) as f:
                        track, cmd, output = f["track"], f["commands"], f["outputs"]
                    self.verify_controls(row, case, track, cmd, output, params)

    def verify_controls(self, row, case, track, cmd, output, params):
        events, calls = iter(row["events"]), iter(row["decisions"])
        t = j = 0
        section = features = blocks = None

        def drive(u, name):
            nonlocal t, section
            end = t + len(u)
            self.assertEqual(next(events), dict(name=name, begin=t, end=end))
            np.testing.assert_allclose(cmd[t:end], u, atol=1.0e-6, rtol=0.0)
            section = track[t:end, :6]
            t = end
            return section.copy()

        def ask(frames):
            nonlocal j, features, blocks
            if len(frames) == 9:
                decision = next(calls)
                blocks = iter(decision["blocks"])
                features = c.h.observed_features(decision["scan"]["estimate"])
                return dict(decision["scan"], count=9)
            block = next(blocks)
            x = c.state(frames[0][0].astype("<f8"), features, block["tick"])
            code = reference(x, block["tick"], params["clock"], params["hint"])
            self.assertEqual(c.sha(code), block["initial_sha"])
            np.testing.assert_array_equal(block["forecast"], output[j])
            j += 1
            return dict(block, actions=block["forecast"])

        history = c.controller(drive, lambda ix: [(q, None) for q in section[ix]], ask, "nine")
        self.assertEqual([r["monitor"] for r in history], [r["monitor"] for r in row["decisions"]])
        self.assertEqual((t, j), (len(cmd), len(output)))
        audit.outcome(track, case, row)

    @unittest.skipUnless(
        (s.OUT / "adp-clean/dev_drop-000800-block1.npz").exists()
        and (s.OUT / "adp-shift/dev_drop-000800-block1.npz").exists(),
        "Нужны старые снимки adaptive",
    )
    def test_prior_selfcal(self):
        import cv2

        cv2.setNumThreads(1)
        for name in ("adp-clean", "adp-shift"):
            folder = s.OUT / name
            with (folder / "episodes.jsonl").open(encoding="utf8") as stream:
                row = json.loads(next(stream))
            frames = []
            observations = row["decisions"][0]["observations"]
            for i, entry in enumerate(observations):
                with np.load(
                    folder / (row["id"] + f"-block{i + 1}.npz"), allow_pickle=False
                ) as data:
                    frames.extend(zip(data["q_rad"].astype("<f8"), data["rgb"], strict=True))
                self.assertEqual(len(frames), entry["count"])
                old = entry["response"]
                self.assertEqual(c.sha(np.stack([rgb for _, rgb in frames])), old["rgb_sha256"])
                cleaned, fitted, meta = c.calibrated(frames)
                self.assertEqual(meta["processed_sha256"], old["processed_sha256"])
                audit.close_log(meta["selfcal"], old["selfcal"])
                self.assertEqual(audit.eligible(old), i + 1 == len(observations))
                self.assertEqual(fitted != c.h.SETUP["wrist"], name == "adp-shift")
                del cleaned


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Нужны включённые assert")
    unittest.main()
