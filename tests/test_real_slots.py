"""Шина и камера в памяти. Ни один тест не открывает последовательный порт."""

from concurrent.futures import Future
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import sys
from threading import Event, get_ident
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
try:
    import numpy as np
    import cv2
    import pxr  # noqa: F401 - skip hardware tests without USD bindings
    import real_slots as live
    import real_slots_transfer as tr
    import real_slots_stream as stream_rtc
    from src.slots_rtc import OVERLAP, MAX_PREFIX, validate_prefix
    from real_slots_model import stations, STEPS, STRIDE, ENDS
    from real_slots_plan import evaluate
    from real_watch import visibility
except ModuleNotFoundError as e:
    if e.name in ("numpy", "cv2", "scipy", "pxr"):
        raise unittest.SkipTest("Используйте .cache/teleop/venv") from e
    raise

a = tr.a
SRC = ROOT / "outputs/real-ik/slots-live-z9oiux_g"
EXAMPLE = (
    ROOT / "outputs/rabbit-sim-v4/tempo-slots-demo-20261220-215604-533c/demo_anywhere-312330.npz"
)
SNAPSHOT = ROOT / "outputs/real-ik/limits-zpp_7y_c/readback.json"


class FakeCamera:
    def __init__(self, frame):
        self.frame = frame
        self.idx = 0

    @property
    def sample(self):
        self.idx += 1
        return self.idx, self.now(), self.frame

    def now(self):
        return 1.0 + self.idx / 30.0


class Drive:
    """Подставляет ограниченную предметом челюсть и сохраняет историю команд."""

    def __init__(self):
        self.g = a.act(stations()[-1])
        self.log = []
        self.bus = self
        self.blocked = True
        self.jaw = 12.7
        self.touch_load = 180
        self.digest = "cal"
        self.thermal_profile = dict(load_raw=[800] * 5 + [250])

    def get(self, name="Present_Position", norm=True):
        if name == "Torque_Enable":
            return np.ones(6)
        if name == "Status":
            return np.zeros(6)
        if name == "Goal_Position":
            return self.g.copy()
        touch = self.blocked and self.g[5] < self.jaw
        if name == "Present_Load":
            return np.array([40] * 5 + [self.touch_load if touch else 40])
        assert name == "Present_Position"
        x = self.g.copy()
        if touch:
            x[5] = self.jaw
        return x

    def inspect(self):
        return [34] * 6, [11.9] * 6

    def sync_write(self, key, d):
        assert key == "Goal_Position" and tuple(d) == a.JOINTS
        self.g = np.array(list(d.values()))
        self.log.append(self.g.copy())


class Immediate:
    """Завершённый Future для прогона с виртуальными часами."""

    def __init__(self, *args, **kwargs):
        pass

    def submit(self, fn):
        future = Future()
        try:
            future.set_result(fn())
        except Exception as exc:
            future.set_exception(exc)
        return future

    def shutdown(self, **kwargs):
        pass


class RTCTest(unittest.TestCase):
    def test_worker_owns_snapshot_and_only_one_query(self):
        src = np.zeros((5, 6, 3), np.uint8)
        q = np.zeros(6)
        prefix = np.zeros((OVERLAP, 6))
        started, finish = Event(), Event()

        def query(img, state, tick, loc, **params):
            started.set()
            if not finish.wait(3):
                raise TimeoutError
            return (get_ident(), img.sum(), state.sum(), params["prefix"].sum(), params["delay"])

        with stream_rtc.Inference(True, lambda: 1.0) as flight:
            model = SimpleNamespace(query=query)
            flight.start(model, src, q, 10, None, 1.0, prefix=prefix, delay=2)
            try:
                self.assertTrue(started.wait(2))
                self.assertFalse(flight.poll())
                src[:] = 10
                q[:] = 1
                prefix[:] = 2
                with self.assertRaisesRegex(RuntimeError, "Повторный"):
                    flight.start(model, src, q, 20, None, 1.0)
            finally:
                finish.set()
            flight.future.result(3)
            result, timing = flight.take(lambda: self.fail("Готовый ответ не должен блокировать"))
            self.assertNotEqual(result[0], get_ident())
            self.assertEqual(result[1:], (0, 0, 0, 2))
            self.assertEqual(timing["wait_ms"], 0)

    def test_inflight_failure_timeout_and_cancel(self):
        with stream_rtc.Inference(True, lambda: 2.0) as flight:
            flight.future = Future()
            flight.stamp = 1.0
            with self.assertRaisesRegex(RuntimeError, "Запоздал"):
                flight.poll()
            flight.stamp = 2.0

            def cancel():
                raise InterruptedError("Esc")

            with self.assertRaises(InterruptedError):
                flight.take(cancel)
            flight.future.set_exception(RuntimeError("CUDA"))
            with self.assertRaisesRegex(RuntimeError, "CUDA"):
                flight.poll()

    def test_invalid_prefix(self):
        valid = np.zeros((OVERLAP, 6))
        validate_prefix(None, 0)
        validate_prefix(valid, MAX_PREFIX)
        for prefix, delay in [
            (valid, 0),
            (None, 2),
            (valid, MAX_PREFIX + 1),
            (valid, True),
            (valid[:2], 1),
            (valid + np.nan, 1),
        ]:
            with self.assertRaises(ValueError):
                validate_prefix(prefix, delay)


class Contract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cfg = a.read("configs/hardware.local.json")["follower"]["id"]
        cls.cal = {
            k: SimpleNamespace(**v)
            for k, v in a.read(f"outputs/calibration/follower/{cfg}.json").items()
        }
        cls.m = a.bind_motor_limits(a.SO101Kinematics(), cls.cal)

    def test_detection_is_not_a_handoff(self):
        self.assertEqual(visibility([])[0], "missing")
        b = [0.5, 2.0, 210.0, 155.0, 0.87, 0]
        self.assertEqual(visibility([b])[0], "truncated_box")
        self.assertEqual(visibility([b, b])[0], "ambiguous")
        self.assertEqual(visibility([[100, 200, 232, 330, 0.88, 0]])[0], "in_frame")

    @unittest.skipUnless(SNAPSHOT.exists(), "Нужен снимок STS")
    def test_fresh_scan_plan(self):
        src = a.read(SNAPSHOT)
        report = evaluate(src)
        self.assertFalse(report["held"])
        self.assertEqual(report["commands_sent"], 0)
        self.assertEqual(report["initial"], src["actual"])
        self.assertEqual(len(report["stations"]), 9)
        self.assertGreater(report["scan_sagged_min_mm"], 53.0)
        np.testing.assert_allclose(report["stations"][-1]["goal"], a.act(stations()[-1]))
        src["enabled"][3] = 1
        with self.assertRaisesRegex(RuntimeError, "Частичное"):
            evaluate(src)

    @unittest.skipUnless((SRC / "scan.json").exists(), "Нужен журнал обзора стенда")
    def test_same_observation_and_square(self):
        scan = a.read(SRC / "scan.json")
        p = SRC / "station-05"
        q = a.read(p / "detections.json")["history"][-1]["state"]
        img = cv2.imread(str(p / "detected.png"))
        loc, center = tr.memory(self.m, scan, (img, q))
        self.assertLess(np.linalg.norm(center - [0.238, -0.121]), 0.004)
        self.assertLess(max(abs(center - loc["goal"])), 0.037)
        self.assertLess(
            np.linalg.norm(np.subtract(loc["xy"], scan["observations"][0]["xy"])), 0.015
        )
        with self.assertRaisesRegex(RuntimeError, "квадрат"):
            tr.memory(self.m, scan, (np.zeros_like(img), q))
        with self.assertRaisesRegex(RuntimeError, "силуэта"):
            tr.memory(self.m, dict(scan, observations=[]), (img, q))

    def test_one_session_passes_objects_directly(self):
        with TemporaryDirectory() as tmp:
            img = np.zeros((480, 640, 3), np.uint8)
            s = SimpleNamespace(
                root=Path(tmp),
                m=self.m,
                cam=FakeCamera(img),
                square=object(),
                log=Mock(),
                win=Mock(),
            )
            model, proc = object(), object()
            info = dict(vision="test", frame=17)
            loc = dict(xy=[0.2, 0.1], angle=0.0, goal=[0.25, -0.09])
            with (
                patch.object(live.survey, "prepare") as prepare,
                patch.object(live.survey, "scan", return_value=info) as scan,
                patch.object(tr, "memory", return_value=(loc, np.array([0.237, -0.12]))) as memory,
                patch.object(tr, "run") as run,
                patch.object(live.survey, "fresh_session") as reopen,
            ):
                live.cycle(s, model, proc, "det")
            prepare.assert_called_once_with(s)
            scan.assert_called_once_with(s, proc, "det")
            memory.assert_called_once_with(self.m, info, s.square)
            run.assert_called_once_with(s, model, info, loc)
            reopen.assert_not_called()
            s.win.checkpoint.assert_not_called()

    def test_camera_export_separate_continuous_ranges(self):
        with TemporaryDirectory() as folder:
            root = Path(folder) / "slots-live-test"
            root.mkdir()
            scan = root.parent / "scan-test"
            scan.mkdir()
            (scan / "steps.jsonl").write_text(json.dumps(dict(cam_index=111)) + "\n")
            (root / "events.jsonl").write_text(
                json.dumps(dict(event="play", stage="scan", run=scan.name)) + "\n"
            )
            video = cv2.VideoWriter(
                str(root / "live.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 30, (640, 480)
            )
            self.assertTrue(video.isOpened())
            try:
                with (root / "live.csv").open("w") as stream:
                    stream.write("frame,time_s\n")
                    for i in range(18):
                        video.write(np.full((480, 640, 3), i * 10, np.uint8))
                        stream.write(f"{100 + i},{1 + i / 30 + (i % 2) * 0.002}\n")
            finally:
                video.release()
            with redirect_stdout(io.StringIO()):
                live.finish_video(root)
            self.assertFalse((root / "video-error.json").exists())
            for report, first, count in [("video", 100, 18), ("episode", 103, 15)]:
                data = a.read(root / (report + ".json"))
                self.assertEqual(data["camera_first"], first)
                self.assertEqual(data["frames"], count)
                self.assertEqual(data["camera_last"], 117)
                self.assertEqual(data["skipped_camera_frames"], 0)
                self.assertLess(data["max_timestamp_error_s"], 0.001)
                self.assertTrue((root / data["path"]).is_file())

    def test_close_clearance_preserves_xy_and_pitch(self):
        # Область смыкания на ближней раскладке slots-live-ek6hf884.
        q = a.geom([10.914825, -33.183427, 64.974259, 67.472486, -21.640229, 13.700124])
        with self.assertRaisesRegex(RuntimeError, "Границы пальцев"):
            a.pose_check(self.m, q, 0.010)
        fixed = tr.clear_fingers(self.m, q)
        a.pose_check(self.m, fixed, 0.010)
        self.assertAlmostEqual(fixed[1:4].sum(), q[1:4].sum())
        np.testing.assert_allclose(fixed[[0, 4, 5]], q[[0, 4, 5]])
        xy = a.edges(self.m, fixed)[:, :2] - a.edges(self.m, q)[:, :2]
        self.assertLess(np.max(np.linalg.norm(xy, axis=1)), 0.0015)
        self.assertGreater(np.min(a.edges(self.m, fixed)[:, 2]), 0.0103)
        np.testing.assert_allclose(tr.clear_fingers(self.m, fixed), fixed)
        deep = q.copy()
        deep[2] += np.deg2rad(2.0)
        with self.assertRaisesRegex(RuntimeError, "Большая коррекция"):
            tr.clear_fingers(self.m, deep)

    def test_slip_is_distinct_from_object_contact(self):
        self.assertTrue(tr.contact(12.6, 9.7, 165))
        self.assertFalse(tr.contact(18.1, 17.64, 40))
        self.assertFalse(tr.contact(9.18, 8.64, 44))

    def replay(self, *, abort=False, slip=False, light=False, rtc=False, pause=False, fail=False):
        if not EXAMPLE.is_file():
            self.skipTest("Нужна запись прогнозов slots-4")
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        img = np.zeros((480, 640, 3), np.uint8)
        s = SimpleNamespace(
            root=root,
            cam=FakeCamera(img),
            arm=Drive(),
            m=self.m,
            cal=self.cal,
            log=Mock(),
            win=Mock(),
            handoff=img,
        )
        self.s = s
        meta = dict(calibration="cal", actual=s.arm.g.tolist())
        with np.load(EXAMPLE) as raw:
            outputs = raw["outputs"].copy()
        if light:
            # Настоящий хват при остановке slots-live-uhxxtaw7. Ошибка 1.595 п.п.
            s.arm.jaw = 10.1889338731444
            s.arm.touch_load = 108
            for block in outputs:
                for target in block:
                    if a.act(target)[5] < 8.59344:
                        u = a.act(target)
                        u[5] = 8.59344
                        target[5] = a.geom(u)[5]
        self.calls = []

        def query(img, q, tick, loc=None, *, prefix=None, delay=0):
            self.calls.append(tick)
            if fail and tick == 10:
                raise RuntimeError("Ошибка процесса RTC")
            if slip and tick >= 170:
                s.arm.blocked = False
            out = outputs[tick // STRIDE].copy()
            if rtc and tick:
                validate_prefix(prefix, delay)
                np.testing.assert_array_equal(
                    prefix, outputs[tick // STRIDE - 1, STRIDE : STRIDE + OVERLAP]
                )
                out[:delay] = prefix[:delay]
            else:
                self.assertIsNone(prefix)
            return dict(tick=tick, actions=out.tolist(), rtc_delay=delay)

        model = SimpleNamespace(query=query, rtc=rtc)
        if pause:

            def shown(*_):
                nonlocal pause
                if pause and self.calls[-1:] == [10]:
                    pause = False
                    return False
                return True

            s.win.show.side_effect = shown
        real_open = Path.open

        def stream(p, *args, **kwargs):
            if p.suffix == ".bgr":
                return open(os.devnull, "wb")
            return real_open(p, *args, **kwargs)

        if abort:
            s.win.show.side_effect = InterruptedError("Esc")
        with (
            patch.object(stream_rtc, "ThreadPoolExecutor", Immediate),
            patch.object(tr, "clock", s.cam.now),
            patch.object(tr, "sleep"),
            patch.object(a, "play") as play,
            patch.object(Path, "open", stream),
            redirect_stdout(io.StringIO()),
        ):
            tr.run(s, model, meta, dict(xy=[0.2, 0.1], angle=0.0, goal=[0.247, -0.09]))
        play.assert_called_once()
        self.assertEqual(play.call_args.args[1], "overview")
        steps = [json.loads(row) for row in (root / "steps.jsonl").read_bytes().splitlines()]
        self.assertEqual(steps[-1]["tick"], STEPS - 1)
        self.assertEqual(a.read(root / "done.json")["queries"], STEPS // STRIDE)
        self.assertGreaterEqual(sum(r["tick"] == int(ENDS[2]) - 1 for r in steps), 18)
        log = np.array([np.rad2deg(a.geom(u)) for u in s.arm.log])
        self.assertTrue(np.all(abs(np.diff(log, axis=0)) * 30 <= tr.SPEED + 1e-6))

    def test_replay_all_45_queries_on_virtual_drive(self):
        self.replay()

    def test_rtc_single_pass_every_tick_and_refresh(self):
        self.replay(rtc=True, pause=True)
        queries = [json.loads(s) for s in (self.s.root / "queries.jsonl").read_bytes().splitlines()]
        self.assertEqual([row["tick"] for row in queries], list(range(0, STEPS, STRIDE)))
        self.assertEqual(self.calls.count(10), 2)
        self.assertTrue(queries[1]["timing"]["refresh"])
        self.assertTrue(all(0 < row["rtc_delay"] <= MAX_PREFIX for row in queries[1:]))
        steps = [json.loads(s) for s in (self.s.root / "steps.jsonl").read_bytes().splitlines()]
        ticks = np.array([row["tick"] for row in steps])
        np.testing.assert_array_equal(ticks[np.r_[True, np.diff(ticks) != 0]], np.arange(STEPS))
        self.assertTrue(a.read(self.s.root / "done.json")["rtc"])

    def test_rtc_error_precedes_next_write(self):
        with self.assertRaisesRegex(RuntimeError, "Ошибка процесса RTC"):
            self.replay(rtc=True, fail=True)
        last = json.loads((self.s.root / "steps.jsonl").read_bytes().splitlines()[-1])
        self.assertEqual(last["tick"], 9)
        self.assertFalse((self.s.root / "done.json").exists())

    def test_rtc_drop_ends_before_carry(self):
        with self.assertRaisesRegex(RuntimeError, "Потеря контакта"):
            self.replay(rtc=True, slip=True)
        last = json.loads((self.s.root / "steps.jsonl").read_bytes().splitlines()[-1])
        self.assertLess(last["tick"], int(ENDS[3]))

    def test_confirmed_grasp_is_latched_even_below_2_7(self):
        self.replay(light=True)
        rows = [json.loads(s) for s in (self.s.root / "steps.jsonl").read_bytes().splitlines()]
        reached = next(r for r in rows if r["tick"] == 163)
        self.assertIsNotNone(reached["hold"])
        self.assertLess(reached["state"][5] - reached["action"][5], 2.7)
        self.assertGreaterEqual(reached["load"][5], 80)

    def test_cancel_never_reaches_motor(self):
        with self.assertRaises(InterruptedError):
            self.replay(abort=True)
        self.assertFalse(self.s.arm.log)

    def test_drop_ends_before_carry(self):
        with self.assertRaisesRegex(RuntimeError, "Потеря контакта"):
            self.replay(slip=True)
        last = json.loads((self.s.root / "steps.jsonl").read_bytes().splitlines()[-1])
        self.assertLess(last["tick"], int(ENDS[3]))


if __name__ == "__main__":
    unittest.main()
