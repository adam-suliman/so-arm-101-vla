"""Реальная IK. Только модель, подставные часы, шина и камера."""

from contextlib import redirect_stdout
import io
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
try:
    import numpy as np
    import pxr  # noqa: F401 - skip hardware tests without USD bindings
    import real_ik_pilot as pilot
    import real_ik_area as area
    from real_ik_clearance import adjust_descent
    from src.real_ik_motion import HZ, PREVIOUS_HZ, trajectory
    from src.rabbit_placement import trajectory as cubic
except ModuleNotFoundError as e:
    if e.name in ("numpy", "cv2", "scipy", "pxr"):
        raise unittest.SkipTest("Используйте .cache/teleop/venv") from e
    raise


def path(phase, **kwargs):
    q = np.zeros(6)
    return np.array(
        [np.rad2deg(u) for _, u in trajectory(q, [phase], pilot.SPEED, pilot.ACCEL, **kwargs)]
    )


class ResetTracking(unittest.TestCase):
    def test_verified_empty_reset_uses_the_view_shoulder_profile(self):
        measured = np.array([0.571429, 37.054945, -35.164835, 97.670330, 53.494505, 41.767881])
        previous = np.array([0.791504, 32.550909, -35.78, 98.09, 53.35, 42.06])
        reset = pilot.empty_reset("pick", "reset", True)
        self.assertTrue(reset)
        self.assertFalse(pilot.empty_reset("pick", "withdraw", True))
        self.assertFalse(pilot.empty_reset("pick", "reset", False))
        self.assertFalse(pilot.empty_reset("scan", "reset", True))
        limits = pilot.limits_for_motion(reset)
        np.testing.assert_array_equal(limits, [4.5, 10.0, 4.5, 4.5, 4.5])
        self.assertFalse(pilot.wait_for_tracking(False, "reset", measured, previous, limits))
        pilot.check_tracking(None, measured, previous, np.r_[limits, 6.0])
        m = pilot.SO101Kinematics()
        pilot.guard_empty_reset(m, measured, previous, np.array([24, 212, 40, 28, 20, 28]))
        with self.assertRaisesRegex(RuntimeError, "не свободен"):
            pilot.guard_empty_reset(m, measured, previous, np.array([24, 212, 40, 28, 20, 150]))
        low = measured.copy()
        low[1] = previous[1] + 9.8
        with self.assertRaisesRegex(RuntimeError, "зазор"):
            pilot.guard_empty_reset(m, low, previous, np.zeros(6))
        low[1] = previous[1] + 10.1
        with self.assertRaisesRegex(RuntimeError, "shoulder_lift"):
            pilot.check_tracking(None, low, previous, np.r_[limits, 6.0])

    def test_withdraw_and_reset_share_the_wait_before_new_target(self):
        measured = np.array([0.57, 37.054945, -35.16, 97.67, 53.49, 41.77])
        pending = np.array([0.79, 32.550909, -35.78, 98.09, 53.35, 42.06])
        limits = pilot.limits_for_motion(False)
        for phase in ("withdraw", "reset"):
            self.assertTrue(pilot.wait_for_tracking(False, phase, measured, pending, limits))
            settled = measured.copy()
            settled[1] = 36.263736
            self.assertFalse(pilot.wait_for_tracking(False, phase, settled, pending, limits))
        self.assertFalse(pilot.wait_for_tracking(False, "close", measured, pending, limits))

    def test_record_true_error_and_unsent_target_without_any_command(self):
        measured = np.array([0.57, 37.054945, -35.16, 97.67, 53.49, 41.77])
        previous = np.array([0.79, 32.550909, -35.78, 98.09, 53.35, 42.06])
        candidate = previous.copy()
        candidate[1] -= 0.1
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(RuntimeError, "shoulder_lift.*4.5040"):
                pilot.check_tracking(
                    SimpleNamespace(),
                    measured,
                    previous,
                    np.r_[pilot.limits_for_motion(False), 6.0],
                    context=(root, "reset", 1183, candidate),
                )
            record = json.loads((root / "tracking-stop.json").read_bytes())
            self.assertEqual(record["command_count"], 1183)
            self.assertEqual(record["phase"], "reset")
            self.assertEqual(record["not_sent"], candidate.tolist())
            self.assertEqual(record["last_command"], previous.tolist())
            self.assertAlmostEqual(record["error"], 4.504036)
            self.assertEqual(record["limit"], 4.5)


class Interpolation(unittest.TestCase):
    def test_empty_withdrawal_stops_at_hold(self):
        # Конфигурация запястья, на которой общий сплайн превышал 36 °/с².
        u = np.zeros(6)
        u[3] = 16.48
        steps = path(("withdraw", np.deg2rad(u), 50, 12))
        plan = [("reopen", np.zeros(6), None)] * 12 + [("withdraw", q, None) for q in steps]
        dense = pilot.half_steps(np.zeros(6), plan, pilot.SPEED, pilot.ACCEL, 129.0)
        out = np.array([q for _, q, _ in dense])
        np.testing.assert_array_equal(out[1::2], [q for _, q, _ in plan])
        np.testing.assert_array_equal(out[:24], 0.0)
        t = np.arange(1, 101) / 100
        np.testing.assert_allclose(out[24:124, 3], u[3] * t**2 * (3 - 2 * t), atol=1.0e-10)
        self.assertLessEqual(np.max(abs(np.diff(out[:, 3], n=2))) * (2 * HZ) ** 2, 36.0)
        with self.assertRaises(ValueError):
            pilot.half_steps(np.zeros(6), [("reset", u, None)], pilot.SPEED, pilot.ACCEL, 129.0)

    def test_synced_axes_limits_and_endpoints(self):
        for name, ticks in (("Обзор", 26), ("view_lift", 30), ("lift", 136), ("lower", 40)):
            for scale in (0.01, 0.5, 1.0, 4.0):
                target = np.array([-4.0, 35.0, -33.0, 6.0, 9.0, 2.0]) * scale
                with self.subTest(phase=name, scale=scale):
                    q = path((name, np.deg2rad(target), ticks, 12))
                    self.assertGreaterEqual(len(q), ticks + 12)
                    np.testing.assert_allclose(q[-13:], np.tile(target, (13, 1)), atol=1e-9)
                    fraction = q / target
                    self.assertLess(np.ptp(fraction, axis=1).max(), 1e-9)
                    self.assertGreaterEqual(np.diff(fraction, axis=0).min(), -1.0e-9)
                    positions = np.vstack([np.zeros((2, 6)), q])
                    for n, bound in ((1, pilot.SPEED), (2, pilot.ACCEL)):
                        peak = abs(np.diff(positions, n=n, axis=0)).max(axis=0) * HZ**n
                        self.assertTrue(np.all(peak <= bound + 1.0e-7))
                    if name == "lift":
                        self.assertLessEqual(
                            peak_speed(q), 1.5 * abs(target).max() * PREVIOUS_HZ / ticks + 1.0e-7
                        )

    def test_reduced_start_and_stop_impulse(self):
        for label, move, minimum in (
            ("ready", [-35.3, 33.7], 290),
            ("view_lift", [2.42, -8.57], 30),
        ):
            phase = (label, np.deg2rad([0, *move, 0, 0, 0]), minimum, 8)
            new = path(phase)
            old = np.array(
                [
                    np.rad2deg(q)
                    for _, q in cubic(np.zeros(6), [phase], pilot.SPEED / HZ, pilot.ACCEL / HZ**2)
                ]
            )
            np.testing.assert_array_equal(old, path(phase, fixed_timing=True))

            def jumps(q):
                return abs(np.diff(np.vstack([np.zeros((3, 6)), q]), n=3, axis=0)).max(axis=0)[1:3]

            self.assertTrue((jumps(new) < jumps(old)).all())
            self.assertLess(peak_speed(new), peak_speed(old))


def peak_speed(q):
    return abs(np.diff(np.vstack([np.zeros(6), q]), axis=0)).max() * HZ


class Replay(unittest.TestCase):
    def test_pre_change_series_if_available(self):
        series = pilot.OUT / "area-zqrwzxhn"
        if not (series / "events.jsonl").exists():
            self.skipTest("Нужна исходная серия area-zqrwzxhn")
        fid = pilot.read("configs/hardware.local.json")["follower"]["id"]
        path_cal = ROOT / "outputs" / "calibration" / "follower" / (fid + ".json")
        cal = {k: SimpleNamespace(**v) for k, v in pilot.read(path_cal).items()}
        digest = hashlib.sha256(path_cal.read_bytes()).hexdigest()
        model = area.SO101Kinematics()
        events = [json.loads(r) for r in (series / "events.jsonl").read_bytes().splitlines()]
        runs = [pilot.OUT / r["run"] for r in events if r["event"] == "play"]
        self.assertEqual(len(runs), 13)
        for run in runs:
            with self.subTest(run=run.name):
                meta = pilot.read(run / "plan.json")
                self.assertEqual(meta["calibration_sha256"], digest)
                self.assertEqual(meta["joints"], list(pilot.JOINTS))
                first = np.array(meta["initial"])
                stage = meta["stage"]
                if stage == "overview":
                    _, plan = area.plan_view(model, first, np.array(meta["start"]), cal)
                elif stage == "scan":
                    _, plan = area.survey(model, first, area.geom(meta["endpoints"][0][1]), cal)
                elif stage == "ready":
                    plan = area.build(model, first, area.short_return(first), cal)
                else:
                    self.assertEqual(stage, "pick")
                    obs = meta["observation"]
                    phases, plan, _, opt = area.capture(model, first, obs, cal)
                    if opt.get("approach") == "tilted":
                        pre = pilot.read(run / "pregrasp.json")
                        report, tail, _ = adjust_descent(
                            model, phases, pre["previous"], pre["samples"], cal, obs
                        )
                        self.assertEqual(report["shortened_mm"], 1.0)
                        plan = (
                            plan[: next(i for i, p in enumerate(plan) if p[0] == "descend")] + tail
                        )
                log = [json.loads(r) for r in (run / "steps.jsonl").read_bytes().splitlines()]
                old = np.vstack([first] + [r["action"] for r in log])
                new = np.vstack([first] + [u for _, u, _ in plan])

                def ends(labels):
                    names = np.array(["start", *labels])
                    return np.flatnonzero(np.r_[names[1:] != names[:-1], True])

                # Реальное раскрытие после контакта зависит от обратной связи.
                np.testing.assert_allclose(
                    old[ends([r["phase"] for r in log]), :5],
                    new[ends([n for n, _, _ in plan]), :5],
                    atol=1e-7,
                )
                for q in (1, 2):
                    self.assertLessEqual(
                        abs(np.diff(new[:, q])).max(), abs(np.diff(old[:, q])).max() + 1e-7
                    )
                self.assertLess((len(plan) - 1) / HZ, log[-1]["time"] - log[0]["time"])


class Timing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = area.SO101Kinematics()
        cls.start = area.act(area.rad(pilot.VIEW))
        cls.plan = [
            (n, area.act(u), None)
            for n, u in trajectory(
                area.geom(cls.start),
                [("Обзор", area.rad(area.VIEWS[0]), 60, 8)],
                pilot.SPEED,
                pilot.ACCEL,
            )
        ]

    def setUp(self):
        self.now = 100.0
        self.sent = []
        self.changed = False
        self.running = True
        self.freeze = False
        self.arm = Mock(position=self.start.copy())
        self.arm.get.side_effect = self.get
        self.arm.inspect.side_effect = lambda: self.sleep(0.014)
        self.arm.bus.sync_write.side_effect = self.write
        self.win = Mock()
        self.win.show.return_value = True
        self.win.held.side_effect = lambda: self.running
        self.img = np.zeros((4, 4, 3), dtype=np.uint8)

    def sleep(self, duration):
        self.now += duration

    @property
    def sample(self):
        i = 0 if self.freeze else int((self.now - 100.0) * HZ)
        return i, 100.0 + i / HZ, self.img

    def get(self):
        self.sleep(0.004)
        return self.arm.position.copy()

    def write(self, key, values):
        self.assertEqual(key, "Goal_Position")
        self.sent.append(self.now)
        self.arm.position = np.array([values[j] for j in pilot.JOINTS])
        self.sleep(0.001)

    def simulate(self, split=False, *, stage="scan"):
        args = area.args_for(stage)
        if split:
            self.win.servo_substeps = 2
            self.win.auto_once = True
            args.control = "auto_once"
        with (
            TemporaryDirectory() as folder,
            redirect_stdout(io.StringIO()),
            patch.object(pilot, "monotonic", lambda: self.now),
            patch.object(pilot, "sleep", self.sleep),
        ):
            root = Path(folder)
            pilot.execute(
                self.arm,
                self,
                self.model,
                root,
                self.plan,
                self.start,
                args,
                None,
                None,
                window=self.win,
            )
            return [json.loads(line) for line in (root / "steps.jsonl").read_bytes().splitlines()]

    def test_carry_without_blue_pixels(self):
        # Последняя команда pick-450d0rq6, в захвате остаётся фигурка.
        self.start = np.array([31.354, 27.601, -28.482, 98.093, 38.294, 7.455])
        self.img = np.full((480, 640, 3), 130, np.uint8)
        self.plan = [(name, self.start.copy(), None) for name in ("transfer", "lower")]
        measured = self.start.copy()
        measured[-1] = 10.391

        def sensor(key="", *args):
            if key == "Present_Load":
                return np.array([0.0, 200.0, 0.0, 0.0, 0.0, 0.0])
            self.sleep(0.004)
            return measured.copy()

        self.arm.get.side_effect = sensor
        for stage in ("pick", "finish"):
            log = self.simulate(stage=stage)
            self.assertEqual([x["phase"] for x in log], ["transfer", "lower"])
            self.assertTrue(all(x["action"][-1] == self.start[-1] for x in log))
        measured[-1] = 7.455
        before = len(self.sent)
        with self.assertRaisesRegex(RuntimeError, "потеря захвата"):
            self.simulate(stage="pick")
        with self.assertRaisesRegex(RuntimeError, "Не подтверждено удержание"):
            self.simulate(stage="finish")
        self.assertEqual(before, len(self.sent))

    def test_frame_and_command_pacing(self):
        log = self.simulate()
        self.assertEqual(len(log), len(self.plan))
        self.assertTrue(all(r["cam_time"] <= r["state_time"] <= r["time"] for r in log))
        self.assertTrue(np.all(np.diff([r["cam_index"] for r in log]) > 0))
        self.assertGreaterEqual(np.diff(self.sent).min(), 1 / HZ - 1e-8)
        self.assertGreater(1 / np.diff(self.sent).mean(), 29.0)
        self.assertGreater(self.arm.inspect.call_count, 7)

    def test_motor_pairs_preserve_knots(self):
        log = self.simulate(split=True)
        q = np.array([r["action"] for r in log])
        reference = np.array([u for _, u, _ in self.plan])
        np.testing.assert_array_equal(q[1::2], reference)
        left = np.vstack([self.start, reference[:-1]])
        self.assertTrue((q[::2] >= np.minimum(left, reference)).all())
        self.assertTrue((q[::2] <= np.maximum(left, reference)).all())
        self.assertTrue(np.all(np.diff([r["cam_index"] for r in log[::2]]) > 0))
        self.assertGreaterEqual(np.diff(self.sent).min(), 1 / (2 * HZ) - 1.0e-8)
        self.assertLess(abs(np.diff(q, axis=0)).max(), abs(np.diff(reference, axis=0)).max() * 0.55)

    def test_freeze_blocks_next_pair(self):
        self.freeze = True
        with self.assertRaisesRegex(RuntimeError, "Устарел кадр"):
            self.simulate(split=True)
        self.assertLessEqual(len(self.sent), 2)

    def test_stop_between_substeps(self):
        self.win.held.side_effect = lambda: not self.sent

        def show(*_):
            if self.sent:
                raise InterruptedError("стоп")
            return True

        self.win.show.side_effect = show
        with self.assertRaises(InterruptedError):
            self.simulate(split=True)
        self.assertEqual(len(self.sent), 1)

    def test_pause_no_catch_up(self):
        def show(*args):
            if not self.changed and len(self.sent) == 8:
                self.changed = True
                self.sleep(0.5)
                return False
            return True

        self.win.show.side_effect = show
        log = self.simulate()
        self.assertGreater(self.sent[8] - self.sent[7], 0.5)
        self.assertGreaterEqual(np.diff(self.sent).min(), 1 / HZ - 1e-8)
        np.testing.assert_allclose([r["action"] for r in log], [p[1] for p in self.plan])

    def test_release_during_wait(self):
        def sleep(dt):
            self.now += dt
            if len(self.sent) == 1 and dt > 0.002:
                self.running = False

        self.sleep = sleep

        def show(*args):
            if not self.running:
                raise InterruptedError("стоп")
            return True

        self.win.show.side_effect = show
        with self.assertRaises(InterruptedError):
            self.simulate()
        self.assertEqual(len(self.sent), 1)

    def test_frozen_camera(self):
        self.freeze = True
        with self.assertRaisesRegex(RuntimeError, "Устарел кадр"):
            self.simulate()
        self.assertEqual(len(self.sent), 1)
