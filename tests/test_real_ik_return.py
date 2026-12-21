"""Возврат в VIEW. Только локальная кинематика и эмуляция команд в памяти."""

from contextlib import redirect_stdout
import io
import json
import os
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
    import real_ik_area as area
    import real_ik_pilot as pilot
    from real_ik_return import plan_view
except ModuleNotFoundError as e:
    if e.name in ("numpy", "cv2", "scipy", "pxr"):
        raise unittest.SkipTest("Для расчёта используйте .cache/teleop/venv") from e
    raise


class ReturnToView(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = pilot.SO101Kinematics()
        fid = pilot.read("configs/hardware.local.json")["follower"]["id"]
        raw = pilot.read(f"outputs/calibration/follower/{fid}.json")
        cls.cal = {k: SimpleNamespace(**v) for k, v in raw.items()}
        cls.target = area.act(area.rad(pilot.VIEW))
        cls.side = area.act(area.rad(area.SIDE))
        cls.low = np.array([-6.6, -23.7, 56.8, 66.8, -2.5, 42.2])
        # area-dunosk4c, view_start. Отсчёты приводов, в т. ч. почти закрытый захват.
        cls.fold_goal = np.r_[
            np.array([7.5, -1188.5, 1066, 708, 20.5]) * 360 / 4095, 12 / 1482 * 100
        ]
        cls.fold_actual = np.r_[
            np.array([4.5, -1185.5, 1065, 710, 16.5]) * 360 / 4095, 17 / 1482 * 100
        ]

    def test_lift_before_turn(self):
        for u in (
            self.low,
            [-12.7, -99.91, 96.52, 47.74, -5.5, 1.62],
            [31.76, 31.59, -20.45, 88.76, 37.76, 42.2],
            [-4.05, 67.78, -76.74, 95.2, -3.57, 32.89],
        ):
            with self.subTest(start=u):
                _, plan = plan_view(self.model, u, u, self.cal)
                self.assertEqual(plan[0][0], "view_lift")
                start = np.array(u)
                origin = pilot.edges(self.model, area.geom(u))[[0, 3]]
                up = [(a, p) for n, a, p in plan if n == "view_lift"]
                cmds = np.vstack([a for a, _ in up])
                self.assertLess(np.abs((cmds - start)[:, [0, 4, 5]]).max(), 1e-6)
                fingers = np.stack([p[[2, 5]] for _, p in up])
                self.assertLess(np.linalg.norm((fingers - origin)[:, :, :2], axis=2).max(), 0.005)
                self.assertGreaterEqual(np.diff(fingers[:, :, 2], axis=0).min(), -1e-6)
                self.assertGreater(
                    min(p[:, 2].min() for n, _, p in plan if n != "view_lift"), 0.067
                )
                np.testing.assert_allclose(plan[-1][1], self.target, atol=1e-6)

    def test_arbitrary_start_and_noop(self):
        for q in ([-32, 4, -19, 76, -12, 32], [5, 25, -32, 61, -60, 30]):
            goal = area.act(area.rad(q))
            _, plan = plan_view(self.model, goal, goal, self.cal)
            self.assertEqual(plan[0][0], "view")
            cmds = np.vstack([goal] + [u for _, u, _ in plan])
            self.assertLessEqual(np.max(abs(np.diff(cmds, axis=0))), 0.68)
            np.testing.assert_allclose(cmds[-1], self.target, atol=1e-6)
        self.assertEqual(plan_view(self.model, self.target, self.target, self.cal), ([], []))

    def test_refuse_unreliable_or_loaded_pose(self):
        for idx, delta in ((0, 6.0), (1, 10.0), (2, np.nan), (5, 2.9)):
            actual = self.side.copy()
            actual[idx] += delta
            with self.assertRaises(RuntimeError):
                plan_view(self.model, self.side, actual, self.cal)
        for bad in ([100.0, 10.0, 10.0, 90.0, 0.0, 28.0], [0.0, 3.0, 40.0, 50.0, 0.0, 36.0]):
            with self.assertRaises(RuntimeError):
                plan_view(self.model, bad, bad, self.cal)

    def test_bent_wrist_near_far_edge(self):
        u = np.array([6.49, 33.68, 11.99, -50.52, 50.56, 49.12])
        phases, plan = plan_view(self.model, u, u, self.cal)
        self.assertEqual([p[0] for p in phases], ["view_center", "view"])
        np.testing.assert_allclose(plan[-1][1], self.target, atol=1e-6)
        near_cable = np.array([40.81, -47.13, 74.27, -44.49, 59.14, 21.21])
        with self.assertRaisesRegex(RuntimeError, "Нет проверенного пути"):
            plan_view(self.model, near_cable, near_cable, self.cal)

    def fixture(self, root, start):
        # Логический такт камеры. Никаких реальных устройств, клавиш или окон.
        arm = Mock(robot=SimpleNamespace(calibration=self.cal), digest="offline")
        arm.position = start.copy()
        arm.get.side_effect = lambda key="", *args: (
            np.zeros(6) if key == "Present_Load" else arm.position.copy()
        )

        def write(key, value):
            self.assertEqual(key, "Goal_Position")
            arm.position = np.array([value[j] for j in pilot.JOINTS])

        arm.bus.sync_write.side_effect = write

        class Frames:
            step = 0

            @property
            def sample(self):
                self.step += 1
                return self.step, self.step / 30, np.zeros((4, 4, 3), np.uint8)

        win = Mock()
        win.held.return_value = win.show.return_value = True
        return SimpleNamespace(
            m=self.model,
            arm=arm,
            win=win,
            cam=Frames(),
            root=root,
            n=0,
            sha=None,
            pilot=False,
            allow_slide=False,
            views=[],
        )

    def simulate(self, s, view_only):
        with (
            patch.object(area, "OUT", s.root),
            patch.object(area, "sleep"),
            patch.object(area, "monotonic", lambda: s.cam.step / 30),
            patch.object(pilot, "monotonic", lambda: s.cam.step / 30),
            patch.object(area, "scan", side_effect=pilot.ViewRequested("обзор")) as scan,
            patch.object(area, "move") as move,
            redirect_stdout(io.StringIO()),
        ):
            area.session(s, 1, view_only)
        move.assert_not_called()
        return scan

    def test_view_only_and_auto_entry(self):
        for start, only in ((self.side, True), (self.low, False), (self.target, True)):
            with TemporaryDirectory() as folder:
                s = self.fixture(Path(folder), start)
                scan = self.simulate(s, only)
                self.assertEqual(scan.call_count, 0 if only else 1)
                np.testing.assert_allclose(s.arm.position, self.target, atol=1e-6)
                if start is self.target:
                    s.arm.bus.sync_write.assert_not_called()
                else:
                    self.assertIn("Захват пуст", s.win.checkpoint.call_args_list[0].args[0])
                if not only:
                    self.assertEqual(s.win.checkpoint.call_count, 2)
                    self.assertIn("Начать 1/1", s.win.checkpoint.call_args.args[0])

    def test_manual_request_before_and_during_trial(self):
        with TemporaryDirectory() as folder:
            s = self.fixture(Path(folder), self.side)
            first = True

            def show(*args):
                nonlocal first
                if first:
                    first = False
                    raise pilot.ViewRequested()
                return True

            s.win.show.side_effect = show
            scan = self.simulate(s, False)
            self.assertEqual(scan.call_count, 1)
            events = [
                json.loads(line)["event"]
                for line in (s.root / "events.jsonl").read_bytes().splitlines()
            ]
            self.assertEqual(events.count("start"), 1)
            self.assertEqual(events.count("view_done"), 2)
            self.assertIn("interrupted_for_view", events)
            self.assertLess(events.index("view_done"), events.index("start"))

    def test_folded_teleop_start(self):
        before = self.model.limits.copy()
        goal, actual = self.fold_goal, self.fold_actual
        for only in (True, False):
            with self.subTest(view_only=only), TemporaryDirectory() as folder:
                s = self.fixture(Path(folder), goal)

                def get(key="", *args):
                    if key == "Present_Load":
                        return np.array([24.0, 24.0, 0.0, 20.0, 28.0, 32.0])
                    if key == "Goal_Position":
                        return s.arm.position.copy()
                    return s.arm.position + (actual - goal)

                s.arm.get.side_effect = get
                scan = self.simulate(s, only)
                self.assertEqual(scan.call_count, 0 if only else 1)
                rows = [
                    json.loads(line)
                    for line in next(s.root.glob("overview-*/steps.jsonl"))
                    .read_bytes()
                    .splitlines()
                ]
                self.assertEqual(rows[0]["phase"], "view_lift")
                np.testing.assert_allclose(rows[0]["state"], actual)
                cmd = np.vstack([goal] + [r["action"] for r in rows])
                self.assertLess(abs(cmd[1] - goal).max(), 0.05)
                self.assertGreaterEqual(np.diff(cmd[:, 1]).min(), -1e-8)
                np.testing.assert_allclose(cmd[-1], self.target, atol=1e-6)
                np.testing.assert_array_equal(self.model.limits, before)
                with self.assertRaisesRegex(RuntimeError, "За границами модели"):
                    pilot.pose_check(self.model, area.geom(goal), 0.018)

    def test_folded_limits(self):
        for idx, value in ((1, -106.4), (0, 45.0), (2, 100.0), (4, 90.0)):
            bad = self.fold_goal.copy()
            bad[idx] = value
            with self.subTest(joint=idx), self.assertRaises(RuntimeError):
                plan_view(self.model, bad, bad, self.cal)
        for shoulders in ([-104.6, -99.0], [-99.0, -100.1, -98.0]):
            plan = [("view_lift", [0.0, angle], None) for angle in shoulders]
            with self.assertRaisesRegex(RuntimeError, "дальше за границу"):
                area.check_unfold(self.model, self.fold_goal, plan)

    def test_no_second_exit_from_usd(self):
        with TemporaryDirectory() as folder:
            s = self.fixture(Path(folder), self.fold_goal)

            def get(key="", *args):
                if key == "Present_Load":
                    return np.zeros(6)
                u = s.arm.position.copy()
                if key != "Goal_Position" and u[1] > -99.4:
                    u[1] = -100.2
                return u

            s.arm.get.side_effect = get
            with self.assertRaisesRegex(RuntimeError, "За границами модели"):
                self.simulate(s, True)
            self.assertLess(s.arm.position[1], -99.0)

    def test_no_motion_without_hold(self):
        with TemporaryDirectory() as folder:
            s = self.fixture(Path(folder), self.side)
            s.win.held.return_value = False
            s.win.show.side_effect = [True] * 12 + [InterruptedError("Esc")]
            with self.assertRaises(InterruptedError):
                self.simulate(s, True)
            s.arm.bus.sync_write.assert_not_called()

    def test_view_only_cli_skips_detector(self):
        with (
            TemporaryDirectory() as folder,
            patch.object(area, "OUT", Path(folder)),
            patch.object(sys, "argv", ["real_ik_area.py", "--view-only", "--run"]),
            patch.object(area, "Follower"),
            patch.object(area, "Camera"),
            patch.object(area, "Window"),
            patch.object(area, "session") as session,
            patch.object(area.subprocess, "Popen") as proc,
            redirect_stdout(io.StringIO()),
        ):
            area.Follower.return_value.__enter__.return_value.robot.calibration = self.cal
            area.main()
            proc.assert_not_called()
            self.assertEqual(session.call_args.args[1:], (0, True))
            self.assertIsNone(session.call_args.args[0].proc)

    def low_stop(self, root, *, stalled=False):
        # Данные view_start из area-8erb_o97 и команда 347 из pick-bryd32c5.
        goal = np.array(
            [-7.07692308, 74.15384615, -85.36263736, 88.17582418, 82.15384615, 35.08771930]
        )
        actual = np.array(
            [-7.51648352, 74.59340659, -82.98901099, 88.87912088, 81.71428571, 34.61538462]
        )
        loads = np.array([32.0, 32.0, 120.0, 44.0, 32.0, 40.0])
        s = self.fixture(root, goal)
        s.initial, s.measured, s.loads = goal, actual, loads

        def get(key="", *args):
            if key == "Present_Load":
                return loads.copy()
            if key == "Goal_Position":
                return s.arm.position.copy()
            return actual.copy() if stalled else actual + (s.arm.position - goal)

        s.arm.get.side_effect = get

        def write(key, joint, value):
            self.assertEqual((key, joint), ("Goal_Position", "shoulder_lift"))
            # То же усечение до целых отсчётов, что при use_degrees в LeRobot.
            motor = self.cal[joint]
            mid = (motor.range_min + motor.range_max) / 2
            s.arm.position[1] = (int(value * 4095 / 360 + mid) - mid) * 360 / 4095

        s.arm.bus.write.side_effect = write
        src = root / "pick-bryd32c5"
        src.mkdir()
        pilot.dump(
            src / "plan.json",
            dict(
                armed=True,
                stage="pick",
                source="real",
                calibration_sha256=s.arm.digest,
                joints=pilot.JOINTS,
            ),
        )
        pilot.dump(src / "failure.json", dict(error="Границы пальцев [[0.3491 0.0539 0.0059]]"))
        row = dict(
            phase="descend",
            frame=347,
            action=[-7.01927, 74.16356, -85.28809, 88.19797, 82.20086, 35.10483],
            state=[-7.51648, 74.41758, -82.98901, 88.87912, 81.71429, 34.61538],
        )
        (src / "steps.jsonl").write_text(json.dumps(row) + "\n", encoding="utf8")
        return s

    def vla_retry(self, root, *, dead_ticks):
        # overview-session-ugt10m77 после view_relief-zho0m485. Ничего
        # не читаем из сеанса на стенде и не создаём в outputs/real-ik.
        goal = np.array(
            [-44.43956044, 25.71428571, -3.51648352, 90.46153846, 2.85714286, 40.75573549]
        )
        actual = np.array([-44.0, 26.59340659, -1.67032967, 90.98901099, 2.85714286, 41.02564103])
        s = self.fixture(root, goal)
        s.initial, s.measured = goal, actual
        camera_stop, prior = root / "vla-stop", root / "view_relief-short"
        camera_stop.mkdir()
        prior.mkdir()
        pilot.dump(
            camera_stop / "series.json",
            dict(source="real", controller="smolvla", calibration_sha256=s.arm.digest),
        )
        pilot.dump(camera_stop / "policy.json", dict(joints=pilot.JOINTS))
        pilot.dump(
            camera_stop / "failure.json", dict(error="Границы пальцев [[0.2054 0.2039 0.0053]]")
        )
        first = goal.copy()
        first[1] = 26.32967033
        with (camera_stop / "steps.jsonl").open("w", encoding="utf8") as f:
            for i, shoulder in enumerate([24.65934, 25.27473, 25.71429]):
                x = [-44.0, shoulder, -0.703297, 90.725275, 2.945055, 41.7004]
                f.write(json.dumps(dict(step=84 + i, state=x, action=first.tolist())) + "\n")
        os.utime(camera_stop / "steps.jsonl", (1_700_000_000, 1_700_000_000))
        pilot.dump(
            prior / "plan.json",
            dict(
                source="real",
                stage="view_relief",
                count=46,
                control="space",
                previous=camera_stop.name,
                armed=True,
                joints=pilot.JOINTS,
                calibration_sha256=s.arm.digest,
                start=actual.tolist(),
                initial=first.tolist(),
            ),
        )
        pilot.dump(prior / "failure.json", dict(error="Нет подъёма по датчикам"))
        command = goal.copy()
        command[1] = 25.78892036
        row = dict(phase="view_lift", action=command.tolist())
        (prior / "steps.jsonl").write_text(json.dumps(row) + "\n", encoding="utf8")
        step = 360 / 4095
        motor = self.cal["shoulder_lift"]
        mid = (motor.range_min + motor.range_max) / 2

        def write(key, joint, value):
            self.assertEqual((key, joint), ("Goal_Position", "shoulder_lift"))
            s.arm.position[1] = (int(value * 4095 / 360 + mid) - mid) * step

        def get(key="", *args):
            if key == "Present_Load":
                return np.array([32.0, 52.0, 96.0, 36.0, 0.0, 28.0])
            if key == "Goal_Position":
                return s.arm.position.copy()
            if not s.arm.bus.sync_write.called:
                s.offset = actual - goal
                s.offset[1] += min(dead_ticks * step, goal[1] - s.arm.position[1])
            return s.arm.position + s.offset

        s.arm.bus.write.side_effect = write
        s.arm.get.side_effect = get
        return s

    def test_vla_stopped_shoulder_to_view(self):
        for dead_ticks, only in ((0, True), (19, False), (23, True)):
            with self.subTest(dead_ticks=dead_ticks), TemporaryDirectory() as folder:
                s = self.vla_retry(Path(folder), dead_ticks=dead_ticks)
                lift = area.LiftOff(
                    self.model, s.initial, s.measured, feedback=True, vla_descent=True
                )
                _, plan = lift.plan(self.cal)
                # Проверяем и последнюю достижимую точку после усечения на шине.
                for base in (s.initial, s.measured):
                    origin = pilot.edges(self.model, area.geom(base))
                    step = 360 / 4095
                    for i in range(1, int(np.ceil((s.initial[1] - plan[-1][1][1]) / step)) + 1):
                        pose = base.copy()
                        pose[1] -= i * step
                        d = pilot.edges(self.model, area.geom(pose)) - origin
                        self.assertLess(np.linalg.norm(d[:, :2], axis=1).max(), 0.005)
                        self.assertGreater(d[:, 2].min(), 0.0)
                scan = self.simulate(s, only)
                self.assertEqual(scan.call_count, 0 if only else 1)
                self.assertTrue(s.arm.bus.write.called and s.arm.bus.sync_write.called)
                self.assertIn("обратной связью", s.win.checkpoint.call_args_list[0].args[0])
                np.testing.assert_allclose(s.arm.position, self.target, atol=1.0e-6)

    def test_vla_no_feedback_no_turn_or_repeat(self):
        with TemporaryDirectory() as folder:
            s = self.vla_retry(Path(folder), dead_ticks=100)
            with self.assertRaisesRegex(RuntimeError, "Отрыв не подтверждён|Нет подъёма"):
                self.simulate(s, True)
            s.arm.bus.sync_write.assert_not_called()
            count = s.arm.bus.write.call_count
            with self.assertRaisesRegex(RuntimeError, "Повтор остановлен"):
                self.simulate(s, True)
            self.assertEqual(s.arm.bus.write.call_count, count)
            s.arm.bus.sync_write.assert_not_called()

    def test_incomplete_shoulder_then_elbow_only(self):
        # view_relief-s8tpq78z. Из 30 отсчётов цели плеча фактически прошёл один.
        for response in ("lift", "stall", "overshoot", "changed_goal"):
            with self.subTest(response=response), TemporaryDirectory() as folder:
                s = self.vla_retry(Path(folder), dead_ticks=29)
                s.measured[0] = -44.08791209
                s.measured[3] = 90.81318681
                with self.assertRaisesRegex(RuntimeError, "Отрыв не подтверждён"):
                    self.simulate(s, True)
                measured = s.arm.get()
                goal = s.arm.get("Goal_Position")
                self.assertAlmostEqual(measured[1], 26.50549, places=4)
                self.assertAlmostEqual(goal[1], 23.07692, places=4)
                self.assertAlmostEqual(
                    pilot.edges(self.model, area.geom(measured))[:, 2].min() * 1000, 5.929, places=2
                )
                s.arm.bus.sync_write.assert_not_called()
                s.arm.bus.write.reset_mock()
                tick = 360 / 4095
                encoder = self.cal["elbow_flex"]
                mid = (encoder.range_min + encoder.range_max) / 2
                if response == "changed_goal":
                    s.arm.position[2] += 3 * tick

                def single(key, joint, value):
                    self.assertEqual((key, joint), ("Goal_Position", "elbow_flex"))
                    self.assertEqual(s.arm.position[1], goal[1])
                    s.arm.position[2] = (int(value * 4095 / 360 + mid) - mid) * tick

                def get(key="", *args):
                    if key == "Present_Load":
                        return np.array([28.0, 168.0, 96.0, 28.0, 0.0, 28.0])
                    if key == "Goal_Position":
                        return s.arm.position.copy()
                    if not s.arm.bus.sync_write.called:
                        steps = round((goal[2] - s.arm.position[2]) / tick)
                        movement = max(0, steps - 5) if response == "lift" else 0
                        if response == "overshoot" and steps >= 11:
                            movement = 11
                        s.offset = measured - s.arm.position
                        s.offset[2] -= movement * tick
                    return s.arm.position + s.offset

                s.arm.bus.write.side_effect = single
                s.arm.get.side_effect = get
                if response == "lift":
                    self.simulate(s, True)
                    self.assertTrue(s.arm.bus.write.called)
                    self.assertTrue(s.arm.bus.sync_write.called)
                    np.testing.assert_allclose(s.arm.position, self.target, atol=1.0e-6)
                else:
                    with self.assertRaises(RuntimeError):
                        self.simulate(s, True)
                    s.arm.bus.sync_write.assert_not_called()
                    if response == "changed_goal":
                        s.arm.bus.write.assert_not_called()
                    elif response == "stall":
                        count = s.arm.bus.write.call_count
                        self.assertGreater(count, 0)
                        with self.assertRaisesRegex(RuntimeError, "Повтор остановлен"):
                            self.simulate(s, True)
                        self.assertEqual(s.arm.bus.write.call_count, count)
                        s.arm.bus.sync_write.assert_not_called()

    def test_contact_then_view_and_automatic_entry(self):
        for only in (True, False):
            with self.subTest(view_only=only), TemporaryDirectory() as folder:
                s = self.low_stop(Path(folder))
                with self.assertRaisesRegex(RuntimeError, "Границы пальцев"):
                    plan_view(self.model, s.initial, s.measured, self.cal)
                scan = self.simulate(s, only)
                self.assertEqual(scan.call_count, 0 if only else 1)
                self.assertIn("Приподнять", s.win.checkpoint.call_args_list[0].args[0])
                self.assertIn("Вернуться в обзор", s.win.checkpoint.call_args_list[1].args[0])
                self.assertEqual(s.arm.bus.write.call_count, 46)
                relief = next(s.root.glob("view_relief-*"))
                steps = list(map(json.loads, (relief / "steps.jsonl").read_bytes().splitlines()))
                z = np.array([v["edge_z_mm"] for v in steps])
                self.assertAlmostEqual(z[0], 5.485, delta=0.01)
                self.assertGreater(z[-1], 9.5)
                self.assertTrue(np.all(np.diff(z) >= -1.0e-6))
                self.assertFalse(
                    np.any(np.diff([v["action"] for v in steps], axis=0)[:, [0, 2, 3, 4, 5]])
                )
                new_goal = pilot.read(relief / "done.json")["goal"]
                begin = pilot.read(next(s.root.glob("overview-*/plan.json")))["initial"]
                np.testing.assert_allclose(begin, new_goal, atol=1.0e-6)
                np.testing.assert_allclose(s.arm.position, self.target, atol=1.0e-6)

    def test_no_return_without_measured_lift_or_second_confirmation(self):
        with TemporaryDirectory() as folder:
            s = self.low_stop(Path(folder), stalled=True)
            with self.assertRaisesRegex(RuntimeError, "Нет подъёма по датчикам"):
                self.simulate(s, True)
            self.assertLess(s.arm.bus.write.call_count, 46)
            s.arm.bus.sync_write.assert_not_called()
        with TemporaryDirectory() as folder:
            s = self.low_stop(Path(folder))
            s.win.checkpoint.side_effect = [None, InterruptedError("Стоп оператором")]
            with self.assertRaises(InterruptedError):
                self.simulate(s, True)
            self.assertEqual(s.arm.bus.write.call_count, 46)
            s.arm.bus.sync_write.assert_not_called()

    def test_no_lift_on_ambiguous_source_load_or_held_object(self):
        for condition in ("missing", "closed", "other_arm", "held", "load", "too_low", "no_space"):
            with self.subTest(condition=condition), TemporaryDirectory() as folder:
                s = self.low_stop(Path(folder))
                src = s.root / "pick-bryd32c5"
                if condition == "missing":
                    (src / "failure.json").unlink()
                elif condition == "closed":
                    with (src / "steps.jsonl").open("a") as f:
                        f.write('{"phase":"close"}\n')
                elif condition == "other_arm":
                    s.arm.digest = "different"
                elif condition == "held":
                    s.measured[5] += 3.0
                elif condition == "load":
                    s.loads[1] = 260.0
                elif condition == "too_low":
                    s.measured[1] += 0.26
                else:
                    s.win.held.return_value = False
                    s.win.show.side_effect = [True] * 12 + [InterruptedError("Esc")]
                with self.assertRaises((RuntimeError, InterruptedError)):
                    self.simulate(s, True)
                s.arm.bus.write.assert_not_called()
                s.arm.bus.sync_write.assert_not_called()
