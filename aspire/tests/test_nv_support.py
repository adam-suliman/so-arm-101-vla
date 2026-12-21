"""The connection, renewal and release guards cannot issue a motor command."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase, mock
import numpy as np
import nv_support as nv


class Stationary(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.time = 100.0
        self.frozen = False
        self.index = 0
        self.pose = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 30.0])
        self.events = []
        self.img = np.zeros((16, 16, 3), dtype=np.uint8)
        self.win = NS(ready=False, show=mock.Mock(), held=lambda: self.win.ready)
        self.s = NS(
            win=self.win,
            cam=self,
            arm=self,
            s2=NS(waited=119.0),
            segment=1,
            log=lambda key, **kw: self.events.append(key),
            pause_planner=lambda: self.events.append("close"),
            resume_planner=lambda: self.events.append("connect"),
        )
        patch = mock.patch.multiple(
            nv, RUNS=self.folder, perf_counter=lambda: self.time, sleep=self.sleep
        )
        patch.start()
        self.addCleanup(patch.stop)

    def sleep(self, dt):
        self.time += dt

    def get(self, field=None):
        return self.pose.copy()

    def inspect(self):
        self.events.append("health")

    @property
    def sample(self):
        self.index += 1
        return (self.index, 100.0 if self.frozen else self.time, self.img)

    def test_connect_disarmed(self):
        nv.parked(self.s, lambda: self.events.append("connect"), "waiting")
        self.assertEqual(self.events[:2], ["health", "connect"])
        self.assertFalse(self.win.ready)

    def test_no_false_success_for_release(self):
        report = nv.describe_result(dict(result="released"))
        self.assertIn("не подтверждено", report)
        self.assertNotIn("полностью", report)
        placement = dict(
            center="inside",
            stable=True,
            overlap="partial",
            relative_release=dict(available=True, box_minus_marker_mm=[14, 19]),
        )
        report = nv.describe_result(dict(result="released", placement=placement))
        self.assertIn("частичное", report)
        self.assertIn("[14, 19]", report)
        placement.update(center="outside", overlap="full")
        self.assertIn(
            "проверьте снимки", nv.describe_result(dict(result="released", placement=placement))
        )
        self.assertNotIn(
            "Выпуск выполнен", nv.describe_result(dict(result="empty", placement=placement))
        )

    def test_startup_abort_survives_release_of_key(self):
        with mock.patch.object(nv, "stop_pressed", side_effect=[False, True, False]):
            with nv.StartupStop() as startup:
                self.assertTrue(startup.stopped.wait(1))
                startup.close()
                with self.assertRaises(InterruptedError):
                    startup.check()
            self.assertFalse(startup.thread.is_alive())

    def test_startup_to_window_handoff(self):
        with mock.patch.object(nv, "stop_pressed", return_value=False):
            with nv.StartupStop() as startup:
                startup.check()
                startup.close()
                startup.check()
            self.assertFalse(startup.thread.is_alive())

    def test_movement_during_connection(self):
        def move():
            self.pose[0] += 2.0
            self.time += 0.5

        with self.assertRaisesRegex(RuntimeError, "Смещение"):
            nv.parked(self.s, move, "waiting")

    def test_stop_before_connection(self):
        (self.folder / "STOP").touch()
        with self.assertRaisesRegex(RuntimeError, "Остановка"):
            nv.parked(self.s, self.s.resume_planner, "waiting")
        self.assertEqual(self.events, [])

    def test_gc_resumes_on_error(self):
        with mock.patch.object(nv, "gc") as collector:
            collector.get_freeze_count.return_value = 0
            with self.assertRaises(InterruptedError):
                with nv.loaded_runtime():
                    collector.freeze.assert_called_once()
                    raise InterruptedError("STOP")
            collector.unfreeze.assert_called_once()
            collector.get_freeze_count.return_value = 100
            with nv.loaded_runtime():
                pass
            collector.freeze.assert_called_once()
            collector.unfreeze.assert_called_once()

    def test_last_message_only_from_active_session(self):
        self.assertIsNone(nv.message_before_exit(self.folder))
        p = self.folder / "system2"
        p.mkdir()
        msg = b'{"type":"item.completed","item":{"type":"agent_message","text":"hand visible"}}\n'
        (p / "events.jsonl").write_bytes(msg)
        self.assertEqual(nv.message_before_exit(self.folder), "hand visible")
        q = p / "resume-002"
        q.mkdir()
        self.assertIsNone(nv.message_before_exit(self.folder))
        (q / "events.jsonl").write_bytes(
            msg + b'{"type":"item.completed","item":{"type":"mcp_tool_call"}}\n'
        )
        self.assertIsNone(nv.message_before_exit(self.folder))

    def test_no_renewal_after_stop(self):
        with self.assertRaisesRegex(RuntimeError, "Стоп"):
            nv.renewal(self.s, lambda s: True)
        self.assertEqual(self.events, [])

    def test_renewal_is_disarmed(self):
        self.win.ready = True
        nv.renewal(self.s, lambda s: True)
        self.assertFalse(self.win.ready)
        self.assertEqual(self.events, ["renew_agent", "close", "connect"])

    def test_fresh_frames(self):
        self.win.ready = True
        stamps = nv.sample_release(self.s, self.folder, lambda s: True)
        self.assertEqual(len(set(k for k, t in stamps)), 4)
        self.assertGreaterEqual(stamps[3][1] - stamps[0][1], 1.0)
        self.assertEqual(len(list(self.folder.glob("goal-*.png"))), 4)
        self.assertGreaterEqual(self.events.count("health"), 4)

    def test_frozen_frame_is_not_evidence(self):
        self.win.ready = self.frozen = True
        with self.assertRaisesRegex(RuntimeError, "кадров"):
            nv.sample_release(self.s, self.folder, lambda s: True)
        self.assertFalse((self.folder / "goal-1.png").exists())

    def test_stop_during_release(self):
        self.win.ready = True
        self.win.show.side_effect = lambda *_: (self.folder / "STOP").touch()
        with self.assertRaisesRegex(RuntimeError, "Стоп"):
            nv.sample_release(self.s, self.folder, lambda s: True)
        self.assertFalse((self.folder / "goal-0.png").exists())
