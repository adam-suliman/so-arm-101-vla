"""File hand-off between the controller and the isolated MCP process. No devices."""

from contextlib import ExitStack
import errno
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cap_bridge
import system2


class Transport(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(TemporaryDirectory()))
        self.s = system2.System2(self.root, "archive")
        self.s.folder.mkdir()
        self.s.index = 21
        self.s.proc = SimpleNamespace(poll=lambda: None)
        self.req = self.s.folder / "022.req"
        self.args = dict(observation="example", action="scan", view=14, reason="край")
        system2.save(self.req, dict(tool="cap_step", args=self.args))
        self.now = 0.0
        stack.enter_context(patch.object(system2, "sleep", self.advance))
        stack.enter_context(patch.object(system2, "perf_counter", lambda: self.now))

    def advance(self, delay):
        self.now += delay

    def test_locked_request_is_consumed_once_with_guard(self):
        original = system2.read
        calls = []

        def busy(p):
            calls.append(p)
            if len(calls) <= 3:
                raise PermissionError(errno.EACCES, "sharing violation")
            return original(p)

        guard = Mock()
        with patch.object(system2, "read", side_effect=busy):
            self.assertEqual(self.s._wait("cap_step", 0.0, guard), self.args)
        self.assertEqual(calls, [self.req] * 4)
        self.assertEqual(self.s.index, 22)
        self.assertEqual(self.s.read_retries, {"022.req": 3})
        self.assertEqual(guard.call_count, 4)
        self.assertFalse((self.s.folder / "023.req").exists())

    def test_operator_stop_during_lock_is_immediate(self):
        guard = Mock(side_effect=[None, InterruptedError("STOP")])
        with patch.object(
            system2, "read", side_effect=PermissionError(errno.EACCES, "busy")
        ) as read:
            with self.assertRaisesRegex(InterruptedError, "STOP"):
                self.s._wait("cap_step", 0.0, guard)
            read.assert_called_once_with(self.req)
        self.assertIsNone(self.s.pending)

    def test_persistent_lock_is_bounded(self):
        with patch.object(system2, "read", side_effect=PermissionError(errno.EACCES, "busy")):
            with self.assertRaisesRegex(PermissionError, "022.req"):
                self.s._wait("cap_step", 0.0, lambda: None)
        self.assertTrue(1.0 <= self.now < 1.02)
        self.assertIsNone(self.s.pending)

    def test_decision_deadline_still_applies(self):
        self.s.waited = 179.97
        with patch.object(system2, "read", side_effect=PermissionError(errno.EACCES, "busy")):
            with self.assertRaises(TimeoutError):
                self.s._wait("cap_step", 0.0, lambda: None)
        self.assertLess(self.now, 0.05)

    def test_bad_json_is_not_retried(self):
        self.req.write_bytes(b"{")
        with self.assertRaises(json.JSONDecodeError):
            self.s._wait("cap_step", 0.0, lambda: None)
        self.assertFalse(self.s.read_retries)

    def test_unrelated_access_error_is_propagated(self):
        exc = PermissionError(errno.EACCES, "unrelated")
        exc.winerror = 1314
        with patch.object(system2, "read", side_effect=exc) as read:
            with self.assertRaises(PermissionError):
                self.s._wait("cap_step", 0.0, lambda: None)
            read.assert_called_once_with(self.req)

    def test_reply_and_image_retries_do_not_republish_request(self):
        folder = self.s.folder
        system2.save(folder / "023.reply", dict(_images=1, observation="current"))
        (folder / "023-0.jpg").write_bytes(b"frame")
        original = Path.read_bytes
        seen = []

        def busy(p):
            seen.append(p.name)
            if seen.count(p.name) == 1:
                raise PermissionError(errno.EACCES, "busy")
            return original(p)

        with (
            patch.object(Path, "read_bytes", busy),
            patch.object(cap_bridge.time, "sleep"),
            patch.object(Path, "replace", autospec=True, side_effect=Path.replace) as publish,
        ):
            response = cap_bridge.exchange(folder, 23, "cap_observe", {})
        publish.assert_called_once()
        self.assertEqual(seen, ["023.reply"] * 2 + ["023-0.jpg"] * 2)
        self.assertEqual(json.loads(response["content"][0]["text"])["observation"], "current")
        self.assertEqual(response["content"][1]["data"], "ZnJhbWU=")
