"""Пороговые тесты таймаута на искусственном времени. Без реальных запусков Kit и GPU."""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import simv4_isaac_capped_long as timer


class TestTimer(unittest.TestCase):
    def test_bounds(self):
        self.assertIsNone(timer.stop_reason(900, 2250, 3100))
        self.assertEqual(timer.stop_reason(900.1, 2250, 3100), "time")
        self.assertEqual(timer.stop_reason(1, 2249, 3100), "commit")
        self.assertEqual(timer.stop_reason(1, 2250, 3099), "ram")
        self.assertFalse(timer.hard_stop(930, 1900))
        self.assertTrue(timer.hard_stop(930.1, 1900))
        self.assertTrue(timer.hard_stop(0, 1899))

    def test_guard(self):
        for t, commit, reason, forced in [
            (425, 2300, None, False),
            (910, 2340, "time", False),
            (935, 6970, "time", True),
            (5, 2060, "commit", False),
            (1, 1840, "commit", True),
        ]:
            proc, done = Mock(), Mock()
            proc.poll.side_effect = [None, 0]
            done.is_set.return_value = False
            with (
                patch.object(timer.c, "emergency_stop", return_value=222) as kill,
                patch.object(timer.time, "monotonic", side_effect=[0, t]),
                patch.object(timer, "save") as save,
                patch.object(timer.f, "memory", return_value=(commit, 8100)),
            ):
                timer.guard(proc, MagicMock(), done)
                self.assertEqual(save.call_args.args[1]["minimum"], commit)
                self.assertEqual(save.call_args.args[1]["stop"], reason)
                self.assertEqual(kill.called, forced)

    def test_resources(self):
        for t, commit, reason in [
            (425, 2350, None),
            (900.2, 2350, "time"),
            (934, 2350, "time"),
            (3, 1910, "commit"),
        ]:
            proc = Mock()
            proc.poll.side_effect = [None, 0, 0]
            folder = MagicMock()
            folder.__truediv__.return_value.is_file.return_value = False
            process = Mock()
            process.children.return_value = []
            process.memory_info.return_value = SimpleNamespace(rss=1024, private=2048)
            before = dict(commit=7780, ram=9810, vram=6500, disk=3800)
            with (
                patch.object(timer.c, "emergency_stop", return_value=222) as kill,
                patch.object(timer, "save"),
                patch("builtins.print"),
                patch.object(timer.time, "monotonic", side_effect=[0, t, t]),
                patch.object(timer.c, "free", return_value=dict(before, commit=commit)),
                patch.object(timer, "shaders", return_value=({}, 0, 0)),
                patch.object(timer, "compile_report", return_value={}),
                patch.object(timer.c, "engine_stats", return_value={}),
                patch("psutil.Process", return_value=process),
            ):
                result = timer.monitor(proc, folder, before, True, 2250)
                self.assertEqual(result["minimum_free"]["commit"], commit)
                self.assertEqual(result["stop"], reason)
                self.assertEqual(kill.called, t > 930 or commit < 1900)

    def test_shader_groups(self):
        path = MagicMock()
        path.exists.return_value = True
        path.read_text.return_value = "\n".join(
            [
                "SHADER COMPILATION: took: 31ms | one",
                "SHADER COMPILATION: took: 49ms | two",
                "SHADER COMPILATION: took: 5ms | one",
            ]
        )
        self.assertEqual(timer.shaders(path), ({"one": 31, "two": 49}, 3, 0.085))


if __name__ == "__main__":
    unittest.main()
