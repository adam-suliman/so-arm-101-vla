"""Проверка старта штатного телеопа без доступа к портам."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from scripts.teleop_align import AXES, differences, match_idle_targets, release_supported


class Alignment(unittest.TestCase):
    def setUp(self):
        self.reg = {
            name: dict.fromkeys(AXES, value)
            for name, value in (
                ("Torque_Enable", 0),
                ("Operating_Mode", 0),
                ("Status", 0),
                ("Present_Load", 0),
                ("Goal_Position", 1500),
                ("Present_Position", 2300),
            )
        }
        self.arm = Mock()
        self.arm.calibration = {k: SimpleNamespace(range_min=500, range_max=3500) for k in AXES}
        self.arm.bus.sync_read.side_effect = lambda name, **kw: self.reg[name].copy()

        def write(name, values, *, normalize):
            self.assertFalse(normalize)
            self.reg[name] = values.copy()

        self.arm.bus.sync_write.side_effect = write

    def test_recorded_mismatch(self):
        leader = dict(zip(AXES, [3.25, 65.45, -65.05, 67.47, 18.06, 4.73]))
        follower = dict(zip(AXES, [-6.99, 65.45, -60.40, 74.90, 23.34, 26.86]))
        results = differences(leader, follower, self.arm.calibration)
        self.assertEqual(
            [k for k, (_, ok) in results.items() if not ok], ["shoulder_pan", "gripper"]
        )
        self.assertLess(results["shoulder_pan"][0], 0)
        self.assertGreater(results["gripper"][0], 0)

    def test_previous_targets_are_not_replayed(self):
        match_idle_targets(self.arm)
        self.arm.bus.sync_write.assert_called_once_with(
            "Goal_Position", self.reg["Present_Position"], normalize=False
        )
        self.assertEqual(self.reg["Goal_Position"], self.reg["Present_Position"])

    def test_never_replace_held_pose_or_enable_partial_arm(self):
        self.reg["Torque_Enable"] = dict.fromkeys(AXES, 1)
        match_idle_targets(self.arm)
        self.reg["Torque_Enable"]["gripper"] = 0
        with self.assertRaises(RuntimeError):
            match_idle_targets(self.arm)
        self.arm.bus.sync_write.assert_not_called()

    def test_no_release_by_default_or_under_load(self):
        self.reg["Torque_Enable"] = dict.fromkeys(AXES, 1)
        release_supported(self.arm, False)
        self.reg["Present_Load"]["shoulder_lift"] = -200
        with self.assertRaises(RuntimeError):
            release_supported(self.arm, True)
        self.arm.bus.sync_write.assert_not_called()
        self.reg["Present_Load"]["shoulder_lift"] = 0
        release_supported(self.arm, True)
        self.arm.bus.sync_write.assert_called_once_with(
            "Torque_Enable", dict.fromkeys(AXES, 0), normalize=False
        )

    def test_alarm_blocks_release_and_alignment(self):
        self.reg["Status"]["gripper"] = 32
        with self.assertRaises(RuntimeError):
            release_supported(self.arm, True)
        with self.assertRaises(RuntimeError):
            match_idle_targets(self.arm)
        self.arm.bus.sync_write.assert_not_called()
