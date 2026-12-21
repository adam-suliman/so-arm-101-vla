"""Проверка STS и журнала ASPIRE на виртуальной шине. Реальный порт не открывается."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock
from types import SimpleNamespace
from contextlib import redirect_stdout
from io import StringIO

from stand import a


class DriveHealth(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        arm = self.arm = object.__new__(a.Follower)
        arm.health = None
        arm.monitor = Path(tmp.name) / "health.jsonl"
        arm.bus = Mock()
        self.pan = iter([36])
        self.registers = {
            "Max_Temperature_Limit": 70,
            "Unloading_Condition": 44,
            "Status": 0,
            "Torque_Enable": 1,
            "Present_Voltage": 119,
            "Max_Torque_Limit": 500,
            "Operating_Mode": 0,
        }
        self.registers.update(
            Min_Voltage_Limit=40,
            Max_Voltage_Limit=140,
            Protection_Current=310,
            Overload_Torque=80,
            Min_Position_Limit=0,
            Max_Position_Limit=4095,
            Homing_Offset=0,
            Present_Load=50,
            Present_Current=9,
        )
        arm.bus.motors = dict.fromkeys(a.JOINTS)
        arm.robot = SimpleNamespace(
            calibration={
                k: SimpleNamespace(range_min=0, range_max=4095, homing_offset=0) for k in a.JOINTS
            }
        )

        def read(name, joint, **kwargs):
            if name == "Present_Temperature":
                return next(self.pan) if joint == "shoulder_pan" else 38
            return self.registers[name]

        arm.bus.read.side_effect = read
        arm.bus.sync_read.side_effect = lambda name, **kw: dict.fromkeys(
            a.JOINTS, self.registers[name]
        )

        self.connect()

    def connect(self):
        with redirect_stdout(StringIO()):
            self.arm.connect_monitor()

    def tearDown(self):
        self.arm.bus.write.assert_not_called()
        self.arm.bus.sync_write.assert_not_called()

    def test_spike_rechecked_and_preserved_for_astra(self):
        self.pan = iter([36, 78, 36, 36, 36])
        self.arm.inspect()
        self.assertEqual(self.arm.inspect()[0][0], 36)
        first, last = [json.loads(line) for line in self.arm.monitor.read_bytes().splitlines()]
        self.assertEqual(first["thermal_profile"]["unloading"], [44] * 6)
        self.assertEqual(last["temp"][0], 78)
        self.assertEqual(last["checked_temp"][0], 36)
        self.assertEqual(last["recheck"]["shoulder_pan"], [36] * 3)
        self.assertEqual(len(last["recheck_time"]["shoulder_pan"]), 3)

    def test_no_fixed_67_cutoff(self):
        self.pan = iter([66, 67, 68, 69])
        for t in range(66, 70):
            self.assertEqual(self.arm.inspect()[0][0], t)

    def test_hardware_error_or_torque_loss_stops_even_with_cold_reading(self):
        self.registers["Status"] = 4
        with self.assertRaisesRegex(RuntimeError, "перегрев"):
            self.arm.inspect()
        self.registers.update(Status=0, Torque_Enable=0)
        self.connect()
        with self.assertRaisesRegex(RuntimeError, "удержания"):
            self.arm.inspect()

    def test_unconfirmed_protection_does_not_start(self):
        self.registers["Unloading_Condition"] = 40
        with self.assertRaisesRegex(RuntimeError, "защита STS"):
            self.connect()

    def test_reconnect_uses_new_eeprom_limit(self):
        self.registers["Max_Temperature_Limit"] = 67
        self.connect()
        self.pan = iter([67, 67])
        with self.assertRaisesRegex(RuntimeError, "Present_Temperature"):
            self.arm.inspect()
