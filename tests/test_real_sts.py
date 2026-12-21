"""Виртуальная шина STS. Нет открытия последовательных портов и камеры."""

from collections import deque
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
try:
    import numpy as np
    from real_ik_pilot import JOINTS, check_tracking
    from real_sts_limits import readonly_packet
    from src.real_ik_health import DriveFault, StsMonitor, check_calibrated
except ModuleNotFoundError as exc:
    if exc.name in ("numpy", "cv2", "scipy", "pxr"):
        raise unittest.SkipTest("Используйте .cache/teleop/venv") from exc
    raise

J = JOINTS[1]
G = JOINTS[-1]


class STSBus:
    """Настройки из чтения шести приводов 20.12.2026. Методы записи отсутствуют."""

    def __init__(self):
        self.motors = dict.fromkeys(JOINTS)
        data = json.loads(
            (ROOT / "outputs/calibration/follower/sylvanian_follower_arm.json").read_bytes()
        )
        self.cal = {k: SimpleNamespace(**data[k]) for k in JOINTS}
        self.reg = {
            k: dict.fromkeys(JOINTS, v)
            for k, v in dict(
                Max_Temperature_Limit=70,
                Unloading_Condition=44,
                Min_Voltage_Limit=40,
                Max_Voltage_Limit=140,
                Protection_Current=310,
                Overload_Torque=80,
                Max_Torque_Limit=1000,
                Torque_Enable=1,
                Status=0,
                Operating_Mode=0,
                Present_Temperature=36,
                Present_Voltage=119,
                Present_Current=18,
                Present_Load=130,
                Present_Position=0.0,
                Goal_Position=0.0,
            ).items()
        }
        for k, v in (
            ("Protection_Current", 250),
            ("Overload_Torque", 25),
            ("Max_Torque_Limit", 500),
        ):
            self.reg[k][G] = v
        for k, field in (
            ("Min_Position_Limit", "range_min"),
            ("Max_Position_Limit", "range_max"),
            ("Homing_Offset", "homing_offset"),
        ):
            self.reg[k] = {j: getattr(c, field) for j, c in self.cal.items()}
        self.queue = {}
        self.calls = []

    def burst(self, name, *samples, joint=J):
        self.queue[name, joint] = deque(samples)

    def read(self, name, joint, **kwargs):
        self.calls.append((name, joint))
        seq = self.queue.get((name, joint))
        item = seq.popleft() if seq else self.reg[name][joint]
        if isinstance(item, Exception):
            raise item
        return item

    def sync_read(self, name, **kwargs):
        return {j: self.read(name, j, **kwargs) for j in JOINTS}


class SensorTests(unittest.TestCase):
    def setUp(self):
        self.bus = STSBus()
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.log = Path(tmp.name) / "health.jsonl"

    def health(self):
        return StsMonitor(self.bus, JOINTS, self.bus.cal, self.log)

    def test_hardware_per_joint(self):
        self.bus.reg["Max_Temperature_Limit"][J] = 65
        m = self.health()
        self.assertEqual(m.profile["limit_c"], [70, 65, 70, 70, 70, 70])
        self.assertEqual(m.profile["load_raw"], [800] * 5 + [250])
        self.assertEqual(m.profile["current_raw"], [310] * 5 + [250])
        self.assertEqual(m.profile["max_torque_raw"], [1000] * 5 + [500])
        self.bus.reg["Max_Temperature_Limit"][J] = 66
        self.assertEqual(self.health().profile["limit_c"][1], 66)
        self.bus.reg["Present_Temperature"][J] = 65
        with self.assertRaisesRegex(DriveFault, J):
            m.inspect()

    def test_spikes_in_static_registers_and_no_mean(self):
        self.bus.burst("Max_Temperature_Limit", 99, 70, 70, 70)
        self.bus.burst("Protection_Current", ConnectionError("miss"), 310, 10, 310, 310)
        self.bus.burst("Max_Position_Limit", 65535)
        self.bus.burst("Homing_Offset", 9999)
        m = self.health()
        self.assertEqual(len(m.retries), 4)
        self.assertEqual(m.profile["limit_c"][1], 70)
        self.assertEqual(m.profile["current_raw"][1], 310)
        self.assertEqual(m.profile["position_max"][1], self.bus.cal[J].range_max)
        self.assertEqual(m.profile["offset"][1], self.bus.cal[J].homing_offset)
        self.bus.burst("Max_Temperature_Limit", 68, 70, 68, 70, 68)
        with self.assertRaisesRegex(DriveFault, "нет согласия"):
            self.health()

    def test_bad_device_protection_is_never_substituted(self):
        for name, value in (
            ("Unloading_Condition", 40),
            ("Overload_Torque", 0),
            ("Min_Voltage_Limit", 145),
            ("Max_Temperature_Limit", 255),
            ("Protection_Current", 0),
        ):
            with self.subTest(register=name):
                self.bus = STSBus()
                self.bus.reg[name][J] = value
                with self.assertRaises(DriveFault):
                    self.health()

    def test_check_calibration_independently(self):
        self.bus.burst("Homing_Offset", 123)
        self.assertEqual(len(check_calibrated(self.bus, JOINTS, self.bus.cal)), 1)
        self.bus.reg["Min_Position_Limit"][J] += 1
        with self.assertRaisesRegex(DriveFault, "калибровк"):
            check_calibrated(self.bus, JOINTS, self.bus.cal)
        with self.assertRaisesRegex(DriveFault, "калибровк"):
            self.health()

    def test_single_spikes_corrected_and_logged(self):
        m = self.health()
        m.inspect()
        for reg, spike in (
            ("Present_Temperature", 251),
            ("Present_Voltage", 0),
            ("Present_Current", 65535),
            ("Present_Load", 900),
        ):
            self.bus.burst(reg, spike)
        temp, volts = m.inspect()
        self.assertEqual(temp[1], 36)
        self.assertAlmostEqual(volts[1], 11.9)
        first, last = map(json.loads, self.log.read_bytes().splitlines())
        self.assertEqual(first["thermal_profile"]["load_raw"][5], 250)
        self.assertEqual(last["temp"][1], 251)
        self.assertEqual(last["checked_temp"][1], 36)
        self.assertEqual(len(last["checks"]), 4)
        self.assertEqual(last["recheck"][J], [36] * 3)

    def test_in_range_high_load_and_signed_current(self):
        self.bus.reg["Present_Current"][J] = 0x8000 + 309
        self.bus.reg["Present_Load"][J] = -799
        m = self.health()
        m.inspect()
        self.assertEqual(m.sample("Present_Current")[1], -309)
        self.assertEqual(m.sample("Present_Load")[1], -799)
        for value in [40, 140]:
            self.bus.reg["Present_Voltage"][J] = value
            self.assertAlmostEqual(m.inspect()[1][1], value * 0.1)

    def test_real_crossing_is_latched(self):
        for name, value, joint in (
            ("Present_Temperature", 70, J),
            ("Present_Voltage", 39, J),
            ("Present_Voltage", 141, J),
            ("Present_Current", 0x8000 + 310, J),
            ("Present_Load", -800, J),
            ("Present_Load", 250, G),
            ("Present_Current", 250, G),
        ):
            with self.subTest(name=name, value=value):
                self.bus = STSBus()
                m = self.health()
                self.bus.burst(name, value, value, joint=joint)
                with self.assertRaisesRegex(DriveFault, name):
                    m.inspect()
                with self.assertRaisesRegex(DriveFault, "Сеанс остановлен"):
                    m.sample("Present_Position", True)

    def test_alarm_during_retry_cannot_be_outvoted(self):
        for field, value in (("Status", 32), ("Operating_Mode", 1), ("Torque_Enable", 0)):
            with self.subTest(field=field):
                self.bus = STSBus()
                m = self.health()
                m.inspect()
                self.bus.burst("Present_Load", 957)
                self.bus.burst(field, self.bus.reg[field][J], value)
                with self.assertRaises(DriveFault):
                    m.sample("Present_Load")

    def test_no_torque_needed_in_readonly_mode(self):
        m = self.health()
        self.bus.reg["Torque_Enable"] = dict.fromkeys(JOINTS, 0)
        m.inspect(expect_torque=None)
        m.inspect(expect_torque=False)
        with self.assertRaisesRegex(DriveFault, "удержания"):
            m.inspect()

    def test_incomplete_packet(self):
        m = self.health()
        sync = self.bus.sync_read

        def missing(*args, **kw):
            raw = sync(*args, **kw)
            del raw[J]
            return raw

        self.bus.sync_read = missing
        with self.assertRaisesRegex(DriveFault, "неполный"):
            m.inspect()

    def test_faulted_pose_and_tracking_are_rechecked_synchronously(self):
        m = self.health()
        m.inspect()
        arm = SimpleNamespace(health=m)
        self.bus.burst("Present_Position", 120.0)
        self.assertEqual(m.sample("Present_Position", True)[1], 0.0)
        self.bus.burst("Present_Position", 99.0, 1.0, 1.1, 1.2)
        self.bus.burst("Present_Position", 1.0, 1.2, 1.5, 1.7, joint=G)
        pose = m.sample("Present_Position", True)
        self.assertEqual((pose[1], pose[5]), (1.2, 1.7))
        prev = np.zeros(6)
        self.bus.burst("Present_Position", 0.4, 0.5, 0.5, 0.5)
        bounds = np.ones(5) * 4.5
        bad = np.array([0, 5, 0, 0, 0, 0])
        self.assertEqual(check_tracking(arm, bad, prev, bounds)[1], 0.5)
        self.bus.reg["Present_Position"][J] = 5.0
        with self.assertRaisesRegex(RuntimeError, "Отставание shoulder_lift"):
            check_tracking(arm, bad, prev, bounds)
        self.assertTrue((self.log.parent / "sensors.jsonl").is_file())
        self.assertEqual(len(self.log.read_bytes().splitlines()), 1)

    def test_command_beyond_encoder_range_rejected(self):
        m = self.health()
        self.bus.reg["Goal_Position"][J] = -111.0
        with self.assertRaisesRegex(DriveFault, "Цель вне калибровки"):
            m.sample("Goal_Position", True)

    def test_readonly_protocol(self):
        def make(*seq):
            packet = [255, 255, *seq]
            packet.append(255 - sum(seq) % 256)
            return bytes(packet)

        for packet, name in (
            (make(1, 2, 1), "PING"),
            (make(1, 4, 2, 13, 1), "READ"),
            (make(254, 10, 130, 60, 2, 1, 2, 3, 4, 5, 6), "SYNC_READ"),
        ):
            self.assertEqual(readonly_packet(packet), name)
        for packet in (
            b"",
            make(1, 4, 3, 40, 1),
            make(254, 4, 131, 40, 1),
            make(1, 4, 2, 13, 1)[:-1] + b"\x00",
            make(1, 2, 6),
            make(254, 2, 5),
        ):
            with self.assertRaises(ValueError):
                readonly_packet(packet)


if __name__ == "__main__":
    unittest.main()
