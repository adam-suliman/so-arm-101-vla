"""Малые CPU-проверки сценария перезахвата. Нет соединения с Kit, политикой или оборудованием."""

from __future__ import annotations

import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.append(str(ROOT / ".cache/simv4-extra"))

import simv4_slots_slip as cli
import simv4_slots_slip_protocol as plan
import simv4_slots_slip_core as core
import simv4_slots_slip_review as review
from simv4_slots_slip_physical import replay, verify_replay, exact_measurement
from simv4_horizon_run import controller, scan_motion, stations, STRIDE
from src.simv4_cases import reset_pose
from src.simv4_score import score


SCAN = scan_motion(stations())[0]
CASE = dict(id="synthetic", start=[0.15, 0.04], goal=[0.19, -0.11], yaw=0.4)


class MockSim:
    """Локальная модель интерфейса step. Проверяет касание, не имитирует PhysX."""

    def __init__(self):
        self.calls = []
        self.occupied = False

    def reset(self, pose, home, goal):
        self.reset_args = (pose, home, goal)
        return np.r_[home, pose, np.zeros(8)].astype("f")

    def step(self, commands):
        self.calls.append(commands.copy())
        obs = np.pad(commands, ((0, 0), (0, 15)))
        if len(commands) == len(SCAN):
            self.occupied = True
        if len(commands) == STRIDE:
            if np.max(commands[:, 5]) > 1.0:
                self.occupied = False
            if self.occupied:
                obs[:, 5] += 0.2
        self.last = obs
        return obs


def events(first=300, again=True, second=450):
    chunks = [("scan", len(SCAN))]
    chunks.extend([("predict", STRIDE)] * (first // STRIDE))
    if again:
        chunks += [("retry", 99), ("scan", len(SCAN))]
        chunks.extend([("predict", STRIDE)] * (second // STRIDE))
    chunks += [("home", 77)]
    t = 0
    rows = []
    for name, length in chunks:
        rows.append(dict(name=name, begin=t, end=t + length))
        t += length
    return rows


def transmit(seq):
    sim = MockSim()
    env = core.SlipEnvironment(sim, Path("not-written"), SCAN)
    env.reset(reset_pose(CASE), stations()[0], CASE["goal"])
    rng = np.random.default_rng(9901)
    for row in seq:
        length = row["end"] - row["begin"]
        nominal = rng.normal(0.0, 0.008, size=(length, 6)).astype("f")
        if row["name"] == "scan":
            nominal = SCAN.copy()
        snapshot = nominal.copy()
        actual = env.step(nominal)
        core.bits(nominal, snapshot, "Изменён вход")
        core.bits(actual, sim.last, "Изменён ответ")
    rec = env.record
    issued = np.vstack(rec["issued"])
    applied = np.vstack(rec["applied"])
    core.bits(applied, np.vstack(sim.calls), "Команды не переданы в симулятор")
    return issued, applied, np.asarray(rec["ends"], dtype=np.int64)


def attempt():
    seq = events()
    issued, applied, ends = transmit(seq)
    evidence = core.verify_commands(seq, issued, applied, ends)
    n = int(ends[-1])
    trace = np.zeros((n, 21), dtype=np.float64)
    trace[:, 5] = 1.05
    first = seq[0]["end"]
    second = next(e["end"] for e in seq if e["name"] == "scan" and e["begin"] > 0)
    loss = first + 224
    pose = reset_pose(CASE)
    pose[2] -= 0.001
    trace[:, 6:13] = pose
    for a, b in ((first + 165, loss), (second + 165, second + 340)):
        trace[a:b, 5] = 0.26
        trace[a:b, 8] += 0.052
        trace[a:b, 19:21] = 0.5
    # Фактическая потеря обеих сил начинается до полного раскрытия.
    trace[loss : loss + 3, 5] = 0.38
    trace[loss : loss + 3, 8] += [0.052, 0.030, 0.010]
    trace[second + 270 :, 6:8] += np.subtract(CASE["goal"], CASE["start"])
    decision = dict(outcome="retry", monitor=[dict(at=200, held=True), dict(at=300, held=False)])
    next_decision = dict(outcome="end", blocks=[{}] * 45, scan=dict(estimate={}))
    row = dict(
        id=CASE["id"],
        events=seq,
        decisions=[decision, next_decision],
        eval_from=second,
        scans=2,
        returned=True,
        track_sha="placeholder",
    )
    scored = score(trace[second:], CASE["goal"])
    row.update(scored, completed=scored["success"], strict=scored["full"])
    return row, trace, evidence, loss


class VerifySlip(unittest.TestCase):
    def test_protocol(self):
        options = cli.parse(["--dev"])
        self.assertEqual(options.stage, "dev")
        for stage in ("dev", "test", "six"):
            name = plan.NAMES[stage]
            self.assertEqual(plan.stage_of(name), stage)
            self.assertEqual(cli.parse(["--review", name]).review, name)
            self.assertEqual(cli.parse(["--physical", name]).physical, name)
            cfg = plan.params(stage, plan.PILOT)
            self.assertEqual(cfg["attempts"], 2)
            self.assertTrue(plan.kit_args(cfg).kit)
        self.assertEqual(plan.params("dev", plan.PILOT)["count"], 4)
        self.assertEqual(plan.params("test", plan.PILOT)["count"], 128)
        with self.assertRaises(ValueError):
            plan.stage_of("tempo-slots-dev1")
        self.assertEqual(plan.params("six", dict(plan.PILOT, vision="multi"))["vision"], "six")

    def test_window(self):
        seq = events()
        issued, applied, ends = transmit(seq)
        evidence = core.verify_commands(seq, issued, applied, ends)
        active = evidence["changed"]
        self.assertEqual(active, list(range(len(SCAN) + 220, len(SCAN) + 255)))
        self.assertEqual(len(active), 35)
        core.bits(issued[:, :5], applied[:, :5], "другие оси")
        core.bits(applied[: active[0]], issued[: active[0]], "до открытия")
        core.bits(applied[active[-1] + 1 :], issued[active[-1] + 1 :], "после открытия")
        self.assertAlmostEqual(float(applied[active[17], 5]), 1.15, places=6)
        complete = core.submit(issued[len(SCAN) : len(SCAN) + 300], 0)
        core.bits(complete, applied[len(SCAN) : len(SCAN) + 300], "разбиение на блоки")

    def test_no_late_injection(self):
        for history in (events(0, False), events(200), events(200, True, 0)):
            issued, applied, ends = transmit(history)
            result = core.verify_commands(history, issued, applied, ends)
            self.assertFalse(result["changed"])
            core.bits(applied, issued, "постороннее вмешательство")

    def test_zero_and_bitwise(self):
        with self.assertRaises(ValueError):
            core.bits(np.array([0.0]), np.array([-0.0]), "signed zero")
        seq = events()
        issued, applied, ends = transmit(seq)
        for t, axis in ((0, 0), (len(SCAN) + 222, 4), (len(SCAN) + 246, 5), (-1, 5)):
            bad = applied.copy()
            bad[t, axis] = np.nextafter(bad[t, axis], np.float32(5.0))
            with self.assertRaises(ValueError):
                core.verify_commands(seq, issued, bad, ends)
        with self.assertRaises(ValueError):
            core.verify_commands(seq, issued, applied, ends[:-1])

    def test_stock_controller(self):
        fake = MockSim()
        env = core.SlipEnvironment(fake, Path("not-written"), SCAN)
        env.reset(reset_pose(CASE), stations()[0], CASE["goal"])
        sections = []
        latest = []
        prompts = []
        cursor = 0

        def drive(cmd, name):
            first = sum(len(x) for x in fake.calls)
            sensed = env.step(cmd)
            latest[:] = [sensed]
            sections.append(dict(name=name, begin=first, end=first + len(cmd)))
            return sensed[:, :6].copy()

        def observe(indices):
            return [(r[:6].copy(), np.zeros((3, 4, 3), np.uint8)) for r in latest[0][indices]]

        def ask(frames):
            nonlocal cursor
            self.assertTrue(all(len(pair) == 2 and pair[0].shape == (6,) for pair in frames))
            prompts.append(len(frames))
            if len(frames) == 9:
                cursor = 0
                return {"estimate": {}}
            output = np.tile(stations()[-1], (50, 1))
            output[:, 5] = 0.0
            cursor += 10
            return dict(tick=cursor - 10, actions=output.tolist())

        decisions = controller(drive, observe, ask, 2)
        self.assertEqual([r["outcome"] for r in decisions], ["retry", "end"])
        self.assertEqual([r["held"] for r in decisions[0]["monitor"]], [True, False])
        self.assertEqual([r["held"] for r in decisions[1]["monitor"]], [True, True])
        self.assertEqual(prompts, [9] + [1] * 30 + [9] + [1] * 45)
        record = env.record
        core.verify_commands(
            sections,
            np.vstack(record["issued"]),
            np.vstack(record["applied"]),
            np.asarray(record["ends"], dtype=np.int64),
        )
        self.assertEqual(sections[-1]["name"], "home")

    def test_strict_success(self):
        row, trace, actuator, k = attempt()
        check = review.assess(0, CASE, row, trace, actuator)
        self.assertEqual(check["loss"]["contact_tick"], k)
        self.assertAlmostEqual(check["loss"]["at_contact_loss_mm"], 52.0, places=5)
        self.assertTrue(check["loss"]["fallen"])
        self.assertTrue(check["raised_again"] and check["carried_again"])
        self.assertTrue(check["recovered_full"])
        self.assertEqual(review.summarize([check])["complete_rate"]["pct"], 100.0)

    def test_required_release_and_fall(self):
        row, trace, proof, k = attempt()
        for kind in (
            "too_low",
            "no_fall",
            "late_fall",
            "one_finger",
            "short_grip",
            "early_loss",
            "old_gap",
        ):
            altered = trace.copy()
            if kind == "too_low":
                altered[k, 8] -= 0.033
            elif kind == "no_fall":
                altered[k : k + 16, 8] = trace[k, 8]
            elif kind == "late_fall":
                altered[k + 1 : k + 16, 8] = trace[k, 8] - 0.015
            elif kind == "one_finger":
                altered[k : k + 40, 19] = 0.018
            elif kind == "short_grip":
                altered[: proof["changed"][0] - 5, 19] = 0.0
            elif kind == "early_loss":
                altered[proof["changed"][0] - 1 : k, 19:] = 0.0
            else:
                altered[k - 12 : k - 8, 19:] = 0.0
            result = review.contact_loss(altered, proof)
            self.assertFalse(result["fallen"], kind)
        self.assertFalse(review.contact_loss(trace, dict(proof, changed=[]))["fallen"])

    def test_standard_success_without_sustained_carry(self):
        row, trace, proof, _ = attempt()
        start = row["eval_from"]
        trace[start + 250 : start + 253, 19:21] = 0.0
        item = review.assess(0, CASE, row, trace, proof)
        self.assertTrue(item["completed"])
        self.assertTrue(item["raised_again"])
        self.assertFalse(item["carried_again"] or item["recovered"])
        self.assertEqual(item["status"], "second_not_carried")

    def test_second_search_and_return(self):
        row, trace, proof, _ = attempt()
        row.update(returned=False, completed=False, strict=False)
        self.assertEqual(review.assess(0, CASE, row, trace, proof)["status"], "no_return")
        row["events"] = events(300, True, 0)
        row["decisions"][-1] = dict(scan={"error": "unobserved"}, outcome="no_search", blocks=[])
        row.update(outcome="no_search", success=False, full=False)
        item = review.assess(0, CASE, row, trace[: row["events"][-1]["end"]], proof)
        self.assertEqual(item["status"], "second_no_search")
        self.assertFalse(item["recovered"])

    def test_denominators(self):
        row, trace, proof, _ = attempt()
        success = review.assess(0, CASE, row, trace, proof)
        no_loss = review.assess(1, CASE, row, trace, dict(proof, changed=[]))
        no_loss["id"] = "miss"
        scores = review.summarize([success, no_loss])
        self.assertEqual(scores["complete_rate"]["pct"], 50.0)
        self.assertEqual(scores["standard_rate"]["pct"], 100.0)
        self.assertEqual(scores["conditioned_on_fall"]["pct"], 100.0)
        self.assertIsNone(review.rate(0, 0)["pct"])

    def test_physical_replay(self):
        sim = MockSim()
        cmd = np.zeros((25, 6), dtype="f")
        first, trace = replay(sim, CASE, cmd, [9, 19, 25])
        self.assertEqual([len(x) for x in sim.calls], [9, 10, 6])
        verify_replay(MockSim(), CASE, cmd, [9, 19, 25], first, trace)
        other = trace.copy()
        other[11, 1] = -0.0
        with self.assertRaises(ValueError):
            exact_measurement(trace, other, "modified")
        for ends in ([], [6, 6, 25], [2, 26], [2, 18], [1.2, 25.0]):
            with self.assertRaises(ValueError):
                replay(MockSim(), CASE, cmd, ends)

    def test_in_memory_recording(self):
        fake = MockSim()
        env = core.SlipEnvironment(fake, Path("not-written"), SCAN)
        env.reset(reset_pose(CASE), stations()[0], CASE["goal"])
        env.step(SCAN)
        env.step(np.zeros((STRIDE, 6), dtype="f"))

        class Memory(io.BytesIO):
            def __exit__(self, *a):
                pass

        buf = Memory()
        with patch.object(Path, "mkdir"), patch.object(Path, "open", return_value=buf):
            env.flush()
            env.flush()
        self.assertEqual(env.index, 1)
        self.assertIsNone(env.record)
        buf.seek(0)
        with np.load(buf, allow_pickle=False) as archive:
            self.assertEqual(set(archive.files), {"initial", "track", "issued", "applied", "ends"})
            core.bits(archive["applied"], np.vstack(fake.calls), "Привод")
            self.assertEqual(archive["track"].shape, (len(SCAN) + STRIDE, 21))


if __name__ == "__main__":
    unittest.main(verbosity=2)
