"""CPU-only contract tests. No simulator, CUDA, network, robot, display or file writes."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import simv4_slots_live_tests as fake
import simv4_unified as main
import simv4_unified_spec as spec
import simv4_unified_core as core
import simv4_unified_audit as audit
import simv4_unified_video as video
import simv4_unified_loss as loss
import simv4_unified_report as report
from src.simv4_cases import vertices, reset_pose

SCENE = spec.flat(213_000_000, "field", 0.085)


def sample(phase="none", stop=3, variant="direct", gap=None, case=SCENE, unstable=False):
    sim, camera, client, folder = (
        fake.Table(gap, unstable),
        fake.Camera(),
        fake.Local(stop),
        fake.Archive(),
    )
    config = spec.design("pilot", variant, "six")
    with patch.object(np, "savez", fake.store_npz):
        row = core.trial(sim, case, config, camera, client, folder, "clean", phase)
    assert sim.reset_count == 1 and camera.index == len(row["captures"])
    data = (folder / (case["id"] + ".npz")).arrays()
    row.update(wall=0.0)
    return json.loads(json.dumps(row, allow_nan=False)), data, client


def replay(row, data, variant, stop, case=SCENE):
    loss.verify_drive(row, data["issued"], data["commands"], row["challenge"]["phase"])
    loss.verify_monitor(row, data["track"], data["issued"])
    return audit.audit_stream(
        case,
        row,
        data,
        fake.Camera(),
        variant,
        fake.PARAMS,
        session=fake.Local(stop).session,
        calibrator=fake.memory_calibrate,
    )


def drop_fixture(phase, height=0.052):
    row, data, client = sample(phase)
    trace = data["track"]
    command = row["challenge"]["changed"][0]
    begin = row["challenge"]["first"]
    # Синтетические факты контакта только для независимого скорера. Давление не читает контроллер.
    release = command + 3
    trace[begin + 140 : release, 19:21] = 0.04
    trace[begin + 140 : release, 5] = 0.30
    trace[begin + 160 : release + 1, 8] += height
    trace[release + 1, 8] += height * 0.6
    return row, trace, release


class Setup(unittest.TestCase):
    def test_preassigned(self):
        all_seeds = set()
        for group in spec.GROUPS:
            cfg = spec.design(group, "bridge", "precision")
            scenes, effects, phases = spec.cases(cfg)
            self.assertEqual(len(scenes), cfg.count)
            self.assertEqual(len(effects), cfg.count)
            self.assertEqual(len(phases), cfg.count)
            self.assertEqual(scenes, spec.cases(spec.design(group, "nine", "six"))[0])
            for scene in scenes:
                self.assertNotIn(scene["seed"], all_seeds)
                all_seeds.add(scene["seed"])
        self.assertEqual(
            all_seeds, set(range(213000000, 213000010)) | set(range(214000000, 214000640))
        )

    def test_exact_edges(self):
        center, half, mark = spec.bounds()
        for name in ("goal-edge", "rabbit-edge"):
            margins = []
            for scene in spec.cases(spec.design(name, "direct", "six"))[0]:
                if name == "goal-edge":
                    free = half - abs(scene["goal"] - center) - mark
                else:
                    free = (half - abs(vertices(reset_pose(scene))[0, :, :2] - center)).min(0)
                self.assertGreaterEqual(min(free), -1e-9)
                self.assertLess(min(free), 1e-9)
                margins.append(max(free) < 1e-9)
            self.assertEqual(sum(margins), 32)

    def test_demo_reproducibility_and_geometry(self):
        name = spec.PREFIX + "demo-a"
        with patch.object(spec, "chosen", return_value=("bridge", "six")):
            plain = spec.demo(name, "demo_anywhere", 7, 2)
            forced = spec.demo(name, "demo_anywhere", 7, 2, "combined", phase="late")
            self.assertEqual(spec.cases(plain)[0], spec.cases(forced)[0])
            falling = spec.demo(name, "demo_drop", 7, 2, "combined", phase="transfer")
            self.assertIn("quaternion_wxyz", spec.cases(falling)[0][0])
            explicit = spec.demo(
                name, "demo_anywhere", 7, 1, scene=[210.0, 100.0, 30.0, 220.0, -130.0]
            )
            item = spec.cases(explicit)[0][0]
            self.assertEqual(item["start"], [0.210, 0.100])
            self.assertEqual(item["goal"], [0.220, -0.130])
            self.assertAlmostEqual(item["yaw"], np.pi / 6)
            explicit.scene[0] = -99.0
            with self.assertRaises(ValueError):
                spec.cases(explicit)
            with self.assertRaises(ValueError):
                spec.demo(name, "demo_drop", 7, 1, scene=[210.0, 100.0, 30.0, 220.0, -130.0])
        for bad in (
            "../../xyz",
            "tempo-unified-demo-../../run",
            "field/one",
            "tempo-unified-demo-slip",
        ):
            with self.assertRaises(ValueError):
                spec.checked_name(bad)

    def test_arguments(self):
        with patch.object(sys, "argv", ["unified", "--run", "pilot", "--vision", "precision"]):
            self.assertEqual(main.arguments().vision, "precision")
        with patch.object(
            sys,
            "argv",
            [
                "unified",
                "--demo",
                "demo_drop",
                "--name",
                "tempo-unified-demo-a",
                "--begin",
                "1",
                "--count",
                "2",
                "--loss-phase",
                "late",
            ],
        ):
            self.assertEqual(main.arguments().loss_phase, "late")

    def test_mask_and_detector(self):
        self.assertEqual(spec.verify_model()["drop_q"], 1.0)
        mask = spec.locked.projection()["nonzero_by_column"]
        self.assertEqual(mask[:6], [0] * 6)
        self.assertGreater(min(mask[6:]), 0)
        q = np.zeros((10, 6), np.float32)
        for deg, expected in (
            (0, False),
            (6.99, False),
            (7.01, True),
            (21.0, True),
            (33.99, True),
            (34.1, False),
        ):
            x = q.copy()
            x[:, 5] = np.deg2rad(deg)
            self.assertEqual(core.sample_gap(x, q, 200)["held"], expected)
        x[:, 5] = np.deg2rad(15.0)
        x[-1, 5] = 0.0
        self.assertTrue(core.sample_gap(x, q, 330)["held"])
        self.assertFalse(core.sample_gap(x, q, 340)["held"])
        self.assertEqual(list(core.MONITOR), list(range(200, 341, 10)))


class Driver(unittest.TestCase):
    def test_scope_and_detection(self):
        for phase, first in (("transfer", 221), ("late", 301)):
            env = core.VirtualDrive(phase)
            seq = np.zeros((450, 6), np.float32)
            seq[:, 0] = np.linspace(-0.8, 0.8, 450)
            acts = np.vstack([env.apply(x, "predict") for x in np.split(seq, 45)])
            self.assertFalse(seq[:, 5].any())
            self.assertEqual(
                np.flatnonzero(acts[:, 5]).tolist(), list(range(first - 1, first + 34))
            )
            self.assertAlmostEqual(float(acts[first + 10, 5]), 1.15)
            env.apply(seq[:10], "retry")
            np.testing.assert_array_equal(env.apply(seq, "predict"), seq)
            row = dict(
                events=[dict(name="predict", begin=i, end=i + 10) for i in range(0, 450, 10)],
                total_steps=450,
            )
            row["challenge"] = core.challenge(row["events"], seq, acts, phase)
            loss.verify_drive(row, seq, acts, phase)
            for t, j in ((0, 0), (100, 5), (first, 5), (449, 3)):
                bad = acts.copy()
                bad[t, j] += 1e-4
                with self.assertRaises(AssertionError):
                    loss.verify_drive(row, seq, bad, phase)
            bad = acts.copy()
            bad[1, 2] = -0.0
            with self.assertRaises(AssertionError):
                loss.verify_drive(row, seq, bad, phase)

    def test_unmodified_and_forecast(self):
        row, data, client = sample("none", stop=6, variant="bridge")
        self.assertEqual(client.observer.seen, [3, 6])
        self.assertEqual(row["scans"], 1)
        self.assertEqual(data["outputs"].shape, (45, 50, 6))
        loss.same_bits(data["issued"], data["commands"])
        self.assertEqual([x["at"] for x in row["decisions"][0]["monitor"]], list(core.MONITOR))
        self.assertEqual(replay(row, data, "bridge", 6)[1], 0.0)
        data["outputs"][0, 49, 4] += 0.01
        with self.assertRaises(AssertionError):
            replay(row, data, "bridge", 6)

    def test_frozen_pixels_and_q_detected(self):
        row, data, _ = sample(variant="nine")
        self.assertEqual([len(x["blocks"]) for x in row["decisions"]], [45])
        changed = deepcopy(row)
        changed["captures"][10]["rgb"] = row["captures"][9]["rgb"]
        with self.assertRaises(AssertionError):
            replay(changed, data, "nine", 3)
        changed = deepcopy(row)
        changed["decisions"][0]["blocks"][0]["q_sha256"] = "f" * 64
        with self.assertRaises(AssertionError):
            replay(changed, data, "nine", 3)

    def test_pulses_and_full_rescan(self):
        for phase, expected in (("transfer", 230), ("late", 310)):
            row, data, client = sample(phase)
            self.assertEqual(client.observer.seen, [3, 9])
            self.assertEqual(row["challenge"]["total"], 10)
            self.assertEqual(row["decisions"][0]["monitor"][-1]["at"], expected)
            self.assertEqual(
                row["decisions"][0]["retreat"]["reverse_ticks"], max(expected - 300, 0)
            )
            self.assertEqual(row["decisions"][1]["blocks"][0]["tick"], 0)
            self.assertEqual(len(row["decisions"][1]["blocks"]), 45)
            self.assertFalse(row["success"])
            self.assertLess(row["challenge"]["changed"][-1], row["eval_from"])
            self.assertEqual(replay(row, data, "direct", 3)[1], 0.0)
            changed = deepcopy(row)
            changed["decisions"][0]["monitor"][-1]["held"] = True
            with self.assertRaises(AssertionError):
                loss.verify_monitor(changed, data["track"], data["issued"])

    def test_ordinary_loss_at_340(self):
        row, data, client = sample("none", gap=340)
        self.assertEqual(client.observer.seen, [3, 9])
        self.assertEqual(row["challenge"]["total"], 0)
        self.assertEqual(row["decisions"][0]["monitor"][-1]["at"], 340)
        self.assertEqual(row["decisions"][0]["retreat"]["reverse_ticks"], 40)
        self.assertEqual(replay(row, data, "direct", 3)[1], 0.0)

    def test_pulse_time_does_not_trigger_retry(self):
        # Механический зазор по показаниям датчика остаётся нормальным даже при изменённой уставке.
        # Истинное положение, скорости и сила контакта в имитации меняются независимо от него.
        class Stuck(fake.Table):
            def step(self, cmd):
                tr = super().step(cmd)
                if len(cmd) == 10:
                    tr[:, 19:21] = self.blocks % 2
                    tr[:, 6] += self.blocks * 0.0001
                    if 220 < self.blocks * 10 <= 260:
                        start = row["eval_from"] + (self.blocks - 1) * 10
                        tr[:, 5] = expected["track"][start : start + 10, 5]
                return tr

        row, expected, _ = sample()
        sim, folder = Stuck(), fake.Archive()
        with patch.object(np, "savez", fake.store_npz):
            alternate = core.trial(
                sim,
                SCENE,
                spec.design("pilot", "direct", "six"),
                fake.Camera(),
                fake.Local(3),
                folder,
                "clean",
                "transfer",
            )
        changed = (folder / (SCENE["id"] + ".npz")).arrays()
        self.assertEqual(alternate["challenge"]["total"], 35)
        self.assertEqual(alternate["scans"], 1)
        self.assertEqual(alternate["events"], row["events"])
        loss.same_bits(changed["issued"], expected["issued"])
        self.assertNotEqual(changed["track"].tobytes(), expected["track"].tobytes())

    def test_missing_scan_and_unsettled_drop_count(self):
        row, data, _ = sample("late", stop=10)
        self.assertEqual(row["outcome"], "no_search")
        self.assertEqual(row["events"][-1]["name"], "home")
        self.assertEqual(data["outputs"].shape, (0, 50, 6))
        self.assertFalse(row["challenge"]["changed"])
        self.assertEqual(replay(row, data, "direct", 10)[1], 0.0)
        falling = spec.dropped(213000004, 1)[0]
        row, data, _ = sample("transfer", case=falling, unstable=True)
        self.assertEqual(list(data), ["initial"])
        self.assertEqual(row["outcome"], "reset_unstable")
        self.assertEqual(row["scans"], 0)
        self.assertFalse(row["completed"])


class Independent(unittest.TestCase):
    def test_release_and_chain(self):
        row, trace, release = drop_fixture("late")
        fact = loss.contact_loss(trace, row["challenge"])
        self.assertTrue(fact["fallen"])
        self.assertEqual(fact["contact_loss"], release)
        self.assertEqual(fact["surface"], release + 2)
        early = loss.early_separation(row, trace)
        self.assertTrue(early["early_release"])
        self.assertEqual(early["early_tick"], 304)
        fact.update(early)
        row.update(completed=True, strict=True, lift=True)
        result = loss.details(row, fact, dict(carried=True, held_at_open=True), second_overlap=True)
        self.assertTrue(result["recovered_full"])
        self.assertTrue(result["recovered_on_square"])
        self.assertFalse(result["recovered_from_outside"])
        other = loss.details(row, fact, dict(carried=True, held_at_open=True), second_overlap=False)
        self.assertTrue(other["recovered_from_outside"])
        self.assertFalse(other["recovered_on_square"])
        self.assertEqual(result["retry_at"], 310)
        # Падение в квадрат и даже новый краткий контакт сами по себе не дают зачёта цепочки.
        short = loss.details(row, fact, dict(carried=False, held_at_open=False))
        self.assertFalse(short["recovered"])
        row["lift"] = False
        missed = loss.details(row, fact, dict(carried=True, held_at_open=True))
        self.assertFalse(missed["lifted_again"])
        self.assertFalse(missed["recovered"])
        trace[release : release + 4, 19] = 0.06
        trace[release + 4 :, 19] = 0.06
        self.assertFalse(loss.contact_loss(trace, row["challenge"])["fallen"])

    def test_low_drop_not_counted(self):
        row, trace, release = drop_fixture("transfer")
        trace[release, 8] -= 0.040
        observed = loss.contact_loss(trace, row["challenge"])
        self.assertTrue(observed["separated"])
        self.assertFalse(observed["above20"])
        self.assertFalse(observed["fallen"])
        trace[:, 19:21] = 0.0
        self.assertFalse(loss.contact_loss(trace, row["challenge"])["held_before"])

    def test_an_unconfirmed_drop_stays_in_denominator(self):
        row, data, _ = sample("transfer")
        track = data["track"]
        physical = audit.outcome(track, SCENE, row)
        fall = loss.contact_loss(track, row["challenge"])
        fall.update(loss.early_separation(row, track))
        details = loss.details(row, fall, physical)
        note = audit.summary(SCENE, row, physical, details)
        group = report.group_data([note])
        self.assertEqual(group["recovery_per_assigned"]["n"], 1)
        self.assertEqual(group["recovery_per_fall"]["n"], 0)
        self.assertIsNone(group["recovery_per_fall"]["percent"])
        self.assertEqual(group["n"], 1)
        self.assertIn(
            "Срыв на спуске",
            report.markdown(
                dict(variant="bridge", localization="six", groups={g: group for g in spec.TEST})
            ),
        )

    def test_video_events(self):
        row, trace, _ = drop_fixture("late")
        fact = loss.contact_loss(trace, row["challenge"])
        evidence = loss.details(row, fact, dict(carried=False, held_at_open=False))
        story = video.Story(
            row,
            0,
            SimpleNamespace(AQUA="a", GOLD="g", CORAL="c", PHASES=list("ABCDEFGH")),
            evidence,
        )
        tick = fact["contact_loss"]
        pos = int(np.searchsorted(story.events, tick, side="right"))
        self.assertEqual(story.label(pos, tick)[3], "Потеря контакта")
        self.assertEqual(len(story.scans), 2)
        self.assertEqual(len(story.requests), len(row["captures"]))
        self.assertFalse(story.recovered)


if __name__ == "__main__":
    unittest.main()
