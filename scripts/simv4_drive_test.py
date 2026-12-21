"""Синтетические тесты вычисления задержек и целостности журналов. Без Kit, GPU и модели."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
from unittest.mock import patch

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "PXR_WORK_THREAD_LIMIT"):
    os.environ[var] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import simv4_drive_run as run
import simv4_drive_audit as audit
import simv4_drive_plant as drive
from simv4_physx import Sim


class SyntheticArm:
    """Числовой двойник интерфейса Tensor API. Отклик тестовый, не модель двигателя."""

    def __init__(self):
        import numpy as np

        self.shared_metatype = SimpleNamespace(
            dof_names=drive.plan()["joint_order"], link_names=["gripper", "jaw"]
        )
        self.max_shapes = 2
        self.props = {k: np.array([v], np.float32) for k, v in drive.plan()["nominal"].items()}
        self.q = np.zeros((1, 6), np.float32)
        self.dq = self.q.copy()
        self.target = self.q.copy()
        self.ticks = 0

    def get_drive_types(self):
        import numpy as np

        return np.ones((1, 6), np.uint8)

    def get_material_properties(self):
        import numpy as np

        return np.tile([0.5, 0.5, 0.0], (1, 2, 1))

    def get_dof_stiffnesses(self):
        return self.props["stiffness"]

    def get_dof_dampings(self):
        return self.props["damping"]

    def get_dof_max_velocities(self):
        return self.props["velocity"]

    def get_dof_max_forces(self):
        return self.props["effort"]

    def set_dof_stiffnesses(self, data, idx):
        self.props["stiffness"] = data.copy()

    def set_dof_dampings(self, data, idx):
        self.props["damping"] = data.copy()

    def set_dof_position_targets(self, data, idx):
        self.target = data.copy()

    def set_dof_positions(self, data, idx):
        self.q = data.copy()

    def set_dof_velocities(self, data, idx):
        self.dq = data.copy()

    def get_dof_position_targets(self):
        return self.target

    def get_dof_positions(self):
        return self.q

    def get_dof_velocities(self):
        return self.dq

    def simulate(self, dt, time):
        assert dt == 1 / 120.0
        self.ticks += 1
        self.dq = (self.target - self.q) * self.props["stiffness"] / self.props["damping"]
        self.q = self.q + self.dq * dt

    def fetch_results(self):
        pass


class SyntheticBody:
    def set_transforms(self, body, idx):
        self.body = body.copy()

    def get_transforms(self):
        return self.body

    def set_velocities(self, vel, idx):
        self.vel = vel.copy()

    def get_velocities(self):
        return self.vel


def synthetic(folder, ids, profile):
    import numpy as np

    # Только объекты в памяти. Конструктор Sim, Kit и рендер не вызываются.
    sim = drive.DriveSim.__new__(drive.DriveSim)
    sim.idx = np.array([0], np.int32)
    sim.arm = sim.sim = SyntheticArm()
    sim.debug = False
    sim.time = 1 / 120.0
    marker = SimpleNamespace(Get=lambda: [0.0, 0.0, 0.72], Set=lambda value: None)
    sim.scene = SimpleNamespace(
        GetPrimAtPath=lambda path: SimpleNamespace(GetAttribute=lambda key: marker)
    )
    body = sim.obj = SyntheticBody()
    body.count = body.max_shapes = 1
    body.get_masses = lambda: np.array([[0.02]])
    body.get_inv_masses = lambda: np.array([[50.0]])
    body.get_inertias = lambda: np.diag([0.000011796296, 0.0000112354055, 0.000006698368]).reshape(
        1, 9
    )
    body.get_coms = lambda: np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]])
    body.get_material_properties = lambda: np.array([[[1.2, 1.0, 0.0]]])
    body.get_contact_offsets = lambda: np.array([[0.02]])
    body.get_rest_offsets = lambda: np.array([[0.0]])
    sim.contact = SimpleNamespace(
        sensor_count=1, filter_count=2, get_contact_force_matrix=lambda dt: np.zeros((1, 2, 3))
    )
    sim.prepare(folder, ids, profile)
    return sim


def start(sim):
    from src.simv4_wrist import stations
    from src.simv4_cases import reset_pose

    sim.reset(reset_pose(dict(start=[0.2, 0.0], yaw=0.0)), stations()[0], [0.3, -0.04])


class TestDrive(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="drive-unit-", dir=run.OUT)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.assertEqual(self.root.resolve().parent, run.OUT.resolve())

    def subdir(self, name):
        output = self.root / name
        output.mkdir()
        return output

    def test_paired_scenes_and_legacy_cli(self):
        import simv4_adaptive as old

        for key in ("pilot", "test"):
            sample = drive.plan()[key]
            a = run.parse(["--prefix", "driveunit", "--split", sample["split"]])
            setup = run.setup(a)
            self.assertEqual(setup["cases"], sample["cases_sha256"])
            self.assertEqual([setup["seeds"][0], setup["seeds"][-1]], sample["seeds"])
            self.assertEqual([k for k in drive.plan()["profiles"]], a.groups)
        a = run.parse(["--prefix", "driveunit", "--groups", "reference", "baseline", "lag1"])
        with patch.object(run, "kit") as spawn:
            run.launch(a, "reference")
        script, args = spawn.call_args.args
        self.assertEqual(script, Path(old.__file__).resolve())
        with (
            patch.object(old, "parent") as start_parent,
            patch.object(sys, "argv", [str(script), *args]),
            patch.dict(os.environ),
        ):
            old.main()
        settings = start_parent.call_args.args[0]
        settings.kit = True
        self.assertEqual(vars(settings), vars(run.options(a, "reference")))
        with patch.object(run, "kit") as spawn:
            run.launch(a, "lag1")
        args = spawn.call_args.args[1]
        child = run.parse(["--kit", *args])
        self.assertEqual(vars(run.options(a, "lag1")), vars(run.options(child, "lag1")))

    def test_baseline_matches_original_loop(self):
        import numpy as np

        source = synthetic(self.subdir("ref"), ["a"], "baseline")
        logged = synthetic(self.subdir("logged"), ["a"], "baseline")
        start(source)
        start(logged)
        commands = drive.probe_commands()
        ref = Sim.step(source, commands)
        measured = logged.step(commands)
        self.assertEqual(source.arm.ticks, logged.arm.ticks)
        self.assertEqual(source.time, logged.time)
        self.assertEqual(ref.tobytes(), measured.tobytes())
        np.testing.assert_array_equal(logged.capture[-1]["q"][:, -1], measured[:, :6])

    def test_physical_delay_by_axis(self):
        import numpy as np
        from src.simv4_wrist import stations

        home = stations()[0].astype(np.float32)
        signal = np.stack([home + x for x in (0.01, 0.02, 0.04, 0.08, 0.09)])
        for delay in (0, 1, 2):
            name = "lag" + str(delay) if delay else "baseline"
            with self.subTest(profile=name):
                sim = synthetic(self.subdir(name), ["a", "b"], name)
                start(sim)
                sim.step(signal[:2])
                sim.step(signal[2:])
                applied = np.concatenate([part["target"] for part in sim.capture[1:]], axis=0)
                for row in range(len(signal)):
                    last = home if row == 0 else signal[row - 1]
                    for sub in range(4):
                        ref = signal[row].copy()
                        if sub < delay:
                            ref[1:3] = last[1:3]
                        np.testing.assert_array_equal(applied[row, sub], ref)
                start(sim)
                sim.step(signal[:1])
                if delay:
                    np.testing.assert_array_equal(sim.capture[-1]["target"][0, 0, 1:3], home[1:3])
                self.assertEqual(list(sim.logs), ["a"])

    def test_all_seven_and_sensor_calibration(self):
        import numpy as np

        spec = drive.plan()
        records = {}
        for group in spec["profiles"]:
            folder = self.subdir(group)
            sim = synthetic(folder, [], group)
            log = sim.finish()
            summary = audit.verify_gains(log, spec, group)
            info, response = audit.verify_probe(
                folder, log["probe"], summary["delay_ticks"], spec["probe"]
            )
            records[group] = response
            self.assertEqual(len(log["traces"]), 0)
            self.assertTrue(all(v["first_motion_ms"] >= summary["delay_ms"] for v in info.values()))
            self.assertEqual(
                log["nominal"]["properties"]["effort"], log["effective"]["properties"]["effort"]
            )
            if group != "baseline":
                for key in audit.JOINTS:
                    self.assertGreater(np.max(abs(records["baseline"][key] - response[key])), 0.001)

    def test_readback_rejects_wrong_axis_or_lag(self):
        import numpy as np

        sim = synthetic(self.root, [], "k85")
        log = sim.finish()
        log["effective"]["properties"]["stiffness"][0] *= 0.85
        log["after"] = log["effective"]
        with self.assertRaises(AssertionError):
            audit.verify_gains(log, drive.plan(), "k85")
        with self.assertRaises(AssertionError):
            audit.verify_probe(self.root, log["probe"], 2, drive.plan()["probe"])
        with np.load(self.root / "drive-probe.npz") as z:
            changed = {k: z[k] for k in z.files}
        changed["target"][0, 0, 4] += 0.003
        np.savez(self.root / "bad.npz", **changed)
        receipt = dict(log["probe"], sha256=run.digest(self.root / "bad.npz"))
        with self.assertRaises(AssertionError):
            audit.read_trace(self.root / "bad.npz", receipt, 0)

    def test_invalid_event_boundaries_and_tracking(self):
        import numpy as np

        requested = drive.probe_commands()
        n = len(requested)
        target = audit.expected_targets(requested, 1)
        data = dict(request=requested, target=target, q=target.copy(), dq=np.zeros_like(target))
        data["q"][:, :, 1] += np.deg2rad(2.0)
        event = [
            dict(begin=0, end=40, phase="scan"),
            dict(begin=40, end=50, phase="transfer"),
            dict(begin=50, end=60, phase="confirm_transfer"),
            dict(begin=60, end=n, phase="home"),
        ]
        observed = audit.errors(data, event)
        x = observed["shoulder_lift"]["post_by_phase"]
        self.assertEqual(x["transfer"]["ticks"], 20)
        self.assertAlmostEqual(x["all"]["mae_deg"], 2.0, places=5)
        self.assertEqual(observed["elbow_flex"]["mean_abs_solver_120hz_deg"], 0.0)
        self.assertGreater(observed["elbow_flex"]["mean_abs_request_120hz_deg"], 0.0)
        with self.assertRaises(AssertionError):
            audit.errors(data, event[1:])
        incoming = [
            dict(
                id="one",
                seed=1,
                initial_center=[0.0, 0.0],
                tracking=observed,
                completed=True,
                completed_full=False,
            )
        ]
        paired = audit.paired_metrics(incoming, [dict(incoming[0], completed_full=True)])
        self.assertEqual(paired["completed_full"]["lost"], ["one"])
        self.assertEqual(paired["tracking"]["shoulder_lift"]["all"]["median_delta_mae_deg"], 0.0)

    def test_prediction_comparison_uses_five_axes(self):
        import numpy as np

        def row(views, angle, gripper):
            keys = np.zeros((8, 6))
            keys[:, 1] = np.deg2rad(angle)
            keys[:, 5] = gripper
            est = dict(
                frame=1,
                goal_frame=views - 1,
                yolo_frame=0,
                xy=[angle / 1000.0, 0.2],
                goal=[0.3, 0.1],
            )
            reply = dict(rgb_sha256=str(views), actions=keys.tolist(), estimate=est)
            first = dict(stations=views, prediction=reply, reason="placed_command")
            return dict(first=audit.first_decision(dict(decisions=[first])))

        d = audit.compare_decisions([row(3, 5.0, 1.15)], [row(9, 0.0, 0.0)])
        self.assertEqual(d["both_scanned"], 1)
        self.assertEqual(d["changed_chosen_frames"], 1)
        self.assertEqual(d["changed_station_count"], 1)
        self.assertAlmostEqual(d["median_keypose_mae_deg"], 1.0)
        self.assertAlmostEqual(d["median_estimated_xy_difference_mm"], 5.0)

    def test_end_to_end_audit_no_detection(self):
        """Синтетическая проверка неудачного поиска и сохранности всех неудач в знаменателе."""
        import numpy as np
        import simv4_adaptive as online
        from src.simv4_cases import save

        class Missing:
            def wrist(self, q, pose, goal):
                return np.zeros((3, 4, 3), np.uint8)

            def predict(self, frames):
                rgb = np.stack([v[1] for v in frames])
                return dict(
                    error="yolo_missing",
                    engine="graph4b",
                    rgb_sha256=hashlib.sha256(rgb).hexdigest(),
                )

        args = run.parse(["--prefix", "driveunit", "--groups", "reference", "baseline", "lag2"])
        suite = run.setup(args)
        where = self.subdir(args.prefix)
        save(where / "suite.json", suite)
        manifest = dict(schema="drive-receipt-1", suite=run.digest(where / "suite.json"), runs={})
        for g in args.groups:
            opts = run.options(args, g)
            d = self.subdir(opts.run)
            cases = online.scenes(opts)
            deps = online.deps(opts)
            sim = synthetic(d, [x["id"] for x in cases], "baseline" if g == "reference" else g)
            sensor = Missing()
            rows = []
            direct = (
                SimpleNamespace(reset=sim.reset, step=lambda cmd: Sim.step(sim, cmd))
                if g == "reference"
                else sim
            )
            with (d / "episodes.jsonl").open("x", encoding="utf8") as stream:
                for case in cases:
                    row = online.episode(direct, sensor, sensor, case, d, opts, False)
                    row["conditions"] = {}
                    rows.append(row)
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
            save(
                d / "run.json",
                dict(
                    schema="adaptive-1",
                    args=vars(opts),
                    cases=cases,
                    hash=suite["cases"],
                    files=deps,
                    hz=30,
                    setup=online.SETUP,
                    cell=online.CELL,
                ),
            )
            sha = run.digest(d / "episodes.jsonl")
            save(d / "result.json", dict(online.totals(rows), rows_sha256=sha))
            save(
                d / "policy.json",
                dict(
                    sha256=deps["outputs/rabbit-sim-v4/key4/best.safetensors"],
                    checkpoint="key4",
                    views=online.stations().tolist(),
                    engine="cal",
                ),
            )
            save(
                d / "transport.json",
                dict(files=run.digest(d / "run.json"), logs=sha, n=sum(r["queries"] for r in rows)),
            )
            files = ["run.json", "episodes.jsonl", "result.json", "policy.json", "transport.json"]
            if g != "reference":
                save(d / "drive.json", dict(sim.finish(), files=suite["files"], probe_only=False))
                files += ["drive.json", "drive-probe.npz"]
            manifest["runs"][g] = {name: run.digest(d / name) for name in files}
        manifest["legacy"] = run.compare_reference(
            self.root / "driveunit-reference", self.root / "driveunit-baseline"
        )
        save(where / "receipt.json", manifest)
        with patch.object(audit, "OUT", self.root):
            report = audit.audit(args.prefix)
            self.assertTrue(report["legacy"]["arrays_bit_identical"])
            self.assertEqual(report["scores"]["lag2"]["outcomes"], {"no_search": 3})
            self.assertEqual(report["tracking"]["lag2"]["elbow_flex"]["n"], 3)
            self.assertEqual(report["paired"]["lag2"]["completed"]["lost"], [])
            self.assertTrue((where / "audit.md").is_file() and (where / "audit.json").is_file())


if __name__ == "__main__":
    run.cpu_guard()
    import atexit
    import psutil

    if os.name == "nt":
        atexit.register(
            lambda: print("PEAK_MiB", psutil.Process().memory_info().peak_pagefile / 2**20)
        )
    unittest.main()
