"""CPU-тесты протокола. Все синтетические треки живут во временном каталоге."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

for k in ("OMP_NUM_THREADS", "PXR_WORK_THREAD_LIMIT", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import simv4_material_run as run
import simv4_material_scene as mat
import simv4_material_audit as audit


class Study(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_pairing_and_freeze(self):
        spec = mat.plan()
        for name in ("pilot", "test"):
            row = spec[name]
            a = run.parse(["--prefix", "x", "--split", row["split"], "--count", str(row["count"])])
            suite = run.setup(a)
            self.assertEqual(suite["cases"], row["cases_sha256"])
            self.assertEqual([suite["seeds"][0], suite["seeds"][-1]], row["seeds"])
            self.assertEqual(run.setup(SimpleNamespace(**suite)), suite)
        a.count = 63
        with self.assertRaises(ValueError):
            run.setup(a)

    def test_original_cli(self):
        import simv4_adaptive as old

        a = run.parse(["--prefix", "x"])
        with patch.object(run, "kit") as spawn:
            run.launch(a, "reference")
        script, args = spawn.call_args.args
        self.assertEqual(script, Path(old.__file__).resolve())
        with (
            patch.object(old, "parent") as start,
            patch.object(sys, "argv", [str(script), *args]),
            patch.dict(os.environ),
        ):
            old.main()
        parent_opts = start.call_args.args[0]
        parent_opts.kit = True
        self.assertEqual(vars(parent_opts), vars(run.options(a, "reference")))
        with patch.object(run, "kit") as spawn:
            run.launch(a, "mixed")
        argv = spawn.call_args.args[1]
        child = run.parse(["--kit", *argv])
        self.assertEqual(vars(run.options(a, "mixed")), vars(run.options(child, "mixed")))

    def test_interleaved_usd_layers(self):
        # Проверяется отдельная активная сцена внутри другого cache context.
        from pxr import Usd

        before = mat.asset_hashes()
        with Usd.StageCacheContext(Usd.StageCache()):
            untouched = Usd.Stage.Open(str(mat.SCENE))
            untouched.SetEditTarget(untouched.GetSessionLayer())
            state = mat.describe(untouched)
            for group in mat.plan()["profiles"]:
                with mat.in_memory(group) as (stage, d):
                    self.assertEqual(stage, Usd.Stage.Open(str(mat.SCENE)))
                    self.assertNotEqual(untouched, stage)
                    self.assertEqual(state, mat.describe(untouched))
                    self.assertEqual(d["table"], state["table"])
                    self.assertEqual(d["hands"], state["hands"])
                    self.assertEqual(stage.GetSessionLayer().empty, group == "baseline")
                self.assertEqual(untouched, Usd.Stage.Open(str(mat.SCENE)))
        self.assertEqual(mat.asset_hashes(), before)

    def test_transport_only_q_and_rgb(self):
        import numpy as np
        import simv4_adaptive as old
        from unittest.mock import Mock

        for n in (3, 6, 9):
            q = np.arange(n * 6, dtype="<f8").reshape(n, 6)
            rgb = np.full((n, 480, 640, 3), 53, np.uint8)
            reply = dict(rgb_sha256=hashlib.sha256(rgb).hexdigest(), error="synthetic")
            client = old.Client.__new__(old.Client)
            client.pipe = Mock()
            client.pipe.recv_bytes.return_value = json.dumps(reply).encode()
            self.assertEqual(client.predict(list(zip(q, rgb))), reply)
            packets = [args.args[0] for args in client.pipe.send_bytes.call_args_list]
            self.assertEqual(packets, [q.tobytes(), rgb.tobytes()])
            sender = old.Stream.__new__(old.Stream)
            sender.lock = threading.Lock()
            sender.calls = 0
            sender.errors = []
            sender.name = "key4"
            sender.model = Mock(sha="fake")
            sender.model.predict.return_value = reply
            channel = Mock()
            channel.recv_bytes.side_effect = [*packets, EOFError()]
            sender._respond(channel)
            self.assertEqual((sender.calls, sender.errors), (1, []))
            call = sender.model.predict.call_args
            self.assertFalse(call.kwargs)
            self.assertEqual(len(call.args), 1)
            frames = call.args[0]
            self.assertEqual(len(frames), n)
            self.assertTrue(all(len(pair) == 2 for pair in frames))
            np.testing.assert_array_equal(np.stack([p[0] for p in frames]), q)
            np.testing.assert_array_equal(np.stack([p[1] for p in frames]), rgb)
            for m in (sender.model, client.pipe, channel):
                m.reset_mock()

    def test_material_checks_reject_false_perturbation(self):
        import numpy as np
        from src.simv4_cases import save

        a = run.parse(["--prefix", "x", "--probe"])
        group = "mixed"
        spec = run.setup(a)
        nominal = mat.target(group)
        mass = nominal["mass_kg"]
        materials = np.tile([0.5, 0.5, 0.0], (2, 1))
        body = SimpleNamespace(
            count=1,
            max_shapes=1,
            get_masses=lambda: np.array([[mass]]),
            get_inv_masses=lambda: np.array([[1.0 / mass]]),
            get_inertias=lambda: np.diag(nominal["inertia"]).reshape(1, 9),
            get_coms=lambda: np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]]),
            get_material_properties=lambda: np.array([[nominal["material"]]]),
            get_contact_offsets=lambda: np.array([[0.02]]),
            get_rest_offsets=lambda: np.array([[0.0]]),
        )
        arm = SimpleNamespace(
            max_shapes=2,
            shared_metatype=SimpleNamespace(link_names=["jaw", "gripper"]),
            get_material_properties=lambda: materials[None, :, :],
        )
        sim = SimpleNamespace(
            obj=body, arm=arm, contact=SimpleNamespace(sensor_count=1, filter_count=2)
        )
        sample = mat.snapshot(sim)
        mat.check_snapshot(sample, group)
        with self.assertRaises(AssertionError):
            mat.check_snapshot(sample, "baseline")
        free = np.zeros((1, 13))
        free[0, 7], free[0, 9] = 0.004 / mass, -9.81 / 120.0
        probe = dict(free=free, slide=np.zeros((45, 13)), slide_origin=np.zeros(7))
        path = self.root / "physics-probe.npz"
        np.savez(path, **probe)
        with mat.in_memory(group) as (_, usd):
            log = dict(
                schema="material-profile-1",
                profile=group,
                probe_only=True,
                files=spec["files"],
                usd=usd,
                tensors_before=sample,
                tensors_after=sample,
                witness=mat.witness_summary(probe, group),
                witness_sha256=mat.digest(path),
            )
        save(self.root / "material.json", log)
        data = audit.readback(self.root, group, spec)[1]
        self.assertAlmostEqual(data["impulse_mass_g"], 24)
        log["tensors_before"]["material"][0] = 1.2
        save(self.root / "material.json", log)
        with self.assertRaises(AssertionError):
            audit.readback(self.root, group, spec)

    def test_paired_gains_and_losses(self):
        x = [
            dict(
                id=f"x{i}", seed=i, initial_center=[0.2, 0.0], completed=True, completed_full=i < 2
            )
            for i in range(3)
        ]
        y = [dict(d, completed_full=i > 0) for i, d in enumerate(x)]
        result = audit.compare(y, x)
        self.assertEqual(result["completed_full"]["gained"], ["x2"])
        self.assertEqual(result["completed_full"]["lost"], ["x0"])
        self.assertEqual(result["completed_full"]["delta_pp"], 0.0)
        with self.assertRaises(AssertionError):
            audit.compare(y, x[::-1])

    def test_independent_replay_and_byte_check(self):
        import numpy as np
        import simv4_adaptive as ad
        from src.simv4_cases import save

        sys.path.insert(0, str(run.ROOT / "tests"))
        from test_simv4_online_video import Synthetic

        class Frames(Synthetic):
            def predict(self, views):
                return dict(super().predict(views), engine="graph4b")

        a = run.parse(["--prefix", "x", "--count", "1", "--groups", "reference", "baseline"])
        spec = run.setup(a)
        dirs = []
        for group in a.groups:
            d = self.root / group
            dirs.append(d)
            d.mkdir()
            opt = run.options(a, group)
            cases = ad.scenes(opt)
            files = ad.deps(opt)
            sim = Frames(6, False, False)
            row = ad.episode(sim, sim, sim, cases[0], d, opt, False)
            row["conditions"] = {}
            (d / "episodes.jsonl").write_text(json.dumps(row) + "\n", "utf8")
            save(
                d / "run.json",
                dict(
                    args=vars(opt),
                    cases=cases,
                    files=files,
                    hash=spec["cases"],
                    schema="adaptive-1",
                    hz=ad.HZ,
                    cell=ad.CELL,
                    setup=ad.SETUP,
                ),
            )
            sha = mat.digest(d / "episodes.jsonl")
            save(
                d / "transport.json",
                dict(files=mat.digest(d / "run.json"), logs=sha, n=row["queries"]),
            )
            save(
                d / "policy.json",
                dict(
                    views=ad.stations().tolist(),
                    checkpoint="key4",
                    engine="cal",
                    sha256=files["outputs/rabbit-sim-v4/key4/best.safetensors"],
                ),
            )
            save(d / "result.json", dict(ad.totals([row]), rows_sha256=sha))
            stats, records = audit.verify_run(d, group, spec, None)
            self.assertEqual(stats["queries"], 2)
            self.assertEqual(records[0]["id"], row["id"])
        self.assertTrue(run.compare_reference(*dirs)["arrays_bit_identical"])
        file = dirs[1] / (row["id"] + ".npz")
        with np.load(file, allow_pickle=False) as tr:
            arrays = {key: tr[key] for key in tr.files}
        arrays["track"][0, 0] += 1.0e-4
        np.savez(file, **arrays)
        with self.assertRaisesRegex(ValueError, "Baseline differs"):
            run.compare_reference(*dirs)


if __name__ == "__main__":
    run.cpu_guard()
    run_dir = str(run.ROOT)
    sys.path.insert(0, run_dir)
    import psutil
    import atexit

    if os.name == "nt":
        atexit.register(
            lambda: print("PEAK_MiB", psutil.Process().memory_info().peak_pagefile / 2**20)
        )
    unittest.main()
