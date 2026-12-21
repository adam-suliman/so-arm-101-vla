"""Синтетический протокол блоков. Не открывает ни одной контрольной сцены."""

from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import simv4_isaac_capped100 as batch
from simv4_isaac_archive import guard


def artificial():
    cases = [dict(id=f"artificial-{i}") for i in range(100)]
    obs = [
        dict(id=c["id"], outcome="reset_unstable" if i in (3, 66) else "scanned")
        for i, c in enumerate(cases)
    ]
    return dict(
        cases=cases,
        run="synthetic",
        observations=obs,
        job=dict(cases=[c for c, r in zip(cases, obs) if r["outcome"] == "scanned"]),
    )


class TestBlocks(unittest.TestCase):
    def setUp(self):
        guard()
        self.enterContext(
            patch.object(batch.base, "REQUIRED", dict(batch.base.REQUIRED, commit=7720, disk=1800))
        )
        self.enterContext(patch.object(batch.base, "WINDOWS", {5: (7720, 150)}))
        self.enterContext(patch.object(batch.f, "stable", batch.base.stable))

    def tearDown(self):
        guard()

    def test_partition(self):
        sub = artificial()
        pairs = [batch.partition(sub, start) for start in batch.GROUPS]
        self.assertEqual([len(obs) for obs, _ in pairs], [16] * 6 + [4])
        self.assertEqual([r for obs, _ in pairs for r in obs], sub["observations"])
        self.assertEqual([r for _, targets in pairs for r in targets], sub["job"]["cases"])
        sub["job"]["cases"].pop()
        self.assertRaises(ValueError, batch.partition, sub, 96)

    def test_incomplete_input(self):
        sub = artificial()
        sub["observations"].pop()
        self.assertRaises(ValueError, batch.partition, sub, 0)

    def test_resume(self):
        sub = artificial()
        with tempfile.TemporaryDirectory(prefix="synthetic-batches-", dir=batch.c.BASE) as path:
            root = Path(path)
            home = root / "home"
            home.mkdir()
            samples = [dict(batch.base.REQUIRED, commit=7800)] * 5

            def launch(directory, job, samples):
                directory.mkdir()
                if directory.name.endswith("r00"):
                    batch.save(directory / "guard.json", dict(minimum=2200, stop="commit"))
                    raise ValueError("stopped")

            with (
                patch.object(batch.c, "BASE", root),
                patch.object(batch.base, "preflight", return_value=samples),
                patch.object(batch.f, "launch", side_effect=launch) as renders,
                patch.object(
                    batch,
                    "proof",
                    side_effect=lambda d, j: dict(batch=d.name, memory={"minimum_commit": 2600}),
                ),
                patch("builtins.print"),
            ):
                self.assertRaises(ValueError, batch.collect, home, sub, 0)
                self.assertFalse(batch.part_key(home, 0).is_file())
                self.assertEqual(batch.collect(home, sub, 0), 1)
                self.assertEqual(batch.collect(home, sub, 0), 0)
                self.assertEqual(renders.call_count, 2)
                self.assertTrue(batch.read(batch.part_key(home, 0))["batch"].endswith("r01"))
                entries = [
                    json.loads(line) for line in (home / "attempts.jsonl").read_bytes().splitlines()
                ]
                self.assertEqual(entries[2]["stats"]["guard.json"]["stop"], "commit")
                self.assertEqual(entries[-1]["phase"], "complete")

    def test_linked_record(self):
        from test_simv4_isaac_paired import fixture
        import simv4_isaac_paired_eval as pair

        for name in ("SCRIPTS", "verify", "render_record"):
            self.enterContext(patch.object(pair, name, getattr(pair, name)))
        pair = batch.activate()
        with tempfile.TemporaryDirectory(prefix="synthetic-linked-", dir=batch.c.BASE) as path:
            root = Path(path)
            home, d, raw, sub = fixture(root)
            uid = sub["cases"][0]["id"]
            rgb = root / "aggregate"
            rgb.mkdir()
            (home / "attempts.jsonl").write_text("{}\n")
            sub["job"]["cases"] = [dict(id=uid)]
            batch.save(home / "submission.json", sub)
            batch.save(d / "job.json", sub["job"])
            info = batch.read(d / "result.json")
            info["job_sha256"] = batch.file_sha(d / "job.json")
            batch.save(d / "result.json", info)
            with (
                patch.object(batch, "TOTAL", 1),
                patch.object(batch, "GROUPS", (0,)),
                patch.object(batch, "validate", return_value=(d, sub, {})),
                patch.object(batch.base.trim, "trace", return_value={}),
            ):
                one = pair.render_record(home, rgb, raw, sub, create=True)
                self.assertEqual(one, pair.render_record(home, rgb, raw, sub))
                self.assertTrue((rgb / (uid + "-frames.npz")).samefile(d / (uid + "-frames.npz")))
                self.assertTrue((rgb / (uid + ".npz")).samefile(d / (uid + ".npz")))

    def test_resource_gate(self):
        def measurements(value):
            return [dict(batch.base.REQUIRED, commit=value)] * 5

        self.assertFalse(batch.base.stable(measurements(7719)))
        self.assertTrue(batch.base.stable(measurements(7720)))
        self.assertEqual(batch.f.ceiling(measurements(7720)), 5470)
        self.assertEqual(batch.f.ceiling(measurements(8000)), 5500)


if __name__ == "__main__":
    unittest.main()
