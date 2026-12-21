"""Small CPU-only cross-checks for joining independent scan/trajectory caches."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "scripts"))
import simv4_horizon_join as j


class CacheJoinTests(unittest.TestCase):
    def setUp(self):
        job = tempfile.TemporaryDirectory(dir=j.ROOT / ".cache")
        self.addCleanup(job.cleanup)
        self.dest = Path(job.name)
        self.folders = [self.dest / x for x in ("part1", "part2")]
        self.inputs = []
        for ii, folder in enumerate(self.folders):
            folder.mkdir()
            meta = dict(
                source="fake-for-unit-test", schema="horizon-vision-1", width=64, files={}, sets={}
            )
            for part, tag in enumerate(j.SETS):
                key = 2 * ii + part + 1
                n = ii + 1
                f = folder / (tag + ".bf16")
                g = folder / (tag + ".safetensors")
                shape = [n, len(j.XT), 1, 960]
                np.full(shape, key, np.uint16).tofile(f)
                fields = {
                    "seed": 10 * key + np.arange(n, dtype=np.int64),
                    "q": np.full((n, len(j.XT), 6), key, dtype="f"),
                    "feat": np.full((n, 2, 3), key + 1, dtype="f"),
                    "target": np.full((n, len(j.XT), 50, 6), key - 1, dtype="f"),
                }
                save_file(fields, str(g))
                meta["sets"][tag] = dict(
                    width=64,
                    n=n,
                    shape=shape,
                    times=j.XT.tolist(),
                    numeric=j.digest(g),
                    visual=j.digest(f),
                )
            j.save(folder / "index.json", meta)
            self.inputs.append(j.inspect(folder))

    def test_merge_keeps_order_across_splits(self):
        files = j.merged_files(self.folders, self.inputs)
        layout = j.layout(self.folders, self.inputs)
        self.assertEqual(layout, {"train": [10, 30, 31], "val": [20, 40, 41]})
        d = self.dest / "merged"
        j.assemble(self.folders, self.inputs, layout, d, files, {})
        j.validate(d, self.folders, layout, files)
        self.assertEqual(
            j.load_file(str(d / "train.safetensors"))["q"][:, 0, 0].tolist(), [1.0, 3.0, 3.0]
        )
        self.assertEqual(
            np.fromfile(d / "val.bf16", dtype="u2").reshape(3, -1)[:, 0].tolist(), [2, 4, 4]
        )

    def test_duplicate_seed_rejected(self):
        d = self.folders[1] / "val.safetensors"
        x = j.load_file(str(d))
        x["seed"][0] = 10
        save_file(x, str(d))
        with self.assertRaises(ValueError):
            j.layout(self.folders, self.inputs)

    def test_tampered_pixels_rejected(self):
        f = self.folders[0] / "train.bf16"
        with f.open("r+b") as out:
            out.write(b"\0\0")
        with self.assertRaises(AssertionError):
            j.inspect(self.folders[0])

    def test_inconsistent_backbone_rejected(self):
        self.inputs[-1]["source"] = "different"
        with self.assertRaises(AssertionError):
            j.merged_files(self.folders, self.inputs)
