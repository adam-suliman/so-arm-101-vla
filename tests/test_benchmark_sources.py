"""Проверка совместимости кода и неизменности файлов, не относящихся к Python."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import unittest

from src.benchmark_sources import (
    matches_files,
    matches_fingerprint,
    matches_kinematics,
    matches_source,
)
from src.simv4_cases import fingerprint

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = json.loads((ROOT / "configs/benchmark_sources.json").read_bytes())
KINEMATICS = "scripts/so101_kinematics.py"


class FrozenSources(unittest.TestCase):
    def test_release_hashes(self):
        for name, pair in REGISTRY.items():
            with self.subTest(name=name):
                path = ROOT / name
                self.assertEqual(path.suffix, ".py")
                self.assertIn(path.parent, (ROOT / "src", ROOT / "scripts"))
                actual = hashlib.sha256(path.read_bytes()).hexdigest()
                self.assertEqual(actual, pair["release"])
                self.assertTrue(matches_source(name, actual, pair["benchmark"]))
                self.assertTrue(matches_source(name, actual, actual))
                self.assertFalse(matches_source(name, "0" * 64, pair["benchmark"]))

    def test_manifest_rejects_extra_missing_and_changed_files(self):
        pair = REGISTRY[KINEMATICS]
        original = {KINEMATICS: pair["benchmark"], "weights.npz": "other"}
        release = {**original, KINEMATICS: pair["release"]}
        self.assertTrue(matches_files(release, original))
        self.assertTrue(matches_fingerprint(release, fingerprint(original)))
        for invalid in ({}, {**release, "extra": "file"}, {**release, "weights.npz": "new"}):
            self.assertFalse(matches_files(invalid, original))
            self.assertFalse(matches_fingerprint(invalid, fingerprint(original)))

    def test_only_registered_python_files(self):
        pair = REGISTRY[KINEMATICS]
        for name in ("weights.safetensors", "copy.py", "configs/sim_workcell.json", "scene.usda"):
            self.assertFalse(matches_source(name, pair["release"], pair["benchmark"]))
        expected = [pair["benchmark"], "scene"]
        self.assertTrue(matches_kinematics([pair["release"], "scene"], expected))
        self.assertFalse(matches_kinematics([pair["release"], "changed"], expected))
        self.assertFalse(matches_kinematics([pair["release"]], expected))
