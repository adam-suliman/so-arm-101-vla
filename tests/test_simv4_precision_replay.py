"""Optional CPU checks on three old dev scans. The only invented box below is an explicit test fixture."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT), str(ROOT / ".cache/simv4-extra")]
import simv4_precision_prefix as source
import simv4_precision_local as local
import simv4_precision_probe as probe
from src.simv4_features import observed_features
from src.simv4_cases import SETUP
import numpy as np


@unittest.skipUnless(
    (source.FOLDER / "episodes.jsonl").is_file()
    and (ROOT / "outputs/rabbit-sim-v4-rgb/joints.json").is_file(),
    "full dev archive required",
)
class TestReadback(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source.cv2.setNumThreads(1)
        cls.rig = source.robot()
        cls.cases = source.read(source.FOLDER / "run.json")["cases"]
        cls.wrist = SETUP["wrist"]

    def scan(self, index):
        case = self.cases[index]
        with (source.FOLDER / "episodes.jsonl").open("rb") as stream:
            row = json.loads(next(line for i, line in enumerate(stream) if i == index))
        return source.images(self.rig, case, row), row["decisions"][0]["scan"]

    def test_ordinary_and_existing_retry(self):
        for index in (0, 1):
            frames, scan = self.scan(index)
            self.assertEqual(scan["estimate"]["yolo_retry"], index == 1)
            before = local.verify(self.rig, frames, self.wrist, scan["estimate"], enhanced=False)
            after = local.verify(self.rig, frames, self.wrist, scan["estimate"])
            self.assertEqual(before, after)
            np.testing.assert_array_equal(observed_features(after), scan["features"])
            del frames

    def test_occluded_corner(self):
        frames, scan = self.scan(80)
        original = scan["estimate"]
        raw = local.original_detection(self.rig, frames, self.wrist, original)
        corrected = local.v.finish(self.rig, frames, self.wrist, raw)
        log = local.diagnostics(corrected)
        self.assertTrue(log["edge"] and 14.0 < log["delta_mm"] < 16.0)
        self.assertEqual(corrected["xy"], original["xy"])
        truth = np.asarray(self.cases[80]["goal"])
        self.assertLess(np.linalg.norm(corrected["goal"] - truth), 0.00032)
        local.verify(self.rig, frames, self.wrist, json.loads(json.dumps(corrected)))
        with self.assertRaises(AssertionError):
            local.verify(self.rig, frames, self.wrist, dict(corrected, goal=original["goal"]))
        with self.assertRaises(ValueError):
            local.verify(self.rig, frames, self.wrist, corrected, enhanced=False)

    @unittest.skipUnless(
        (probe.DOC / "known-selection.json").exists()
        and (probe.SOURCE / "episodes.jsonl").exists(),
        "old isolated diagnostics required",
    )
    def test_original_gpu_receipts(self):
        selected = source.read(probe.DOC / "known-selection.json")
        for key, file in (
            ("plan", "plan.json"),
            ("probe", "known-gpu-all.json"),
            ("geometry", "known-geometry-all.json"),
        ):
            self.assertEqual(selected[key], source.digest(probe.DOC / file))
        measured = source.read(probe.DOC / "known-gpu-all.json")
        unsigned = source.read(probe.DOC / "known-geometry-all.json")
        self.assertEqual(measured["files"], unsigned["files"])
        self.assertEqual(measured["variants"][: len(local.PROBES)], list(map(list, local.PROBES)))
        expected = {item["id"]: item for item in selected["known"]}
        for obs, check in zip(measured["observations"], unsigned["observations"], strict=True):
            self.assertEqual(obs["initial"], "yolo_missing")
            self.assertEqual(obs["sha256"], check["sha256"])
            if obs["blank"]:
                self.assertEqual(obs["error"], "yolo_missing")
                self.assertFalse(obs["tests"] or check["inputs"])
                continue
            uid = obs["id"]
            saved = obs["estimate"]
            ranked = obs["tests"][: len(local.PROBES)]
            first = next(test for test in ranked if test["matched"])
            self.assertEqual(first["name"], saved["yolo_variant"])
            self.assertEqual(first["score"], saved["yolo_conf"])
            self.assertEqual(
                expected[uid]["accepted_in_12"], sum(test["matched"] for test in ranked)
            )
            self.assertEqual(
                saved["yolo_probe_sha"], check["inputs"][saved["yolo_extra"] - 1]["input_sha"]
            )
            frames, _, _ = probe.frames_for(probe.camera(self.rig)("original"), uid)
            self.assertEqual(local.verify(self.rig, frames, self.wrist, saved), saved)
            del frames

    def test_synthetic_registration_only(self):
        frames, scan = self.scan(0)
        proposals = local.v.prepare(self.rig, frames, self.wrist, local.PROBES)
        self.assertTrue(proposals)
        for i in (0, len(proposals) - 1):
            proposal = proposals[i]
            box = dict(score=0.73, xyxy=proposal.roi.tolist())
            raw = local.v.restored(
                self.rig, frames, self.wrist, proposal, box, i + 1, "yolo_missing"
            )
            saved = local.v.finish(self.rig, frames, self.wrist, raw)
            self.assertEqual(
                saved["yolo_probe_sha"], hashlib.sha256(proposal.image(frames)).hexdigest()
            )
            self.assertTrue(local.diagnostics(saved)["extra_yolo"])
            local.verify(self.rig, frames, self.wrist, json.loads(json.dumps(saved)))
            with self.assertRaises(AssertionError):
                local.verify(self.rig, frames, self.wrist, dict(saved, yolo_probe_sha="0" * 64))
        self.assertNotIn("yolo_extra", scan["estimate"])


if __name__ == "__main__":
    unittest.main()
