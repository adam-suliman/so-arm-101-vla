"""Мини-проверка передачи без настоящего Kit, torch и GPU. Только старые кадры №1 и №2."""

import contextlib
import io
import os
from pathlib import Path
import sys
import tempfile
from unittest import TestCase, main
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT), str(ROOT / ".cache/simv4-extra")]
for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"
os.environ.update(CUDA_VISIBLE_DEVICES="-1", OPENCV_OPENCL_RUNTIME="disabled")

from simv4_isaac_transfer import guard

guard()
import numpy as np
from scipy.spatial.transform import Rotation
import simv4_isaac_transfer_eval as t
from src.simv4_cases import save


class FakeSim:
    def reset(self, pose, home, goal):
        self.row = np.r_[home, pose, np.zeros(8)].astype(np.float32)
        return self.row

    def step(self, commands):
        out = np.tile(self.row, (len(commands), 1))
        out[:, :6] = commands
        return out


class FakePolicy:
    sha = "fixture"

    def __init__(self, args):
        assert args.vision == "yolo-gpu-retry-aim" and args.checkpoint == "key4"
        self.calls = 0

    def predict(self, frames):
        assert 1 <= len(frames) <= 9
        for q, rgb in frames:
            assert q.shape == (6,) and q.dtype == np.float32
            assert rgb.shape == (480, 640, 3) and rgb.dtype == np.uint8
        self.calls += 1
        if self.calls == 2:
            raise ValueError("fixture_empty")
        return dict(actions=np.tile(frames[-1][0], (8, 1)).tolist())


def fixture(folder):
    metadata = t.read(t.ARCHIVE / "run.json")
    fits = t.read(t.FITS)
    stage = folder / "prepare"
    (stage / "observations").mkdir(parents=True)
    (stage / "reconstruction").mkdir()
    records = []
    refs = []
    for i in range(2):
        guard()
        info, ref = t.prepare_episode(i, metadata, fits["episodes"][i], stage)
        records.append(info)
        refs.append(ref)
    save(stage / "observations/items.json", records)
    save(stage / "reconstruction/cases.json", refs)
    save(
        stage / "result.json",
        dict(
            n=2,
            variants=list(t.MODES),
            primary=t.PRIMARY,
            alignment_limits=t.ALIGN,
            goal=t.GOAL.tolist(),
            input_sha256=t.file_sha(stage / "observations/items.json"),
            reconstruction_sha256=t.file_sha(stage / "reconstruction/cases.json"),
            archive_sha256=t.file_sha(t.ARCHIVE / "run.json"),
            poses_sha256=t.file_sha(t.FITS),
        ),
    )


class Transfer(TestCase):
    def test_angular_frame(self):
        q = Rotation.from_euler("xyz", [0.32, 0.5, -0.4])
        original = np.array([0.23, -0.02, 0.74])
        raw = np.r_[t.CELL["figure_center_xyz_m"], np.roll(q.as_quat(), 1)]
        result = t.drop_pose(raw, original)
        expected = Rotation.from_euler("z", original[-1]) * q
        np.testing.assert_allclose(result[:2], original[:2], rtol=0, atol=1e-7)
        self.assertLess(t.qdistance(result[3:], np.roll(expected.as_quat(), 1)), 0.0001)
        self.assertLess(t.qdistance(result[3:], -result[3:]), 0.0001)

    def test_center_alignment(self):
        center = np.array([0.21, -0.07, 0.736783])
        first = t.aligned_pose(center, 1.12)
        second = t.aligned_pose(center, 1.17)
        self.assertAlmostEqual(t.qdistance(first[3:], second[3:]), np.rad2deg(0.05), places=6)
        np.testing.assert_allclose(t.geometry([first, second])[0], [center, center], atol=1e-8)

    def test_transfer(self):
        with (
            tempfile.TemporaryDirectory(prefix="fixture-", dir=ROOT / "tests") as scratch,
            patch.object(t, "IDS", t.IDS[:2]),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            folder = Path(scratch)
            fixture(folder)
            base = np.array([0.22, 0.08, 0.759, 1, 0, 0, 0], np.float32)
            t.physical(folder, FakeSim(), "reset", default=base, fixture=True)
            with patch.dict(
                os.environ, SIMV4_RTX_WHITE="1", SIMV4_VISION=t.VISION, NVIDIA_TF32_OVERRIDE="0"
            ):
                t.predict(folder / "prepare/observations", folder / "predict", FakePolicy)
            t.physical(folder, FakeSim(), "replay", default=base, fixture=True)
            t.verify(folder, guard, fixture=True)
            result = t.read(folder / "verify.json")
            self.assertEqual(result["n"], 2)
            for name in t.MODES:
                group = result["results"]["replay"][name]
                self.assertEqual(group["outcomes"], dict(no_search=1, no_contact=1))
                self.assertEqual(group["repeat_matched"], 2)
            first = t.read(folder / "prepare/reconstruction/cases.json")[0]
            with np.load(folder / "replay/fitted/episode-01.npz", allow_pickle=False) as data:
                self.assertEqual(len(data["search"]), first["handoff"] + 1)
            with (folder / "predict/episodes.jsonl").open("ab") as stream:
                stream.write(b"altered")
            with self.assertRaisesRegex(ValueError, "SHA"):
                t.verify(folder, guard, fixture=True)
            self.assertFalse({"torch", "isaacsim", "omni", "pxr", "leisaac"} & sys.modules.keys())
        print("CPU_DONE", guard())


if __name__ == "__main__":
    main()
