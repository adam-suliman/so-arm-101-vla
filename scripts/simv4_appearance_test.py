"""CPU-тесты обёртки запястной камеры. Без Kit, Torch, портов и запуска политики."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter
import unittest

for key in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "TBB_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "PXR_WORK_THREAD_LIMIT",
):
    os.environ[key] = "1"
os.environ.update(CUDA_VISIBLE_DEVICES="-1", SIMV4_RTX_WHITE="0")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.append(str(ROOT / ".cache/simv4-extra"))
CAL = ROOT / "outputs/rabbit-sim-v4-rgb/joints.json"
SEED = 16073

import psutil

PROC = psutil.Process()


def budget(start=False):
    m = PROC.memory_info()
    private = getattr(m, "private", m.rss) // 2**20
    peak = getattr(m, "peak_pagefile", m.rss) // 2**20
    free = psutil.virtual_memory().available // 2**20
    commit = free
    if os.name == "nt":
        data = (ctypes.c_ulonglong * 8)(64)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(data)):
            raise OSError("GlobalMemoryStatusEx")
        commit = data[4] // 2**20
    status = dict(private=private, peak=peak, commit=commit, ram=free)
    if peak >= 175 or private >= 165 or free < 1850 or commit < (2400 if start else 2140):
        raise RuntimeError(f"Insufficient memory margin {status}")
    return status


if __name__ == "__main__":
    print("START", budget(True), flush=True)
    if hasattr(PROC, "cpu_affinity"):
        loads = psutil.cpu_percent(0.1, percpu=True)
        PROC.cpu_affinity([min(PROC.cpu_affinity(), key=loads.__getitem__)])

import numpy as np
from src.simv4_appearance import (
    Appearance,
    PerturbedRenderer,
    Photometry,
    RANGES,
    MODES,
    _camera_delta,
    _DECODE,
    _ENCODE,
    sample,
)


def digest(array):
    return hashlib.sha256(array).hexdigest()


def scene():
    if not CAL.is_file():
        raise FileNotFoundError(CAL)
    from simv4_rgb_data import Calibration
    from src.simv4_cases import SETUP, reset_pose
    from src.simv4_wrist import stations
    from src.simv4_render import Renderer

    base = Renderer(Calibration(CAL), SETUP, cache_views=1, fast=True)
    case = dict(start=[0.217, 0.041], goal=[0.224, -0.118], yaw=0.27)
    pose = reset_pose(case)
    pose[2] -= 0.001  # Убираем стартовый зазор PhysX при неподвижной сцене.
    return base, stations(), pose, np.array(case["goal"]), SETUP


class ParameterTests(unittest.TestCase):
    def test_ranges_and_paired_severity(self):
        for seed in (0, 42, SEED, 2**32 + SEED, 2**63 - 1):
            pairs = []
            for level, r in RANGES.items():
                p = sample(seed, level)
                self.assertEqual(p, Appearance.from_dict(json.loads(json.dumps(p.as_dict()))))
                pairs.append(p)
                values = dict(
                    mm=math.hypot(*p.translation_mm),
                    deg=math.hypot(*p.rotvec_deg),
                    ev=abs(p.exposure_ev),
                    wb=abs(p.balance),
                    read=p.read_std,
                    shot=p.shot_slope,
                    gradient=sum(map(abs, p.gradient_xy)),
                )
                for k, v in values.items():
                    self.assertTrue(r[k][0] <= v <= r[k][1], (k, v))
                self.assertEqual(p, sample(seed, level, "combined"))
                self.assertEqual(p.rotvec_deg, sample(seed, level, "camera").rotvec_deg)
                self.assertEqual(p.translation_mm, sample(seed, level, "translate").translation_mm)
                self.assertEqual(p.balance, sample(seed, level, "light").balance)
                self.assertEqual(p.read_std, sample(seed, level, "noise").read_std)
            a, b = pairs
            for k in ("rotvec_deg", "translation_mm", "gradient_xy"):
                x, y = np.array(getattr(a, k)), np.array(getattr(b, k))
                np.testing.assert_allclose(
                    x / np.linalg.norm(x), y / np.linalg.norm(y), rtol=1.0e-12
                )
            self.assertGreater(a.balance * b.balance, 0)
            self.assertGreater(a.exposure_ev * b.exposure_ev, 0)
        self.assertNotEqual(sample(SEED).balance, sample(2**32 + SEED).balance)

    def test_reject_corrupt(self):
        for n in (-1, 2**63, True):
            with self.assertRaises(ValueError):
                sample(n)
        with self.assertRaises(ValueError):
            sample(SEED, mode="unknown")
        with self.assertRaises(ValueError):
            sample(SEED, level="unregistered")
        for bad in (
            {"schema": "changed"},
            {"translation_mm": [0, 0]},
            {"exposure_ev": float("nan")},
            {"mode": "clean"},
            {"read_std": -0.1},
        ):
            with self.assertRaises(ValueError):
                Appearance.from_dict({**sample(SEED).as_dict(), **bad})

    def test_local_transform(self):
        from scipy.spatial.transform import Rotation

        for mode in MODES:
            p = sample(SEED, "strong", mode)
            d = _camera_delta(p)
            np.testing.assert_allclose(
                d[:3, :3],
                Rotation.from_rotvec(np.deg2rad(p.rotvec_deg)).as_matrix(),
                atol=1.0e-14,
                rtol=0,
            )
            np.testing.assert_allclose(
                d[:3, 3], np.array(p.translation_mm) * 0.001, atol=1.0e-14, rtol=0
            )
            np.testing.assert_array_equal(d[3], [0, 0, 0, 1])
            np.testing.assert_allclose(d[:3, :3].T @ d[:3, :3], np.eye(3), atol=1.0e-14, rtol=0)


class PhotometryTests(unittest.TestCase):
    def test_roundtrip(self):
        np.testing.assert_array_equal(
            _ENCODE[np.rint(_DECODE * 65535).astype(np.uint16)], np.arange(256)
        )
        image = np.full((480, 640, 3), 127, dtype=np.uint8)
        for mode in ("clean", "translate", "camera", "rotate"):
            np.testing.assert_array_equal(image, Photometry(sample(SEED, mode=mode))(image, 2))
        with self.assertRaises(ValueError):
            Photometry(sample(SEED))(image[1:], 0)
        with self.assertRaises(ValueError):
            Photometry(sample(SEED))(image, -1)

    def test_ramp_and_balance(self):
        p = sample(SEED, "strong", "light")
        image = np.full((480, 640, 3), 118, dtype=np.uint8)
        photo = Photometry(p)
        y = photo(image, 0)
        np.testing.assert_array_equal(photo(image, 1), y)
        self.assertTrue((image == 118).all())
        for i, j in ((0, 0), (0, 639), (479, 0), (479, 639), (240, 320)):
            x1, y1 = p.gradient_xy
            gain = 2.0**p.exposure_ev * (1 + x1 * (j / 319.5 - 1) + y1 * (i / 239.5 - 1))
            ref = (
                ((118 / 255.0 + 0.055) / 1.055) ** 2.4
                * gain
                * np.array([1 + p.balance, 1.0, 1.0 - p.balance])
            )
            encoded = 255.0 * (1.055 * ref ** (1 / 2.4) - 0.055)
            np.testing.assert_allclose(y[i, j], encoded, rtol=0, atol=0.52)

    def test_noise_changes_with_signal_and_frame(self):
        for level in RANGES:
            p = sample(SEED, level, "noise")
            photo = Photometry(p)
            image = np.full((480, 640, 3), 170, dtype=np.uint8)
            image[:240] = 70
            a, b = photo(image, 0), photo(image, 1)
            self.assertNotEqual(digest(a), digest(b))
            self.assertEqual(digest(a), digest(photo(image, 0)))
            self.assertNotEqual(digest(b), digest(photo(image, 2**32 + 1)))
            u = a[::4, ::3, 0].astype(np.float32) - image[::4, ::3, 0]
            v = b[::4, ::3, 0].astype(np.float32) - image[::4, ::3, 0]
            self.assertLess(abs(np.corrcoef(u.ravel(), v.ravel())[0, 1]), 0.04)
            stdev = []
            for k, i in enumerate((70, 170)):
                piece = a[k * 240 : (k + 1) * 240, ::3, 0]
                err = _DECODE[piece] - float(_DECODE[i])
                observed = float(err.std())
                expected = math.sqrt(p.read_std**2 + p.shot_slope * float(_DECODE[i]))
                self.assertLess(abs(float(err.mean())), 0.035 * expected)
                self.assertLess(abs(observed / expected - 1.0), 0.10)
                stdev.append(observed)
            self.assertGreater(stdev[1], stdev[0])


class RenderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        budget()
        cls.base, q, cls.pose, cls.goal, cls.setup = scene()
        cls.q = q[4]
        cls.ref = cls.base.wrist(cls.q, cls.pose, cls.goal)
        budget()

    def setUp(self):
        budget()

    def test_warm_cache_isolation_and_zero_change(self):
        # У базового растеризатора уже запомнены фон и неподвижная часть захвата.
        base = self.base
        self.assertEqual(len(base._backgrounds), 1)
        self.assertIsNotNone(base._fixed_gripper)

        def snapshot():
            return (
                json.dumps(self.setup, sort_keys=True),
                digest(base._offset),
                tuple(digest(x) for x in base._fixed_gripper),
                tuple((k, *(digest(m) for m in v)) for k, v in base._backgrounds.items()),
                digest(base._mesh_scratch),
                base._scratch,
            )

        before = snapshot()
        for mode in ("clean", "camera", "combined"):
            change = PerturbedRenderer(base, sample(SEED, mode=mode), cache_views=1)
            clone = change._renderer
            self.assertFalse(np.shares_memory(clone._mesh_scratch, base._mesh_scratch))
            self.assertTrue(set(base._scratch).isdisjoint(clone._scratch))
            self.assertIsNone(clone._fixed_gripper)
            self.assertFalse(clone._backgrounds)
            result = change.wrist(self.q, self.pose, self.goal)
            self.assertEqual((result.shape, result.dtype), ((480, 640, 3), np.uint8))
            self.assertEqual(digest(result) == digest(self.ref), mode == "clean")
            self.assertEqual(before, snapshot())
            self.assertTrue(
                np.array_equal(result, change.wrist(self.q, self.pose, self.goal, frame_id=0))
            )
            alt = self.pose.copy()
            alt[1] += 0.018
            self.assertFalse(
                np.array_equal(result, change.wrist(self.q, alt, self.goal, frame_id=0))
            )
            self.assertEqual(before, snapshot())
            del result, clone, change
        np.testing.assert_array_equal(base.wrist(self.q, self.pose, self.goal), self.ref)

    def test_camera_rerender_local_coordinates(self):
        p = sample(SEED, "strong", "camera")
        camera = PerturbedRenderer(self.base, p)
        off = self.base._offset
        expected = off[:3, 3] + off[:3, :3] @ np.asarray(p.translation_mm) * 0.001
        np.testing.assert_allclose(camera._renderer._offset[:3, 3], expected, atol=1.0e-15, rtol=0)
        from scipy.spatial.transform import Rotation

        shift = Rotation.from_rotvec(np.deg2rad(p.rotvec_deg)).as_matrix()
        np.testing.assert_allclose(
            camera._renderer._offset[:3, :3], off[:3, :3] @ shift, atol=1.0e-14, rtol=0
        )
        a = camera.wrist(self.q, self.pose, self.goal)
        b = camera.wrist(self.q, self.pose, self.goal)
        np.testing.assert_array_equal(a, b)
        self.assertGreater(np.count_nonzero(self.ref[::4, ::4] != a[::4, ::4]), 500)
        self.assertFalse(np.shares_memory(a, b))

    def test_counter_and_replay(self):
        p = sample(SEED, "mild", "combined")
        change = PerturbedRenderer(self.base, p)
        a = digest(change.wrist(self.q, self.pose, self.goal))
        b = digest(change.wrist(self.q, self.pose, self.goal))
        self.assertNotEqual(a, b)
        with self.assertRaises(ValueError):
            change.wrist(self.q[:-1], self.pose, self.goal)
        self.assertEqual(change.next_frame, 2)
        self.assertEqual(a, digest(change.wrist(self.q, self.pose, self.goal, frame_id=0)))
        self.assertEqual(change.next_frame, 2)
        del change
        replay = PerturbedRenderer(self.base, json.loads(json.dumps(p.as_dict())), cache_views=1)
        self.assertEqual(b, digest(replay.wrist(self.q, self.pose, self.goal, frame_id=1)))
        self.assertEqual(a, digest(replay.wrist(self.q, self.pose, self.goal, frame_id=0)))
        self.assertEqual(replay.next_frame, 0)
        print("EXAMPLE", json.dumps(dict(parameters=p.as_dict(), first=a, second=b)), flush=True)


def probe(seed):
    """Снимок локализации в одной фиксированной сцене. Это не проверка управления или детектора."""
    from src import simv4_rgb, simv4_rgb6, simv4_multiface
    from src.simv4_cases import labels

    base, poses, pose, goal, setup = scene()
    weights = simv4_rgb6.DEFAULT
    print("WEIGHTS", simv4_rgb6.validate(weights), flush=True)
    for level in RANGES:
        for mode in MODES:
            if level == "strong" and mode == "clean":
                continue
            budget()
            p = sample(seed, level, mode)
            modified = PerturbedRenderer(base, p)
            frames = []
            h = hashlib.sha256()
            times = []
            for q in poses:
                t = perf_counter()
                im = modified.wrist(q, pose, goal)
                times.append(1000.0 * (perf_counter() - t))
                h.update(im)
                frames.append((q, im))
            budget()
            obs, white = simv4_rgb.measurements(
                base.model, frames, setup["wrist"], simv4_rgb.load()
            )
            row = dict(
                level=level,
                mode=mode,
                seed=seed,
                rgb_sha256=h.hexdigest(),
                median_ms=round(float(np.median(times)), 2),
                views=len(obs),
            )
            try:
                est = simv4_multiface.solve(obs, weights)
            except ValueError as e:
                if str(e) != "rabbit_missing":
                    raise
                row["error"] = str(e)
            else:
                center, angle = labels(pose)
                error = abs(math.degrees(simv4_rgb.wrap(2 * (est["angle"] - angle[0]))) * 0.5)
                row.update(
                    side=est["side"],
                    inliers=est["inliers"],
                    axis_deg=round(error, 3),
                    xy_mm=round(float(1000 * np.linalg.norm(est["xy"] - center[0])), 3),
                )
            try:
                target, index, area = simv4_rgb._target(white)
            except ValueError as e:
                if str(e) != "target_missing":
                    raise
                row["goal_error"] = str(e)
            else:
                row["goal_mm"] = round(float(np.linalg.norm(target - 1000 * goal)), 3)
            print("PROBE", json.dumps(row, allow_nan=False), flush=True)
            del modified, frames, obs, white, im


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument(
        "--probe",
        action="store_true",
        help="Отдельно вывести ошибки RGB6 для демонстрационной сцены",
    )
    a.add_argument("--seed", type=int, default=SEED, help="Seed параметров только для --probe")
    args = a.parse_args()
    print("VERSIONS", sys.version.split()[0], np.__version__, flush=True)
    tests = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=2).run(tests)
    print("TESTED", budget(), flush=True)
    if not result.wasSuccessful():
        raise SystemExit(1)
    if args.probe:
        probe(args.seed)
        print("PROBED", budget(), flush=True)


if __name__ == "__main__":
    main()
