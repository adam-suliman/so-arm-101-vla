"""Регрессии геометрии, видимости и обработки RGB на SO-101. Никаких приводов или GPU."""

import importlib.util
import os
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / ".cache/simv4-extra"))
os.environ.setdefault("PXR_WORK_THREAD_LIMIT", "2")

try:
    import cv2
    import numpy as np
    from src import simv4_wrist as wrist
    from src.simv4_cases import SETUP, cases, reset_pose
except ModuleNotFoundError as exc:
    if exc.name not in ("numpy", "scipy", "cv2"):
        raise
    raise unittest.SkipTest("Используйте .cache/policy-env и .cache/simv4-extra") from exc


class FlatView:
    @staticmethod
    def forward(q):
        pose = np.eye(4)
        pose[:3, 3] = [q[0], q[1], 0.72]
        return {"gripper": pose}


CALIBRATION = dict(
    position=[0.0, 0.0, 0.24], rotation_opengl_wxyz=[1.0, 0.0, 0.0, 0.0], horizontal_fov_deg=60.0
)


class WristTests(unittest.TestCase):
    def test_projection_in_both_directions(self):
        q = np.array([0.211, 0.055, 0.0, 0.0, 0.0, 0.0])
        c = wrist._camera(FlatView(), q, CALIBRATION)
        xyz = np.array([[211.0, 55.0, 18.0], [241.0, 56.0, 18.0], [200.0, 20.0, 18.0]])
        uv = wrist._project(xyz, c)
        np.testing.assert_allclose(uv[0], [319.5, 239.5], atol=1.0e-8)
        self.assertGreater(uv[1, 0], 319.5)
        self.assertGreater(uv[2, 1], 239.5)
        np.testing.assert_allclose(wrist._back(uv, c, 18.0), xyz[:, :2], atol=1.0e-8)

    def test_missing_inputs(self):
        q = np.array([0.21, 0.0, 0.0, 0.0, 0.0, 0.0])
        rgb = np.zeros((480, 640, 3), np.uint8)
        for qs, img in [
            (q, rgb[:, :-1]),
            (q, rgb.astype(np.float32)),
            (q[:5], rgb),
            (q * np.nan, rgb),
        ]:
            with self.assertRaises(ValueError):
                wrist.estimate(FlatView(), [(qs, img)], CALIBRATION)
        with self.assertRaisesRegex(ValueError, "rabbit_missing"):
            wrist.estimate(FlatView(), [(q, rgb)], CALIBRATION)
        with self.assertRaisesRegex(ValueError, "target_missing"):
            wrist._target([(wrist._white(rgb), wrist._camera(FlatView(), q, CALIBRATION))])

    def test_occlusion_and_separate_goal(self):
        # Два снимка с неперекрывающимися рабочими зонами. Направления и
        # размер кадра задаём вручную, без вызовов функций проекции оценщика.
        rabbit = np.zeros((480, 640, 3), np.uint8)
        target = rabbit.copy()
        q = np.array([0.14, 0.1, 0.0, 0.0, 0.0, 0.0])
        drift = np.array([0.30, -0.1, 0.0, 0.0, 0.0, 0.0])
        corners, mesh, _ = wrist._shape()
        f = 320.0 / np.tan(np.pi / 6)
        xy = mesh[:, :2] - 0.5 * (corners[:, :2].min(0) + corners[:, :2].max(0))
        pixels = [319.5, 239.5] + xy * [1, -1] * f / (240.0 - mesh[:, 2:])
        mask = np.zeros(rabbit.shape[:2], np.uint8)
        cv2.fillConvexPoly(mask, cv2.convexHull(np.round(pixels).astype(np.int32)), 1)
        rabbit[mask > 0] = [140, 120, 82]
        rabbit[(mask > 0) & (np.arange(480)[:, None] >= 240)] = [41, 65, 90]
        rabbit[305:, 307:337] = [155] * 3
        target[147:333, 134:320] = [151] * 3
        with self.assertRaisesRegex(ValueError, "target_missing"):
            wrist.estimate(FlatView(), [(q, rabbit)], CALIBRATION)
        result = wrist.estimate(FlatView(), [(drift, target), (q, rabbit)], CALIBRATION)
        self.assertEqual((result["frame"], result["goal_frame"]), (1, 0))
        np.testing.assert_allclose(result["xy"], q[:2], atol=0.001)
        np.testing.assert_allclose(result["goal"], [0.26, -0.10], atol=0.001)
        self.assertLess(abs(result["yaw"]), np.deg2rad(2))


@unittest.skipUnless(importlib.util.find_spec("pxr"), "Нужен USD для проверки рабочего поля")
class SceneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from scripts.so101_kinematics import SO101Kinematics

        cls.model = SO101Kinematics()

    def test_grid_coverage(self):
        qs = wrist.stations()
        self.assertTrue(
            np.all(qs >= self.model.limits[:, 0]) and np.all(qs <= self.model.limits[:, 1])
        )
        for margin, depth in ((40, 0.6), (38, 17.0), (38, 32.0)):
            x, y = np.meshgrid(
                np.linspace(60 + margin, 360 - margin, 57),
                np.linspace(-210 + margin, 210 - margin, 87),
            )
            points = np.column_stack([x.ravel(), y.ravel(), np.full(x.size, depth)])
            visible = np.zeros(len(points), bool)
            for q in qs:
                c = wrist._camera(self.model, q, SETUP["wrist"])
                uv = wrist._project(points, c)
                front = (points - c[0]) @ c[1][:, -1] > 0
                visible |= front & (uv > [0, 0]).all(1) & (uv < [370, 480]).all(1)
            self.assertTrue(visible.all(), f"{depth} mm, missed {np.sum(~visible)}")

    @unittest.skipUnless(
        (ROOT / ".cache/simv4-render/scene.npz").is_file()
        and (ROOT / ".cache/simv4-render/raster.dll").is_file(),
        "Нужна сборка CPU-рендера",
    )
    def test_colored_feet_at_mat_boundary(self):
        from src.simv4_render import Renderer

        render = Renderer(self.model, SETUP)
        trace = ROOT / "outputs/rabbit-sim-v4/scan01/vision-000000.npz"
        qs = np.load(trace)["q"] if trace.exists() else wrist.stations()
        for case in [cases("vision", 1, index)[0] for index in (26, 37, 1274)]:
            pose = reset_pose(case)
            pose[2] -= 0.001
            frames = [(q, render.wrist(q, pose, case["goal"])) for q in qs]
            result = wrist.estimate(self.model, frames, SETUP["wrist"])
            np.testing.assert_allclose(result["xy"], case["start"], atol=0.0015)
            np.testing.assert_allclose(result["goal"], case["goal"], atol=0.0006)
            self.assertLess(abs(result["yaw"] - case["yaw"]), np.deg2rad(3))


if __name__ == "__main__":
    unittest.main()
