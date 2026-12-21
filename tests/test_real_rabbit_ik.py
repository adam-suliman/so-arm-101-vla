"""Тесты только по модели и журналам, без обращения к роботу."""

import json
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
try:
    import numpy as np
    import cv2
    from real_ik_pilot import (
        PICK_VIEW,
        PROFILE,
        JOINTS,
        limits_for_motion,
        edges,
        pose_check,
        collect_phases,
        state_for_policy,
        action_for_sim,
        build,
        verified_return,
    )
    from so101_kinematics import SO101Kinematics
    from src.real_rabbit_pose import white_rabbit
    from export_real_ik import load_trial
    import pxr  # noqa: F401 - skip hardware tests without USD bindings
except ModuleNotFoundError as e:
    if e.name in ("numpy", "cv2", "scipy", "pxr"):
        raise unittest.SkipTest("Для офлайн-проверки используйте .cache/teleop/venv") from e
    raise


class OfflineSO101(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = SO101Kinematics()
        cls.start = state_for_policy(np.deg2rad(PICK_VIEW), PROFILE)

    def test_limits(self):
        self.assertEqual(limits_for_motion(True).tolist(), [4.5, 10.0, 4.5, 4.5, 4.5])
        self.assertEqual(limits_for_motion(False, True).tolist(), [4.5, 10.0, 4.5, 4.5, 4.5])
        self.assertEqual(limits_for_motion(False).tolist(), [4.5] * 5)
        for stage in ("pick", "finish", "target", "view"):
            self.assertFalse(verified_return(SimpleNamespace(stage=stage, source="pick-x")))
        self.assertFalse(verified_return(SimpleNamespace(stage="ready", source=None)))

    def test_folded_operational_range_from_sts(self):
        from real_ik_pilot import bind_motor_limits
        from real_ik_return import plan_view

        raw = json.loads(
            (ROOT / "outputs/calibration/follower/sylvanian_follower_arm.json").read_bytes()
        )
        cal = {k: SimpleNamespace(**v) for k, v in raw.items()}
        m = bind_motor_limits(SO101Kinematics(), cal)
        # Снимок при отключённом удержании 20.12.2026. Никакой записи на руку.
        x = np.array([-3.824, -104.396, 96.264, 70.066, 6.022, 2.024])
        g = np.array([-4.088, -104.659, 96.176, 69.011, 6.549, 1.35])
        self.assertLess(np.rad2deg(m.limits[1, 0]), -106.0)
        for start in (x, g):
            phases, plan = plan_view(m, start, x, cal)
            self.assertEqual(phases[-1][0], "view")
            self.assertGreater(len(plan), 0)
            self.assertGreater(min(p[2:, 2].min() for _, _, p in plan), 0.020)

    def test_approach(self):
        cal = {k: SimpleNamespace(range_min=0, range_max=4095) for k in JOINTS}
        phases = collect_phases(self.model, self.start, dict(xy=[0.229, 0.083], angle=0.22))
        plan = build(self.model, self.start, phases, cal)
        self.assertGreater(len(plan), 500)
        self.assertEqual(phases[-1][0], "retreat")
        self.assertGreater(min(p[:, 2].min() for _, _, p in plan), 0.010)
        pre, low = phases[1][1], phases[2][1]
        self.assertAlmostEqual(
            edges(self.model, pre)[0, 2] - edges(self.model, low)[0, 2], 0.010, places=4
        )
        with self.assertRaises(RuntimeError):
            collect_phases(self.model, self.start, dict(xy=[0.31, 0.1], angle=0.2))
        with self.assertRaises(RuntimeError):
            pose_check(self.model, low, 0.2)

    def test_area_route(self):
        from real_ik_area import VIEW, SIDE, VIEWS, aim, act, survey, capture

        raw = json.loads(
            (ROOT / "outputs/calibration/follower/sylvanian_follower_arm.json").read_bytes()
        )
        cal = {k: SimpleNamespace(**v) for k, v in raw.items()}
        u = act(np.deg2rad(VIEW))
        for v in [
            aim(self.model, [0.331, 0.056]),
            np.deg2rad(SIDE),
            *np.deg2rad(VIEWS),
            np.deg2rad(SIDE),
        ]:
            phases, plan = survey(self.model, u, v, cal)
            self.assertGreater(min(p[:, 2].min() for _, _, p in plan), 0.067)
            u = act(v)
        for xy in [[0.47, 0.056], [0.27, -0.13], [0.05, 0.0]]:
            with self.assertRaises(RuntimeError):
                capture(self.model, u, dict(xy=xy, angle=0.1), cal)
        from real_ik_area import mat_center_ok

        outer = [0.39832985, -0.07759578]
        self.assertTrue(mat_center_ok(outer))
        with self.assertRaisesRegex(ValueError, "Не прошла проверка IK"):
            capture(
                self.model,
                act(np.deg2rad([9, 2, -29, 83, 0, 28])),
                dict(xy=outer, angle=-0.06105, size_mm=[60.6, 87.2]),
                cal,
            )
        far = [0.3327, 0.0568]
        phases, plan, recovery, cfg = capture(
            self.model,
            act(aim(self.model, far)),
            dict(xy=far, angle=-0.07, size_mm=[52.0, 83.0]),
            cal,
        )
        self.assertEqual(cfg["approach"], "tilted")
        self.assertGreaterEqual(cfg["margin_mm"], 3)
        self.assertEqual([phases[-1][0], recovery[-1][0]], ["retreat", "reset"])
        q = aim(self.model, [0.21, 0.055])
        phases, plan, recovery, cfg = capture(
            self.model, act(q), dict(xy=[0.21, 0.055], angle=0.4), cal
        )
        self.assertEqual([phases[-1][0], recovery[-1][0]], ["retreat", "reset"])
        self.assertGreater(len(plan), 500)

    def test_reframe_for_close_rabbit(self):
        from real_ik_area import reframe, act, survey, capture, rad, SIDE

        raw = json.loads(
            (ROOT / "outputs/calibration/follower/sylvanian_follower_arm.json").read_bytes()
        )
        cal = {k: SimpleNamespace(**v) for k, v in raw.items()}
        g = act(rad([-8.84, -46, 35.76, 89, 0, 28]))
        row = dict(
            status="HANDOFF",
            reject="possible_finger_occlusion",
            state=[-9.1, -44.8, 42.5, 92.6, 0.4, 30.5],
            boxes=[[167.0, 143.5, 403.0, 281.5, 0.89, 0.0]],
        )
        q = reframe(self.model, g, row)
        self.assertAlmostEqual(np.rad2deg(q[0]), -2.8, delta=0.2)
        np.testing.assert_allclose(act(q)[1:], g[1:], atol=0.001)
        survey(self.model, g, q, cal)
        survey(self.model, act(q), rad(SIDE), cal)
        self.assertIsNone(reframe(self.model, g, dict(row, status="STOP")))
        self.assertIsNone(reframe(self.model, g, dict(row, reject="truncated_box")))
        self.assertIsNone(reframe(self.model, g, dict(row, boxes=row["boxes"] * 2)))
        ph, _, _, _ = capture(
            self.model,
            act(q),
            dict(xy=[0.18108, 0.03606], angle=0.07181, size_mm=[42.7, 83.3]),
            cal,
        )
        self.assertEqual(ph[-1][0], "retreat")

    def test_outer_slide(self):
        from real_ik_area import slide, aim, act, capture

        raw = json.loads(
            (ROOT / "outputs/calibration/follower/sylvanian_follower_arm.json").read_bytes()
        )
        cal = {k: SimpleNamespace(**v) for k, v in raw.items()}
        obs = dict(
            xy=[0.35, 0.04],
            angle=0.0,
            confidence=0.85,
            pixels=9000,
            blue_pixels=3000,
            size_mm=[52.0, 82.0],
        )
        g = act(aim(self.model, obs["xy"]))
        ph, plan, info = slide(self.model, g, obs, cal, aim)
        self.assertGreater(info["start"][0], 0.35 + 0.026)
        self.assertLess(info["end"][0], 0.35)
        self.assertGreater(min(p[:, 2].min() for _, _, p in plan), 0.029)
        self.assertLessEqual(info["slide_mm"], 78.0)
        self.assertEqual(ph[-1][0], "slide_view")
        capture(self.model, act(ph[-1][1]), dict(obs, xy=info["predicted_xy"]), cal)
        corner = dict(obs, xy=[0.39819, -0.07453], angle=-0.07559, size_mm=[61.1, 86.69])
        with self.assertRaisesRegex(RuntimeError, "кромки"):
            slide(self.model, g, corner, cal, aim)
        for bad in (
            dict(obs, blue_pixels=0),
            dict(obs, confidence=0.5),
            dict(obs, xy=[0.2, 0]),
            dict(obs, xy=[0.47, 0.04]),
            dict(obs, size_mm=[np.nan, 80.0]),
        ):
            with self.assertRaises(RuntimeError):
                slide(self.model, g, bad, cal, aim)

    def test_held_transfer_if_available(self):
        from resume_real_ik_lift import remaining

        src = ROOT / "outputs/real-ik/pick-nge93bze"
        if not (src / "failure.json").exists():
            self.skipTest("Нужна запись остановки с зайцем")
        raw = json.loads(
            (ROOT / "outputs/calibration/follower/sylvanian_follower_arm.json").read_bytes()
        )
        cal = {k: SimpleNamespace(**v) for k, v in raw.items()}
        digest = json.loads((src / "plan.json").read_bytes())["calibration_sha256"]
        goal = np.array([4.96703, 45.75824, -56.61538, 95.91209, 6.9011, 14.97976])
        ph, plan = remaining(self.model, src, goal, cal, digest)
        self.assertEqual([n for n, *_ in ph], ["transfer", "lower", "release", "retreat"])
        self.assertTrue(
            all(abs(u[-1] - goal[-1]) < 0.001 for n, u, _ in plan if n in ("transfer", "lower"))
        )
        with self.assertRaises(RuntimeError):
            remaining(self.model, src, goal + 0.5, cal, digest)

    def test_resume_legacy_color_stop_requires_grip(self):
        from tempfile import TemporaryDirectory
        from resume_real_ik_lift import remaining
        from real_ik_pilot import IK, read, dump

        fid = read("configs/hardware.local.json")["follower"]["id"]
        cal = {
            k: SimpleNamespace(**v)
            for k, v in read(f"outputs/calibration/follower/{fid}.json").items()
        }
        goal = np.array([31.340659, 27.56044, -28.483516, 98.021978, 38.285714, 7.422402])
        with TemporaryDirectory() as td:
            src = Path(td)
            dump(
                src / "plan.json",
                dict(
                    armed=True,
                    stage="pick",
                    source="real",
                    joints=JOINTS,
                    calibration_sha256="test",
                    config=IK,
                    endpoints=read("configs/real_drop_reference.json")["endpoints"],
                ),
            )
            dump(src / "failure.json", dict(error="Пропал контакт или синяя одежда в захвате"))

            def save(opening):
                row = dict(phase="transfer", action=goal.tolist(), state=[*goal[:5], opening])
                (src / "steps.jsonl").write_text(json.dumps(row) + "\n", encoding="utf8")

            save(10.391)
            ph, plan = remaining(self.model, src, goal, cal, "test")
            self.assertEqual([n for n, *_ in ph], ["transfer", "lower", "release", "retreat"])
            self.assertTrue(
                all(abs(u[5] - goal[5]) < 1e-6 for n, u, _ in plan if n in ("transfer", "lower"))
            )
            save(7.42)
            with self.assertRaisesRegex(RuntimeError, "Не подтверждена точка продолжения"):
                remaining(self.model, src, goal, cal, "test")

    def test_replay_if_available(self):
        root = ROOT.parent / "dataset/real-episodes/flora-rabbit-ik-20261213"
        if not (root / "meta/real_ik.json").exists():
            self.skipTest("Исходные записи отсутствуют")
        m = json.loads((root / "meta/real_ik.json").read_bytes())
        self.assertEqual(len(m["episodes"]), 5)
        for meta in m["episodes"]:
            d = ROOT / "outputs/real-ik" / meta["id"]
            if not d.exists():
                self.skipTest("Нужны исходные журналы")
            im, v, info = load_trial(d)
            self.assertEqual(len(im), info["samples"])
            self.assertEqual(info["log_sha256"], meta["log_sha256"])
            scan = json.loads((d / "detections.json").read_bytes())["history"][-1]
            x = action_for_sim(scan["state"], PROFILE)
            rgb = cv2.imread(str(d / "detected.png"))[:, :, ::-1]
            result = white_rabbit(self.model, x, PROFILE["wrist"], rgb, scan["boxes"][0], 0.72)
            np.testing.assert_allclose(result["xy"], meta["observation"]["xy"], atol=1.0e-6)
            self.assertTrue((v[-12:, 0, 5] > 36).all())


if __name__ == "__main__":
    unittest.main()
