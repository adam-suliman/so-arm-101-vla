"""Проверить воспроизводимость стартов и изоляцию настроек симулятора."""

import math
import unittest

from scripts.prepare_rabbit_rollouts import PROFILE, SELECTION, starts, read


class RabbitRollouts(unittest.TestCase):
    def test_randomized_profile(self):
        setup = read("experiments/rabbit-real-v3-sim-v1/setup.json")
        profile = read(PROFILE)
        cell = read("configs/sim_workcell.json")
        seed = setup["sampling"]["seed"]
        poses, params = starts(seed, 5, cell)
        self.assertEqual(poses, setup["reset_xy_yaw"])
        self.assertEqual(params, setup["sampling"])
        self.assertNotEqual(starts(seed + 1, 5, cell)[0], poses)
        for key, val in profile.items():
            if key != "reset_xy_yaw":
                self.assertEqual(val, setup[key])
        low, high = params["bearing_deg"]
        strata = [
            math.floor((math.degrees(math.atan2(y, x)) - low) * 5 / (high - low))
            for x, y, _ in poses
        ]
        self.assertEqual(sorted(strata), list(range(5)))
        for x, y, yaw in poses:
            self.assertTrue(params["radius_m"][0] <= math.hypot(x, y) <= params["radius_m"][1])
            self.assertLessEqual(abs(yaw), math.pi / 3)

    def test_real_v3_identity(self):
        choice = read(SELECTION)
        bundle = read("experiments/rabbit-real-v3-sim-v1/setup.json")["policy_bundle"]
        chosen = choice["candidates"][choice["winner"]]
        self.assertEqual(bundle["variant"], choice["winner"])
        self.assertEqual(bundle["checkpoint"], chosen["path"])
        self.assertEqual(bundle["step"], chosen["step"])
        self.assertEqual(bundle["sha256"], chosen["sha256"])
        files = {f["path"]: f for f in bundle["files"]}
        self.assertEqual(len(files), 7)
        self.assertEqual(files["model.safetensors"]["sha256"], chosen["sha256"])


if __name__ == "__main__":
    unittest.main()
