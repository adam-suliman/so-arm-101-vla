"""Независимость вмешательств на входе эксперта. Веса для тестов не загружаются."""

import unittest
import numpy as np
import simv4_ablate as intervention


class Interventions(unittest.TestCase):
    def setUp(self):
        self.inputs = [np.zeros(s) for s in ((2, 4, 4, 3), (2, 6), (1, 2, 3))]
        self.other = [a + 1 for a in self.inputs]
        self.cases = intervention.interventions(self.inputs, self.other)

    def test_channels(self):
        self.assertEqual(tuple(self.cases), intervention.MODES)
        bits = dict(
            intact=(0, 0, 0),
            swap_rgb=(1, 0, 0),
            swap_q=(0, 1, 0),
            swap_pair=(1, 1, 0),
            swap_estimate=(0, 0, 1),
            zero_visual=(0, 0, 0),
            zero_state=(0, 0, 0),
        )
        for key, channels in bits.items():
            with self.subTest(key=key):
                for i, donor in enumerate(channels):
                    self.assertIs(self.cases[key][i], (self.other if donor else self.inputs)[i])

    def test_flags(self):
        for key, (im, q, features, flag) in self.cases.items():
            self.assertEqual(flag, {"zero_visual": "vision", "zero_state": "states"}.get(key))

    def test_role_order(self):
        with self.subTest("do not exchange pick-place roles"):
            for inputs in [self.other, self.inputs]:
                for x in inputs:
                    x.reshape(2, -1)[1] += 2
            for channels in self.cases.values():
                for x in channels[:3]:
                    a, b = x.reshape(2, -1)
                    np.testing.assert_array_equal(b - a, np.full_like(a, 2))
