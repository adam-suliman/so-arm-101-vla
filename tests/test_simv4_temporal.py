"""ACT-подобное смешивание. Ни одна будущая съёмка не используется."""

import unittest
import numpy as np
from src.simv4_temporal import Mixture, blend


class CausalWindows(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(41).normal(size=(45, 50, 6))

    def test_identity(self):
        np.testing.assert_array_equal(self.x, blend(self.x, 1, 0.2))

    def test_only_past(self):
        a = blend(self.x, 5, 0.1)
        self.x[17:] = 100
        b = blend(self.x, 5, 0.1)
        np.testing.assert_array_equal(a[:17], b[:17])
        self.assertFalse(np.array_equal(a[17], b[17]))

    def test_align(self):
        a = blend(self.x, 3, 0.0)
        for t in range(len(a)):
            for j in range(10):
                selected = [self.x[i, 10 * (t - i) + j] for i in range(max(t - 2, 0), t + 1)]
                np.testing.assert_allclose(a[t, j], np.mean(selected, axis=0))
        np.testing.assert_array_equal(a[:, 10:], self.x[:, 10:])

    def test_order(self):
        o = Mixture(5, 0.3)
        with self.assertRaises(ValueError):
            o.apply(10, self.x[0])
        for i in range(8):
            o.apply(i * 10, self.x[i])
        np.testing.assert_array_equal(o.apply(0, self.x[8]), self.x[8])

    def test_decay(self):
        x = np.zeros_like(self.x)
        x[1] = 1
        for gain, new in [(np.log(2), 2 / 3), (-np.log(2), 1 / 3)]:
            a = blend(x, 3, gain)
            np.testing.assert_allclose(a[1, :10], new)
