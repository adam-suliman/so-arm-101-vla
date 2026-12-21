"""Изоляция детерминированного начального условия от команд, будущих кадров и физики."""

import unittest
import numpy as np
from src.simv4_horizon import XT, ENDS, STRIDE, HORIZON, state
from src.simv4_slot_clock import reference, clocks


class Slots(unittest.TestCase):
    def test_dimension_and_axes(self):
        for variant in ("phase", "blend"):
            table = clocks(variant)
            self.assertEqual(table.shape, (len(XT), HORIZON, 10))
            np.testing.assert_array_equal(table[:-1, STRIDE:], table[1:, :-STRIDE])
            self.assertTrue(np.all((0 <= table) & (table <= 1)))
            self.assertTrue(np.all(table[:, :, :8].sum(-1) <= 1 + 1e-6))

    def test_times(self):
        code = clocks("phase")
        for t, left in enumerate(XT):
            j = np.minimum(left + np.arange(50), ENDS[-1] - 1)
            np.testing.assert_array_equal(
                code[t, :, :8].argmax(1), np.searchsorted(ENDS, j, side="right")
            )
        self.assertTrue(np.all(code[-1, :, 7] == 1) and np.all(code[-1, :, 8:] == 1))

    def test_no_actions(self):
        f = np.array([[0.19, -0.85, 0.91], [0.24, 0.45, 0.14]])
        base = state(np.zeros(6), f, 40)
        moved = state(np.ones(6), f, 40)
        a = reference(base, 40, "phase", 0.8)
        np.testing.assert_array_equal(a, reference(moved, 40, "phase", 0.8))
        np.testing.assert_array_equal(a[:, :6], np.zeros((50, 6)))
        np.testing.assert_allclose(a[:, 6:22], np.broadcast_to(base[6:22] * 0.8, (50, 16)))
        self.assertFalse(np.array_equal(a, reference(base, 50, "phase", 0.8)))

    def test_bad_input(self):
        for bad in (-1, 1, 20.3, 450):
            with self.assertRaises(ValueError):
                reference(np.zeros(32), bad, "phase", 1.0)
        with self.assertRaises(ValueError):
            clocks("ground_truth")
        with self.assertRaises(ValueError):
            reference(np.full(32, np.nan), 20, "phase", 1.0)
