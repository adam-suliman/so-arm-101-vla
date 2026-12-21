"""Локальная проверка контракта коррекции по RGB, без сцены и прямого контакта с моделями."""

import os
import sys
import unittest
from pathlib import Path

os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="-1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
from src.simv4_balance import apply

cv2.setNumThreads(1)


class BalanceTests(unittest.TestCase):
    def test_preserve_unobserved(self):
        self.assertEqual(apply([]), [])
        source = np.full((480, 640, 3), 26, dtype=np.uint8)
        source[65:275, 45:230] = [101, 78, 77]
        _, corrected = apply([(np.zeros(6), source)])[0]
        self.assertTrue(np.array_equal(corrected, source))
        self.assertFalse(np.shares_memory(corrected, source))

    def test_flat_reference(self):
        im = np.full((480, 640, 3), 24, dtype=np.uint8)
        im[:120, 390:] = im[320:, 430:] = [155, 155, 155]
        im.flags.writeable = False
        q = np.zeros(6)
        q.flags.writeable = False
        data = apply([(q, im)] * 3)
        for joints, corrected in data:
            self.assertTrue(np.array_equal(corrected, im))
            np.testing.assert_array_equal(joints, q)

    def test_cast(self):
        original = np.full((480, 640, 3), 50, dtype=np.uint8)
        original[:120, 390:] = original[320:, 430:] = [121, 132, 143]
        original[65:275, 45:230] = [125, 117, 82]
        original.flags.writeable = False
        batch = [(np.zeros(6), original)] * 3
        first = apply(batch)
        second = apply(batch)
        for (_, a), (_, b) in zip(first, second):
            np.testing.assert_array_equal(a, b)
            self.assertEqual(a.shape, (480, 640, 3))
            self.assertEqual(a.dtype, np.uint8)
            np.testing.assert_allclose(a[35, 480], [155, 155, 155], atol=1, rtol=0)
            self.assertGreater(a[120, 160, 0], a[120, 160, 2])
        np.testing.assert_array_equal(original[35, 480], [121, 132, 143])

    def test_reject(self):
        im = np.zeros((480, 640, 3), dtype=np.uint8)
        q = np.zeros(6)
        for joints, img in (
            (q[:5], im),
            (q, im[:15]),
            (q * np.nan, im),
            (q, im.astype(np.float32)),
        ):
            with self.assertRaises(ValueError):
                apply([(joints, img)])


if __name__ == "__main__":
    unittest.main()
