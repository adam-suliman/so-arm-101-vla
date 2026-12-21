import unittest
from src.rabbit_metrics import choose_threshold, iou, score


class TestRabbitMetrics(unittest.TestCase):
    def test_iou(self):
        self.assertEqual(iou([5, 0, 10, 10], [0, 0, 10, 10, 1]), 0.5)
        self.assertEqual(iou([10, 0, 12, 10], [0, 0, 10, 10, 0]), 0)

    def test_duplicates_background_and_missed_target(self):
        samples = [
            dict(positive=True, candidates=[(0.8, 0.5), (0.7, 0.9)]),
            dict(positive=True, candidates=[(0.9, 0.49)]),
            dict(positive=False, candidates=[(0.5, 0)]),
            dict(positive=False, candidates=[]),
        ]
        got = score(samples, 0.5)
        self.assertEqual((got["tp"], got["fp"], got["fn"]), (1, 3, 1))
        self.assertAlmostEqual(got["f1"], 1 / 3)
        self.assertEqual(score(samples, 0.95)["f1"], 0)

    def test_plateau(self):
        xs = [dict(f1=v, fp=0, confidence=i) for i, v in enumerate([1, 0, 1, 1, 1, 0])]
        best, limits = choose_threshold(xs)
        self.assertEqual((best["confidence"], limits), (3, [2, 4]))
