"""Проверка связности видео и первичных 53 входов без Kit, GPU или записи файлов."""

from __future__ import annotations

import hashlib
import sys
import unittest

import numpy as np

import simv4_isaac_horizon_video as hz
import simv4_isaac_horizon_video_encode as enc


class SlotsVideo(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        enc.configure()
        hz.clip.settings()
        cls.meta = hz.source()
        cls.track, cls.stops = hz.states(cls.meta)

    def test_inputs(self):
        actual = hz.Inputs(self.meta, self.track)
        self.assertEqual(tuple(self.stops), hz.INPUTS)
        self.assertEqual(len(hz.INPUTS), 53)
        ids = [hashlib.sha256(actual[i]).hexdigest() for i in self.stops]
        self.assertEqual(
            hz.canonical(ids), "e8f03f82a6e8a5320ca9ae29d3de9cf621e345addae6805195395ad59ef5ea3c"
        )
        self.assertEqual(ids[8:], self.meta["policy_rgb"])
        self.assertNotIn(201, actual)

    def test_mismatch(self):
        altered = self.track.copy()
        altered[210, 1] += 0.01
        with self.assertRaises(AssertionError):
            _ = hz.Inputs(self.meta, altered)[210]
        hashes = list(self.meta["policy_rgb"])
        hashes[44] = "f" * 64
        with self.assertRaises(ValueError):
            _ = hz.Inputs(dict(self.meta, policy_rgb=hashes), self.track)[640]

    def test_views(self):
        self.assertEqual((738, 13), self.track.shape)
        hz.plan(self.meta)
        self.assertEqual(12, len(list(hz.clip.chunks())))
        self.assertEqual(2 * 738, sum(n for _, _, n in hz.clip.chunks()))
        self.assertFalse(set(sys.modules).intersection({"carb", "torch", "omni.kit.app"}))

    def test_overlay(self):
        board = enc.Board(self.meta, self.track, self.stops)
        self.assertTrue(board.label(200).endswith("9 / 9"))
        self.assertTrue(board.label(201).endswith("1 / 45"))
        self.assertTrue(board.label(650).endswith("45 / 45"))
        self.assertEqual(board.label(651), board.label(737))
        self.assertTrue(set(self.stops) <= set(enc.encode.CHECK))
        left = bytes([43]) * hz.clip.BYTES
        right = bytes([178]) * hz.clip.BYTES
        for i in (200, 420, 737):
            frame = np.asarray(board.compose(i, left, right))
            self.assertEqual(frame.shape, (640, 1280, 3))
            self.assertEqual(frame[64:544, :640, :].tobytes(), left)
            self.assertEqual(frame[64:544, 640:, :].tobytes(), right)


if __name__ == "__main__":
    unittest.main()
