"""Проверки исходного трека, камеры и монтажа. Без Kit, GPU и управляющих команд."""

import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import simv4_isaac_video as v

if v.f.memory()[0] < 2700:
    raise unittest.SkipTest("Нужен commit не менее 2700 МиБ")
import numpy as np
import simv4_isaac_video_encode as e


class TestClip(unittest.TestCase):
    def setUp(self):
        e.memory()
        self.meta = v.source()
        self.values, self.stops = v.states(self.meta)

    def tearDown(self):
        e.memory()

    def test_chunk_order(self):
        chunks = list(v.chunks())
        self.assertEqual(len(chunks), 10)
        for view in v.CAMERAS:
            indices = [
                i
                for begin, camera, count in chunks
                if camera == view
                for i in range(begin, begin + count)
            ]
            self.assertEqual(indices, list(range(654)))
        self.assertEqual(sum(job[2] for job in chunks), 1308)

    def test_actual_states(self):
        with np.load(v.TRACK, allow_pickle=False) as source:
            self.assertFalse(np.array_equal(source["track"][:, :6], source["commands"]))
            np.testing.assert_array_equal(self.values[: v.SCAN], source["scan_track"][:, :13])
            np.testing.assert_array_equal(self.values[v.SCAN :], source["track"][:, :13])
            np.testing.assert_array_equal(self.stops, source["observations"] - 1)
        invalid = dict(self.meta, track_sha256="wrong")
        self.assertRaises(ValueError, v.states, invalid)

    def test_fixed_projection(self):
        info = self.meta["overview"]
        fixed = v.overview_matrix(info)
        np.testing.assert_allclose(fixed[:3, :3].T @ fixed[:3, :3], np.eye(3), atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(fixed[:3, :3]), 1.0)
        np.testing.assert_allclose(
            v.project([info["camera_look_at_xyz_m"]], fixed, 45), [[320, 240]], atol=1e-8
        )
        corners = np.array([[x, y, 0.7202] for x in (0.06, 0.36) for y in (-0.21, 0.21)])
        uv = v.project(corners, fixed, 45)
        self.assertTrue(np.all((uv > 10) & (uv < [630, 470])))
        self.assertRaises(ValueError, v.project, [fixed[:3, 3] + fixed[:3, 2]], fixed, 45)

    def test_transforms(self):
        rig = v.c.Rig()
        fixed = v.overview_matrix(self.meta["overview"])
        wrist = self.meta["wrist"]
        offset = np.eye(4)
        offset[:3, :3] = v.c.rotate_wxyz(wrist["rotation_opengl_wxyz"])
        offset[:3, 3] = wrist["position"]
        for value in self.values[::53]:
            side = v.transforms(rig, value[:6], value[6:13], "overview", offset, fixed)
            arm = v.transforms(rig, value[:6], value[6:13], "wrist", offset, fixed)
            np.testing.assert_array_equal(side["camera"], fixed)
            np.testing.assert_array_equal(arm["camera"], arm["gripper"] @ offset)
            np.testing.assert_array_equal(arm["rabbit"][:3, 3], value[6:9])
            for name in set(arm) - {"camera"}:
                np.testing.assert_array_equal(arm[name], side[name])

    def test_rgb_contract(self):
        class Stage:
            def __init__(self):
                self.warm = []
                self.q = []

            def pose(self, q, p, goal):
                self.q.append(np.concatenate((q, p)))
                return np.eye(4).tolist()

            def image(self, hold):
                self.warm.append(hold)
                im = np.zeros((480, 640, 3), np.uint8)
                im[10, 10] = len(self.q)
                return im, "RGBA8_UNORM"

        stage = Stage()
        job = dict(self.meta, camera="wrist", start=200, count=3)
        with tempfile.TemporaryDirectory(prefix="synthetic-clip-check-", dir=v.c.BASE) as tmp:
            directory = Path(tmp)
            with patch("builtins.print"):
                rows = v.stream(stage, directory, job, self.values, lambda _: None)
            self.assertEqual(stage.warm, [24, 5, 5])
            np.testing.assert_array_equal(np.asarray(stage.q), self.values[200:203])
            payload = (directory / "frames.rgb").read_bytes()
            self.assertEqual(
                [x["tick"] for x, b in v.checked_frames(io.BytesIO(payload), rows)], [200, 201, 202]
            )
            for damaged in (payload[1:], payload + b"x", b"x" + payload[1:]):
                self.assertRaises(ValueError, list, v.checked_frames(io.BytesIO(damaged), rows))

    def test_board(self):
        board = e.Board(self.meta, self.values, self.stops)
        rgb = v.scanned(self.meta)
        output = board.compose(0, rgb[0].tobytes(), rgb[-1].tobytes())
        out = np.asarray(output)
        np.testing.assert_array_equal(out[64:544, :640], rgb[0])
        np.testing.assert_array_equal(out[64:544, 640:], rgb[-1])
        self.assertEqual(len(board.ends), len(e.TITLES))
        self.assertIn("9 / 9", board.label(200))
        self.assertEqual(board.label(201), e.TITLES[1])
        self.assertEqual(board.label(653), e.TITLES[-1])

    def test_codec(self):
        if v.f.memory()[0] < 2850:
            self.skipTest("Дождаться окна для проверки FFmpeg")

        class Synthetic:
            @staticmethod
            def image(mode, i):
                width, height = e.SIZES[mode]
                rgb = np.full((height, width, 3), [50, 110, 200], np.uint8)
                rgb[12:44, 12 + i : 32 + i] = 240
                return rgb.tobytes()

        with tempfile.TemporaryDirectory(prefix="synthetic-clip-codec-", dir=v.c.BASE) as temp:
            dst = Path(temp) / "synthetic.mp4"
            case = Synthetic()
            self.assertLess(e.encode("split", 40, case, dst), 180)
            result = e.decode("split", 40, case, dst)
            self.assertEqual(result["frames"], 40)
            self.assertEqual(result["fps"], 30)
            self.assertLess(result["decode_peak_mib"], 180)


if __name__ == "__main__":
    unittest.main()
