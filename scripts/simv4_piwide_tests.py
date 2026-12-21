"""Быстрые проверки архива, токенов и входов. Без Torch, Kit, инференса YOLO и запроса GPU."""

from __future__ import annotations
import os
import sys
import unittest

os.environ.update(
    OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1", CUDA_VISIBLE_DEVICES=""
)
import simv4_piwide_base as b
import simv4_piwide_data as prep
import simv4_piwide_model as model
import simv4_piwide_sim as sim
import numpy as np


class Wide(unittest.TestCase):
    def setUp(self):
        b.light()

    def tearDown(self):
        self.assertNotIn("torch", sys.modules)
        self.assertNotIn("onnxruntime", sys.modules)
        self.assertNotIn("omni", sys.modules)
        b.light()

    def test_plan(self):
        a = b.split("dev")
        self.assertEqual((a["split"], a["begin"], a["count"]), ("dev_anywhere", 610000, 64))
        if not b.LOCK.exists():
            with self.assertRaises(ValueError):
                b.split("test")
        self.assertEqual(b.split("pilot")["split"], "train_anywhere")

    def test_preparation(self):
        rows, picks, tensors, source = prep.select()
        self.assertEqual(len(rows), 256)
        self.assertEqual(len(np.unique(picks)), 256)
        self.assertEqual(tensors["y"].shape, (256, 2, 4, 6))
        self.assertEqual(source, "cbae2e28a5623c505662b635e60a3a1528e4b2fea7e614f3f221f599e76aacc7")
        idx, images, q, seed, digest = next(prep.packets(picks))
        self.assertEqual(seed, rows[idx]["seed"])
        np.testing.assert_allclose(prep.normalized(q), tensors["q"][idx], rtol=0, atol=2.0e-6)

    def test_alignment(self):
        import cv2

        cv2.setNumThreads(1)
        rng = np.random.default_rng(37)
        frames = rng.integers(0, 256, size=(9, 480, 640, 3), dtype=np.uint8)
        q = rng.normal(size=(9, 6)).astype("f")
        info = dict(
            frame=6,
            goal_frame=1,
            xy=[0.17, 0.10],
            angle=0.66,
            goal=[0.18, -0.09],
            aim_features=[[0.2, 0.1, 0.0], [0.3, -0.6, 0.05]],
        )
        output, ids = sim.handoff(q, frames, info)
        self.assertEqual(ids, [6, 1])
        expected = np.stack(
            [cv2.resize(frames[i], (320, 240), interpolation=cv2.INTER_AREA) for i in ids]
        )
        np.testing.assert_array_equal(output["rgb"], expected)
        np.testing.assert_array_equal(output["q_rad"], q[ids])
        np.testing.assert_array_equal(output["x"], np.array(info["aim_features"], "f"))
        self.assertEqual(set(output), {"q_rad", "rgb", "x"})

    def test_indices(self):
        for tag in b.MODELS:
            name = b.weights(tag, verify=False)
            start, index = b.header(name)
            cfg = b.read(name.parent / "config.json")
            self.assertEqual(cfg["chunk_size"], 50)
            self.assertEqual((cfg["min_period"], cfg["max_period"]), (0.004, 4.0))
            self.assertTrue(all(x["dtype"] == "F32" for x in index.values()))
            self.assertEqual(index[model.VOCAB]["shape"], [257152, 2048])
            self.assertEqual(index[model.LANG + "17.self_attn.v_proj.weight"]["shape"], [256, 2048])
            self.assertEqual(
                index[model.EXP + "layers.17.self_attn.v_proj.weight"]["shape"], [256, 1024]
            )
            self.assertEqual(
                index[model.VIS + "encoder.layers.26.self_attn.q_proj.weight"]["shape"],
                [1152, 1152],
            )
            self.assertEqual(
                start + max(x["data_offsets"][1] for x in index.values()), name.stat().st_size
            )

    def test_prompts(self):
        rows, picks, tensors, _ = prep.select()
        q = tensors["q"].reshape(-1, 6)
        for model_name in b.MODELS:
            tokens = model.token_ids(model_name, q)
            self.assertEqual(tokens.shape, (512, model.PREFIX_LEN[model_name] - 256))
            lengths = (tokens != 0).sum(1)
            self.assertGreater(lengths.min(), 5)
            self.assertLessEqual(lengths.max(), tokens.shape[1])
            self.assertEqual(np.unique(tokens, axis=0).shape[0] == 1, model_name == "pi0")
            print("PIWIDE_PROMPT", model_name, [int(lengths.min()), int(lengths.max())], flush=True)

    def test_environment(self):
        files = sim.dependencies()
        self.assertIn("src/simv4_action.py", files)
        self.assertIn("outputs/rabbit-sim-v4/key4/best.safetensors", files)

    def test_existing_physics(self):
        import json
        import simv4_piwide_audit as inspect

        root = b.ORIGINAL / "sect-smol4"
        cases = b.read(root / "run.json")["cases"]
        records = [json.loads(line) for line in (root / "episodes.jsonl").read_bytes().splitlines()]
        with np.load(b.ORIGINAL / "sector24" / "initial.npz", allow_pickle=False) as z:
            starts = z["home"]
        self.assertEqual(len(records), 24)
        for i, (case, row) in enumerate(zip(cases, records, strict=True)):
            with np.load(root / (case["id"] + ".npz"), allow_pickle=False) as z:
                inspect.check_motion(
                    dict(row, scan_steps=0),
                    case,
                    np.array(row["keys"]),
                    starts[i],
                    z["commands"],
                    z["ends"],
                    z["track"],
                )

    def test_paired(self):
        from simv4_piwide_audit import paired

        before = [dict(id=str(i), success=i < 5) for i in range(8)]
        after = [dict(id=str(i), success=i >= 3) for i in range(8)]
        check = paired(before, after, "success")
        self.assertEqual(check["improved"], ["5", "6", "7"])
        self.assertEqual(check["lost"], ["0", "1", "2"])
        self.assertEqual(check["mcnemar_p"], 1.0)
        with self.assertRaises(ValueError):
            paired(before, after[::-1], "success")

    def test_action_design(self):
        import simv4_piwide_fit as fit

        rows, picks, tensors, _ = prep.select()
        x = fit.spatial(tensors["x"])
        self.assertEqual(x.shape, (512, 24))
        np.testing.assert_array_equal(x[:, 3], np.tile([-1.0, 1.0], 256))
        self.assertTrue(np.isfinite(x).all())
        order = fit.shuffle(512, 16, 32, b.RNG)
        np.testing.assert_array_equal(np.sort(order.ravel()), np.arange(512))


if __name__ == "__main__":
    unittest.main(verbosity=2)
