"""Сравнение CUDA Graph с неизменённой SmolVLA key4 без физического робота."""

import argparse
import os
import time
from pathlib import Path
from unittest.mock import patch
import numpy as np
from simv4_budget import check, OUT
from simv4_fast import resources, batch_inputs
from src.simv4_manifest import digest
from src.simv4_cases import save


class TwoViewGraph:
    """Только для одного двухкадрового запроса с шестью суставными углами."""

    def __init__(self, policy, images, q, features):
        from transformers.models.smolvlm import modeling_smolvlm as vision

        self.s = s = policy.s
        torch = s.torch
        self.validate(images, q, features)
        self.image = torch.as_tensor(images, device="cuda").contiguous()
        self.pose = torch.tensor(s.normalize_q(q), device="cuda", dtype=torch.float32)
        self.spatial = torch.tensor(features[0], device="cuda", dtype=torch.float32)
        self.role = torch.tensor([-1.0, 1.0], device="cuda")
        self.net = net = policy.net
        self.policy = policy.policy
        encoder = self.policy.model.vlm_with_expert.get_vlm_model().vision_model
        embeds = encoder.embeddings
        # Для неизменной формы входа маска и позиционные коды постоянны.
        # Их штатное построение в Transformers использует булеву индексацию,
        # вызывающую синхронизацию с CPU, запрещённую внутри cudaStreamBeginCapture.
        positions, masks, pixels = [], [], []
        original = vision.create_bidirectional_mask

        def remember(*a, **kw):
            assert kw["attention_mask"].shape[0] == 2 and bool(kw["attention_mask"].all())
            masks.append(original(*a, **kw))
            return masks[-1]

        def note(module, args, output):
            positions.append(output)

        def note_pixels(module, args, kwargs):
            pixels.append(kwargs["patch_attention_mask"])

        def operation():
            visual = s.visual_features(self.policy, self.image)
            return (net(visual, self.pose, self.spatial, self.role) * net.std + net.mean).reshape(
                1, 8, 6
            )

        with torch.inference_mode():
            with (
                embeds.position_embedding.register_forward_hook(note),
                embeds.register_forward_pre_hook(note_pixels, with_kwargs=True),
                patch.object(vision, "create_bidirectional_mask", remember),
            ):
                reference = operation()
            assert len(positions) == len(masks) == len(pixels) == 1
            self.position, self.mask = positions[0], masks[0]
            self.pixels = pixels[0]
            assert self.pixels.is_cuda and self.pixels.all()
            original_encoder = encoder.forward

            def masked(pixel_values, patch_attention_mask=None, **kwargs):
                assert patch_attention_mask is None
                return original_encoder(pixel_values, patch_attention_mask=self.pixels, **kwargs)

            def constant_position(pixel_values, patch_attention_mask):
                return (
                    embeds.patch_embedding(pixel_values).flatten(2).transpose(1, 2) + self.position
                )

            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            self.graph = torch.cuda.CUDAGraph()
            with (
                patch.object(vision, "create_bidirectional_mask", lambda *a, **kw: self.mask),
                patch.object(encoder, "forward", masked),
                patch.object(embeds, "forward", constant_position),
            ):
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        test = operation()
                torch.cuda.current_stream().wait_stream(stream)
                torch.testing.assert_close(test, reference, rtol=0.0, atol=0.0)
                with torch.cuda.graph(self.graph, stream=stream):
                    self.out = operation()
            self.graph.replay()
            torch.testing.assert_close(self.out, reference, rtol=0.0, atol=5.0e-5)
            self.capture_max = float((self.out - reference).abs().max())

    @staticmethod
    def validate(images, q, features):
        if (
            images.shape != (2, 240, 320, 3)
            or images.dtype != np.uint8
            or q.shape != (2, 6)
            or features.shape != (1, 2, 3)
            or not np.isfinite(q).all()
            or not np.isfinite(features).all()
        ):
            raise ValueError("Неверный вход для двухкадровой политики")

    def __call__(self, images, q, features):
        self.validate(images, q, features)
        torch = self.s.torch
        with torch.inference_mode():
            self.image.copy_(torch.from_numpy(images))
            self.pose.copy_(torch.from_numpy(self.s.normalize_q(q).astype("f")))
            self.spatial.copy_(torch.from_numpy(features[0].astype("f")))
            self.graph.replay()
            actions = self.out.cpu().numpy()
        if not np.isfinite(actions).all():
            raise ValueError("nonfinite_actions")
        return actions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--budget", type=int, default=2410)
    parser.add_argument("--checkpoint", default="key4")
    parser.add_argument("--repeat", type=int, default=3)
    a = parser.parse_args()
    assert a.run.replace("-", "").isalnum() and 1 <= a.repeat <= 20 and __debug__
    root = OUT / a.run
    check(5350, a.budget + 1350, 600, commit=5450)
    root.mkdir(exist_ok=False)
    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    from simv4_predict import Policy

    p = Policy(a.checkpoint, a.budget)
    cases = [
        (uid, (p.s.compress_images(img), q, np.array(feat)[None]))
        for uid, q, img, feat in batch_inputs()
    ]
    for i, id in enumerate(["image", "state", "features"]):
        mix = list(cases[0][1])
        mix[i] = cases[19][1][i]
        cases.append((id, tuple(mix)))
    print("READY", resources(), flush=True)
    start = time.perf_counter()
    engine = TwoViewGraph(p, *cases[0][1])
    setup = time.perf_counter() - start
    print("CAPTURED", setup, engine.capture_max, resources(), flush=True)
    rows = []
    for i in range(a.repeat):
        for j in np.random.default_rng(104519 + i).permutation(len(cases)):
            name, inputs = cases[j]
            begin = time.perf_counter()
            for_check = p.batch(*inputs)
            middle = time.perf_counter()
            fast = engine(*inputs)
            end = time.perf_counter()
            rows.append(
                dict(
                    name=name,
                    trial=i,
                    original_ms=1e3 * (middle - begin),
                    graph_ms=1e3 * (end - middle),
                    max_rad=float(np.abs(fast - for_check).max()),
                    exact=bool(np.array_equal(fast, for_check)),
                )
            )
    timing = {
        k: np.percentile([row[k] for row in rows], [50, 95]).tolist()
        for k in ("original_ms", "graph_ms")
    }
    tests = [engine(*x) for _, x in cases]
    delta = {
        name: float(np.rad2deg(np.abs(tests[-3 + i] - tests[0])).max())
        for i, (name, _) in enumerate(cases[-3:])
    }
    worst = max(r["max_rad"] for r in rows)
    valid = worst < 0.00005 and all(v > 0 for v in delta.values())
    result = dict(
        args=vars(a),
        seconds_setup=setup,
        sha=p.sha,
        script_sha=digest(Path(__file__)),
        passed=valid,
        max_rad=worst,
        changed_degrees=delta,
        exact=sum(r["exact"] for r in rows),
        timing=timing,
        trials=rows,
        performance=resources(),
    )
    save(root / "verification.json", result)
    print(
        "RESULT",
        valid,
        len(rows),
        result["exact"],
        worst,
        timing,
        delta,
        result["performance"],
        flush=True,
    )
    if not valid:
        raise RuntimeError("Расхождение с эталонной политикой")


if __name__ == "__main__":
    main()
