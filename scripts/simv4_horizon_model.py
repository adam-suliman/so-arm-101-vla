"""LeRobot SmolVLA, текущий кадр, память сканирования и предсказание 50×6 действий."""

from __future__ import annotations
from pathlib import Path
import json
import time

import simv4_smol as s
import torch
import torch.nn.functional as F
import numpy as np
from safetensors.torch import load_file
from lerobot.utils.constants import OBS_STATE, OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK
from lerobot.configs.types import PolicyFeature, FeatureType
from simv4_chunk_model import FullUnit
from simv4_native import Native
from src.benchmark_sources import matches_source
from src.simv4_cases import OUT
from src.simv4_manifest import digest
from src.simv4_horizon import state, POSE_OFFSET, POSE_SCALE, HORIZON, STRIDE


def init(policy, width):
    cfg = policy.config
    cfg.input_features[OBS_STATE] = PolicyFeature(type=FeatureType.STATE, shape=(32,))
    cfg.resize_imgs_with_padding = (width, width)
    policy.reset()
    assert cfg.chunk_size == HORIZON == 50 and cfg.max_state_dim == 32 and cfg.max_action_dim == 32
    return policy


class Model(FullUnit):
    """Дообучаем эксперт и проекции. Для проверки используем штатный predict_action_chunk без перехвата головы."""

    def __init__(self, policy, args):
        super().__init__(init(policy, args.width), args)
        self.args = args
        self.policy.config.num_steps = args.denoise
        self.register_buffer(
            "shift", torch.as_tensor(POSE_OFFSET, device="cuda", dtype=torch.float32)
        )
        self.register_buffer(
            "gain", torch.as_tensor(POSE_SCALE, device="cuda", dtype=torch.float32)
        )
        weight = torch.ones(HORIZON, device="cuda", dtype=torch.float32)
        weight[:STRIDE] = args.first
        self.register_buffer("w", (weight / weight.mean())[None, :, None])

    def loss(self, visual, x, y, z, t):
        # Часть шагов начинается непосредственно в позиции t=1.
        padded = F.pad(y, (0, 26))
        sample = t[:, None, None] * z + (1 - t[:, None, None]) * padded
        velocity = self.prepared(visual, x, sample, t).float()
        errors = ((velocity - (z - padded)) ** 2) * self.w
        # Неиспользуемые 26 каналов входят в следующий шаг интегрирования модели.
        return errors[:, :, :6].mean() + 0.03 * errors[:, :, 6:].mean()

    def inputs(self, rgb, x):
        return {
            s.CAM: torch.as_tensor(rgb, device="cuda").permute(0, 3, 1, 2).float().div_(255.0),
            OBS_STATE: x,
            OBS_LANGUAGE_TOKENS: self.tokens.expand(len(x), -1),
            OBS_LANGUAGE_ATTENTION_MASK: self.lang_valid.expand(len(x), -1),
        }

    @torch.no_grad()
    def sample(self, visual, x):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = torch.zeros(len(x), HORIZON, 32, device="cuda")
            for j in range(self.args.denoise):
                t = torch.full((len(x),), 1 - j / self.args.denoise, device="cuda")
                z = z - self.prepared(visual, x, z, t).float() / self.args.denoise
        return z[:, :, :6]


class Wrist(Native):
    """Граф инференса охватывает VLM и все шаги SmolVLA после кодирования нового изображения."""

    def __init__(self, checkpoint, budget=2610):
        self.s = s
        s.resource_setup(budget)
        d = OUT / checkpoint
        meta = json.loads((d / "info.json").read_bytes())
        assert meta["schema"] == "horizon-50x6" and meta["source"] == s.BASE_SPEC["sha256"]
        key = "scripts/simv4_horizon_model.py"
        assert matches_source(key, digest(Path(__file__).resolve()), meta["sources"][key])
        self.sha = digest(d / "best.safetensors")
        assert self.sha == json.loads((d / "result.json").read_bytes())["weights_sha256"]
        args = meta["args"]
        from types import SimpleNamespace

        self.unit = Model(s.base_policy().cuda(), SimpleNamespace(**args))
        self.unit.restore(load_file(str(d / "best.safetensors")))
        self.policy = self.unit.policy.eval().requires_grad_(False)
        self.graph = None

    @torch.no_grad()
    def act(self, q, rgb, features, index):
        begin = time.perf_counter()
        x = torch.tensor(state(q, features, index)[None], device="cuda")
        batch = self.unit.inputs(rgb[None], x)
        if self.graph is None:
            self._capture(batch, torch.zeros((1, HORIZON, 32), device="cuda"))
        for key, val in batch.items():
            self.buf[key].copy_(val)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            self.visual.copy_(self._encode(batch))
        self.graph.replay()
        pred = self.pred[0].float().cpu().numpy().copy()
        ordinates = pred * POSE_SCALE + POSE_OFFSET
        if index == 0:
            fast = self.unit.sample(self.visual.bfloat16(), x).float()[0].cpu().numpy()
            np.testing.assert_allclose(fast, pred, rtol=0.01, atol=0.014)
        assert ordinates.shape == (50, 6) and np.isfinite(ordinates).all()
        return dict(actions=ordinates.tolist(), ms=1000 * (time.perf_counter() - begin))
