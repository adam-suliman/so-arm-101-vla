"""Штатный predict_action_chunk и заданный код начального условия в 26 каналах дополнения."""

from __future__ import annotations
import time
import hashlib
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from types import SimpleNamespace
from safetensors.torch import load_file

import simv4_horizon_model as h
import simv4_smol as s
from simv4_horizon_run import OUT, read, digest
from src.benchmark_sources import matches_source
from src.simv4_horizon import state, POSE_SCALE, POSE_OFFSET, HORIZON, STRIDE
from src.simv4_slot_clock import clocks, reference


class Model(h.Model):
    """Начальное значение z для эксперта зависит от уже измеренного обзора и номера команды."""

    def __init__(self, policy, args):
        super().__init__(policy, args)
        self.register_buffer(
            "timeslots", torch.as_tensor(clocks(args.clock), device="cuda"), persistent=False
        )

    def code(self, x, slots):
        """Build [batch, 50, 32] from 6 action channels, 16 scan values and 10 time features."""
        memory = x[:, None, 6:22].expand(-1, HORIZON, -1)
        tokens = torch.cat([memory, self.timeslots[slots]], dim=-1) * self.args.hint
        return F.pad(tokens, (6, 0))

    def loss(self, visual, x, y, z, t, slots):
        """Flow matching on the expert trajectory with a separate loss for the padded channels."""
        origin = self.code(x, slots) + z
        target = F.pad(y, (0, 26))
        u = t[:, None, None]
        noisy = origin * u + (1 - u) * target
        velocity = self.prepared(visual, x, noisy, t).float()
        error = (velocity - (origin - target)) ** 2 * self.w
        return error[:, :, :6].mean() + self.args.padded * error[:, :, 6:].mean()

    @torch.no_grad()
    def sample(self, visual, x, slots):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = self.code(x, slots)
            for i in range(self.args.denoise):
                t = torch.full((len(x),), 1 - i / self.args.denoise, device="cuda")
                z = z - self.prepared(visual, x, z, t).float() / self.args.denoise
        return z[:, :, :6]


class Wrist(h.Wrist):
    """Keep the image encoder and action expert resident across repeated camera updates."""

    def __init__(self, checkpoint, budget=2640):
        self.s = s
        s.resource_setup(budget)
        d = OUT / checkpoint
        meta = read(d / "info.json")
        assert meta["schema"] == "simv4-slots-1" and meta["source"] == s.BASE_SPEC["sha256"]
        key = "scripts/simv4_slots_model.py"
        assert matches_source(key, digest(Path(__file__).resolve()), meta["sources"][key])
        self.sha = digest(d / "best.safetensors")
        assert self.sha == read(d / "result.json")["weights_sha256"]
        self.args = SimpleNamespace(**meta["args"])
        self.unit = Model(s.base_policy().cuda(), self.args)
        self.unit.restore(load_file(str(d / "best.safetensors")))
        self.policy = self.unit.policy.eval().requires_grad_(False)
        self.graph = None

    @torch.no_grad()
    def act(self, q, rgb, features, index):
        """Predict 50 absolute joint targets. The controller consumes the first STRIDE rows."""
        stamp = time.perf_counter()
        state_now = state(q, features, index)
        x = torch.as_tensor(state_now[None], device="cuda")
        slots = torch.tensor([index // STRIDE], dtype=torch.long, device="cuda")
        batch = self.unit.inputs(rgb[None], x)
        code = self.unit.code(x, slots)
        if self.graph is None:
            self._capture(batch, code)
        self.z.copy_(code)
        for key, val in batch.items():
            self.buf[key].copy_(val)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            self.visual.copy_(self._encode(batch))
        self.graph.replay()
        pred = self.pred[0].float().cpu().numpy().copy()
        if index in (0, 130, 300):
            # The public inference call and the cached path must see the same time and memory.
            control = reference(state_now, index, self.args.clock, self.args.hint)
            np.testing.assert_allclose(control, code[0].cpu().numpy(), atol=1e-6, rtol=0.0)
            fast = self.unit.sample(self.visual.bfloat16(), x, slots).float()[0].cpu().numpy()
            np.testing.assert_allclose(fast, pred, rtol=0.01, atol=0.014)
        values = pred * POSE_SCALE + POSE_OFFSET
        assert values.shape == (50, 6) and np.isfinite(values).all()
        initial = hashlib.sha256(code[0].float().cpu().contiguous().numpy().tobytes()).hexdigest()
        return dict(
            actions=values.tolist(), ms=(time.perf_counter() - stamp) * 1000, initial_sha=initial
        )
