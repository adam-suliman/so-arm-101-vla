"""SmolVLA with a neural visual bottleneck and several hypotheses for the commanded joint trajectories."""

from __future__ import annotations
import hashlib
import math
import time

import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
from safetensors.torch import load_file

from simv4_budget import OUT
from src.simv4_manifest import digest
import simv4_eye as eye
from simv4_eye import read

WIDTH = 192
MODES = 4
DIM = 24


class Router(nn.Module):
    """Latents learned from two image summaries. No geometric or task-state formulas in this layer."""

    def __init__(self):
        super().__init__()
        i, j = torch.triu_indices(5, 5)
        self.register_buffer("left", i, persistent=False)
        self.register_buffer("right", j, persistent=False)

        def fc(n, m):
            return nn.Sequential(nn.Linear(n, m), nn.SiLU())

        self.trunk = nn.Sequential(fc(20, WIDTH), fc(WIDTH, WIDTH), fc(WIDTH, WIDTH))
        self.gates = nn.Sequential(fc(WIDTH, 96), nn.Linear(96, MODES))
        self.project = nn.Sequential(
            fc(WIDTH + MODES, WIDTH), fc(WIDTH, WIDTH), nn.Linear(WIDTH, DIM)
        )

    def forward(self, p, assignment=None):
        small = torch.cat([p, p[:, self.left] * p[:, self.right]], 1)
        h = self.trunk(small)
        logits = self.gates(h)
        selected = logits.argmax(-1) if assignment is None else assignment
        code = (selected[:, None] == torch.arange(MODES, device=p.device)).float()
        return self.project(torch.cat([h, code], 1)), logits


class Motor(eye.s.KeyPolicy):
    def __init__(self, policy, router, depth=2):
        super().__init__(policy, depth)
        self.sensor = router
        self.queries = nn.Parameter(self.codes.clone().float(), requires_grad=True)
        self.trainable = [(n, p) for n, p in self.named_parameters() if p.requires_grad]

    def forward(self, visual, q, p, labels=None, return_aux=False):
        m = self.net
        b = q.shape[0]
        f, choice = self.sensor(p, labels)
        design = torch.cat((self.queries.expand(b, -1, -1), f[:, None].expand(-1, 4, -1)), -1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            state = m.state_proj(F.pad(torch.cat((q, f), 1), (0, 2)))[:, None]
            prefix = torch.cat((visual * math.sqrt(960), self.lang.expand(b, -1, -1), state), dim=1)
            act = m.action_in_proj(design)
            suffix = m.action_time_mlp_out(
                F.silu(m.action_time_mlp_in(torch.cat([act, self.t1.expand_as(act)], 2)))
            )
            (_, out), _ = self.vision.forward(
                attention_mask=self.mask.expand(b, -1, -1),
                position_ids=self.pos.expand(b, -1),
                inputs_embeds=[prefix, suffix],
                use_cache=False,
            )
        y = m.action_out_proj(out.float())[..., :6]
        return (y, f, choice) if return_aux else y


class RGBMotor(nn.Module):
    def __init__(self, checkpoint):
        super().__init__()
        cfg = read(OUT / checkpoint / "info.json")
        assert cfg["source"] == eye.s.BASE_SPEC["sha256"]
        d = OUT / checkpoint
        f = d / "best.safetensors"
        assert digest(f) == read(d / "result.json")["weights_sha256"]
        self.rgb = eye.SoftEye().cuda()
        self.projection = eye.Embed().cuda()
        self.policy = eye.s.base_policy().cuda()
        self.policy.config.resize_imgs_with_padding = (256, 256)
        self.expert = Motor(self.policy, Router().cuda(), cfg["depth"])
        self.expert.restore(load_file(str(f)))
        p = OUT / "latent-basis/readout.npz"
        assert digest(p) == read(p.parent / "fit.json")["sha256"]
        with np.load(p, allow_pickle=False) as z:
            self.register_buffer("decoder", torch.as_tensor(z["weight"], device="cuda"))
        self.eval().requires_grad_(False)

    def forward(self, images, joints):
        uv, s = self.rgb(images)
        _, ids = eye.select(s)
        state, summary = self.projection(joints, uv, s)
        vis = eye.image_tokens(self.policy, images, ids).flatten(0, 1)
        out = self.expert(vis, state, summary)
        z = (out * self.expert.std + self.expert.mean).reshape(-1, 8, 6)
        u = (self.decoder[:, :, :8].unsqueeze(0) * z.transpose(1, 2).unsqueeze(2)).sum(-1)
        y = u + self.decoder[:, :, -1].unsqueeze(0)
        return y.transpose(1, 2), z


class Service:
    def __init__(self, checkpoint):
        import cv2

        cv2.setNumThreads(1)
        torch.set_num_threads(2)
        eye.s.resource_setup(2680)
        self.sha = digest(OUT / checkpoint / "best.safetensors")
        self.model = RGBMotor(checkpoint)
        self.task = self.model.expert.task
        self.device = torch.device("cuda")

    @torch.inference_mode()
    def predict(self, frames):
        import cv2

        ts = time.perf_counter()
        assert len(frames) == 9
        x = np.stack([img for _, img in frames])
        q = np.asarray([q for q, _ in frames], dtype="<f8")
        assert x.shape == (9, 480, 640, 3) and x.dtype == np.uint8 and q.shape == (9, 6)
        rgb = np.stack([cv2.resize(a, (160, 120), interpolation=cv2.INTER_AREA) for a in x])
        y, key = self.model(
            torch.from_numpy(rgb[None]).to(self.device),
            torch.from_numpy(q[None]).float().to(self.device),
        )
        actions = y[0].float().cpu().numpy().copy()
        coeff = key[0].float().cpu().numpy().copy()
        assert actions.shape == (546, 6) and np.isfinite(actions).all()
        return dict(
            actions=actions.tolist(),
            latent=coeff.tolist(),
            rgb_sha256=hashlib.sha256(x).hexdigest(),
            q_sha256=hashlib.sha256(q).hexdigest(),
            forward_ms=(time.perf_counter() - ts) * 1000,
        )
