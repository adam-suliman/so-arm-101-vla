"""One image-sequence-conditioned action tensor. No external localization, phase, timing or kinematics input."""

from __future__ import annotations
import time
import hashlib

import cv2
import torch
from torch import nn
import numpy as np
from safetensors.torch import load_file
from simv4_budget import OUT
from src.simv4_manifest import digest
import simv4_eye as eye


class DensePolicy(nn.Module):
    """SmolVLA action expert with a learned linear temporal decoder on the joint latent."""

    def __init__(self, checkpoint):
        super().__init__()
        cfg = eye.read(OUT / checkpoint / "info.json")
        assert cfg["source"] == eye.s.BASE_SPEC["sha256"]
        source = OUT / checkpoint / "best.safetensors"
        assert digest(source) == eye.read(source.parent / "result.json")["weights_sha256"]
        self.rgb = eye.SoftEye().cuda()
        self.projection = eye.Embed().cuda()
        self.policy = eye.s.base_policy().cuda()
        self.policy.config.resize_imgs_with_padding = (256, 256)
        self.expert = eye.EyePolicy(self.policy, cfg["config"]["depth"])
        self.expert.restore(load_file(str(source)))
        p = OUT / "latent-basis/readout.npz"
        assert digest(p) == eye.read(p.parent / "fit.json")["sha256"]
        with np.load(p, allow_pickle=False) as z:
            self.register_buffer("dense", torch.as_tensor(z["weight"], device="cuda"))
        self.eval().requires_grad_(False)

    def forward(self, images, joints):
        uv, s = self.rgb(images)
        _, ids = eye.select(s)
        q, p = self.projection(joints, uv, s)
        visual = eye.image_tokens(self.policy, images, ids).flatten(0, 1)
        code = self.expert.decode(self.expert(visual, q, p), p).reshape(-1, 8, 6)
        # This layer is learned from the motor records. No action interpolation at run time.
        y = (self.dense[:, :, :8].unsqueeze(0) * code.movedim(2, 1).unsqueeze(2)).sum(-1)
        y = y + self.dense[:, :, -1].unsqueeze(0)
        return y.transpose(1, 2), code


class Service:
    def __init__(self, checkpoint):
        cv2.setNumThreads(1)
        torch.set_num_threads(2)
        eye.s.resource_setup(2820)
        self.sha = digest(OUT / checkpoint / "best.safetensors")
        self.model = DensePolicy(checkpoint)
        self.task = self.model.expert.task
        self.device = torch.device("cuda")

    @torch.inference_mode()
    def predict(self, frames):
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
