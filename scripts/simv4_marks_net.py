"""Выученные ориентиры запястной камеры. Никаких запросов координат сцены при инференсе."""

from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
from src.simv4_marks import decode, combine


def conv(cin, cout, k=3, stride=1):
    return nn.Sequential(
        nn.Conv2d(cin, cout, k, stride, k // 2, bias=False),
        nn.BatchNorm2d(cout, momentum=0.1),
        nn.SiLU(inplace=True),
    )


class Residual(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.body = nn.Sequential(
            conv(c, c), nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c)
        )

    def forward(self, x):
        return F.silu(x + self.body(x))


class MarkNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(conv(3, 16, 5, 2), conv(16, 24, 3, 2), Residual(24))
        self.deep = nn.Sequential(conv(24, 48, 3, 2), Residual(48), Residual(48), conv(48, 32, 1))
        self.merge = nn.Sequential(conv(56, 48), Residual(48), conv(48, 32), nn.Conv2d(32, 14, 1))
        with torch.no_grad():
            self.merge[-1].bias[0:4].fill_(-3.3)
            self.merge[-1].bias[-2:].fill_(-2.0)
        yy, xx = torch.meshgrid(torch.arange(30), torch.arange(40), indexing="ij")
        self.register_buffer("grid", torch.stack([xx, yy], dim=0).float(), persistent=False)

    def forward(self, pixels, augment=False):
        x = pixels.permute(0, 3, 1, 2).float() / 255.0
        if augment:
            bias = x.new_empty((len(x), 3, 1, 1)).uniform_(-0.025, 0.025)
            gain = x.new_empty((len(x), 1, 1, 1)).uniform_(0.89, 1.12)
            x = (x * gain + bias).clamp_(0, 1)
        hi = self.stem((x - 0.42) * 3.0)
        lo = F.interpolate(self.deep(hi), size=hi.shape[-2:], mode="bilinear", align_corners=False)
        maps = self.merge(torch.cat([hi, lo], 1)).float()
        scores = maps[:, :4].sigmoid()
        delta = maps[:, 4:12].reshape(-1, 4, 2, 30, 40)
        return scores, delta, maps[:, 12:]

    def loss(self, pixels, points, quality, seg):
        scores, delta, mask = self.forward(pixels, True)
        goal = (points + 0.5) * 0.25 - 0.5
        dist = (goal[:, :, :, None, None] - self.grid).clamp(-10, 10)
        # Неполные силуэты не должны перевешивать полноценный ракурс.
        q = ((quality - 0.40) / 0.56).clamp(0, 1)
        q = torch.cat([q[:, :1].expand(-1, 3), q[:, 1:]], 1)
        mass = torch.exp(-0.5 * dist.square().sum(2) / 0.95**2) * q[:, :, None, None]
        heat = (scores - mass).square() * (1.0 + mass * 3.0)
        h_loss = heat.sum() / mass.sum().clamp_min(1.0)
        err = (
            (delta - dist).square().sum(2) * mass.square()
        ).sum() / mass.square().sum().clamp_min(1.0)
        seg_loss = F.binary_cross_entropy_with_logits(mask, seg.permute(0, 3, 1, 2).float() / 255.0)
        return h_loss + 0.55 * err + 0.45 * seg_loss, torch.stack(
            [h_loss.detach(), err.detach(), seg_loss.detach()]
        )

    def read(self, pixels):
        score, delta, _ = self.forward(pixels)
        high = score.amax((2, 3))
        # Локальное усреднение координат возле максимума при субпиксельных смещениях.
        w = score**5
        pos = ((delta + self.grid) * w[:, :, None]).sum((3, 4)) / w.sum((2, 3)).clamp_min(1.0e-12)[
            :, :, None
        ]
        return (pos + 0.5) * 4.0 - 0.5, high


class MarksDetector:
    def __init__(self, where, threshold=0.32):
        self.threshold = threshold
        from safetensors.torch import load_file

        with np.load(where / "mapping.npz") as data:
            self.nominal = data["nominal"]
            self.weights = data["weights"]
        net = MarkNet()
        net.load_state_dict(load_file(str(where / "best.safetensors")))
        self.net = net.cuda().to(memory_format=torch.channels_last).eval().requires_grad_(False)

    @torch.no_grad()
    def __call__(self, _model, frames, _wrist):
        import cv2

        pixels = np.stack(
            [cv2.resize(img, (160, 120), interpolation=cv2.INTER_AREA) for _, img in frames]
        )
        q = np.stack([j for j, _ in frames])
        assert pixels.shape == (9, 120, 160, 3) and q.shape == (9, 6)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            uv, conf = self.net.read(torch.as_tensor(pixels, device="cuda"))
        pts = decode(uv.cpu().numpy(), q, self.nominal, self.weights)
        return combine(pts, conf.cpu().numpy(), minimum=(0.40, self.threshold))
