"""Отдельный вариант со штатным прямым вызовом LeRobot SmolVLAPolicy.predict_action_chunk."""

from __future__ import annotations
import time
import hashlib
import json

import simv4_smol as s
import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
from lerobot.policies.smolvla.modeling_smolvla import (
    create_sinusoidal_pos_embedding,
    make_att_2d_masks,
)
from lerobot.utils.constants import (
    OBS_STATE,
    OBS_LANGUAGE_TOKENS,
    OBS_LANGUAGE_ATTENTION_MASK,
    ACTION,
)
from lerobot.configs.types import PolicyFeature, FeatureType
from src.simv4_cases import CELL, SETUP, OUT
from src.simv4_features import observed_features
from src.simv4_wrist import estimate


def pose_ref(f, local):
    # При local=True углы основания и поворота захвата отсчитываются
    # относительно направления на цель и измеренной поперечной оси.
    zero = torch.zeros_like(f[:, 0])
    if not local:
        return torch.zeros_like(f[:, :1])[:, None, :].expand(-1, 4, 6)
    return torch.stack([-f[:, 1], zero, zero, zero, f[:, 2], zero], -1)[:, None].expand(-1, 4, -1)


def obs_vec(state, feature, role, local):
    if local:
        feature = torch.stack([feature[:, 0], torch.zeros_like(feature[:, 1]), feature[:, 2]], -1)
    geo = s.tokens_for(feature, role)
    # Два признака для ближнего радиуса с более крутым наклоном запястья.
    radius = feature[:, 0]
    inner = torch.sigmoid((0.098 - radius) / 0.007)
    extra = torch.stack((inner, inner * feature[:, 2]), dim=1)
    return torch.cat([state, geo, extra], dim=1)


class FlowUnit(nn.Module):
    def __init__(self, policy, args, task=CELL["task_instruction"]):
        super().__init__()
        self.policy = policy
        self.args = args
        self.depth = args.depth
        self.chunk = args.chunk
        self.adim = 24 // self.chunk
        assert self.chunk in (1, 4)
        cfg = policy.config
        cfg.device = "cuda"
        cfg.input_features[OBS_STATE] = PolicyFeature(type=FeatureType.STATE, shape=(32,))
        cfg.output_features[ACTION] = PolicyFeature(type=FeatureType.ACTION, shape=(self.adim,))
        cfg.resize_imgs_with_padding = (args.width, args.width)
        cfg.chunk_size = cfg.n_action_steps = self.chunk
        cfg.num_steps = args.denoise
        cfg.pad_language_to = "longest"
        policy.reset()
        m = policy.model
        assert m.config is cfg and not m.add_image_special_tokens and not m.prefix_length
        v = m.vlm_with_expert
        tok = v.processor.tokenizer([task + "\n"], return_tensors="pt")["input_ids"].cuda()
        self.register_buffer("tokens", tok, persistent=False)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            emb = v.embed_language_tokens(tok) * np.sqrt(960.0)
        self.register_buffer("lang", emb.detach(), persistent=False)
        self.register_buffer("mean", torch.zeros((1, self.chunk, self.adim), device="cuda"))
        self.register_buffer("std", torch.ones_like(self.mean))
        seq = (args.width // 64) ** 2 + len(tok[0]) + 1 + self.chunk
        flags = torch.zeros(1, seq, dtype=torch.bool, device="cuda")
        flags[:, -1 - self.chunk :] = True
        self.register_buffer(
            "mask", make_att_2d_masks(torch.ones_like(flags), flags), persistent=False
        )
        self.register_buffer("pos", torch.arange(seq, device="cuda")[None], persistent=False)
        self.register_buffer(
            "scale", torch.tensor(960**0.5, dtype=torch.bfloat16, device="cuda"), persistent=False
        )
        for layer in (
            m.action_in_proj,
            m.action_time_mlp_in,
            m.action_time_mlp_out,
            m.action_out_proj,
            m.state_proj,
            v.lm_expert.norm,
        ):
            layer.float().requires_grad_(True)
        if self.depth:
            for layer in v.lm_expert.layers[-self.depth :]:
                layer.float().requires_grad_(True)
        self.learned = [(k, p) for k, p in self.named_parameters() if p.requires_grad]

    def normalize(self, y, fit=False):
        y = y.reshape(-1, self.chunk, self.adim)
        if fit:
            # Для chunk=4 среднее и отклонение общие для всех четырёх поз.
            common = y.reshape(-1, 1, self.adim)
            self.mean.copy_(common.mean(0, keepdim=True).expand_as(self.mean))
            self.std.copy_(common.std(0, keepdim=True).clamp_min(0.02).expand_as(self.std))
        return (y - self.mean) / self.std

    def restore(self, weights):
        params = {**dict(self.learned), "mean": self.mean, "std": self.std}
        assert weights.keys() == params.keys()
        with torch.no_grad():
            for k, v in params.items():
                v.copy_(weights[k])

    def fitted(self):
        return {
            k: v.detach().cpu().contiguous()
            for k, v in [*self.learned, ("mean", self.mean), ("std", self.std)]
        }

    def prepared(self, visual, state, noised, t):
        # Эквивалент LeRobot VLAFlowMatching.forward для запомненных признаков RGB.
        m = self.policy.model
        b = visual.shape[0]
        x = m.action_in_proj(noised)
        tm = create_sinusoidal_pos_embedding(
            t,
            m.vlm_with_expert.expert_hidden_size,
            m.config.min_period,
            m.config.max_period,
            device=x.device,
        ).to(x.dtype)
        suffix = m.action_time_mlp_out(
            F.silu(m.action_time_mlp_in(torch.cat([x, tm[:, None].expand_as(x)], -1)))
        )
        prefix = torch.cat(
            [visual * self.scale, self.lang.expand(b, -1, -1), m.state_proj(state)[:, None]], 1
        )
        (_, outputs), _ = m.vlm_with_expert.forward(
            attention_mask=self.mask.expand(b, -1, -1),
            position_ids=self.pos.expand(b, -1),
            inputs_embeds=[prefix, suffix],
            use_cache=False,
        )
        return m.action_out_proj(outputs.float())

    def loss(self, visual, state, y, noise, t):
        target = F.pad(y, (0, 32 - self.adim))
        z = t[:, None, None] * noise + (1 - t[:, None, None]) * target
        pred = self.prepared(visual, state, z, t)
        return F.mse_loss(pred[:, :, : self.adim], (noise - target)[:, :, : self.adim])

    def decode(self, pred, ref):
        return (pred[:, :, : self.adim].float() * self.std + self.mean).reshape(-1, 4, 6) + ref

    def inputs(self, rgb, state):
        return {
            s.CAM: torch.as_tensor(rgb, device="cuda").permute(0, 3, 1, 2).float().div_(255.0),
            OBS_STATE: state,
            OBS_LANGUAGE_TOKENS: self.tokens.expand(len(state), -1),
            OBS_LANGUAGE_ATTENTION_MASK: torch.ones_like(self.tokens, dtype=torch.bool).expand(
                len(state), -1
            ),
        }

    @torch.no_grad()
    def predict(self, images, q, f, seed=721):
        # Настоящий метод LeRobot, без замены forward, детерминированное зерно начального шума.
        state = torch.tensor(s.normalize_q(q), dtype=torch.float32, device="cuda")
        feat = torch.tensor(f.reshape(-1, 3), dtype=torch.float32, device="cuda")
        role = (torch.arange(len(q), device="cuda") % 2).float() * 2 - 1
        batch = self.inputs(images, obs_vec(state, feat, role, self.args.local))
        ref = pose_ref(feat, self.args.local)
        noise = torch.randn(
            (len(q), self.chunk, 32),
            device="cuda",
            generator=torch.Generator(device="cuda").manual_seed(seed),
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = self.policy.predict_action_chunk(batch, noise=noise * self.args.sigma)
        return self.decode(out, ref).cpu().numpy().reshape(-1, 8, 6)


class FlowPredict:
    localizer = staticmethod(estimate)

    def __init__(self, checkpoint, budget):
        from types import SimpleNamespace
        from so101_kinematics import SO101Kinematics
        from safetensors.torch import load_file
        import cv2

        cv2.setNumThreads(1)
        s.resource_setup(budget)
        self.model = SO101Kinematics()
        d = OUT / checkpoint
        args = SimpleNamespace(**json.loads((d / "info.json").read_bytes())["config"])
        path = d / "best.safetensors"
        self.sha = hashlib.sha256(path.read_bytes()).hexdigest()
        self.net = FlowUnit(s.base_policy().cuda(), args)
        self.net.restore(load_file(str(path)))
        self.net.requires_grad_(False).eval()

    def predict(self, frames):
        start = time.perf_counter()
        loc = self.localizer(self.model, frames, SETUP["wrist"])
        end = time.perf_counter()
        select = [frames[loc[name]] for name in ("frame", "goal_frame")]
        q = np.stack([v[0] for v in select])
        img = s.compress_images([v[1] for v in select])
        feat = observed_features(loc)[None]
        actions = self.net.predict(img, q, feat)[0]
        assert np.isfinite(actions).all()
        return dict(
            estimate=loc,
            actions=actions.tolist(),
            vision_ms=1000 * (end - start),
            policy_ms=1000 * (time.perf_counter() - end),
            peak_vram_mb=round(torch.cuda.max_memory_reserved() / 2**20),
        )
