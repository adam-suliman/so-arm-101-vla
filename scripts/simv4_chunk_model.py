"""Исходные 50 действий SmolVLA. Входом служит только один RGB, 6 измерений и текст."""

from __future__ import annotations
import math
import simv4_smol as s
import torch
from torch import nn
import torch.nn.functional as F
from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks
from lerobot.utils.constants import (
    ACTION,
    OBS_STATE,
    OBS_LANGUAGE_TOKENS,
    OBS_LANGUAGE_ATTENTION_MASK,
)
from safetensors.torch import load_file
from src.simv4_cases import CELL
from simv4_flow import FlowUnit


class FullUnit(nn.Module):
    prepared = FlowUnit.prepared

    def __init__(self, policy, args):
        super().__init__()
        self.policy = policy
        cfg = policy.config
        cfg.device = "cuda"
        assert cfg.chunk_size == 50 and cfg.num_steps == 10 and cfg.n_action_steps == 50
        assert cfg.empty_cameras == 0 and cfg.max_action_dim == 32 and cfg.max_state_dim == 32
        assert cfg.pad_language_to == "max_length" and cfg.resize_imgs_with_padding[0] == args.width
        m = policy.model
        v = m.vlm_with_expert
        data = v.processor.tokenizer(
            [CELL["task_instruction"] + "\n"],
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=cfg.tokenizer_max_length,
        )
        tokens = data["input_ids"].cuda()
        lt = data["attention_mask"].bool().cuda()
        self.register_buffer("tokens", tokens, persistent=False)
        self.register_buffer("lang_valid", lt, persistent=False)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            lang = v.embed_language_tokens(tokens) * math.sqrt(960.0)
        self.register_buffer("lang", lang.detach(), persistent=False)
        image_size = (args.width // 64) ** 2
        seq = image_size + cfg.tokenizer_max_length + 1 + 50
        flags = torch.zeros(1, seq, dtype=torch.bool, device="cuda")
        flags[:, -51:] = True
        valid = torch.ones_like(flags)
        valid[:, image_size:-51] = lt
        self.register_buffer("mask", make_att_2d_masks(valid, flags), persistent=False)
        self.register_buffer("pos", valid.long().cumsum(1) - 1, persistent=False)
        self.register_buffer(
            "scale", torch.tensor(960**0.5, dtype=torch.bfloat16, device="cuda"), persistent=False
        )
        stats = load_file(
            str(s.BASE / "policy_preprocessor_step_5_normalizer_processor.safetensors")
        )
        for name, key in [("q", OBS_STATE), ("u", ACTION)]:
            for what in ["mean", "std"]:
                self.register_buffer(
                    name + "_" + what, stats[key + "." + what].cuda().float(), persistent=False
                )
        for layer in [
            m.action_in_proj,
            m.action_time_mlp_in,
            m.action_time_mlp_out,
            m.action_out_proj,
            v.lm_expert.norm,
            m.state_proj,
            *v.lm_expert.layers[-args.depth :],
        ]:
            layer.float().requires_grad_(True)
        self.learned = [(k, p) for k, p in self.policy.named_parameters() if p.requires_grad]

    def normalize(self, q, u):
        return F.pad((q - self.q_mean) / (self.q_std + 1e-8), (0, 26)), (u - self.u_mean) / (
            self.u_std + 1e-8
        )

    def loss(self, visual, state, target, noise, t, valid):
        y = F.pad(target, (0, 26))
        z = t[:, None, None] * noise + (1.0 - t[:, None, None]) * y
        velocity = self.prepared(visual, state, z, t)[:, :, :6]
        err = (velocity - (noise - y)[:, :, :6]).square() * valid[:, :, None]
        return err.sum() / valid.sum().clamp_min(1) / 6.0

    def inputs(self, rgb, state):
        b = len(state)
        return {
            s.CAM: torch.as_tensor(rgb, device="cuda").permute(0, 3, 1, 2).float() / 255.0,
            OBS_STATE: state[:, :6],
            OBS_LANGUAGE_TOKENS: self.tokens.expand(b, -1),
            OBS_LANGUAGE_ATTENTION_MASK: self.lang_valid.expand(b, -1),
        }

    def fitted(self):
        return {k: v.detach().cpu().contiguous() for k, v in self.learned}

    def restore(self, weights):
        names = dict(self.learned)
        assert weights.keys() == names.keys()
        with torch.no_grad():
            for k, p in names.items():
                p.copy_(weights[k])
