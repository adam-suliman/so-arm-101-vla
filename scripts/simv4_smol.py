"""SmolVLA real-v3 c блоком из четырёх ключевых действий для каждой из двух частей задачи.

Состояние состоит из углов и пространственных признаков, вычисленных по RGB.
Модель не использует данные симулятора, оптимизатор IK или эталонные действия.
"""

from pathlib import Path
import hashlib
import json
import os
import sys
import math

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.update(
    HF_HOME=str(ROOT / ".cache/huggingface"),
    HF_HUB_OFFLINE="1",
    HF_DATASETS_OFFLINE="1",
    HF_HUB_DISABLE_TELEMETRY="1",
    HF_HUB_DISABLE_PROGRESS_BARS="1",
    TOKENIZERS_PARALLELISM="false",
    OMP_NUM_THREADS="2",
    MKL_NUM_THREADS="2",
)
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from safetensors.torch import load_file
from src.simv4_cases import CELL, SETUP

BASE_SPEC = json.loads((ROOT / "experiments/rabbit-real-v3-sim-v1/setup.json").read_bytes())[
    "policy_bundle"
]
BASE = ROOT / BASE_SPEC["checkpoint"]
VLM = ROOT / ".cache/backbone/4cde9d208e19519c36917aa170fffc7e381aa0ad"
CAM = "observation.images.camera2"
SEED = 104519
torch.set_num_threads(2)


def resource_setup(mib):
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    space, total = torch.cuda.mem_get_info()
    if space < (mib + 1024) * 2**20:
        raise RuntimeError(f"CUDA free {space / 2**20:.0f} MiB, need {mib + 1024} MiB")
    torch.cuda.set_per_process_memory_fraction(mib * 2**20 / total)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(SEED)


def sdpa(mask, batch, dim, qs, ks, vs):
    q, k, v = [x.transpose(1, 2) for x in (qs, ks, vs)]
    g = q.size(1) // k.size(1)
    return (
        F.scaled_dot_product_attention(
            q,
            k.repeat_interleave(g, 1),
            v.repeat_interleave(g, 1),
            attn_mask=mask[:, None],
            dropout_p=0.0,
        )
        .transpose(1, 2)
        .reshape(batch, -1, q.size(1) * dim)
    )


def base_policy():
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    source = BASE / "model.safetensors"
    with source.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != BASE_SPEC["sha256"]:
            raise ValueError("Checkpoint hash mismatch")
    cfg = PreTrainedConfig.from_pretrained(str(BASE))
    cfg.vlm_model_name = str(VLM)
    # model.safetensors уже содержит все 500 тензоров, в том числе VLM.
    cfg.load_vlm_weights = False
    cfg.device = "cpu"
    with torch.device("meta"):
        policy = SmolVLAPolicy(cfg)
    weights = load_file(str(source), device="cpu")
    policy.load_state_dict(weights, strict=True, assign=True)
    del weights
    assert not any(p.is_meta for p in policy.parameters())
    # Непостоянные буферы, не входящие в safetensors, инициализируем через собственные конструкторы.
    for name, b in list(policy.named_buffers()):
        if b.is_meta:
            owner, _, key = name.rpartition(".")
            layer = policy.get_submodule(owner)
            if key == "position_ids":
                setattr(layer, key, torch.arange(b.numel(), dtype=b.dtype).reshape(b.shape))
            elif key in ("inv_freq", "original_inv_freq"):
                fresh = type(layer)(layer.config, device=torch.device("cpu"))
                setattr(layer, key, getattr(fresh, key))
            else:
                raise ValueError((name, b.shape))
    policy.eval().requires_grad_(False)
    policy.model.vlm_with_expert.get_attention_interface = lambda: sdpa
    return policy


def compress_images(images):
    import cv2

    return np.stack([cv2.resize(im, (320, 240), interpolation=cv2.INTER_AREA) for im in images])


@torch.no_grad()
def visual_features(policy, images):
    pixels = torch.as_tensor(images, device="cuda").permute(0, 3, 1, 2).float().div_(255.0)
    rgb = policy.prepare_images({CAM: pixels})[0][0]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        tokens = policy.model.vlm_with_expert.embed_image(rgb)
    assert tokens.shape[1:] == (64, 960)
    # Сохраняем пространственный порядок четырёх квадрантов из 8×8 токенов.
    return tokens.reshape(-1, 2, 4, 2, 4, 960).mean((2, 4)).reshape(-1, 4, 960).bfloat16()


def normalize_q(q):
    v = (q / np.pi) * 180.0
    v[..., :5] -= np.array(SETUP["sim_zero_deg"])
    lo, hi = SETUP["gripper_deg"]
    v[..., 5] = (v[..., 5] - lo) * 100 / (hi - lo)
    return (v - np.array([0, -50, 30, 90, 0, 30])) / np.array([40, 35, 30, 45, 45, 45])


def tokens_for(x, role):
    # Признаки геометрии из проекции на стол, без суставных решений.
    r, b, a = x.unbind(-1)
    z = (r - 0.206) / 0.1
    one = torch.ones_like(r)
    near = F.softplus((0.135 - r) / 0.012) * 0.20
    far = F.softplus((r - 0.262) / 0.012) * 0.15
    a2 = a * a
    features = [
        z,
        b,
        a,
        role,
        one,
        z * z,
        a2,
        b * b,
        a * z,
        z * b,
        a * b,
        near,
        far,
        z**3 * 0.25,
        a.sin(),
        a.cos(),
        a2 * z,
        near * a,
        far * a,
        near * near,
        far * far,
        role * z,
        role * a,
        role * b,
    ]
    return torch.stack(features, dim=-1)


class KeyPolicy(nn.Module):
    """Один прямой проход эксперта SmolVLA для всех суставов и обеих ролей."""

    def __init__(self, policy, depth=2, task=CELL["task_instruction"]):
        super().__init__()
        self.net = m = policy.model
        self.depth = depth
        self.task = task
        self.vision = v = m.vlm_with_expert
        tok = v.processor.tokenizer([task + "\n"], return_tensors="pt")["input_ids"].cuda()
        with torch.no_grad():
            lang = v.embed_language_tokens(tok) * math.sqrt(960)
        self.register_buffer("lang", lang.detach().bfloat16(), persistent=False)
        steps = torch.eye(4).cuda()
        from lerobot.policies.smolvla.modeling_smolvla import create_sinusoidal_pos_embedding

        t1 = create_sinusoidal_pos_embedding(
            torch.ones(1, device="cuda"),
            v.expert_hidden_size,
            m.config.min_period,
            m.config.max_period,
            device=steps.device,
        )
        self.register_buffer("t1", t1[:, None].bfloat16(), persistent=False)
        # Коды фаз задают порядок ключевых действий, значения суставов предсказывает эксперт.
        self.register_buffer("codes", torch.cat([steps, steps * 2 - 1], -1)[None], persistent=False)
        n = 4 + tok.size(-1) + 1
        seq = n + 4
        self.register_buffer("pos", torch.arange(seq, device="cuda")[None], persistent=False)
        mask = torch.ones(1, seq, seq, device="cuda", dtype=torch.bool)
        mask[:, :n, n:] = False
        mask[:, : n - 1, n - 1] = False
        self.register_buffer("mask", mask, persistent=False)
        self.register_buffer("mean", torch.zeros(6, device="cuda"))
        self.register_buffer("std", torch.ones(6, device="cuda"))
        # Целевое представление переопределяет прежние 50 соседних тактов на 4 опорные позы.
        for block in (
            m.action_in_proj,
            m.action_time_mlp_in,
            m.action_time_mlp_out,
            m.action_out_proj,
        ):
            block.float().requires_grad_(True)
        if depth:
            for layer in v.lm_expert.layers[-depth:]:
                layer.float().requires_grad_(True)
        v.lm_expert.norm.float().requires_grad_(True)
        self.trainable = [(n, p) for n, p in self.named_parameters() if p.requires_grad]
        self.batch_size = None

    def optim_groups(self):
        result = [{"params": [], "scale": scale} for scale in (1.0, 0.08)]
        for name, p in self.trainable:
            result[int("lm_expert" in name)]["params"].append(p)
        return result

    def forward(self, visual, observed, features, role):
        m = self.net
        b = visual.shape[0]
        f = tokens_for(features, role)
        states = F.pad(torch.cat((observed, f), 1), (0, 2))
        design = torch.cat([self.codes.expand(b, -1, -1), f[:, None].expand(-1, 4, -1)], -1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            state = m.state_proj(states)[:, None]
            prefix = torch.cat((visual * math.sqrt(960), self.lang.expand(b, -1, -1), state), dim=1)
            # Детерминированный readout общего эксперта, одно время вместо десяти шагов flow sampling.
            # Эквивалент embed_suffix(...)[0] без создания лишних масок на CPU внутри CUDA Graph.
            actions = m.action_in_proj(design)
            timed = torch.cat([actions, self.t1.expand_as(actions)], 2)
            suffix = m.action_time_mlp_out(F.silu(m.action_time_mlp_in(timed)))
            (_, out), _ = self.vision.forward(
                attention_mask=self.mask.expand(b, -1, -1),
                position_ids=self.pos.expand(b, -1),
                inputs_embeds=[prefix, suffix],
                use_cache=False,
            )
        return m.action_out_proj(out.float())[..., :6]

    def fitted(self):
        d = {name: p.detach().cpu().contiguous() for name, p in self.trainable}
        d.update(mean=self.mean.detach().cpu(), std=self.std.detach().cpu())
        return d

    def restore(self, weights):
        names = dict(self.trainable)
        names.update(mean=self.mean, std=self.std)
        assert names.keys() == weights.keys()
        with torch.no_grad():
            for name, p in names.items():
                p.copy_(weights[name])
