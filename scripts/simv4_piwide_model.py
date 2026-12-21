"""Вычисления π0 / π0.5 из тензоров LeRobot, с раздельным размещением слоёв.

Этот модуль не загружает CUDA при импорте. Совпадение с эталонным LeRobot
в полной точности проверяется отдельно на одном и том же учебном кадре.
"""

from __future__ import annotations
import math
import sys
import warnings
import numpy as np
import simv4_piwide_base as b
from simv4_piwide_base import need

ROOT = "paligemma_with_expert."
PALI = ROOT + "paligemma."
VIS = PALI + "model.vision_tower.vision_model."
PROJECT = PALI + "model.multi_modal_projector.linear"
LANG = PALI + "model.language_model.layers."
EXP = ROOT + "gemma_expert.model."
VOCAB = PALI + "lm_head.weight"
M = 18
PREFIX_LEN = {"pi0": 288, "pi05": 320}


class Bank:
    """На CPU читаются только запрошенные тензоры. Для GPU сохраняется текущая группа."""

    def __init__(self, tag, device, dtype, verify=True, strict=True):
        global torch, F
        import torch
        from torch.nn import functional as F

        self.device = device
        self.gpu = device == "cuda"
        self.tag = tag
        self.dtype = dtype
        self.strict = strict
        self.path = b.weights(tag, verify)
        self.start, self.index = b.header(self.path)
        self.cache = {}
        self.trainable = {}
        self.touched = set()
        self.rows_read = 0
        self.check()

    def check(self):
        cfg = b.read(self.path.parent / "config.json")
        need(cfg["type"] == self.tag and cfg["max_action_dim"] == 32 and cfg["chunk_size"] == 50)
        need(cfg["min_period"] == 0.004 and cfg["max_period"] == 4.0)
        need(all(s["dtype"] == "F32" for s in self.index.values()))
        need(self.index[VIS + "embeddings.patch_embedding.weight"]["shape"] == [1152, 3, 14, 14])
        need(self.index[LANG + "17.self_attn.k_proj.weight"]["shape"] == [256, 2048])
        need(self.index[EXP + "layers.17.self_attn.k_proj.weight"]["shape"] == [256, 1024])
        need(self.index[VOCAB]["shape"] == [257152, 2048])
        need(self.index["action_in_proj.weight"]["shape"] == [1024, 32])

    def from_source(self, name):
        info = self.index[name]
        lo, hi = info["data_offsets"]
        size = hi - lo
        need(
            0 < size <= 128 * 2**20
            and size == math.prod(info["shape"]) * 4
            and self.start + hi <= self.path.stat().st_size,
            name,
        )
        if size >= 32 * 2**20 or len(self.touched) % 32 == 0:
            cost = min(160, 32 + size // 2**20)
            if self.gpu:
                b.reserve(cost)
            else:
                b.reserve(cost, 2250, 1110)
        view = np.memmap(
            self.path, mode="r", dtype="<f4", shape=tuple(info["shape"]), offset=self.start + lo
        )
        keep = (
            name.endswith("norm.weight")
            or name.startswith(("action_", "state_proj", "time_mlp"))
            or name.endswith((".dense.weight", ".dense.bias"))
            or "layer_norm" in name
            or "post_layernorm" in name
        )
        dtype = torch.float32 if keep else self.dtype
        # Нормировки AdaRMS постоянны при t=1. Матрицы хранятся в BF16 при расчёте на GPU.
        if self.gpu and ".dense." in name:
            dtype = self.dtype
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="The given NumPy array is not writable.*", category=UserWarning
            )
            src = torch.from_numpy(view)
            value = src.to(device=self.device, dtype=dtype)
        self.touched.add(name)
        return value

    def __call__(self, name):
        if name in self.trainable:
            return self.trainable[name]
        if name in self.cache:
            return self.cache[name]
        tensor = self.from_source(name)
        if self.gpu:
            self.cache[name] = tensor
        return tensor

    def linear(self, x, name):
        w = self(name + ".weight")
        bias = self(name + ".bias") if name + ".bias" in self.index else None
        return F.linear(x.to(w.dtype), w, bias)

    def lookup(self, tokens):
        values, inverse = np.unique(np.asarray(tokens, dtype="i8").reshape(-1), return_inverse=True)
        need(len(values) < 512 and values.min() >= 0 and values.max() < 257152)
        dim = 2048
        stride = dim * 4
        first = self.start + self.index[VOCAB]["data_offsets"][0]
        samples = np.empty((len(values), dim), np.float32)
        with self.path.open("rb") as f:
            for i, idx in enumerate(values):
                f.seek(first + int(idx) * stride)
                need(f.readinto(samples[i]) == stride)
        self.rows_read += len(values)
        self.touched.add(VOCAB)
        t = torch.from_numpy(samples[inverse.reshape(tokens.shape)]).to(self.device)
        return (t * math.sqrt(dim)).to(self.dtype)

    def clear(self):
        self.cache.clear()
        if self.gpu:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()


def token_ids(tag, normalized):
    if str(b.CACHE / "deps") not in sys.path:
        sys.path.insert(0, str(b.CACHE / "deps"))
    import sentencepiece

    if not hasattr(token_ids, "tokenizer"):
        path = b.CACHE / "tokenizer.model"
        need(b.sha(path) == b.TOKEN_SHA, "Подмена токенизатора")
        token_ids.tokenizer = sentencepiece.SentencePieceProcessor(model_file=str(path))
    tok = token_ids.tokenizer
    text = b.ORIGINAL_TASK.strip().replace("_", " ").replace("\n", " ")
    if tag == "pi0":
        ids = [tok.encode(text, add_bos=True) + tok.encode("\n") for _ in normalized]
    else:
        discrete = np.digitize(normalized, bins=np.linspace(-1, 1, 257)[:-1]) - 1
        ids = [
            tok.encode(f"Task: {text}, State: {' '.join(map(str, row))};\nAction: ", add_bos=True)
            for row in discrete
        ]
    size = PREFIX_LEN[tag] - 256
    need(max(map(len, ids)) <= size, "Превышена длина подсказки")
    tokens = np.zeros((len(ids), size), dtype="i8")
    for i, seq in enumerate(ids):
        tokens[i, : len(seq)] = seq
    return tokens


def pixels(bank, rgb):
    need(rgb.dtype == np.uint8 and rgb.ndim == 4 and rgb.shape[-1] == 3)
    h, w = rgb.shape[1:3]
    ratio = max(w / 224, h / 224)
    a, c = int(h / ratio), int(w / ratio)
    top, extra_height = divmod(224 - a, 2)
    left, extra_width = divmod(224 - c, 2)
    x = (
        torch.from_numpy(np.ascontiguousarray(rgb))
        .to(bank.device)
        .permute(0, 3, 1, 2)
        .float()
        .div_(255.0)
    )
    x = F.interpolate(x, size=(a, c), mode="bilinear", align_corners=False).clamp_(0, 1)
    return (
        F.pad(x, (left, left + extra_width, top, top + extra_height)).mul_(2).sub_(1).to(bank.dtype)
    )


def visual(bank, rgb):
    """SigLIP 27 × 1152, 16 голов внимания, проекция в 256 токенов × 2048."""
    pixel = pixels(bank, rgb)
    n = len(pixel)
    w = bank(VIS + "embeddings.patch_embedding.weight")
    bias = bank(VIS + "embeddings.patch_embedding.bias")
    if bank.gpu:
        # 14 × 14 stride 14 без перекрытия. Линейное умножение уменьшает рабочий буфер cuDNN.
        patches = pixel.reshape(n, 3, 16, 14, 16, 14).permute(0, 2, 4, 1, 3, 5).reshape(n, 256, -1)
        x = F.linear(patches, w.flatten(1), bias)
    else:
        x = F.conv2d(pixel, w, bias, stride=14).flatten(2).transpose(1, 2)
    x = x + bank(VIS + "embeddings.position_embedding.weight")[None]

    def norm(x, name):
        return F.layer_norm(
            x.float(),
            (1152,),
            bank(name + ".weight").float(),
            bank(name + ".bias").float(),
            eps=1.0e-6,
        ).to(x.dtype)

    for j in range(27):
        name = VIS + f"encoder.layers.{j}."
        z = norm(x, name + "layer_norm1")
        q, k, v = (
            bank.linear(z, name + "self_attn." + key + "_proj")
            .reshape(n, 256, 16, 72)
            .transpose(1, 2)
            for key in ("q", "k", "v")
        )
        a = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
        x = x + bank.linear(a.transpose(1, 2).reshape(n, 256, 1152), name + "self_attn.out_proj")
        z = norm(x, name + "layer_norm2")
        x = x + bank.linear(
            F.gelu(bank.linear(z, name + "mlp.fc1"), approximate="tanh"), name + "mlp.fc2"
        )
    return bank.linear(norm(x, VIS + "post_layernorm"), PROJECT)


def rope(positions, dtype):
    inv = 1.0 / (
        10000.0 ** (torch.arange(0, 256, 2, device=positions.device, dtype=torch.float32) / 256)
    )
    freq = positions.float()[:, :, None] * inv
    f = torch.cat([freq, freq], dim=-1)
    return f.cos().to(dtype)[:, None], f.sin().to(dtype)[:, None]


def rotate(x, rot):
    a, c = x.chunk(2, dim=-1)
    return x * rot[0] + torch.cat([-c, a], dim=-1) * rot[1]


def normalization(bank, name, x, modulations):
    v = x.float()
    y = v * torch.rsqrt(v.square().mean(dim=-1, keepdim=True) + 1.0e-6)
    if modulations is None:
        return (y * (1.0 + bank(name + ".weight").float())).to(x.dtype), None
    scale, shift, gate = modulations[name]
    return (y * (1.0 + scale.float()) + shift.float()).to(x.dtype), gate.to(x.dtype)


def attn(q, k, v, valid):
    """Одна общая KV-голова. Упаковка запросов без восьми копий кэша."""
    n, h, q_len, d = q.shape
    kv_len = k.shape[2]
    if q_len > 64 and q.is_cuda:
        return F.scaled_dot_product_attention(
            q, k.expand(-1, h, -1, -1), v.expand(-1, h, -1, -1), attn_mask=valid, dropout_p=0.0
        )
    queries = q.reshape(n, h * q_len, d)
    weights = torch.bmm(queries, k[:, 0].transpose(1, 2)) * (d**-0.5)
    weights = weights.view(n, h, q_len, kv_len).masked_fill(~valid, torch.finfo(q.dtype).min)
    p = weights.float().softmax(dim=-1).to(q.dtype)
    return torch.bmm(p.reshape(n, h * q_len, kv_len), v[:, 0]).reshape(n, h, q_len, d)


def gemma(bank, root, x, rot, valid, modulations=None, kv=None):
    n, t, width = x.shape
    z, g = normalization(bank, root + "input_layernorm", x, modulations)
    q, k, v = (
        bank.linear(z, root + "self_attn." + key + "_proj").reshape(n, t, h, 256).transpose(1, 2)
        for key, h in (("q", 8), ("k", 1), ("v", 1))
    )
    q, k = rotate(q, rot), rotate(k, rot)
    if kv is None:
        cache = torch.cat([k, v], dim=1)
    else:
        cache = None
        k = torch.cat([kv[:, :1], k], dim=2)
        v = torch.cat([kv[:, 1:2], v], dim=2)
    a = attn(q, k, v, valid)
    r = bank.linear(a.transpose(1, 2).reshape(n, t, 2048), root + "self_attn.o_proj")
    x = x + (r if g is None else r * g)
    z, g = normalization(bank, root + "post_attention_layernorm", x, modulations)
    h = F.gelu(bank.linear(z, root + "mlp.gate_proj"), approximate="tanh") * bank.linear(
        z, root + "mlp.up_proj"
    )
    r = bank.linear(h, root + "mlp.down_proj")
    return x + (r if g is None else r * g), cache


def prefix(bank, image, ids):
    text = bank.lookup(ids)
    x = torch.cat([image, text], dim=1)
    mask = F.pad(torch.from_numpy(ids != 0).to(bank.device), (256, 0), value=True)
    return x, mask


def language(bank, x, mask, lo, hi):
    need(0 <= lo < hi <= M)
    rot = rope(mask.long().cumsum(1) - 1, bank.dtype)
    valid = mask[:, None, None, :]
    cache = []
    for j in range(lo, hi):
        x, pair = gemma(bank, LANG + str(j) + ".", x, rot, valid)
        cache.append(pair.masked_fill(~valid.transpose(-1, -2), 0.0))
    return x, torch.stack(cache, dim=1)


def timestep(bank, t=1.0):
    freq = torch.linspace(0.0, 1.0, 512, dtype=torch.float64, device=bank.device)
    phase = (1.0 / (0.004 * 1000.0**freq)) * (2 * math.pi) * t
    return torch.cat([phase.sin(), phase.cos()]).float()[None]


def adarms(bank, time):
    if bank.tag == "pi0":
        return None
    h = F.silu(bank.linear(F.silu(bank.linear(time, "time_mlp_in")), "time_mlp_out"))
    names = [
        EXP + f"layers.{j}." + tail
        for j in range(M)
        for tail in ("input_layernorm", "post_attention_layernorm")
    ]
    values = {}
    for name in [*names, EXP + "norm"]:
        values[name] = bank.linear(h, name + ".dense").unsqueeze(1).chunk(3, dim=-1)
    return values


def action_embed(bank, design, qstate, time):
    a = bank.linear(design, "action_in_proj")
    if bank.tag == "pi0":
        state = bank.linear(qstate, "state_proj")[:, None]
        z = F.silu(
            bank.linear(torch.cat([a, time[:, None].expand_as(a)], dim=-1), "action_time_mlp_in")
        )
        a = torch.cat([state, bank.linear(z, "action_time_mlp_out")], dim=1)
    return a.to(bank.dtype)


def expert(bank, kv, mask, suffix, mods):
    n, t, d = suffix.shape
    need(d == 1024 and kv.shape == (n, M, 2, mask.shape[-1], 256))
    steps = mask.long().sum(1)[:, None] + torch.arange(t, device=bank.device)
    rot = rope(steps, bank.dtype)
    valid = F.pad(mask, (0, t), value=True)[:, None, None, :]
    if bank.tag == "pi0":
        valid = valid.expand(-1, -1, t, -1).clone()
        valid[:, 0, 0, -(t - 1) :] = False
    x = suffix
    for j in range(M):
        x, _ = gemma(bank, EXP + f"layers.{j}.", x, rot, valid, mods, kv[:, j])
    return normalization(bank, EXP + "norm", x, mods)[0][:, int(bank.tag == "pi0") :].float()


def velocity(bank, kv, mask, x_t, state, t=1.0):
    clock = timestep(bank, t)
    mod = adarms(bank, clock)
    suffix = action_embed(bank, x_t, state, clock)
    hidden = expert(bank, kv, mask, suffix, mod)
    return bank.linear(hidden, "action_out_proj"), hidden
