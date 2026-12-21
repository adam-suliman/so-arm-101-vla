"""Послойный запуск оригинальных π0.5 и π0 из LeRobot на CPU с ограничением памяти.

Только одиночный worker. Хуки на время вычисления модуля подставляют его собственные
тензоры из проверенного safetensors и сразу восстанавливают meta-параметры.
"""

import argparse
import ctypes as ct
import json
import os
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

from simv4_pi_fetch import CACHE, MODEL, PI0_SHA, PI0_SIZE, SO_SHA, SO_SIZE, SHA, SIZE, digest

os.environ.update(
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="2",
    MKL_NUM_THREADS="2",
    CUDA_VISIBLE_DEVICES="",
    HF_HUB_OFFLINE="1",
    HF_DATASETS_OFFLINE="1",
    HF_HUB_DISABLE_TELEMETRY="1",
    HF_HOME=str(CACHE / "hf"),
)
sys.path[:0] = [str(CACHE / "cpu"), str(CACHE / "deps")]
import numpy as np
import psutil

MI = 2**20
PROC = psutil.Process()
MIN_FREE_MIB = 2200
STOP_AT = None
WORKER_MIB = 1070


def set_worker_budget(limit):
    global WORKER_MIB
    if not 900 <= limit <= 1260:
        raise ValueError("Допустимый предел worker 900..1260 МиБ")
    WORKER_MIB = limit


def set_deadline(utc):
    """При возобновлении пересчитывается только незавершённый блок."""
    global STOP_AT
    if utc:
        when = datetime.fromisoformat(utc)
        if not utc.endswith("Z") or when.tzinfo is None:
            raise ValueError("Ожидается UTC, например 2026-12-19T18:40:00Z")
        STOP_AT = when.timestamp()


class WinMem(ct.Structure):
    _fields_ = [("length", ct.c_uint32), ("load", ct.c_uint32)] + [
        (k, ct.c_uint64) for k in ("phy", "avail", "total", "commit", "virt", "vfree", "extra")
    ]


def memory():
    m = PROC.memory_info()
    s = WinMem()
    s.length = ct.sizeof(s)
    if not ct.windll.kernel32.GlobalMemoryStatusEx(ct.byref(s)):
        raise OSError("GlobalMemoryStatusEx")
    return {
        "rss_mib": round(m.rss / MI, 1),
        "peak_rss_mib": round(m.peak_wset / MI, 1),
        "private_mib": round(m.private / MI, 1),
        "peak_commit_mib": round(m.peak_pagefile / MI, 1),
        "commit_mib": s.commit // MI,
        "free_mib": s.avail // MI,
    }


def guard(extra_mib=0):
    m = memory()
    if STOP_AT is not None and time.time() >= STOP_AT:
        print(json.dumps(dict(event="paused", reason="end_of_cpu_slot", **m)), flush=True)
        raise SystemExit(0)
    if max(m["rss_mib"], m["private_mib"]) + extra_mib > WORKER_MIB:
        raise MemoryError(
            f"Остановлен только пилот π0.5 до следующей аллокации {extra_mib} МиБ, {m}"
        )
    if m["free_mib"] < MIN_FREE_MIB + extra_mib or m["commit_mib"] < 1600 + extra_mib:
        raise MemoryError(f"Мало доступной RAM, {m}")


def import_model():
    global PI0Pytorch, PI0Config
    global \
        torch, \
        PI05Pytorch, \
        PI05Config, \
        resize_with_pad_torch, \
        make_att_2d_masks, \
        prepare_attention_masks_4d
    guard(640)
    if not (CACHE / "cpu/torch/__init__.py").is_file():
        raise RuntimeError("Для запуска необходим отдельный CPU PyTorch")
    import torch

    if torch.version.cuda is not None or not Path(torch.__file__).resolve().is_relative_to(
        CACHE / "cpu"
    ):
        raise RuntimeError("Ожидается локальная сборка CPU без CUDA")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    from lerobot.policies.pi05.modeling_pi05 import PI05Pytorch, PI05Config
    from lerobot.policies.pi0.modeling_pi0 import PI0Pytorch, PI0Config
    from lerobot.policies.common.vla_utils import (
        resize_with_pad_torch,
        make_att_2d_masks,
        prepare_attention_masks_4d,
    )


class Weights:
    """Отображение только текущего модуля в память. Изменять тензоры запрещено."""

    def __init__(self, path, verify=True):
        self.path = path
        self.is_pi0 = path.parent.name == "pi0"
        self.is_so101 = path.parent.name == "so101"
        self.sha = PI0_SHA if self.is_pi0 else SHA
        self.size = PI0_SIZE if self.is_pi0 else SIZE
        if self.is_so101:
            self.sha, self.size = SO_SHA, SO_SIZE
        self.actual_size = path.stat().st_size
        if verify and (self.actual_size != self.size or digest(path) != self.sha):
            raise ValueError("Не совпадает размер или SHA-256 модели")
        with path.open("rb") as stream:
            length = int.from_bytes(stream.read(8), "little")
            if not 0 < length < 1_000_000:
                raise ValueError("Неизвестный заголовок safetensors")
            self.index = json.loads(stream.read(length))
        self.start = 8 + length
        aliases = self.index.pop("__metadata__")
        expected = {
            "paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight": "paligemma_with_expert.paligemma.lm_head.weight"
        }
        if self.is_so101:
            from simv4_pi_so101 import translate

            self.index = translate(self.index, aliases)
        elif aliases != expected:
            raise ValueError("Неожиданная связь входных эмбеддингов")
        else:
            for k, alt in aliases.items():
                self.index[k] = self.index[alt]
        self.touched = set()
        self.calls = 0
        self.file = path.open("rb")

    def validate(self, model):
        params = dict(model.named_parameters())
        if set(params) != set(self.index):
            raise ValueError(f"Различия в параметрах {set(params) ^ set(self.index)}")
        for k, param in params.items():
            entry = self.index[k]
            left, right = entry["data_offsets"]
            bpe = 2 if self.is_so101 and entry["dtype"] == "BF16" else 4
            if (
                entry["shape"] != list(param.shape)
                or entry["dtype"] not in ("F32", "BF16")
                or right - left != bpe * param.numel()
                or not 0 <= left < right <= self.size - self.start
            ):
                raise ValueError(f"Несовместимый тензор {k}")

    def tensor(self, name):
        spec = self.index[name]
        left, right = spec["data_offsets"]
        count = right - left
        if count > 128 * MI:
            raise ValueError(f"Не предусмотрен плотный слой размером {count}")
        bf16 = spec["dtype"] == "BF16"
        if count >= 32 * MI or self.calls % 100 == 0:
            guard((3 if bf16 else 1) * count / MI + 24)
        if self.start + right > self.actual_size:
            raise ValueError(f"Файл не содержит {name}")
        view = np.memmap(
            self.file,
            dtype="<u2" if bf16 else "<f4",
            mode="r",
            shape=tuple(spec["shape"]),
            offset=self.start + left,
        )
        self.touched.add(name)
        self.calls += 1
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="The given NumPy array is not writable.*", category=UserWarning
            )
            value = torch.from_numpy(view)
            return value.view(torch.bfloat16).float() if bf16 else value

    def tokens(self, name, tokens):
        # У штатного слоя Gemma общий словарь на 2.1 ГБ. Оставляем только строки
        # из текущего сообщения и меняем номера, масштабирование остаётся штатным.
        spec = self.index[name]
        n, dim = spec["shape"]
        unique, inverse = torch.unique(tokens, sorted=True, return_inverse=True)
        assert 0 < len(unique) <= 600 and 0 <= unique.min() and unique.max() < n
        bf16 = spec["dtype"] == "BF16"
        buf = np.empty((len(unique), dim), dtype="<u2" if bf16 else "<f4")
        stride = dim * buf.itemsize
        for i, j in enumerate(unique.tolist()):
            self.file.seek(self.start + spec["data_offsets"][0] + j * stride)
            if self.file.readinto(buf[i]) != stride:
                raise ValueError("Неполный словарь токенов")
        self.touched.add(name)
        self.calls += 1
        value = torch.from_numpy(buf)
        return (value.view(torch.bfloat16).float() if bf16 else value), inverse

    def hooks(self, module, prefix):
        pairs = dict(module.named_parameters(recurse=False))
        if not pairs:
            return

        def before(mod, args):
            if torch.is_grad_enabled():
                raise RuntimeError("Потоковые слои используются только без градиента")
            if prefix.endswith(".language_model.embed_tokens"):
                rows, inverse = self.tokens(prefix + ".weight", args[0])
                mod._parameters["weight"] = torch.nn.Parameter(rows, requires_grad=False)
                return (inverse,)
            for key in pairs:
                mod._parameters[key] = torch.nn.Parameter(
                    self.tensor(prefix + "." + key), requires_grad=False
                )

        def after(mod, args, result):
            mod._parameters.update(pairs)

        module.register_forward_pre_hook(before)
        module.register_forward_hook(after, always_call=True)


def attach_buffers(m):
    for name, buf in list(m.named_buffers()):
        prefix, _, leaf = name.rpartition(".")
        owner = m.get_submodule(prefix)
        if leaf == "position_ids":
            val = torch.arange(buf.shape[1]).expand_as(buf)
        elif leaf == "embed_scale":
            val = torch.tensor(owner.scalar_embed_scale)
        elif leaf in ("inv_freq", "original_inv_freq") and owner.rope_type == "default":
            val, _ = owner.compute_default_rope_parameters(owner.config, torch.device("cpu"))
        else:
            raise ValueError("Неизвестный служебный тензор " + name)
        if val.device.type != "cpu" or buf.shape != val.shape or buf.dtype != val.dtype:
            raise ValueError(f"Ошибка буфера {name}")
        setattr(owner, leaf, val)


def build(weights):
    cfg = json.loads((weights.path.parent / "config.json").read_bytes())
    tag = "pi0" if weights.is_pi0 else "pi05"
    expected_dtype = "bfloat16" if weights.is_so101 else "float32"
    if cfg["type"] != tag or cfg["dtype"] != expected_dtype or cfg["chunk_size"] != 50:
        raise ValueError("Нужна штатная модель с горизонтом 50")
    model_cls, config_cls = (PI0Pytorch, PI0Config) if weights.is_pi0 else (PI05Pytorch, PI05Config)
    options = config_cls(device="cpu", dtype="float32", train_expert_only=True, push_to_hub=False)
    for key in (
        "paligemma_variant",
        "action_expert_variant",
        "chunk_size",
        "max_action_dim",
        "min_period",
        "max_period",
        "num_inference_steps",
        "tokenizer_max_length",
    ):
        if cfg[key] != getattr(options, key):
            raise ValueError(f"Различие конфигурации {key}")
    with torch.device("meta"):
        m = model_cls(options)
        if weights.is_so101:
            from simv4_pi_so101 import install

            assert cfg["state_cond"]
            install(m)
    m.eval()
    weights.validate(m)
    attach_buffers(m)
    for key, module in m.named_modules():
        weights.hooks(module, key)
    return m


def check_layer(path):
    """Два пути через один настоящий первый слой Gemma и идентичные фиксированные входы."""
    from copy import deepcopy
    from transformers.cache_utils import DynamicCache

    weights = Weights(path, verify=path.name == MODEL)
    model = build(weights)
    prefix = "paligemma_with_expert.gemma_expert.model.layers.0"
    first = model.get_submodule(prefix)
    expert = model.paligemma_with_expert.gemma_expert.model
    expert.config._attn_implementation = "eager"
    with torch.no_grad():
        ref = deepcopy(first)
        for mod in ref.modules():
            mod._forward_pre_hooks.clear()
            mod._forward_hooks.clear()
            mod._forward_hooks_always_called.clear()
        ref.load_state_dict(
            {k: weights.tensor(prefix + "." + k).clone() for k in ref.state_dict()},
            assign=True,
            strict=True,
        )
        torch.manual_seed(1505)
        x = torch.randn(2, 50, 1024)
        pos = torch.arange(50)[None].expand(2, -1)
        common = {
            "position_ids": pos,
            "position_embeddings": expert.rotary_emb(x, pos),
            "adarms_cond": None if weights.is_pi0 else torch.randn(2, 1024),
            "attention_mask": torch.zeros(2, 1, 50, 50),
        }
        a = first(x, past_key_values=DynamicCache(), **common)
        b = ref(x, past_key_values=DynamicCache(), **common)
        assert (
            torch.equal(a, b)
            and torch.isfinite(a).all()
            and all(p.is_meta for p in first.parameters())
        )
        print(
            json.dumps(
                dict(
                    shape=list(a.shape),
                    max_abs_diff=float((a - b).abs().max()),
                    tensors=len(weights.touched),
                    sha_verified=path.name == MODEL,
                    **memory(),
                )
            )
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-layer", action="store_true", required=True)
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument("--pi0", action="store_true")
    variant.add_argument("--so101", action="store_true")
    parser.add_argument(
        "--allow-partial-layer-only",
        action="store_true",
        help="Только численная самопроверка первого слоя на ещё неполном файле.",
    )
    args = parser.parse_args()
    folder = CACHE / "pi0" if args.pi0 else CACHE / "so101" if args.so101 else CACHE
    path = folder / MODEL
    if not path.exists() and args.allow_partial_layer_only:
        path = folder / (MODEL + ".part")
    guard(680)
    start = time.monotonic()
    import_model()
    check_layer(path)
    print("CPU seconds", round(time.monotonic() - start, 3))


if __name__ == "__main__":
    main()
