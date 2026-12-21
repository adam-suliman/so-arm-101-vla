"""Импорт только тензоров адаптированной к SO-101 π0.5 в локальную реализацию LeRobot.

Проверяем связи имён и восстанавливаем состояние как дополнительное слагаемое AdaRMS.
Внешний исходный код не загружается этим модулем. Расчёт идёт в FP32 на CPU.
"""

import json
from pathlib import Path
import numpy as np

from simv4_pi_fetch import CACHE, SO_SIZE


def translate(records, aliases):
    if len(records) != 824 or len(aliases) != 255:
        raise ValueError("Неизвестный вариант pi05-so101")
    converted, used = {}, set()
    for name in [*records, *aliases]:
        key = aliases.get(name, name)
        if name.startswith("model.vlm."):
            new = "paligemma_with_expert.paligemma." + name.removeprefix("model.vlm.")
        elif name.startswith("model.action_expert.") and not name.endswith(
            ".model.embed_tokens.weight"
        ):
            new = "paligemma_with_expert.gemma_expert." + name.removeprefix("model.action_expert.")
        elif name.startswith("model.suffix_embedder."):
            new = name.removeprefix("model.suffix_embedder.")
        elif name.startswith("model.action_out_proj."):
            new = name.removeprefix("model.")
        else:
            continue
        if new in converted:
            raise ValueError(f"Повтор тензора {new}")
        converted[new] = records[key]
        used.add(key)
    remaining = set(records) - used
    expected = {
        f"{base}.{stat}"
        for base in (
            "normalize_inputs.buffer_observation_state",
            "normalize_targets.buffer_action",
            "unnormalize_outputs.buffer_action",
        )
        for stat in ("mean", "std")
    }
    if remaining != expected:
        raise ValueError(f"Неучтённые тензоры {remaining ^ expected}")
    return converted


def normalization(path=None):
    path = Path(path) if path else CACHE / "so101" / "model.safetensors"
    if path.stat().st_size != SO_SIZE:
        raise ValueError("Неполные веса SO101")
    parts = {}
    with path.open("rb") as f:
        length = int.from_bytes(f.read(8), "little")
        if length >= 1_000_000:
            raise ValueError("Неверный заголовок")
        header = json.loads(f.read(length))
        for key in (
            "normalize_inputs.buffer_observation_state",
            "normalize_targets.buffer_action",
            "unnormalize_outputs.buffer_action",
        ):
            for suffix in ("mean", "std"):
                info = header[key + "." + suffix]
                if info["shape"] != [6] or info["dtype"] != "F32":
                    raise ValueError("Неизвестный формат нормализации SO101")
                f.seek(length + 8 + info["data_offsets"][0])
                parts[key, suffix] = np.frombuffer(f.read(24), dtype="<f4").copy()
    for name in ("mean", "std"):
        assert np.array_equal(
            parts["normalize_targets.buffer_action", name],
            parts["unnormalize_outputs.buffer_action", name],
        )
    result = tuple(
        parts[key, suffix]
        for key in ("normalize_inputs.buffer_observation_state", "normalize_targets.buffer_action")
        for suffix in ("mean", "std")
    )
    assert np.isfinite(result).all() and min(result[1].min(), result[3].min()) > 0
    return result


def install(m):
    import torch

    nn = torch.nn
    width = m.action_in_proj.out_features
    m.state_proj = nn.Linear(32, width)
    m.state_mlp_in = nn.Linear(width, width)
    m.state_mlp_out = nn.Linear(width, width)
    original = m.embed_suffix

    def conditioned(noisy_actions, timestep):
        z, mask, att, condition = original(noisy_actions, timestep)
        s = m._so101_state
        if s.shape != (len(noisy_actions), 32):
            raise ValueError("Неверная форма состояния")
        x = nn.functional.silu(m.state_mlp_in(m.state_proj(s)))
        return z, mask, att, condition + nn.functional.silu(m.state_mlp_out(x))

    m.embed_suffix = conditioned
