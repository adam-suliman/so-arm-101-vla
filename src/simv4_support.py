"""Различные устойчивые опоры при сбросе виртуальной сцены. Отдельная проверка обобщения."""

import json
from functools import lru_cache
from pathlib import Path
import numpy as np

SEEDS = {
    "sides_train": 67000000,
    "sides_dev": 68000000,
    "sides_test": 69000000,
    "sides_demo": 70000000,
}
BANK = Path(__file__).resolve().parents[1] / "experiments/rabbit-sim-v4/supports.json"


@lru_cache(maxsize=1)
def poses():
    config = json.loads(BANK.read_bytes())
    assert config["version"] == 1 and config["frames"] == "wxyz"
    template = np.asarray([k["quat"] for k in config["templates"]])
    assert (
        template.shape == (4, 4) and (np.abs(np.linalg.norm(template, axis=1) - 1.0) < 1.0e-4).all()
    )
    return template


def samples(split, n, begin, cell):
    assert split in SEEDS and 0 < n <= 1000000 and 0 <= begin <= 1000000 - n
    center = np.array(cell["mat_center_xy_m"])
    half = np.array(cell["mat_size_xy_m"]) / 2
    out = []
    for idx in range(begin, begin + n):
        seed = SEEDS[split] + idx
        rng = np.random.default_rng(seed)
        yaw = rng.uniform(-np.pi, np.pi)
        for _ in range(10000):
            xy = center + rng.uniform(-1, 1, 2) * (half - 0.038)
            goal = center + rng.uniform(-1, 1, 2) * (half - 0.040)
            if np.linalg.norm(xy - goal) >= 0.085:
                break
        else:
            raise ValueError("No target sampled")
        out.append(
            dict(
                id=f"{split}-{idx:06}",
                source="sim",
                seed=seed,
                task=cell["task_instruction"],
                start=xy.tolist(),
                goal=goal.tolist(),
                yaw=float(yaw),
                side=idx % 4,
            )
        )
    return out
