"""Различать боковой и обычный захваты при одинаковом положении центра."""

import json
import numpy as np
from functools import lru_cache
from pathlib import Path
from src.simv4_features import spatial

HERE = Path(__file__).resolve().parents[1] / "experiments/rabbit-sim-v4"


def encode(f, modes, profile):
    """Ось захвата в плоскости стола. Фактические команды всем осям выдаёт SmolVLA."""
    x = np.array(f, dtype=float, copy=True)
    mode = np.atleast_1d(modes)
    assert x.shape == (len(mode), 2, 3) and np.isin(mode, [0, 1, 2]).all()
    for label, rule in enumerate(profile["modes"], 1):
        x[mode == label, 0, 2] = np.deg2rad(rule["angle"])
    return x


@lru_cache(maxsize=1)
def drift():
    return json.loads((HERE / "inner_aim.json").read_bytes())


def prepare_observation(loc, inner=False, compensate=False):
    f = spatial(loc["xy"], loc["angle"], loc["goal"])[None]
    mode = 0
    if inner:
        from src.simv4_inner import inner_mode, load_profile

        prof = load_profile()
        mode = int(inner_mode(f, prof)[0])
        loc["approach_mode"] = mode
    if compensate:
        from src.simv4_aim import load, world_axes, predicted_mm, shifted

        if mode:
            extra = drift()
            assert prof["modes"] == extra["modes"]
            delta = (
                np.array(extra["median_mm"][mode]) @ world_axes(f[0])
                if extra["enabled"]
                else np.zeros(2)
            )
        else:
            delta = predicted_mm(f[0], load())
        f = shifted(f, delta)
        loc["predicted_drift_mm"] = delta.tolist()
    if mode:
        f = encode(f, [mode], prof)
    if compensate or inner:
        loc["aim_features"] = f[0].tolist()
    return loc
