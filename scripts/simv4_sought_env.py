"""Среда и регистратор PhysX. Контроллерам передаются только step и sensor."""

import os
import re
import sys
import numpy as np
from simv4_budget import ROOT, OUT

sys.path.insert(0, str(ROOT))

from simv4_sought_core import overview, SETUP
from src.simv4_cases import reset_pose
from src.simv4_manifest import digest


def directory(name):
    if not re.fullmatch(r"sought-[a-z0-9-]{1,60}", name):
        raise ValueError("Ожидается имя каталога с префиксом sought-")
    return OUT / name


def sources(method, play=False):
    from types import SimpleNamespace
    from src.simv4_manifest import files

    data = files(SimpleNamespace(mode="sought", vision=method.removesuffix("-roi")))
    extra = ["scripts/simv4_sought_" + n + ".py" for n in ("env", "scan", "vision", "core")]
    extra += [
        "configs/rabbit_search.json",
        "scripts/simv4_chunk_extra.py",
        "scripts/simv4_chunk_train.py",
    ]
    if play:
        extra += [
            "scripts/simv4_sought_run.py",
            "scripts/simv4_native.py",
            "scripts/simv4_chunk_model.py",
            "experiments/rabbit-sim-v4/direct-choice.json",
            "outputs/rabbit-sim-v4/direct-brisk/info.json",
        ]
    data.update({p: digest(ROOT / p) for p in extra})
    return data


def setup():
    os.environ["SIMV4_RTX_WHITE"] = "0"
    if "SIMV4_PIPE" in os.environ:
        raise RuntimeError("Нужен отдельный клиент политики")


def renderer():
    from src.simv4_render import Renderer
    from so101_kinematics import SO101Kinematics

    return Renderer(SO101Kinematics(), SETUP, fast=True)


class Episode:
    def __init__(self, sim, renderer, case):
        self._sim = sim
        self._renderer = renderer
        self._goal = case["goal"]
        self.initial = sim.reset(reset_pose(case), overview(), self._goal)
        self._track = []
        self._commands = []
        self._ticks = 0

    def step(self, commands):
        q = np.asarray(commands)
        if q.ndim != 2 or q.shape[1] != 6 or not len(q) or not np.isfinite(q).all():
            raise ValueError("Некорректный блок команд")
        state = self._sim.step(q)
        if state.shape != (len(q), 21) or not np.isfinite(state).all():
            raise ValueError("Сбой физики")
        self._commands.append(q.copy())
        self._track.append(state)
        self._ticks += len(q)

    def sensor(self, tick=None):
        """Номер такта с единицы. Нулевой кадр предшествует первой команде."""
        tick = self._ticks if tick is None else int(tick)
        if not 0 <= tick <= self._ticks:
            raise ValueError("Кадр из будущего")
        obs = self.initial
        if tick:
            for part in self._track:
                if tick <= len(part):
                    obs = part[tick - 1]
                    break
                tick -= len(part)
        image = self._renderer.wrist(obs[:6], obs[6:13], self._goal)
        return obs[:6].copy(), image.copy()

    def archive(self):
        return np.vstack(self._commands), np.vstack(self._track)
