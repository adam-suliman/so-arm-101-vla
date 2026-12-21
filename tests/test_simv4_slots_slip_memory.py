"""Контракт журнала Sim → controller → штатный аудит → независимый повтор. Все архивы в RAM."""

from __future__ import annotations

from contextlib import contextmanager, ExitStack
import hashlib
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.append(str(ROOT / ".cache/simv4-extra"))
import simv4_horizon_run as base
import simv4_horizon_audit as horizon
import simv4_temporal_audit as temporal
import simv4_slots_audit as slots
import simv4_slots_run as policy
import simv4_slots_slip_core as core
import simv4_slots_slip_protocol as protocol
import simv4_slots_slip_review as review
import simv4_slots_slip_physical as physical
from src import simv4_render as render
from src.simv4_slot_clock import reference
from src.simv4_horizon import state
from src.simv4_manifest import digest


class Item:
    def __init__(self, files, name=""):
        self.files = files
        self.name = name

    def __truediv__(self, name):
        return Item(self.files, self.name + "/" + name)

    @property
    def parent(self):
        return Item(self.files, self.name.rpartition("/")[0])

    def mkdir(self, **kwargs):
        pass

    def exists(self):
        return self.name in self.files

    def read_bytes(self):
        return self.files[self.name]

    @contextmanager
    def open(self, mode="r", **kw):
        if mode in ("r", "rb"):
            yield (
                io.BytesIO(self.read_bytes())
                if mode == "rb"
                else io.StringIO(self.read_bytes().decode())
            )
        else:
            assert mode in ("x", "xb") and not self.exists()
            stream = io.BytesIO() if mode == "xb" else io.StringIO()
            yield stream
            self.files[self.name] = (
                stream.getvalue() if mode == "xb" else stream.getvalue().encode()
            )


class OnePixel:
    def __init__(self, *args, **kwargs):
        pass

    def wrist(self, q, pose, goal):
        return np.frombuffer(hashlib.sha256(q.tobytes()).digest(), np.uint8)[:3].reshape(1, 1, 3)


class Table:
    """Фактически предмет не поднимается, даже если сигнал захвата выглядит правильным."""

    def reset(self, pose, home, goal):
        self.pose = pose
        self.index = 0
        return np.r_[home, pose, np.zeros(8)].astype("f")

    def step(self, q):
        result = np.pad(q, ((0, 0), (0, 15)))
        result[:, 6:13] = self.pose
        if len(q) == 10:
            if self.index >= 30 or self.index < 22:
                result[:, 5] += 0.25
            self.index += 1
        return result


class Predictor:
    sha = "mock"

    def __init__(self, checkpoint):
        pass

    def close(self):
        pass

    def step(self, frames):
        pixels = np.stack([p for q, p in frames])
        sha = hashlib.sha256(pixels).hexdigest()
        if len(frames) == 9:
            self.tick = 0
            loc = dict(xy=[0.17, 0.02], goal=[0.23, -0.11], angle=0.6)
            self.features = base.observed_features(loc)
            return dict(estimate=loc, features=self.features.tolist(), rgb_sha256=sha)
        assert len(frames) == 1
        values = np.tile(base.stations()[-1], (50, 1))
        values[:, 5] = 0.0
        q = frames[0][0].astype(float)
        x = state(q, self.features, self.tick)
        initial = reference(x, self.tick, "phase", 1.0)
        answer = dict(
            tick=self.tick,
            actions=values.tolist(),
            forecast=values.tolist(),
            initial_sha=hashlib.sha256(initial.tobytes()).hexdigest(),
            rgb_sha256=sha,
        )
        self.tick += 10
        return answer


class Coverage(unittest.TestCase):
    def test_rollout_review_and_replay(self):
        root = Item({})
        name = "tempo-slots-slip-mock"
        folder = root / name
        settings = dict(protocol.params("dev", protocol.PILOT), run=name, count=1, begin=410200)
        config = protocol.kit_args(settings)
        deps = {"outputs/rabbit-sim-v4/slots-1/best.safetensors": "mock"}
        write, load = np.savez, np.load

        def archive(path, *args, **kwargs):
            if isinstance(path, Item):
                with path.open("xb") as buf:
                    return write(buf, *args, **kwargs)
            return write(path, *args, **kwargs)

        def unpack(path, *args, **kwargs):
            if isinstance(path, Item):
                path = io.BytesIO(path.read_bytes())
            return load(path, *args, **kwargs)

        with ExitStack() as stack:

            def replace(module, key, value):
                stack.enter_context(patch.object(module, key, value))

            for module in (base, horizon, temporal, slots, review):
                replace(module, "OUT", root)
            for module in (base, horizon, temporal, slots):
                replace(module, "save", protocol.seal)
            for module in (base, horizon):
                replace(module, "dependencies", lambda args: deps)
            for module in (render, horizon):
                replace(module, "Renderer", OnePixel)
            import so101_kinematics

            for module in (horizon, so101_kinematics):
                replace(module, "SO101Kinematics", object)
            replace(base, "Client", Predictor)
            replace(np, "savez", archive)
            replace(np, "load", unpack)
            env = core.SlipEnvironment(
                Table(), Path("no-output"), base.scan_motion(base.stations())[0]
            )
            env.folder = folder / "actuator"
            base.run(env, config)
            env.flush()
            results = base.read(folder / "result.json")
            self.assertEqual(results["retry"], 1)
            self.assertEqual(results["query_count"], 77)
            self.assertFalse(results["contact"])
            protocol.seal(
                root / config.checkpoint / "info.json",
                dict(args=dict(clock="phase", hint=1.0, denoise=1)),
            )
            protocol.seal(
                folder / "mixture.json",
                dict(
                    args=settings,
                    files=policy.hashes(),
                    calls=77,
                    result=digest(folder / "result.json"),
                    command=["--dev"],
                ),
            )
            protocol.seal(
                folder / "slots.json",
                dict(
                    schema="slots-rollout-v1",
                    files=policy.dependency_set(),
                    mixture=digest(folder / "mixture.json"),
                    clock="phase",
                    hint=1.0,
                    denoise=1,
                ),
            )
            protocol.seal(
                folder / "slip.json", dict(actuators=[digest(folder / "actuator" / "0000.npz")])
            )
            audit = review.review(name)
            self.assertEqual(audit["statuses"], {"unsupported_at_open": 1})
            self.assertEqual(audit["evidence"]["injected"], 1)
            self.assertEqual(audit["evidence"]["recovered"], 0)
            self.assertEqual(base.read(folder / "slots-checked.json")["initial_conditions"], 75)
            physical.physical_review(Table(), folder)
            replayed = base.read(folder / "slip-physical.json")
            self.assertTrue(replayed["bitwise"])
            self.assertEqual(replayed["scalar_checks"], (1 + replayed["frames"]) * 21)


if __name__ == "__main__":
    unittest.main(verbosity=2)
