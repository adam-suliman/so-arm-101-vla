"""CPU-проверки изоляции сцен, условий slots и согласования прогнозов без torch или Kit."""

from __future__ import annotations

from contextlib import redirect_stdout
import io
import os
import sys
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import simv4_isaac_horizon_slots as s

if s.f.memory()[0] < 2750:
    raise unittest.SkipTest("Мало свободной памяти")
os.environ.update(
    CUDA_VISIBLE_DEVICES="-1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1"
)
sys.path.insert(0, str(s.ROOT / ".cache/simv4-extra"))
import simv4_isaac_horizon_tests as fake
from simv4_isaac_compact import read, save, file_sha, digest
from src.simv4_slot_clock import reference
from src.simv4_horizon import state
from src.simv4_temporal import Mixture
import numpy as np


def opts():
    return dict(
        checkpoint="slots-synthetic",
        count=2,
        begin=0,
        split="rtx_dev",
        windows=5,
        growth=0.35,
        attempts=1,
        vision="six",
        run="synthetic",
    )


def configuration():
    return dict(
        options=opts(),
        weights="fake",
        initial=dict(type="slots", hint=1.0, clock="blend"),
        cases=fake.cases(),
        protocol=s.PROTOCOL,
        scene_sha256="synthetic",
        scan=fake.phy.h.scan_motion(fake.phy.h.stations())[1].tolist(),
    )


def localize(views):
    return dict(
        xy=[0.13, 0.09 if views[0][1][0, 0, 0] > 9 else -0.05], angle=0.15, goal=[0.17, -0.13]
    )


class Model:
    sha = "fake"

    def act(self, q, pixels, features, tick):
        code = reference(state(q, features, tick), tick, "blend", 1.0)
        # Знаки прогнозов противоположны, чтобы обнаружить перепутывание слотов.
        raw = np.tile(fake.phy.h.stations()[-1], (50, 1))
        raw[:, 0] += np.sign(features[0, 1]) * (tick + 10) * 1.0e-4
        return dict(actions=raw.tolist(), initial_sha=digest(code), ms=1.0)


def cpu(d, job, mark, check, publish):
    publish(fake.phy.physics(d, job, fake.FakeSim, check))


def stage(self, kind, generation, number=0, **payload):
    fake.check()
    name = f"{kind[0]}{generation:02d}_{number}"
    d = self.run / (name + "-a00")
    d.mkdir()
    job = dict(
        payload,
        stamp=self.stamp,
        stage=name,
        kind=kind,
        generation=generation,
        previous_hash=self.chain,
    )
    if kind == "cpu":
        result = {}
        s.prepared_cpu(d, job, lambda _: None, fake.check, result.update)
    elif kind == "render":
        camera = fake.FakeCamera()
        result = dict(views=s.hardware.render_views(camera, d, job, lambda _: None, fake.check))
    else:
        result = s.hardware.infer(Model(), localize, d, job, fake.check)
    target = d / "result.json"
    save(target, result)
    record = dict(
        stamp=self.stamp,
        stage=name,
        folder=d.name,
        kind=kind,
        generation=generation,
        elapsed_s=1,
        peak_mib=12,
        min_commit=9999,
        files={"result.json": file_sha(target)},
    )
    save(self.run / (name + ".json"), record)
    self.chain = file_sha(self.run / (name + ".json"))
    self.records.append(record)
    return d, result


class TestMixture(unittest.TestCase):
    def setUp(self):
        fake.check()
        s.configure()

    def test_counterfactual_streams(self):
        for windows in (1, 2, 3, 4, 5):
            for growth in (-2.0, 0.0, 0.33, 4.0):
                mixer = Mixture(windows, growth)
                data = np.random.default_rng(110).normal(size=(45, 50, 6))
                for i in range(45):
                    reference_out = mixer.apply(10 * i, data[i])
                    clipped = s.mix_one(data[max(0, i + 1 - windows) : i + 1], windows, growth)
                    np.testing.assert_array_equal(reference_out, clipped)
        self.assertRaises(ValueError, s.mix_one, np.zeros((5, 50, 6)), 3, 1.0)

    def test_no_usd_after_scan(self):
        # Модель подменена только внутри теста. Любая повторная инициализация
        # геометрии на такте 10 считается ошибкой.
        from so101_kinematics import SO101Kinematics
        from hashlib import sha256

        s.core.HOME.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="slots-observation-", dir=s.core.HOME) as name:
            path = Path(name).resolve()
            self.assertEqual(path.parent, s.core.HOME.resolve())
            folder = path / "r01"
            folder.mkdir()
            src = folder / "in-000.npz"
            q = np.zeros((1, 6), dtype=np.float32)
            frame = np.full((1, 480, 640, 3), 75, np.uint8)
            np.savez(src, rgb=frame, q_rad=q)
            features = [[0.2, 0.2, 0.0], [0.2, -0.1, 0.0]]
            item = dict(
                slot=0,
                path=src.name,
                folder=folder.name,
                sha256=file_sha(src),
                rgb_sha256=digest(frame),
                q_sha256=digest(q),
                features=features,
            )
            job = dict(
                stage="p01_0",
                kind="predict",
                generation=1,
                stamp="test",
                previous_hash="test",
                checkpoint="slots-synthetic",
                weights="fake",
                vision="six",
                inputs=[item],
            )
            with (
                patch.dict(sys.modules, simv4_slots_model=SimpleNamespace(Wrist=lambda _: Model())),
                patch.object(
                    SO101Kinematics, "__init__", side_effect=AssertionError("Не нужен USD")
                ),
                patch.dict(os.environ, SIMV4_RTX_WHITE="1", NVIDIA_TF32_OVERRIDE="0"),
            ):
                actual = s.slot_predict(path / "p01", job, lambda _: None, fake.check)
            answer = actual["replies"]["0"]
            self.assertEqual((answer["tick"], answer["block"]["tick"]), (10, 10))
            self.assertEqual(answer["block"]["rgb_sha256"], sha256(frame).hexdigest())
            self.assertEqual(answer["features"], features)
            self.assertNotIn("scan", answer)
            self.assertEqual(np.shape(answer["actions"]), (50, 6))

    def test_noise(self):
        q = np.arange(6) / 10
        feats = np.arange(6).reshape(2, 3) / 20
        for key in ("phase", "blend"):
            config = dict(type="slots", clock=key, hint=1.5)
            for tick in range(0, 450, 10):
                code = reference(state(q, feats, tick), tick, key, 1.5)
                valid = dict(initial_sha=digest(code), tick=tick)
                self.assertTrue(s.verify_code(config, q, feats, valid, tick))
                code[4, 0] = 1.0e-10
                self.assertRaises(
                    ValueError,
                    s.verify_code,
                    config,
                    q,
                    feats,
                    dict(valid, initial_sha=digest(code)),
                    tick,
                )
        self.assertRaises(ValueError, s.verify_code, config, q, feats, valid, 120)

    def test_options(self):
        for change in (
            dict(growth=float("nan")),
            dict(windows=6),
            dict(attempts=2),
            dict(count=17),
            dict(checkpoint="key4"),
            dict(split="rtx_test", begin=99),
            dict(split="rtx_test", begin=100, count=33),
        ):
            self.assertRaises(ValueError, s.validate, dict(opts(), **change))
        self.assertEqual(s.validate(dict(opts(), split="rtx_test", begin=100, count=32)), "slots")

    def test_pilot_reconstruction(self):
        path = s.core.HOME / "hz1dev"
        if not (path / "c01_0.json").is_file():
            self.skipTest("Нет завершённого ресурсного пилота")
        stamp = file_sha(path / "spec.json")
        old = read(path / "spec.json")
        config = dict(
            old,
            protocol=s.PROTOCOL,
            initial=dict(type="horizon"),
            options=dict(old["options"], windows=1, growth=0.0),
        )
        mixed = s.reconstruct(path, config, stamp, 0)
        self.assertEqual((mixed["forecasts"], mixed["initial_conditions"]), (16, 0))
        raw = read(path / mixed["raw_folder"] / "result.json")
        for slot, answer in mixed["replies"].items():
            np.testing.assert_array_equal(answer["actions"], raw["replies"][slot]["actions"])
            self.assertEqual(answer["block"]["mixed_sha256"], answer["block"]["forecast_sha256"])

    def test_full_trajectory(self):
        s.core.HOME.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="slots-synthetic-", dir=s.core.HOME) as name:
            path = Path(name).resolve()
            self.assertEqual(path.parent, s.core.HOME.resolve())
            spec = configuration()
            save(path / "spec.json", spec)
            queue = s.Queue(path, spec, SimpleNamespace(mode="run", until=45))
            # Проверяются вся логика смешивания и весь протокол принятия решений.
            # Физические и аппаратные операции заменены контролируемой последовательностью.
            with (
                patch.object(s.core.Queue, "stage", stage),
                patch.object(s, "CPU", cpu),
                patch.object(queue, "check"),
                patch.dict(s.core.DATA_NEED, commit=2750),
                redirect_stdout(io.StringIO()),
            ):
                queue.work()
            result = read(path / "verify.json")
            self.assertEqual(
                (
                    result["rendered_images"],
                    result["referenced_images"],
                    result["matching_prefixes"],
                ),
                (106, 108, 90),
            )
            proof = read(path / "mixture.json")
            self.assertEqual(proof["forecasts"], 90)
            self.assertEqual(proof["initial_conditions"], 90)
            self.assertEqual(result["stages"], 136)
            # Сравнить фактически применённые прогнозы с двумя независимыми обычными Mixture.
            for slot in range(2):
                case = spec["cases"][slot]
                data = fake.phy.previous(path / result["final_folder"], case)
                expected = Mixture(5, 0.35)
                for j, actions in enumerate(data["outputs"]):
                    raw = read(path / f"p{j:02d}_0-a00" / "result.json")["replies"][str(slot)][
                        "actions"
                    ]
                    np.testing.assert_array_equal(expected.apply(10 * j, raw), actions)
            latest = path / proof["merges"][-1]["folder"] / "result.json"
            saved = read(latest)
            saved["replies"]["0"]["actions"][0][0] += 0.00001
            save(latest, saved)
            self.assertRaises(
                ValueError,
                queue.verify_mixtures,
                read(path / result["final_folder"] / "result.json"),
            )


if __name__ == "__main__":
    cap = s.f.OwnLimit(156)
    result = unittest.main(exit=False)
    assert "torch" not in sys.modules and "omni.kit.app" not in sys.modules
    print("PEAK_MIB", cap.read()["peak_job"] // s.f.MIB)
    raise SystemExit(not result.result.wasSuccessful())
