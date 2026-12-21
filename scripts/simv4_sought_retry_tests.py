"""Тесты решения и интерфейсов на CPU. Нет Kit, ONNX, PyTorch или записи опытов."""

import inspect
import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

os.environ.update(
    CUDA_VISIBLE_DEVICES="-1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"
)
from simv4_chunk_extra import memory_check

if __name__ == "__main__":
    memory_check(2700)
import numpy as np
import simv4_sought_retry as app
import simv4_sought_retry_core as core
from simv4_sought_core import frames_sha
from simv4_sought_retry_audit import original_proof
from simv4_sought_retry_demo import options, stages
from simv4_sought_retry_video import sampled


def validate_archive_roundtrip():
    """Только проверка сериализации. Подставные датчики из записей, без моделирования новой физики."""
    from contextlib import redirect_stdout
    from io import StringIO
    from tempfile import TemporaryDirectory
    from pathlib import Path
    from simv4_chunk_train import ROOT
    import simv4_sought_env as environment
    import simv4_sought_vision as detection
    import simv4_client as inference
    import simv4_sought_retry_audit as inspector
    from simv4_sought_retry_video import clip

    control = app.original_data(app.DEV)
    sample = 6
    uid = control.cases[sample]["id"]
    ref = control.journal[sample]
    with np.load(control.folder / (uid + ".npz"), allow_pickle=False) as z:
        outcomes = z["raw"]
        issued = np.vstack((z["scan_commands"], z["commands"], z["return_commands"]))
        states = np.vstack((z["scan_track"], z["track"], z["return_track"]))
    with np.load(control.folder / "scan" / (uid + ".npz"), allow_pickle=False) as z:
        images = z["rgb"]
        lookup = {t: img for t, img in zip(z["ticks"], images)}

    class RecordedVision:
        def __init__(self, *args):
            self.hello = dict(test_fixture=True)

        def predict(self, frames):
            if len(frames) == 9:
                packet = dict(ref["decision"], ranked=ref["decision"]["ranked"][:1])
            else:
                packet = ref["checks"][0]["result"]
            if packet["rgb_sha256"] != frames_sha(frames):
                raise ValueError("Подмена входа поиска")
            return packet

        def close(self):
            pass

    class RecordedBlocks:
        def __init__(self, *args):
            self.sha = control.identity["model"]

        def predict(self, frames, seed=None):
            if seed is not None:
                self.i = 0
            response = outcomes[self.i]
            self.i += 1
            return dict(
                actions=response, policy_ms=0.0, peak_vram_mb=0, rgb_sha256=frames_sha(frames)
            )

        def close(self):
            pass

    class RecordedPrefix:
        def __init__(self, case, commands):
            j = control.cases.index(case)
            self.initial, self.history = app.history(control, j)
            self.first = commands
            self.clock = 0
            self.controls = []

        def sensor(self, t=None):
            k = self.clock if t is None else t
            return states[k - 1, :6], lookup.get(k, images[-1])

        def step(self, cmd):
            start = self.clock
            self.clock += len(cmd)
            if not np.allclose(cmd, issued[start : self.clock], atol=1.0e-7, rtol=0):
                raise ValueError("Сериализация изменила команды")
            self.controls.append(cmd)

        def archive(self):
            return np.vstack([self.first, *self.controls]), np.vstack(
                [self.history, states[: self.clock]]
            )

    def tape(sim, scene, case, cmd):
        e = RecordedPrefix(case, cmd)
        return e, e.sensor

    name = "sought-retry-unit-fixture"
    config = SimpleNamespace(run=name, source=app.DEV, pilot=True)
    # Результаты заглушек не должны попадать в дерево физических прогонов.
    parent = (ROOT / ".cache").resolve()
    if parent.parent != ROOT.resolve():
        raise ValueError("Неизвестный путь для временного теста")
    with TemporaryDirectory(prefix="retry-test-", dir=parent) as location:
        target = Path(location).resolve()
        if target.parent != parent or not target.name.startswith("retry-test-"):
            raise ValueError("Неподходящий временный каталог")
        place = environment.directory
        with (
            patch.object(environment, "renderer", return_value=None),
            patch.object(
                environment,
                "directory",
                lambda label: target / name if label == name else place(label),
            ),
            patch.object(detection, "Vision", RecordedVision),
            patch.object(inference, "Client", RecordedBlocks),
            patch.object(app, "restore", tape),
            redirect_stdout(StringIO()),
        ):
            app.rescan(None, config)
            app.execute(None, config)
            audit = inspector.audit(name)
            row, parts = clip(name)
        if len(parts) != 2 or row["id"] != control.cases[10]["id"] or audit["totals"]["n"] != 3:
            raise ValueError("Нарушена связь контрольного и повторного трека")
        if (target / name).resolve().parent != target:
            raise ValueError("Неверная тестовая траектория")
    if target.exists():
        raise ValueError("Неудалённый временный тест")


class Decision(unittest.TestCase):
    def setUp(self):
        self.q = np.ones((600, 6))
        self.u = self.q.copy()
        self.q[90:220, 5] = 0.24
        self.u[90:220, 5] = 0.01

    def test_channels_only(self):
        self.assertEqual(list(inspect.signature(core.judge).parameters), ["measured", "commands"])
        with self.assertRaises(ValueError):
            core.judge(np.zeros((600, 21)), self.u)
        with self.assertRaises(ValueError):
            core.judge(self.q[:-1], self.u[:-1])
        self.q[0, 0] = np.nan
        with self.assertRaises(ValueError):
            core.judge(self.q, self.u)
        self.assertTrue(core.judge(self.q[:0], self.u[:0])["retry"])

    def test_full_grip_then_release(self):
        self.assertFalse(core.judge(self.q, self.u)["retry"])
        self.q[-30, 5] = 0.7
        self.assertTrue(core.judge(self.q, self.u)["retry"])

    def test_false_grip(self):
        self.assertTrue(core.judge(self.u, self.u)["retry"])
        self.q[95:220, 5] = self.u[95:220, 5]
        self.assertTrue(core.judge(self.q, self.u)["retry"])
        self.q[95, 5] = 0.24
        self.assertFalse(core.judge(self.q, self.u)["retry"])

    def test_alternative_view(self):
        raw = dict(
            ok=True,
            ranked=[dict(index=2, score_px=8.0), dict(index=3, score_px=76.0)],
            proposal=dict(xy=[0.22, 0.09]),
        )
        alternate, why = core.proposals(raw, 2)
        self.assertEqual((alternate["ranked"][0]["index"], why), (3, "neighbor_first"))
        self.assertEqual(core.proposals(raw, 1)[0]["ranked"][0]["index"], 2)
        centered, reason = core.proposals(dict(raw, proposal=dict(xy=[0.22, -0.13])), 2)
        self.assertEqual(reason, "near_goal")
        self.assertFalse(centered["ranked"])
        missing, status = core.proposals(dict(ok=False, ranked=[], reason="yolo_missing"), None)
        self.assertFalse(missing["ok"])

    def test_no_success_from_departure(self):
        failure = dict(complete=False, complete_full=False, returned=True, outcome="not_released")
        hit = dict(complete=True, complete_full=True, returned=True, outcome="full")
        followup = dict(
            complete=False,
            complete_full=False,
            returned=True,
            after_rest=True,
            after_overlap_mm2=2100.0,
            after_inside=True,
            no_retouch=True,
        )
        self.assertEqual(app.compare(failure, followup)["cell"], "failed")
        self.assertEqual(app.compare(hit, followup)["cell"], "kept")
        self.assertEqual(app.compare(hit, dict(followup, after_rest=False))["cell"], "lost")
        self.assertEqual(app.compare(failure, dict(followup, complete=True))["cell"], "rescued")
        self.assertEqual(app.compare(failure, None)["cell"], "failed")


class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        memory_check(2700)
        cls.base = app.original_data(app.DEV)
        original_proof(cls.base)

    def test_gate_on_all_dev_cases(self):
        triggered = []
        for j, record in enumerate(self.base.records):
            decision, cmd = app.prefix(self.base, j)
            if decision["gate"]["retry"]:
                triggered.append(j)
            # Проверяем инвариантность к обманным исходам. Подмена действует только внутри теста в памяти.
            with patch.dict(
                record,
                {
                    "complete": not record["complete"],
                    "outcome": "unavailable",
                    "contact": None,
                    "lift": None,
                    "returned": None,
                    "success": None,
                },
            ):
                again, commands = app.prefix(self.base, j)
            self.assertEqual(again, decision)
            self.assertTrue(np.array_equal(cmd, commands))
        self.assertEqual(triggered, [10, 17])

    def test_route_from_archived_sensor_packets(self):
        index = 6
        row = self.base.journal[index]
        path = self.base.folder / "scan" / (row["id"] + ".npz")
        with np.load(path, allow_pickle=False) as z:
            q, images, ticks, baseline = z["q"], z["rgb"], z["ticks"], z["commands"]
        sensor = {int(t): (qi, img) for t, qi, img in zip(ticks, q, images)}
        replies = iter([row["decision"]] + [r["result"] for r in row["checks"]])

        def recorded(frames):
            expected = next(replies)
            self.assertEqual(frames_sha(frames), expected["rgb_sha256"])
            return expected

        client = SimpleNamespace(predict=recorded)
        commands = []
        info, packet = core.search_again(commands.append, sensor.__getitem__, client, None)
        self.assertTrue(np.array_equal(np.vstack(commands), baseline))
        self.assertEqual(info["selected"], row["selected"])
        self.assertTrue(np.array_equal(packet["ticks"], ticks))
        self.assertTrue(np.array_equal(packet["q"], q))
        self.assertTrue(np.array_equal(packet["rgb"], images))
        self.assertIsNone(next(replies, None))

    def test_prefix_change_detected(self):
        base = self.base
        j = 10
        key, cmd = app.prefix(base, j)
        initial, full = app.history(base, j)
        stub = SimpleNamespace(initial=initial, archive=lambda: (cmd, full))
        actual = app.certify(stub, base, j, cmd)
        self.assertTrue(np.array_equal(full[-1], actual[0]))
        full[-1, 6] += 0.001
        with self.assertRaises(ValueError):
            app.certify(stub, base, j, cmd)

    def test_demo_arguments(self):
        args = SimpleNamespace(
            count=1, begin=None, video=True, scene=[210, 100, 30, 220, -130], fps=30, speed=1.0
        )
        count, begin, manual, fps, speed, base, name = options(args)
        self.assertTrue(manual and begin == 750000)
        self.assertEqual(
            [v[0] for v in stages(base, name, count, begin, manual, True, fps, speed)],
            ["initial", "review", "second", "verify", "video"],
        )
        args.scene = [1, 0, 20, 220, -130]
        with self.assertRaises(ValueError):
            options(args)
        args.scene = None
        args.count = 256
        self.assertTrue(840000 <= options(args)[1] <= 899744)
        args.begin = 820000
        with self.assertRaises(ValueError):
            options(args)
        self.assertEqual(sampled(2154, 30, 1.0), list(range(2155)))
        self.assertEqual(sampled(2154, 24, 2.0)[-1], 2154)

    def test_resources(self):
        self.assertNotIn("torch", sys.modules)
        self.assertNotIn("onnxruntime", sys.modules)
        self.assertNotIn("omni", sys.modules)
        print("CPU_ONLY", memory_check(1800), flush=True)

    def test_archive_roundtrip_without_physics(self):
        validate_archive_roundtrip()

    def test_no_recovery_no_kit(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from simv4_sought_retry_demo import reuse_if_no_review

        src = SimpleNamespace(
            cases=self.base.cases[:10], folder=self.base.folder, records=self.base.records
        )
        with (
            patch.object(app, "original_data", return_value=src),
            patch.object(app, "rescan") as review,
            patch.object(app, "execute") as second,
            redirect_stdout(StringIO()),
        ):
            self.assertTrue(reuse_if_no_review(app.DEV, "sought-retry-empty"))
            self.assertIsNone(review.call_args.args[0])
            self.assertIsNone(second.call_args.args[0])
            src.cases = self.base.cases[:11]
            self.assertFalse(reuse_if_no_review(app.DEV, "sought-retry-needed"))
            self.assertEqual(review.call_count, 1)
            self.assertEqual(second.call_count, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
