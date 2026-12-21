"""Тесты причинного протокола. Нет доступа к GPU, Kit, реальным приводам и контрольной выборке."""

from __future__ import annotations

import io
import os
import sys
from contextlib import redirect_stdout
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import simv4_isaac_horizon as q
from simv4_isaac_compact import save, read, file_sha

os.environ.update(CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
sys.path.insert(0, str(q.ROOT / ".cache/simv4-extra"))
if q.f.memory()[0] < 2750:
    raise unittest.SkipTest("Требуется запас 2750 МиБ")
import numpy as np
import simv4_isaac_horizon_worker as work
import simv4_isaac_horizon_physics as phy


class FakeSim:
    # Детерминированная подмена только в модуле тестов.
    def close(self):
        pass

    def reset(self, pose, home, goal):
        self.pose = pose.copy()
        return self.step([home])[0]

    def step(self, cmd):
        data = np.zeros((len(cmd), 21), np.float32)
        data[:, :6] = cmd
        data[:, 6:13] = self.pose
        return data


class FakeCamera:
    def __init__(self):
        self.ticks = 0
        self.events = []

    def pose(self, q, p, g):
        self.pose_taken = (q.copy(), p.copy(), g)

    def image(self, n):
        self.events.append(n)
        self.ticks += 1
        frame = np.zeros((480, 640, 3), np.uint8)
        frame[0, 0] = self.ticks
        return frame, "RGBA"


class FakePolicy:
    sha = "fake"

    def __init__(self):
        self.asked = []

    def act(self, state, pixels, features, tick):
        self.asked.append((tick, int(pixels[0, 0, 0])))
        np.testing.assert_array_equal(features.shape, (2, 3))
        return dict(actions=np.tile(phy.h.stations()[-1], (50, 1)).tolist(), ms=3.0)


def check():
    if q.f.memory()[0] < 2750:
        raise RuntimeError("Снизился резерв commit")


def cases():
    return phy.h.requested_cases(SimpleNamespace(split="dev", begin=999810, count=2))


def localize(views):
    if views[0][1][0, 0, 0] > 9:
        raise ValueError("Нет детекции")
    return dict(xy=[0.13, 0.08], angle=0.15, goal=[0.17, -0.13])


def synthetic(path, simulate, model):
    def stage(kind, generation, key, **payload):
        d = path / f"{key}{generation:02d}"
        d.mkdir()
        job = dict(kind=kind, generation=generation, **payload)
        if kind == "cpu":
            out = phy.physics(d, job, simulate, check)
        elif kind == "render":
            camera = FakeCamera()
            out = dict(views=work.render_views(camera, d, job, lambda _: None, check))
            assert camera.events == [24] + [5] * (len(camera.events) - 1)
        else:
            out = work.infer(model, localize, d, job, check)
        save(d / "result.json", out)
        stages.append(dict(kind=kind, generation=generation, folder=d.name))
        return d, out

    stages = []
    meta = dict(
        options=dict(checkpoint="fake", vision="six", attempts=1, split="dev"),
        cases=cases(),
        scene_sha256="abc",
        weights="fake",
        scan=phy.h.scan_motion(phy.h.stations())[1].tolist(),
    )
    params = dict(cases=meta["cases"])
    memory = None
    for i in range(46):
        cpu, result = stage("cpu", i, "p", **params)
        if not result["views"]:
            break
        rtx, rendered = stage("render", i, "r", views=result["views"])
        inputs = q.proposals([(rtx, item) for item in rendered["views"]], memory)
        cuda, pred = stage(
            "predict", i, "m", weights=model.sha, inputs=inputs, checkpoint="fake", vision="six"
        )
        if not i:
            memory = pred["replies"]
        params.update(
            previous=cpu.name,
            previous_sha256=file_sha(cpu / "result.json"),
            response=cuda.name,
            response_sha256=file_sha(cuda / "result.json"),
        )
    return meta, stages


class Tests(unittest.TestCase):
    def setUp(self):
        check()
        q.settings()
        q.HOME.mkdir(exist_ok=True, parents=True)
        self.temp = tempfile.TemporaryDirectory(prefix="causal-synthetic-", dir=q.HOME)
        self.path = Path(self.temp.name).resolve()
        self.assertEqual(self.path.parent, q.HOME.resolve())
        self.addCleanup(self.temp.cleanup)

    def test_horizon(self):
        model = FakePolicy()
        with redirect_stdout(io.StringIO()):
            spec, steps = synthetic(self.path, FakeSim, model)
        self.assertEqual(len(steps), 136)
        self.assertEqual(model.asked, [(0, 9)] + [(i, 1) for i in range(10, 450, 10)])
        m = phy.verify_run(self.path, spec, steps)
        self.assertEqual(
            (m["rounds"], m["rendered_images"], m["referenced_images"], m["matching_prefixes"]),
            (45, 62, 63, 90),
        )
        self.assertEqual(m["outcomes"], {"no_contact": 1, "no_search": 1})
        self.assertEqual(m["returned"], 2)
        changed = self.path / "r08/in-000.npz"
        with np.load(changed) as f:
            im, qs = f["rgb"], f["q_rad"]
        qs[0, 0] += 0.002
        np.savez(changed, rgb=im, q_rad=qs)
        self.assertRaises((ValueError, AssertionError), phy.verify_run, self.path, spec, steps)

    def test_archived_scan(self):
        # Прямое сопоставление станций с уже проверенной серией разработки rx_dev.
        source = q.c.BASE / "pair-capped2-rgb"
        raw = q.c.OUT / "rx_dev"
        if not ((raw / "run.json").exists() and source.is_dir()):
            self.skipTest("Отсутствует архив 16 сцен разработки")
        seq = read(raw / "run.json")["cases"]
        self.assertEqual(len(seq), 16)
        for case in seq:
            check()
            uid = case["id"]
            with np.load(raw / (uid + ".npz")) as original:
                commands = original["scan_commands"]
                trace = original["scan_track"]
                observed = original["observations"] - 1

            class ReplayScan:
                def reset(self, *args):
                    return np.zeros(21, np.float32)

                def step(self, cmd):
                    np.testing.assert_array_equal(cmd, commands)
                    return trace.copy()

            _, row, states = phy.episode(ReplayScan(), case, 0, None, None, check)
            self.assertFalse(row["complete"])
            np.testing.assert_array_equal(states, trace[observed, :13])
            with np.load(source / (uid + "-frames.npz")) as input_frames:
                np.testing.assert_array_equal(states[:, :6], input_frames["q_rad"])
            with np.load(source / (uid + ".npz")) as second:
                np.testing.assert_array_equal(trace, second["scan_track"])

    def test_isolation(self):
        asked = dict(
            slot=3, folder="one", path="in-003.npz", sha256=None, rgb_sha256=None, q_sha256=None
        )
        for extraneous in ("goal", "pose", "id", "case", "states", "outcome", "features"):
            with self.assertRaisesRegex(ValueError, "изоляция"):
                work.visual_input(dict(asked, **{extraneous: [0, 1]}), self.path, 0)
        self.assertRaisesRegex(ValueError, "изоляция", work.visual_input, asked, self.path, 1)
        self.assertRaisesRegex(
            ValueError,
            "Подмена модели",
            work.infer,
            FakePolicy(),
            localize,
            self.path,
            dict(generation=0, weights="other", inputs=[]),
            check,
        )

    def test_split_and_memory(self):
        self.assertEqual([len(x) for x in q.portions(list(range(64)), 0)], [16] * 4)
        self.assertEqual([len(x) for x in q.portions(list(range(64)), 4)], [64])
        self.assertEqual([len(x) for x in q.portions(list(range(18)), 0)], [16, 2])
        full = dict(q.base.REQUIRED, commit=7720)
        self.assertEqual(q.cap_for("render", [full] * 5), 5470)
        for k in full:
            self.assertRaises(
                ValueError, q.cap_for, "render", [full] * 4 + [dict(full, **{k: full[k] - 1})]
            )
        self.assertEqual(q.cap_for("cpu", [q.CPU_NEED]), 1550)
        self.assertEqual(q.cap_for("predict", [q.CUDA_NEED] * 3), 5206)
        self.assertEqual(q.cap_for("predict", [dict(q.CUDA_NEED, commit=7950)] * 3), 5500)

    def test_prefix(self):
        tr = np.zeros((201, 21), np.float32)
        old = dict(track=tr, commands=tr[:, :6], initial=tr[0], outputs=np.empty((0, 50, 6)))
        new = dict(old, track=np.zeros((211, 21), np.float32), outputs=np.full((1, 50, 6), 0.07))
        phy.same_prefix(new, old)
        for col in (0, 5, 6, 10, 14, 18, 19, 20):
            new["track"][182, col] = 1.0e-8
            self.assertRaisesRegex(ValueError, "истории", phy.same_prefix, new, old)
            new["track"][182, col] = 0.0

    def test_checkpoint(self):
        save(self.path / "spec.json", {"s": 1})
        queue = q.Queue(self.path, {}, SimpleNamespace(mode="run", max_new=1, rechecks=0))

        # Подтверждение полноценной стадии через синтетические журналы и хеши.
        def single(d, job, records):
            d.mkdir()
            cap = 1550 * q.f.MIB
            save(d / "job.json", job)
            save(d / "gate.json", dict(samples=records, max_job_mib=1550, soft=2250, hard=1900))
            save(d / "limit.json", dict(job_limit=cap))
            save(d / "guard.json", dict(stop=None, killed=None, minimum=3250, soft=2250, hard=1900))
            save(
                d / "resources.json",
                dict(exit_code=0, stop=None, reserve=dict(commit=2250), kill_commit=1900, wall=1.5),
            )
            save(
                d / "result.json",
                dict(
                    job_sha256=file_sha(d / "job.json"),
                    job_limit=cap,
                    peak_job=200000000,
                    rows=[],
                    views=[],
                    matched_prefixes=0,
                ),
            )
            rec = dict(job_limit=cap, commit=3700)
            (d / "phases.jsonl").write_text(
                "".join(
                    q.json.dumps(dict(rec, event=name)) + "\n" for name in ("attached", "saved")
                ),
                "utf8",
            )
            for name in ("resources.jsonl", "commit.jsonl"):
                (d / name).touch()

        def make():
            return q.Queue(self.path, {}, SimpleNamespace(mode="verify"))

        with (
            patch.object(queue, "check"),
            patch.object(q, "gate", return_value=[q.CPU_NEED]),
            patch.object(q, "single", single),
        ):
            d, result = queue.stage("cpu", 0, cases=[])
        self.assertEqual(make().stage("cpu", 0, cases=[]), (d, result))
        self.assertRaises(ValueError, make().stage, "cpu", 0, cases=[dict(id="different")])
        (d / "STOP").touch()
        self.assertRaises(ValueError, make().stage, "cpu", 0, cases=[])


if __name__ == "__main__":
    cap = q.f.OwnLimit(156)
    out = unittest.main(exit=False)
    assert "torch" not in sys.modules and "omni.kit.app" not in sys.modules
    print("PEAK_MIB", cap.read()["peak_job"] // q.f.MIB)
    raise SystemExit(not out.result.wasSuccessful())
