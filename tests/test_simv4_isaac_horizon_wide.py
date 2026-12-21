"""Изоляция процессов, выбор по dev, синтетическая обратная связь. Без Kit, torch и контроля."""

from __future__ import annotations

from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import simv4_isaac_horizon_wide as w
from simv4_isaac_compact import read, save, file_sha

sp, cpu = w.spec, w.cpu
if w.f.memory()[0] < 2800:
    raise unittest.SkipTest("Требуется запас 2800 МиБ")
LIMIT = cpu.GroupLimit(156) if __name__ == "__main__" else None
os.environ.update(CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
import simv4_isaac_horizon_slots_tests as fixture


def args():
    return dict(
        run="widefixture",
        split="wide_dev",
        profile="compact",
        count=sp.N,
        begin=sp.BEGIN,
        checkpoint="slots-1",
        vision="six",
        attempts=1,
        growth=0.0,
        windows=1,
    )


def light():
    if w.f.memory()[0] < 2800:
        raise unittest.SkipTest("Во время тестов уменьшилась доступная память")


def cpu_fake(d, job, mark, check, publish):
    save(d / cpu.MERGED, job)
    for k in range(cpu.WORKERS):
        i = cpu.indices(k)
        piece = cpu.simulate(d, job, k, fixture.fake.FakeSim, light)
        save(
            d / cpu.slot_path(k),
            dict(
                **piece,
                part=k,
                begin=i.start,
                end=i.stop,
                stamp=file_sha(d / cpu.MERGED),
                wall_s=0.01,
                job_limit=cpu.PER_KIT * w.f.MIB,
                peak_job=1,
            ),
        )
    merged = cpu.grouped(d, job)
    scores = fixture.fake.phy.h.stats(merged["rows"]) if not merged["views"] else None
    publish(dict(**merged, metrics=scores))


def stage_fake(self, kind, generation, number=0, **payload):
    # Физика, рендер и модель заменены внутри теста, контроль префиксов и вызовов штатный.
    light()
    key = f"{kind[0]}{generation:02d}_{number}"
    d = self.run / (key + "-a00")
    d.mkdir()
    job = dict(
        payload,
        stamp=self.stamp,
        kind=kind,
        generation=generation,
        stage=key,
        previous_hash=self.chain,
    )
    if kind == "cpu":
        result = {}
        w.slots.prepared_cpu(d, job, lambda _: None, light, result.update)
        cpu.validate_proof(d, job, result)
    elif kind == "render":
        views = w.slots.hardware.render_views(
            fixture.fake.FakeCamera(), d, job, lambda _: None, light
        )
        result = dict(views=views)
    else:
        # Первая сцена видна, для остальных фиксируются штатные ошибки поиска.
        result = w.slots.hardware.infer(fixture.Model(), fixture.fake.localize, d, job, light)
    save(d / "result.json", result)
    record = dict(
        kind=kind,
        stage=key,
        generation=generation,
        folder=d.name,
        stamp=self.stamp,
        elapsed_s=1.0,
        peak_mib=10,
        min_commit=9999,
        files={"result.json": file_sha(d / "result.json")},
    )
    if kind == "render":
        record["number_images"] = sum(len(v["images"]) for v in result["views"])
    path = self.run / (key + ".json")
    save(path, record)
    self.chain = file_sha(path)
    self.records.append(record)
    return d, result


class Wide(unittest.TestCase):
    def setUp(self):
        light()
        w.configure()
        w.core.HOME.mkdir(exist_ok=True, parents=True)
        local = tempfile.TemporaryDirectory(prefix="wide-synthetic-", dir=w.core.HOME)
        self.d = Path(local.name).resolve()
        self.assertEqual(self.d.parent, w.core.HOME.resolve())
        self.addCleanup(local.cleanup)

    def test_nested_commit(self):
        if LIMIT is None:
            self.skipTest("Запустите как отдельный скрипт для изолированной проверки Job")
        command = (
            "import sys;sys.path.insert(0,'scripts');import simv4_isaac_frame_probe as f;"
            "j=f.OwnLimit(40);print(j.read()['job_limit'],flush=True);input()"
        )
        with subprocess.Popen(
            [sys.executable, "-ISB", "-c", command],
            cwd=ROOT,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ) as proc:
            try:
                LIMIT.check_child(proc)
                out, _ = proc.communicate("ok\n", timeout=10)
            finally:
                if proc.poll() is None:
                    proc.terminate()
            self.assertEqual(proc.returncode, 0)
            self.assertEqual(int(out), 40 * w.f.MIB)

    def test_dev_spec(self):
        run = self.d / "widepilot"
        a = w.parse(["init", "--run", run.name, "--split", "wide_dev"])
        with redirect_stdout(StringIO()):
            w.prepare(a, run)
        meta = w.validate_run(run)
        self.assertEqual(
            meta["scene_sha256"], "2c2c33e12ba4046e0f40b06e65997f4d7cd9bced7ac4064cb876e7b2a2caed6b"
        )
        self.assertEqual(
            meta["weights"], "449dbd945c80fe8c0c624be098403e07eade0f86304e867037bda48db26efdef"
        )
        self.assertEqual(meta["layout"]["jobs_without_fallback"], 107)
        self.assertEqual(
            [sum("flush" in meta["cases"][i]["id"] for i in cpu.indices(j)) for j in range(4)],
            [8] * 4,
        )
        self.assertEqual(meta["gates"]["cap"]["cpu"], 5120)
        self.assertRaises(ValueError, sp.validate, dict(args(), attempts=2))
        self.assertRaises(ValueError, sp.validate, dict(args(), windows=2))
        self.assertRaises(ValueError, sp.validate, dict(args(), checkpoint="slots-4"))

    def test_ranking(self):
        a = [91, 88, 89, -3.1]
        for other, name in (
            (a, "slots-1"),
            ([91, 88, 89, -3.2], "slots-1"),
            ([91, 88, 90, -4.9], "slots-4"),
            ([92, 85, 83, -6.1], "slots-4"),
        ):
            models = {"slots-1": dict(rank=a), "slots-4": dict(rank=other)}
            lock = dict(base="slots-1", challenger="slots-4", models=models, all=dict(models))
            self.assertEqual(sp.winner(lock), name)
            lock["all"]["slots-3"] = dict(rank=[96, 96, 96, -1.0])
            self.assertRaises(ValueError, sp.winner, lock)
        rows = [
            dict(completed=i < 90, strict=i < 85, scans=1 if i < 86 else 2, distance_mm=i)
            for i in range(96)
        ]
        self.assertEqual(sp.checked_rank(rows), [90, 85, 86, -44.5])
        self.assertRaises(ValueError, sp.checked_rank, rows[:-1])

    def test_prior_choice_manifest(self):
        plan = self.d / "plan.json"
        choice = self.d / "choice.json"
        save(plan, dict(schema="fake"))
        cases = [
            dict(id=str(i), stratum=("field", "flush", "near", "edge", "right", "sides")[i % 6])
            for i in range(96)
        ]
        roster = {}
        for model, k in (("slots-1", 90), ("slots-3", 91), ("slots-4", 92)):
            run = self.d / f"tempo-{model}-extended-dev"
            run.mkdir()
            d = self.d / model
            d.mkdir()
            (d / "best.safetensors").write_text("synthetic " + model)
            files = dict(mock=model)
            opts = dict(
                phase="dev",
                checkpoint=model,
                attempts=2,
                vision="six",
                windows=1,
                growth=0.0,
                count=96,
            )
            save(
                run / "run.json",
                dict(
                    cases=cases,
                    hash=w.core.canonical(cases),
                    plan=file_sha(plan),
                    args=opts,
                    files=files,
                ),
            )
            data = [
                dict(id=str(i), completed=i < k, strict=i < k - 2, scans=1, distance_mm=i)
                for i in range(96)
            ]
            (run / "episodes.jsonl").write_text("".join(json.dumps(row) + "\n" for row in data))
            save(
                run / "checked.json",
                dict(
                    completed=k,
                    full_cycle=k - 2,
                    script=file_sha(sp.EXTENDED),
                    rows=file_sha(run / "episodes.jsonl"),
                    spec=file_sha(run / "run.json"),
                ),
            )
            roster[model] = dict(
                model=model,
                model_sha=file_sha(d / "best.safetensors"),
                rank=sp.checked_rank(data),
                sources=w.core.canonical(files),
                audit=file_sha(run / "checked.json"),
            )
        save(
            choice,
            dict(
                plan=file_sha(plan),
                base="slots-1",
                challenger="slots-4",
                all=roster,
                models={k: roster[k] for k in ("slots-1", "slots-4")},
            ),
        )
        with (
            patch.object(sp, "PLAN", plan),
            patch.object(sp, "CHOICE", choice),
            patch.object(sp, "OUT", self.d),
        ):
            self.assertEqual(sp.selection("wide_hold")["model"], "slots-4")
            (self.d / "slots-4" / "best.safetensors").write_text("synthetic mismatch")
            self.assertRaises(ValueError, sp.selection, "wide_hold")

    def test_duplicates(self):
        with patch.object(sp, "OUT", self.d), patch.object(w.core, "HOME", self.d):
            run = self.d / "prev"
            run.mkdir()
            save(run / "run.json", {"cases": [{"seed": 97}]})
            self.assertEqual(sp.assert_fresh([{"seed": 99}]), 1)
            self.assertRaises(ValueError, sp.assert_fresh, [{"seed": 97}])

    def test_partitions(self):
        views = list(range(128))
        q = object.__new__(w.Queue)
        q.run = self.d
        q.meta = {"options": {"profile": "fast"}}
        q.small = False
        with patch.object(w.f, "memory", return_value=(8300, 11000)):
            self.assertEqual(len(list(q.portions(views, 0))), 8)
            self.assertEqual(list(q.portions(views, 12)), [views])
        with patch.object(w.f, "memory", return_value=(7800, 11000)):
            self.assertEqual(len(list(q.portions(views, 0))), 19)
            self.assertEqual(list(q.portions(views, 20)), [views[:64], views[64:]])
        (self.d / "attempts.jsonl").write_text(
            json.dumps(dict(event="interrupted", name="r00_1-a00")) + "\n"
        )
        q.small = w.interrupted(self.d)
        save(self.d / "r00_0.json", dict(number_images=144))
        with patch.object(w.f, "memory", return_value=(8300, 11000)):
            groups = list(q.portions(views, 0))
            self.assertEqual(groups[0], views[:16])
            self.assertTrue(all(len(g) <= 7 for g in groups[1:]))
            self.assertEqual(sum(groups, []), views)
            self.assertEqual(list(q.portions(views[1:], 30)), [views[1:65], views[65:]])

    def test_one_full_and_three_failed_searches(self):
        # Одно синтетическое прохождение на 45 прогнозов и три нулевых, всего по одному на группу.
        with (
            patch.object(sp, "N", 4),
            patch.object(sp, "GROUPS", {"anywhere": 3, "flush": 1}),
            patch.object(cpu, "N", 4),
        ):
            cfg = args()
            cases = sp.scenes(SimpleNamespace(**cfg))
            meta = dict(
                options=cfg,
                weights="fake",
                initial=dict(type="slots", clock="blend", hint=1.0),
                cases=cases,
                protocol=w.slots.PROTOCOL,
                scene_sha256="test",
                selection={"model": "fake"},
                scan=fixture.fake.phy.h.scan_motion(fixture.fake.phy.h.stations())[1].tolist(),
            )
            save(self.d / "spec.json", meta)
            q = w.Queue(self.d, meta, SimpleNamespace(mode="run", until=45))
            with (
                patch.object(w.core.Queue, "stage", stage_fake),
                patch.object(w.slots, "CPU", cpu_fake),
                patch.object(q, "check"),
                redirect_stdout(StringIO()),
            ):
                q.work()
                w.summarize(q)
            verified = read(self.d / "groups.json")
            self.assertEqual(verified["rendered_images"], 80)
            self.assertEqual(verified["checked_prefixes"], 180)
            self.assertEqual(verified["forecasts"], 45)
            self.assertEqual(verified["groups"]["combined"]["outcomes"]["no_search"], 3)
            self.assertEqual(verified["groups"]["flush"]["n"], 1)
            final = self.d / "c45_0-a00"
            path = final / cpu.slot_path(2)
            fake = read(path)
            fake["rows"][0]["id"] = "other"
            save(path, fake)
            self.assertRaises(ValueError, cpu.grouped, final, read(final / cpu.MERGED))


if __name__ == "__main__":
    result = unittest.main(exit=False)
    assert not {"torch", "carb", "omni.kit.app"}.intersection(sys.modules)
    print("PEAK_MIB", LIMIT.read()["peak_job"] // w.f.MIB)
    raise SystemExit(not result.result.wasSuccessful())
