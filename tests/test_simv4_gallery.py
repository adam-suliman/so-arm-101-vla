"""Скрытые проверки офлайн-галереи. Не открывать проигрыватель, рендерер, Kit или CUDA."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
import json
import math
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import simv4_gallery as g


def example(index=0, *, outcome="full", returned=True, scans=1, missing=False, moves=True):
    uid = f"demo-{index:06}"
    case = dict(id=uid, goal=[0.2, -0.07])
    row = dict(
        id=uid,
        initial=[0.0] * 6 + [0.15, 0.07, 0.74, 1.0, 0.0, 0.0, 0.0] + [0.0] * 8,
        success=outcome in ("partial", "full"),
        full=outcome == "full",
        outcome=outcome,
        scans=scans,
        returned=returned,
        offset_mm=[-2.0, 1.0],
    )
    if moves:
        row.update(
            decisions=[{}] * scans, events=[dict(phase="scan", begin=0, end=60)], total_steps=60
        )
    e = g.make_entry(index, case, row, set() if missing else {uid + ".npz"})
    e.start = (150.0 + index, 70.0)
    return e


class Counts(unittest.TestCase):
    def test_distinct_outcomes(self):
        data = [
            example(),
            example(1, outcome="partial", scans=2),
            example(2, outcome="miss"),
            example(3, returned=False),
            example(4, returned=None, missing=True),
            example(5, outcome="reset_unstable", moves=False, returned=None, scans=0),
        ]
        c = g.summary(data)
        self.assertEqual(
            dict(c), dict(all=6, full=2, partial=1, miss=3, ready=4, retry=1, missing=1, empty=1)
        )
        self.assertEqual([r.index for r in g.select(data, "partial", retry=True)], [1])
        self.assertEqual([r.index for r in g.select(data, "miss", ready=True)], [2, 3])
        self.assertEqual(data[3].reason, "Без возврата")
        self.assertEqual(data[4].status, "full")
        self.assertEqual(data[0].final, (198.0, -69.0))

    def test_overlap_selection(self):
        data = [example(i) for i in range(4)]
        for w, h in ((410, 240), (650, 520), (1024, 800)):
            m = g.Map(w, h)
            self.assertGreater(m.at([60.0, 0])[1], m.at([360.0, 0])[1])
            self.assertLess(m.at([210.0, 210.0])[0], m.at([210.0, -210.0])[0])
            self.assertAlmostEqual(math.dist(m.at([60.0, 0]), m.at([360.0, 0])), m.scale * 300)
            point = m.at(data[0].goal)
            self.assertEqual([m.hit(data, point, "goal", i) for i in range(6)], [0, 1, 2, 3, 0, 1])
            self.assertIsNone(m.hit(data, (0.0, 0.0)))
            self.assertIsNone(m.hit([], point))

    def test_not_every_experiment_is_compatible(self):
        for name in (
            "demo-20261220-050346-84ce",
            "tempo-slots-demo-20261220-050346-009a",
            "demo-eye-20261220-050346-3d9081",
        ):
            self.assertTrue(g.DEMOS.fullmatch(name))
        for name in ("direct-demo-20261220-050346-84ce", "../final-loop", "demo-horizon-x/../y"):
            self.assertFalse(g.DEMOS.fullmatch(name))
        with self.assertRaises(ValueError):
            g.load(g.Series("../final-loop", "bad", "bad", 1))

    def test_corrupted_status(self):
        with self.assertRaises(ValueError):
            g.make_entry(
                0,
                dict(id="ok", goal=[0.14, 0.05]),
                dict(
                    id="ok",
                    outcome="full",
                    initial=[0.0] * 9 + [1.0] + [0.0] * 11,
                    full=True,
                    success=True,
                    returned=False,
                    completed=True,
                ),
                {"ok.npz"},
            )
        with self.assertRaises(ValueError):
            g.xy([0.0, float("nan")])


class LocalLogs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = {
            s.name: s
            for s in g.discover()
            if (g.OUT / s.name / "episodes.jsonl").stat().st_size <= 3 * 2**20
        }
        if not cls.catalog:
            raise unittest.SkipTest("Нет коротких локальных журналов")

    def test_local_counts_and_reader(self):
        from simv4_review import read_record

        for name, info in self.catalog.items():
            with self.subTest(series=name):
                rows = g.load(info)
                c = g.summary(rows)
                self.assertEqual(c["miss"] + c["partial"] + c["full"], info.size)
                self.assertEqual(c["empty"] + c["missing"] + c["ready"], info.size)
                first = next(
                    (r for r in rows if r.ready and r.status == "miss"),
                    next((r for r in rows if r.ready), None),
                )
                if first:
                    record = read_record(name, str(first.index))
                    self.assertEqual(first.uid, record.case["id"])
                    self.assertEqual(first.seconds, record.n / g.HZ)
                    self.assertLess(math.dist(record.centers[0], first.start), 2.0)
                    self.assertLess(math.dist(1000 * record.goal, first.goal), 1.0e-6)

    def test_metadata_validation_and_reduced_copy(self):
        info = next(iter(self.catalog.values()))
        with self.assertRaises(ValueError):
            g.load(replace(info, size=info.size + 1))
        read = g.small

        def damaged(path, limit):
            b = read(path, limit)
            if path.name == "result.json":
                return json.dumps(dict(json.loads(b), rows_sha256="invalid")).encode()
            return b

        with patch.object(g, "small", damaged), self.assertRaises(ValueError):
            g.load(info)
        original = g.load(info)
        with patch.object(g.os, "scandir", return_value=nullcontext(())):
            absent = g.load(info)
        self.assertEqual([r.status for r in original], [r.status for r in absent])
        self.assertTrue(all(not r.ready for r in absent))
        self.assertFalse(g.select(absent, ready=True))


class HiddenUI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import tkinter as tk

        cls.root = tk.Tk()
        cls.root.withdraw()
        cls.root.attributes("-alpha", 0.0)
        cls.errors = []
        cls.root.report_callback_exception = lambda typ, exc, tb: cls.errors.append(repr(exc))
        cls.ui = g.Gallery(cls.root)
        cls.ui.body.pack_forget()
        cls.available = {s.name: s for s in cls.ui.catalog}
        if not cls.available:
            cls.ui.close()
            raise unittest.SkipTest("Нет локальных журналов")

    @classmethod
    def tearDownClass(cls):
        cls.ui.close()

    def setUp(self):
        self.assertEqual(self.root.state(), "withdrawn")
        self.assertEqual(self.root.winfo_viewable(), 0)

    def tearDown(self):
        self.assertFalse(self.errors)
        self.assertEqual(self.root.state(), "withdrawn")
        self.assertEqual(self.root.winfo_viewable(), 0)

    def wait_loaded(self):
        stop = time.monotonic() + 8
        while self.ui.work is not None and time.monotonic() < stop:
            self.root.update()
        self.assertIsNone(self.ui.work)
        self.assertTrue(self.ui.rows, self.ui.hint.cget("text"))

    def open_series(self, name):
        if name not in self.available:
            self.skipTest(f"{name} отсутствует")
        self.ui.mode.set(self.available[name].family)
        self.ui.family(name)
        self.wait_loaded()

    def layout(self, w, h):
        # Создаём дочерние дескрипторы виджетов без показа окна на рабочем столе.
        self.ui.body.place(x=15, y=10, width=w - 30, height=h - 20)
        self.root.update_idletasks()

        def configure(widget):
            widget.winfo_id()
            children = widget.winfo_children()
            if children:
                widget.event_generate(
                    "<Configure>", width=widget.winfo_width(), height=widget.winfo_height()
                )
                self.root.update_idletasks()
                for item in children:
                    configure(item)

        configure(self.ui.body)
        self.root.update()
        self.ui.draw()
        self.assertFalse(self.root.winfo_viewable())

    def test_hidden_geometry(self):
        self.open_series("live-final-edge")
        for w, h in ((810, 560), (960, 665), (1150, 810), (1920, 1080)):
            self.layout(w, h)
            c = self.ui.canvas
            self.assertGreater(c.winfo_width(), 380)
            self.assertGreater(c.winfo_height(), 200)
            self.assertGreater(self.ui.tree.winfo_height(), 180)
            self.assertGreater(len(c.find_all()), len(self.ui.shown))
            self.assertGreater(len(c.find_withtag("selected")), 4)
            lo_x, lo_y, hi_x, hi_y = c.bbox("all")
            self.assertGreaterEqual(min(lo_x, lo_y), 0)
            self.assertLessEqual(hi_x, c.winfo_width())
            self.assertLessEqual(hi_y, c.winfo_height())
            for widget in [
                self.ui.details,
                self.ui.coords,
                self.ui.watch_button,
                *self.ui.buttons.values(),
                self.ui.legend,
            ]:
                # Копирование в новый Font округляет пиксели до типографских пунктов.
                width = self.root.tk.call(
                    "font", "measure", widget.cget("font"), widget.cget("text")
                )
                self.assertGreaterEqual(widget.winfo_width(), width, (widget.cget("text"), w, h))

    def test_number_misses_and_review_routing(self):
        self.open_series("live-final-edge")
        ui = self.ui
        ui.apply("miss")
        misses = [j for j, r in enumerate(ui.rows) if r.status == "miss"]
        self.assertEqual([e.index for e in ui.shown], misses)
        if misses and ui.current.ready:
            with patch("simv4_review.open_review", return_value=None) as opened:
                ui.watch()
            opened.assert_called_once_with("live-final-edge", str(misses[0]), parent=self.root)
        ui.number.set("0")
        ui.jump()
        self.root.update()
        self.assertEqual(ui.current.index, 0)
        ui.number.set(str(len(ui.rows)))
        ui.jump()
        self.assertEqual(ui.current.index, 0)
        ui.apply("all")
        ui.retry_check.invoke()
        self.assertEqual([r.index for r in ui.shown], [r.index for r in ui.rows if r.scans > 1])

    def test_unavailable_disables_player(self):
        self.open_series("final-loop")
        ui = self.ui
        ui.rows = [replace(r, availability="missing") for r in ui.rows]
        ui.apply()
        self.assertEqual(str(ui.watch_button["state"]), "disabled")
        with patch("simv4_review.open_review") as opened:
            ui.watch()
        opened.assert_not_called()
        self.assertIn("архив", ui.hint.cget("text"))
        ui.local_check.invoke()
        self.assertIsNone(ui.current)
        self.assertEqual(ui.shown, [])

    def test_mouse_on_coincident_goals(self):
        self.open_series("final-fixed")
        self.layout(900, 650)
        self.ui.switch("goal")
        x, y = self.ui.projection.at(self.ui.rows[0].goal)
        self.ui.click(SimpleNamespace(x=x, y=y))
        self.assertEqual(self.ui.current.index, 0)
        self.ui.click(SimpleNamespace(x=x, y=y))
        self.assertEqual(self.ui.current.index, 1)
        self.ui.switch("start")
        p = self.ui.projection.at(self.ui.rows[3].start)
        self.ui.click(SimpleNamespace(x=p[0], y=p[1]))
        self.assertEqual(self.ui.current.index, 3)
        self.ui.move(1)
        self.assertEqual(self.ui.current.index, 4)

    def test_shared_case_id_and_cancel(self):
        self.open_series("tempo-slots-pilot")
        self.ui.pick(1)
        uid = self.ui.current.uid
        self.open_series("tempo-slots-points-pilot")
        self.assertEqual(uid, self.ui.current.uid)
        self.ui.choose()
        self.assertIsNotNone(self.ui.work)
        self.ui.refresh()
        self.wait_loaded()
        self.assertEqual(self.ui.series.name, "tempo-slots-points-pilot")


if __name__ == "__main__":
    unittest.main()
