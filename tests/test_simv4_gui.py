"""Геометрия и запуск расстановок в окне без Kit и доступа к USB."""

from types import SimpleNamespace
import tkinter as tk
import unittest
import numpy as np

from simv4_gui import Scene, MID, HALF, MODES, pixel, world, resolved, Panel, OUT, CLEAR


class Geometry(unittest.TestCase):
    def test_map(self):
        pts = np.array([MID, MID - HALF, MID + HALF])
        np.testing.assert_allclose(world(pixel(pts)), pts, atol=1.0e-9)
        self.assertLess(pixel(MID + HALF)[0], pixel(MID)[0])
        self.assertLess(pixel(MID + HALF)[1], pixel(MID)[1])

    def test_borders(self):
        for i in (-1, 1):
            for j in (-1, 1):
                for yaw in range(-180, 181, 5):
                    s = Scene(210 + i * 480, j * 401, yaw, 302 - i * 551, -j * 333).clamp()
                    s.checked()
                    self.assertTrue(np.all(abs([s.x, s.y] + s.shell() - MID) <= HALF))

    def test_same_as_cli(self):
        for i in (0, 1, 11, 9021, 999999):
            s = Scene.sample(i)
            for name in MODES:
                args = s.options(name)
                start = args.index("--scene") + 1
                coords = [float(v) for v in args[start : start + 5]]
                if name == CLEAR:
                    self.assertIn("--clearance", args)
                    np.testing.assert_allclose(
                        np.array(coords) - s.vector(),
                        [20.0, 20.7909, 0.0, 20.0, 20.7909],
                        rtol=0,
                        atol=1.0e-7,
                    )
                else:
                    self.assertEqual(coords, s.vector())
                self.assertEqual(int(args[args.index("--begin") + 1]), i)
                self.assertEqual("--video" in args, True)
                self.assertNotIn("--video", s.options(name, False))

    def test_paths(self):
        self.assertIsNone(resolved(str(OUT / ".." / "replay.mp4"), OUT))
        self.assertEqual(
            resolved(str(OUT / "demo-test" / "episodes.jsonl"), OUT),
            OUT.resolve() / "demo-test" / "episodes.jsonl",
        )


class EmptyWindow(unittest.TestCase):
    def setUp(self):
        try:
            self.root = tk.Tk()
        except tk.TclError as e:
            self.skipTest(str(e))
        self.root.withdraw()
        self.addCleanup(self.root.destroy)
        self.panel = Panel(self.root)
        self.root.update_idletasks()

    def test_placement(self):
        p = self.panel
        p.point(SimpleNamespace(x=1, y=10), "rabbit")
        p.point(SimpleNamespace(x=600, y=455), "goal")
        p.rotate(90)
        p.scene.checked()
        self.assertTrue(p.scene.y > 0 > p.scene.ty)
        self.assertTrue(p.scene.x > p.scene.tx)
        p.randomize()
        p.scene.checked()
        p.line("Журнал " + str(OUT / "demo-test" / "episodes.jsonl"))
        self.assertEqual(p.folder, OUT.resolve() / "demo-test")
        p.busy = True
        before = p.scene
        p.rotate(30)
        self.assertEqual(p.scene, before)

    def test_fits(self):
        self.assertLessEqual(self.root.winfo_reqwidth(), 1200)
        controls = self.panel.go.master
        h = sum(w.winfo_reqheight() for w in controls.winfo_children())
        self.assertLess(h + 110, int(controls.master.cget("height")))
