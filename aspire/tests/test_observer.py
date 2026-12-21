"""Offline contract and integration tests. No camera, port, or paid model calls."""

from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from time import perf_counter, sleep
from types import SimpleNamespace
from unittest import TestCase, mock
import json
import struct

from session import PROFILE_KEY
import grana_live
import observer
import run
import system2
from stand import np, read


class Contracts(TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(TemporaryDirectory()))
        self.image = np.full((480, 640, 3), 240, np.uint8)
        self.image[150:200, 100:250] = [240, 160, 100]
        self.stamps = [(20 + i, i * 0.37) for i in range(4)]

    def test_profile(self):
        with mock.patch.object(system2.shutil, "which", return_value="codex.exe"):
            old = system2.command(self.root)
            new = system2.command(self.root, observer=True)
        self.assertIn('model_reasoning_effort="low"', old)
        self.assertNotIn('service_tier="priority"', old)
        model, effort, tier = {
            "sol": ("gpt-6.2-sol", "low", "ultrafast"),
            "astra": ("gpt-6.3-astra", "max", "priority"),
        }[PROFILE_KEY]
        self.assertEqual(new[new.index("-m") + 1], model)
        self.assertIn(f'model_reasoning_effort="{effort}"', new)
        self.assertIn(f'service_tier="{tier}"', new)
        self.assertIn("--observer", " ".join(new))

    def test_goal_geometry(self):
        square = dict(covers_drop=True, center_mm=[244, -100])

        def center(points, stamps=None, sq=square):
            return observer.estimate(points, stamps or self.stamps, sq)["center"]

        self.assertEqual(center([[244, -100]] * 4), "inside")
        self.assertEqual(center([[305, -100]] * 4), "outside")
        self.assertEqual(center([[282, -100]] * 4), "unknown")
        self.assertEqual(center([[244, -100]] * 4, sq=None), "unknown")
        self.assertEqual(center([[244, -100]] * 3 + [[263, -100]]), "unknown")
        self.assertEqual(center([[244, -100]] * 4, [(2, 0.37 * i) for i in range(4)]), "unknown")
        self.assertEqual(center([[244, -100]] * 3 + [None]), "unknown")

    def test_telemetry_and_no_false_drop(self):
        boxes = [[100, 100, 250, 250, 0.9, 0]]
        trace = observer.Trace(self.root, lambda image: boxes)
        trace.process("lift", 17.0, 6.0, (1, 1.0, self.image))
        self.assertEqual(trace.latest["status"], "held_evidence")
        boxes.clear()
        for i in (2, 3):
            trace.process("transfer", 17.0, 6.0, (i, i * 0.1, self.image))
        self.assertFalse(trace.summary["events"])
        trace.process("transfer", 17.0, 6.0, (4, 0.4, self.image))
        self.assertEqual(trace.summary["events"][0]["alert"], "lost_sight")
        self.assertIsNone(trace.summary["placement"]["stable"])

    def test_latest_frame_only_and_stale_frames(self):
        args = SimpleNamespace(area="visible", overhead=None, grana_port=None)
        stack = self.stack.enter_context(ExitStack())
        with (
            mock.patch("vision.yolo", return_value=(mock.Mock(), "fake")),
            mock.patch("observer.Thread.start"),
        ):
            ob = observer.Observer(stack, self.root, args)
        t = perf_counter()
        ob.motion("lift", 18.0, 15.0, (1, t - 1, self.image))
        self.assertFalse(ob.pending)
        for i in (2, 3):
            ob.motion(str(i), 18.0, 15.0, (i, perf_counter(), self.image))
        self.assertEqual(len(ob.pending), 1)
        self.assertEqual(ob.pending[0][3][0], 3)
        ob.worker = mock.Mock()
        ob.worker.is_alive.return_value = False

    def test_verdict_cannot_grant_motion(self):
        ob = mock.Mock()
        ctrl = system2.System2(self.root, "contract", observer=ob)
        ctrl.folder.mkdir()
        ctrl.accepted = 2.0
        state = dict(
            observation="valid", phase="verify", result="released", allowed=["return_view"]
        )
        ob.enrich.return_value = (state, [])
        reply = dict(observation="valid", reason="видно", action="pick", overlap="partial", view=-1)
        ctrl.request = mock.Mock(return_value=(reply, state, 1.0))
        with self.assertRaises(RuntimeError):
            ctrl.decide(state, [])
        ob.verdict.assert_not_called()
        reply.update(action="return_view")
        self.assertEqual(ctrl.decide(state, []), ("return_view", -1))
        ob.verdict.assert_called_once_with("partial", "видно")

    def test_observer_plan_never_arms(self):
        import vision

        for module in (run.a, run.pilot):
            self.stack.enter_context(mock.patch.object(module, "OUT", self.root))
        self.stack.enter_context(mock.patch.object(run, "RUNS", self.root))
        for attr in ("Camera", "Follower"):
            self.stack.enter_context(mock.patch.object(run.a, attr))
        self.stack.enter_context(mock.patch.object(run, "yolo", return_value=(None, "test")))
        self.stack.enter_context(mock.patch.object(vision, "yolo", return_value=(None, "test")))
        self.stack.enter_context(mock.patch.object(run, "at_view", return_value=True))
        self.stack.enter_context(mock.patch("bench_cap.planner.Planner"))
        self.stack.enter_context(mock.patch.object(run, "instance_id", return_value="test"))
        self.stack.enter_context(mock.patch.object(run.a, "SO101Kinematics"))
        perform = self.stack.enter_context(
            mock.patch.object(run, "episode", return_value="dry_observe")
        )
        with mock.patch("sys.argv", ["run.py", "--plan"]):
            run.main()
        state, actuate = perform.call_args.args
        self.assertFalse(actuate)
        self.assertEqual(read(state.root / "manifest.json")["pipeline"], "observer")
        self.assertEqual(read(state.root / "observer/summary.json")["samples"], 0)

    def test_grana_live_loopback(self):
        if not grana_live.GRANA.is_dir():
            self.skipTest("Grana checkout unavailable")
        captured = []

        class Server(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def send(self, **data):
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps(dict(schema="grana.inference.v1", **data)).encode())

            def do_GET(self):
                self.send(ready=True, prediction_frames=dict(last=7), views=["wrist"])

            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                magic, version, n = struct.unpack_from("<4sII", body)
                header = json.loads(body[12 : 12 + n])
                captured.append((magic, version, header, body[12 + n : 15 + n]))
                prediction = dict(
                    slot=7,
                    frame_index=header["frame_indices"][-1],
                    stage_id=3,
                    progress=dict(D=0.61),
                )
                self.send(
                    request_id=header["request_id"], result=dict(selected_prediction=prediction)
                )

        server = self.stack.enter_context(HTTPServer(("127.0.0.1", 0), Server))
        Thread(target=server.serve_forever, daemon=True).start()
        self.stack.callback(server.shutdown)
        grana = grana_live.Grana(server.server_port, "test", self.root)
        self.stack.callback(grana.close)
        for i in range(8):
            grana.feed(i, i * 0.15, np.array([[[10, 20, 30]]], np.uint8), None)
        for _ in range(100):
            if grana.latest:
                break
            sleep(0.02)
        self.assertEqual(grana.latest["progress_D"], 0.61)
        magic, version, header, pixel = captured[0]
        self.assertEqual((magic, version, pixel), (b"GRNB", 1, bytes([30, 20, 10])))
        self.assertEqual(header["prediction_frame"], "last")
        self.assertEqual(header["frame_indices"], list(range(8)))
        self.assertEqual(header["roles"], ["C", "D"])
