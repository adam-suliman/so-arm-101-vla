"""Run the actual episode, observation, Observer and CAP checks on scripted input.

No stand, device, RPC client, agent, simulator, detector or solver is loaded.
File exchanges and STOP are confined to one TemporaryDirectory per test.
"""

from contextlib import ExitStack, redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase, mock

import cv2
import numpy as np

from bench_cap import contract


HERE = Path(__file__).resolve().parents[1] / "real"
VIEW = np.array([-10.0, 4.0, -5.0, 86.0, 0.0, 30.0])
START = np.array([-14.0, -10.0, 3.0, 93.0, 0.0, 30.0])
RETREAT = np.array([31.0, 29.0, -26.0, 97.0, 37.0, 42.0])


def forbidden(*args, **kwargs):
    raise AssertionError("This test does not permit external I/O")


def insist(ok, message):
    if not ok:
        raise RuntimeError(message)


def save(path, data):
    path.write_text(json.dumps(data, allow_nan=False, ensure_ascii=False), encoding="utf8")


def read(path):
    return json.loads(path.read_bytes())


def load(name, file):
    """Private copies of controller modules, with imports already isolated."""
    spec = importlib.util.spec_from_file_location(name, file)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class Inputs:
    """Scripted wrist pixels and six readings. No dynamics or real-time waits."""

    def __init__(self):
        self.time = 100.0
        self.index = 0
        self.q = START.copy()
        self.scanned = self.released = False
        self.marker_shift = 0

    def sleep(self, duration):
        self.time += duration

    def get(self, field=None, *args):
        if field == "Present_Load":
            return np.array([0.0, 25.0, 20.0, 0.0, 0.0, 8.0])
        if field not in (None, "Goal_Position"):
            raise AssertionError(field)
        return self.q.copy()

    def inspect(self):
        return np.full(6, 35.0), np.full(6, 11.9)

    @property
    def sample(self):
        self.index += 1
        self.time += 0.033
        image = np.full((480, 640, 3), 25, np.uint8)
        if self.scanned:
            u = 440 + self.marker_shift
            image[160:321, u - 80 : u + 81] = 254
        x = 440 if self.released else 160
        image[202:278, x - 20 : x + 20] = 220
        image[222:258, x - 20 : x + 20] = (248, 165, 100)
        image[0, 0] = self.index % 256
        return self.index, self.time, image

    @staticmethod
    def detect(_, image):
        y, x = np.nonzero((image[:, :, 0] > 240) & (image[:, :, 2] == 100))
        return dict(
            boxes=[[int(x.min()), int(y.min()) - 20, int(x.max()) + 1, int(y.max()) + 21, 0.98, 0]]
        )

    @staticmethod
    def ground(model, pose, cam, uv, z):
        # Test projection only. The 160 pixel marker represents an 80 mm square.
        return (np.asarray(uv, float) - [440.0, 240.0]) * 0.0005 + [0.240, -0.100]


class AstraFlow(TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(redirect_stdout(io.StringIO()))
        root = Path(self.stack.enter_context(TemporaryDirectory()))
        self.root = root
        self.io = board = Inputs()
        self.actions = []
        self.packets = []
        self.selected = []
        self.stop_at = None
        self.bad_id = self.no_exit = self.force_pick = False
        self.repeat_frame = self.change_image = self.use_skill = False
        self.rejections = 0
        self.captures = []
        self.checked = []
        self.returns = []
        self.brain_calls = []

        def sample(arm, model):
            return dict(
                goal=arm.get().tolist(),
                measured=arm.get().tolist(),
                max_change=0.01,
                calibration="mock",
                min_edge_mm=95.0,
                at_view=np.allclose(arm.get(), VIEW),
            )

        def validate(model, goal, measured, cal):
            self.returns.append(goal.copy())
            np.testing.assert_allclose(goal, RETREAT)

        def home(s, folder):
            self.assertTrue(s.win.held())
            self.actions.append("home")
            board.q = VIEW.copy()

        def move(s, dest):
            self.assertTrue(s.win.held())
            self.actions.append("scan")
            board.scanned = True
            board.q = np.rad2deg(dest)

        def decide(phase, *, safe, free, **kwargs):
            self.assertTrue(safe and free)
            self.brain_calls.append(phase)
            return {"start": "observe", "released": "verify", "home": "return_view"}[phase]

        def no_recovery(*args):
            raise ValueError("No interrupted movement in this test")

        outer = (17.0, -13.0, 5.0, 88.0, 0.0, 30.0)
        fake = NS(
            Camera=forbidden,
            Follower=forbidden,
            SO101Kinematics=forbidden,
            JOINTS=["pan", "lift", "elbow", "wrist", "roll", "jaw"],
            CAM=None,
            TABLE=0.72,
            IK={"drop_mm": [240.0, -100.0]},
            CELL={"goal_size_xy_m": [0.08, 0.08]},
            VIEWS=[(-28.0, -9.0, 1.0, 89.0, 0.0, 30.0), outer],
            OUTER=[outer],
            geom=np.deg2rad,
            act=np.rad2deg,
            rad=np.deg2rad,
            insist=insist,
            pose_check=mock.Mock(),
            edges=lambda *_: np.array([[0.0, 0.0, 0.095]]),
            mat_center_ok=lambda xy: True,
            at_goal=lambda xy: False,
            detect=board.detect,
            ground=board.ground,
            observe=self.observe,
            move=move,
            survey=lambda *x: ([], [1]),
            capture=self.capture,
            play=self.play,
            begin_once=mock.Mock(),
        )
        stand = NS(
            ARM=root,
            RUNS=root,
            DATA=root,
            HERE=root,
            a=fake,
            cv2=cv2,
            np=np,
            pilot=NS(check_view_links=mock.Mock(), verify_start=self.verify_start),
            at_view=lambda goal, measured: np.allclose(measured, VIEW),
            uid=forbidden,
            json=json,
            read=read,
            save=save,
            sample=sample,
        )
        # Install all device and executable boundaries before importing the real control flow.
        self.stack.enter_context(mock.patch.object(cv2, "VideoCapture", forbidden))
        self.stack.enter_context(mock.patch("subprocess.Popen", forbidden))
        session = NS(
            instance_id=forbidden,
            SID=None,
            MODEL="offline",
            PROFILE_ID="offline",
            PROFILE_LABEL="offline",
            OBSERVER_PROFILE={},
            reasoning_args=forbidden,
            profile_for=lambda *_: dict(model="offline"),
        )
        self.stack.enter_context(
            mock.patch.dict(
                sys.modules,
                {
                    "stand": stand,
                    "session": session,
                    "real.session": session,
                    "brain": NS(Brain=forbidden, Grip=forbidden, APPROVED="stub"),
                    "home": NS(
                        Console=object, countdown=mock.Mock(), go_view=home, validate=validate
                    ),
                    "vision": NS(yolo=lambda *_: (object(), "no-model")),
                    "experience": NS(
                        CAMERA_GAPS=(),
                        VIEW_ERROR="not ready",
                        learned=lambda *_: None,
                        previous_scan=lambda *_: None,
                        last_scan=forbidden,
                        matches_scan=forbidden,
                    ),
                    "return_after_scan": NS(prepare=no_recovery),
                    "bench_cap.host": NS(attach=forbidden, station=forbidden),
                    "native_cap.gateway": NS(
                        CapProgramCatalog=object,
                        CapProgramDefinition=forbidden,
                        LoadedCapProgram=forbidden,
                        LocalSession=forbidden,
                        LiveAgentSession=forbidden,
                        ToolRegistry=forbidden,
                        camera_data=forbidden,
                        uvicorn=None,
                    ),
                },
            )
        )
        load("discovery", HERE / "discovery.py")
        self.skills = load("skills", HERE / "skills.py")
        ob = load("observer", HERE / "observer.py")
        system = load("system2", HERE / "system2.py")
        sys.modules["real.system2"] = system
        planner = load("_offline_planner", HERE.parent / "bench_cap/planner.py")
        local = load("_offline_advisor", HERE.parent / "bench_cap/server.py")
        self.run_module = run = load("_offline_run", HERE / "run.py")
        support = load("nv_support", HERE / "nv_support.py")
        for module in (run, ob, system, support):
            module.perf_counter = lambda: board.time
            module.sleep = board.sleep
        # Pump the observer queue synchronously in play() so tests have no scheduling race.
        ob.Thread = lambda **kw: NS(
            start=lambda: None, join=lambda timeout: None, is_alive=lambda: False
        )
        args = NS(area="visible", nv_session=True, overhead=None, grana_port=None)
        observer = ob.Observer(self.stack, root, args)
        boss = planner.Planner(root, "offline", task="test", observer=observer)
        # Do not enter the live planner context. The request, serialization,
        # proposal match, guards and System2.decide remain production code.
        boss.folder.mkdir()
        (boss.folder / "events.jsonl").touch()
        self.advisor = local.Advisor(boss.folder)
        boss.proc = NS(poll=lambda: None, wait=lambda timeout: 0, returncode=0)
        boss.worker = NS(join=lambda timeout: None)
        self.wait = boss._wait
        boss._wait = self.exchange
        save(root / "manifest.json", dict(pickup_area="visible"))
        win = NS(
            held=lambda: not (root / "STOP").exists(),
            show=mock.Mock(),
            reset_grip=mock.Mock(),
            deadline=board.time + 120,
            lock_area=lambda: "visible",
            lower_signal=False,
        )
        self.s = NS(
            root=root,
            n=0,
            win=win,
            arm=board,
            cam=board,
            cal={},
            m=object(),
            proc=object(),
            label="offline",
            sha="stub",
            brain=NS(decide=decide),
            area="visible",
            observer=observer,
            auto_once=True,
            s2=boss,
            segment=1,
            pause_planner=forbidden,
            nv_session=True,
        )
        self.s.log = lambda event, **kw: run.write_event(self.s, event, **kw)

    def observe(self, model, arm, cam, proc, folder, win, label, sha):
        i, _, image = cam.sample
        boxes = self.io.detect(proc, image)["boxes"]
        row = dict(index=i - 1 if self.repeat_frame else i, boxes=boxes, state=arm.get().tolist())
        save(folder / "detections.json", dict(reason="ok", history=[row]))
        self.assertTrue(cv2.imwrite(str(folder / "detected.png"), image))
        return dict(xy=[0.100, -0.100]), None

    def capture(self, model, goal, obs, cal, *, area):
        self.assertEqual(area, "visible")
        self.captures.append(self.io.index)
        ph = [("retreat", np.deg2rad(RETREAT), 1, 1)]
        return ph, [1, 2, 3], ([] if self.no_exit else [4]), dict(approach="vertical")

    def verify_start(self, model, measured, frame, obs):
        self.checked.append(self.io.index)
        self.assertGreater(self.checked[-1], self.captures[-1])
        if len(self.checked) <= self.rejections:
            raise ValueError("scripted stale silhouette")

    def play(self, s, stage, goal, phases, path, obs, exit_path, opts):
        self.assertEqual((stage, path, exit_path), ("pick", [1, 2, 3], [4]))
        self.assertTrue(s.win.held())
        self.assertEqual(len(self.captures), len(self.checked))
        self.actions.append("pick")
        folder = self.root / "pick-once"
        folder.mkdir()  # Any duplicate call fails.
        for phase in ("lift", "transfer", "release"):
            sample = self.io.sample
            s.observer.motion(phase, 16.0, 11.0, sample)
            s.observer.trace.process(*s.observer.pending.popleft())
            self.assertTrue(cv2.imwrite(str(folder / f"end-{phase}.png"), sample[2]))
        self.io.q = RETREAT.copy()
        self.io.released = True
        return folder, "complete"

    def exchange(self, name, start, guard):
        """Supply only the file messages that would be produced by the MCP client."""
        boss = self.s.s2
        index = boss.index + 1
        args = {}
        picked = None
        if name == "cap_step":
            state, _ = contract.snapshot(boss.folder, index - 1)
            choices = contract.choices(state)
            self.assertEqual(
                state["nv_menu"],
                {"cap_program_" + k: dict(action=a, view=v) for k, (a, v) in choices.items()},
            )
            self.packets.append(state)
            if state["phase"] == "search":
                picked = (
                    "pick"
                    if ("pick" in choices or self.force_pick and self.io.scanned)
                    else "scan_0"
                )
                if self.use_skill:
                    picked = "skill"
            else:
                picked = {"start": "observe", "verify": "return_view"}[state["phase"]]
            # Retransmission must be idempotent, and cannot switch the program.
            args = self.advisor.propose_so101(picked)
            self.assertEqual(args, self.advisor.propose_so101(picked))
            if len(choices) > 1:
                other = next(k for k in choices if k != picked)
                with self.assertRaisesRegex(ValueError, "different proposal"):
                    self.advisor.propose_so101(other)
            self.selected.append(picked)
            self.assertEqual(self.advisor.count, len(self.selected))
            if self.bad_id and picked == "pick":
                args["observation"] = self.packets[-2]["observation"]
            if self.change_image and picked == "pick":
                (boss.folder / f"{index - 1:03}-0.jpg").write_bytes(b"corrupted temporary fixture")
            args.update(
                reason="synthetic", overlap="partial" if picked == "return_view" else "unknown"
            )
        else:
            self.assertEqual(name, "cap_observe")
        save(boss.folder / f"{index:03}.req", dict(tool=name, args=args))
        result = self.wait(name, start, guard)
        if picked and picked == self.stop_at:
            (self.root / "STOP").touch()  # STOP between the step request and local authorization.
        return result

    def episode(self):
        with ExitStack() as stack:
            stack.push(self.s.s2)  # Test terminal cleanup without ever running __enter__.
            return self.run_module.episode(self.s, actuate=True)

    def assert_closed_once(self, interrupted):
        folder = self.s.s2.folder
        self.assertTrue((folder / "closed").exists())
        self.assertEqual(read(folder / "meta.json")["interrupted"], interrupted)
        ends = [read(p) for p in folder.glob("*.reply") if read(p).get("end")]
        self.assertEqual(len(ends), 1)
        self.assertEqual(ends[0]["interrupted"], interrupted)
        with self.assertRaises(ValueError):
            self.advisor.propose_so101(self.selected[-1])

    def test_observer_episode(self):
        self.assertEqual(self.episode(), "released")
        self.assertEqual(self.selected, ["observe", "scan_0", "pick", "return_view"])
        self.assertEqual(self.actions, ["scan", "pick", "home"])
        start, first, ready, release = self.packets
        self.assertEqual(start["phase"], "start")
        self.assertTrue(first["sightings"]["rabbit"]["confirmed"])
        self.assertIsNone(first["sightings"]["square"])
        self.assertNotIn("pick", first["allowed"])
        self.assertEqual(ready["plan"], dict(ticks=3, approach="vertical"))
        self.assertTrue(ready["search"]["ik"] and ready["sightings"]["drop_confirmed"])
        self.assertEqual(ready["sightings"]["square"]["center_mm"], [240.0, -100.0])
        self.assertEqual(len(self.captures), 1)
        self.assertEqual(len(self.returns), 1)
        self.assertEqual(self.brain_calls, ["released", "home"])
        self.assertEqual(release["allowed"], ["return_view"])
        self.assertEqual(release["_images"], 4)  # current pair, then lift and transfer
        evidence = release["observer"]
        self.assertEqual([r["history"] for r in evidence["extra_images"]], ["lift", "transfer"])
        self.assertTrue(evidence["placement"]["stable"])
        self.assertEqual(evidence["placement"]["center"], "inside")
        self.assertEqual(evidence["placement"]["overlap"], "unknown")
        relative = evidence["placement"]["relative_release"]
        self.assertTrue(relative["available"])
        self.assertFalse(relative["footprint_verified"])
        self.assertEqual(read(self.root / "observer/placement.json")["overlap"], "partial")
        self.assertEqual(len({p["observation"] for p in self.packets}), 4)
        self.assertEqual(len(self.s.s2.decisions.read_bytes().splitlines()), 4)
        np.testing.assert_array_equal(self.io.q, VIEW)
        self.assert_closed_once(False)

    def test_initial_view_and_learned_menu(self):
        self.io.q = VIEW.copy()
        self.use_skill = True

        def propose(state, views):
            op, idx = ("pick", -1) if state["ik"] else ("scan", views[0]["id"])
            return dict(action=op, view=idx)

        skill = NS(sha="stub", propose=propose)
        with mock.patch.object(self.skills, "champion", return_value=skill) as champion:
            self.assertEqual(self.episode(), "released")
        champion.assert_called_once_with("visible", self.root, self.root / "observer/skills")
        self.assertEqual(self.selected, ["skill", "skill", "return_view"])
        self.assertEqual(self.actions, ["scan", "pick", "home"])
        self.assertEqual(self.brain_calls, ["start", "released", "home"])
        self.run_module.a.begin_once.assert_called_once()
        self.assert_closed_once(False)

    def test_stop_before_pick(self):
        self.stop_at = "pick"
        with self.assertRaisesRegex(RuntimeError, "Стоп"):
            self.episode()
        self.assertEqual(self.selected, ["observe", "scan_0", "pick"])
        self.assertEqual(self.actions, ["scan"])
        self.assertEqual(self.checked, [])
        self.assert_closed_once(True)

    def test_stop_before_return(self):
        self.stop_at = "return_view"
        with self.assertRaisesRegex(RuntimeError, "Стоп"):
            self.episode()
        self.assertEqual(self.actions, ["scan", "pick"])
        self.assertEqual(self.s.observer.placement["overlap"], "unknown")
        self.assert_closed_once(True)

    def test_stale_pick_confirmation(self):
        self.bad_id = True
        with self.assertRaisesRegex(ValueError, "CAP proposal differs"):
            self.episode()
        self.assertEqual(self.actions, ["scan"])
        self.assertEqual(self.checked, [])
        self.assert_closed_once(True)

    def test_changed_wrist_after_selection(self):
        self.change_image = True
        with self.assertRaisesRegex(ValueError, "CAP proposal differs"):
            self.episode()
        self.assertEqual(self.actions, ["scan"])
        self.assertEqual(self.checked, [])
        self.assert_closed_once(True)

    def test_duplicate_exposure_cannot_confirm_marker(self):
        self.repeat_frame = self.force_pick = True
        with self.assertRaisesRegex(ValueError, "Choose one"):
            self.episode()
        self.assertIsNone(self.packets[-1]["sightings"]["square"])
        self.assertNotIn("pick", self.packets[-1]["allowed"])
        self.assertEqual(self.captures, [])
        self.assertEqual(self.actions, ["scan"])

    def test_displaced_marker_does_not_authorize_pick(self):
        self.io.marker_shift = -110
        self.force_pick = True
        with self.assertRaisesRegex(ValueError, "Choose one"):
            self.episode()
        self.assertFalse(self.packets[-1]["sightings"]["square"]["covers_drop"])
        self.assertNotIn("pick", self.packets[-1]["allowed"])
        self.assertEqual(self.captures, [])
        self.assertEqual(self.actions, ["scan"])

    def test_missing_exit_path_does_not_authorize_pick(self):
        self.no_exit = self.force_pick = True
        with self.assertRaisesRegex(ValueError, "Choose one"):
            self.episode()
        self.assertTrue(self.packets[-1]["sightings"]["drop_confirmed"])
        self.assertFalse(self.packets[-1]["search"]["ik"])
        self.assertNotIn("plan", self.packets[-1])
        self.assertEqual(self.actions, ["scan"])

    def test_discarded_plan_requires_new_observation_and_never_plays_twice(self):
        self.rejections = 1
        self.assertEqual(self.episode(), "released")
        self.assertEqual(self.selected, ["observe", "scan_0", "pick", "pick", "return_view"])
        self.assertLess(self.checked[0], self.captures[1])
        self.assertNotEqual(self.packets[2]["observation"], self.packets[3]["observation"])
        self.assertTrue(self.packets[3]["search"]["rejected"])
        self.assertEqual(self.actions, ["scan", "pick", "home"])

    def test_second_failed_fresh_check_never_plays(self):
        self.rejections = 2
        with self.assertRaisesRegex(ValueError, "stale silhouette"):
            self.episode()
        self.assertEqual(len(self.checked), 2)
        self.assertEqual(self.actions, ["scan"])
        self.assert_closed_once(True)
