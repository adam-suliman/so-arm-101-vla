"""System 2 contract checks. No CLI, actual camera, or serial device."""

import io
from contextlib import redirect_stderr, redirect_stdout, ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import unittest
from unittest.mock import Mock, patch

import curriculum as env
import skills
import system2
from stand import np, save


class Contract(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(TemporaryDirectory()))
        stack.enter_context(redirect_stdout(io.StringIO()))
        stack.enter_context(redirect_stderr(io.StringIO()))
        self.state = dict(
            phase="search",
            observation="one",
            allowed=["scan", "skill"],
            views=[dict(id=6)],
            skill=dict(action="scan", view=6),
        )
        self.request = dict(observation="one", action="skill", view=-1, reason="Край кадра")

    def test_no_replay_or_unlisted_motion(self):
        self.assertEqual(system2.validate_step(self.state, self.request), ("scan", 6))
        for extra in [
            dict(observation="old"),
            dict(action="stop"),
            dict(action="pick"),
            dict(action="scan", view=7),
            dict(view=6),
            dict(view=True),
            dict(view=1.5),
            dict(inject=1),
            dict(reason=""),
        ]:
            with self.assertRaises(RuntimeError):
                system2.validate_step(self.state, dict(self.request, **extra))
        with self.assertRaises(RuntimeError):
            system2.validate_step(
                dict(self.state, skill=dict(action="pick", view=-1)), self.request
            )

    def test_motion_is_asynchronous_and_only_once(self):
        s2 = system2.System2(self.root, "offline")
        s2.pending, s2.flight, s2.accepted = 2, "pick", perf_counter()
        now = perf_counter()
        for phase in ("close", "descend", "align"):
            s2.motion(phase, now, (2, now, None))
        self.assertTrue(s2.frames.empty())
        s2.motion("lift", now, (3, now - 0.5, None))
        self.assertTrue(s2.frames.empty())
        for phase in ("lift", "transfer"):
            s2.motion(phase, now, (4, now, None))
        self.assertEqual(s2.frames.get_nowait()[:2], (2, "lift"))
        self.assertTrue(s2.frames.empty())

    def test_no_implicit_step_after_cli_exit_or_timeout(self):
        s2 = system2.System2(self.root, "offline")
        s2.folder.mkdir()
        s2.proc = Mock()
        s2.proc.poll.return_value = None
        with self.assertRaises(TimeoutError):
            s2._wait("cap_step", perf_counter() - 56, lambda: None)
        s2.proc.poll.return_value = 1
        with self.assertRaisesRegex(RuntimeError, "CLI"):
            s2.decide(self.state, [])
        self.assertIsNone(s2.pending)

    def test_guard_stop(self):
        s = Mock(auto_once=True, n=1)
        s.s2.waited = 0.0
        s.arm.get.return_value = np.zeros(6)
        s.win.held.side_effect = InterruptedError("ESC")
        with self.assertRaises(InterruptedError):
            system2.online(s, self.state)
        s.s2.decide.assert_not_called()

    def test_freshness_and_pose_guard(self):
        class Camera:
            @property
            def sample(self):
                return 5, perf_counter(), None

        s = Mock(auto_once=False, n=1, cam=Camera())
        s.arm.inspect.return_value = ([36] * 6, [12] * 6)
        s.arm.get.return_value = np.zeros(6)
        s.s2.decide.return_value = ("scan", 6)
        with patch("stand.RUNS", self.root):
            with self.assertRaisesRegex(RuntimeError, "свежего"):
                system2.online(s, self.state)
            telemetry = s.s2.decide.call_args.args[0]["telemetry"]
            self.assertEqual(telemetry["order"][2], "elbow_flex")
            self.assertEqual(telemetry["temperature_c"], [36] * 6)
            self.assertEqual(telemetry["load_raw"], [0] * 6)
            s.arm.get.side_effect = [np.zeros(6), np.zeros(6), np.zeros(6), np.ones(6)]
            with self.assertRaisesRegex(RuntimeError, "изменилась"):
                system2.online(s, self.state)


class Programs(unittest.TestCase):
    def test_arbitrary_executable_input_blocked(self):
        for code in [
            "import os",
            "while True: pass",
            'open("bad")',
            "s = sense(); v = s.__class__",
            "x = 42 ** 9999",
            "for v in views():\n for v in views(): pass",
            "s=sense();s['x']=1",
            "x=views()",
            "a='hello'*10000",
            "for v in views():\n choose('servo',1)",
        ]:
            with self.assertRaises((ValueError, SyntaxError)):
                skills.Skill("bad", code)

    def test_contract_and_split(self):
        from replay import episode

        views = episode()["steps"][1]["state"]["views"]
        with patch.object(env, "menu", return_value=views):
            env.check_contract(skills.Skill("reference", skills.BASELINE), "visible")
            self.assertRaises(
                ValueError, env.check_contract, skills.Skill("bad", "choose('pick',-1)"), "visible"
            )
        cases = env.splits(42, "visible")
        self.assertEqual(cases, env.splits(42, "visible"))
        self.assertEqual(len({tuple(r["offset_mm"]) for g in cases.values() for r in g}), 64)

    def test_persisted_registry_cannot_cross_areas_or_silently_change_code(self):
        with TemporaryDirectory() as tmp:
            library = Path(tmp)
            skill = skills.Skill("alternate", skills.BASELINE)
            save(library / "visible.json", dict(area="visible", validated=True, sha256=skill.sha))
            path = library / "programs" / (skill.sha + ".json")
            save(path, skill.record())
            self.assertIsNone(skills.champion("mat", library=library))
            self.assertEqual(skills.champion("visible", library=library).sha, skill.sha)
            save(path, dict(skill.record(), code="choose('pick',-1)"))
            with self.assertRaises(ValueError):
                skills.champion("visible", library=library)


if __name__ == "__main__":
    unittest.main()
