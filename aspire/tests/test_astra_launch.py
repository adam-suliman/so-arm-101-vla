"""No CLI, external processes or physical devices. Exercise the operator launcher."""

from contextlib import ExitStack, redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import astra


class Launch(unittest.TestCase):
    def setUp(self):
        st = ExitStack()
        self.addCleanup(st.close)
        self.root = Path(st.enter_context(TemporaryDirectory()))
        st.enter_context(redirect_stdout(io.StringIO()))
        st.enter_context(patch.object(astra, "RUNS", self.root))
        self.auth = st.enter_context(patch.object(astra, "software"))
        self.devices = st.enter_context(patch.object(astra, "devices", return_value=True))
        self.stop = st.enter_context(patch.object(astra, "interrupted", return_value=False))
        self.proof = st.enter_context(patch.object(astra, "verify_closed"))
        self.trial = st.enter_context(patch.object(astra.subprocess, "call", return_value=0))
        self.plan = st.enter_context(patch.object(astra.subprocess, "Popen"))
        self.child = self.plan.return_value.__enter__.return_value
        self.child.wait.side_effect = self.ready
        self.result = "dry_scan"
        self.bad = False

    def ready(self, timeout):
        folder = self.root / "plan-rehearsal"
        agent = folder / "system2"
        agent.mkdir(parents=True)

        def write(file, payload):
            file.write_text(json.dumps(payload), encoding="utf8")

        write(
            folder / "manifest.json",
            dict(
                source="real",
                actuate=False,
                nv_session=True,
                system2=True,
                pipeline="observer",
                pickup_area="visible",
                nv_sources=astra.signatures(),
                **astra.OBSERVER_PROFILE,
            ),
        )
        write(folder / "outcome.json", dict(result=self.result))
        write(agent / "bench-end.json", dict(direct_hardware_interface=False, proposals=1))
        write(
            agent / "meta.json",
            dict(
                exit=0, transport="nvlabs-so101-advice", interrupted=False, **astra.OBSERVER_PROFILE
            ),
        )
        write(agent / "decisions.jsonl", dict(action=self.result[4:]))
        if self.bad:
            write(folder / "failure.json", {"error": "fault"})
        return 0

    def test_only_explicit_run(self):
        self.plan.assert_not_called()
        self.trial.assert_not_called()
        astra.main(["--plan"])
        self.plan.assert_called_once()
        self.trial.assert_not_called()

    def test_mismatched_service_tier_never_reaches_trial(self):
        def wrong_tier(timeout):
            self.ready(timeout)
            path = self.root / "plan-rehearsal" / "system2" / "meta.json"
            path.write_text(json.dumps(dict(json.loads(path.read_bytes()), service_tier="default")))
            return 0

        self.child.wait.side_effect = wrong_tier
        with self.assertRaisesRegex(RuntimeError, "Профиль"):
            astra.main(["--run"])
        self.trial.assert_not_called()

    def test_dry_check_then_one_trial(self):
        self.assertEqual(astra.main(["--run"]), 0)
        self.plan.assert_called_once()
        self.assertNotIn("--run", self.plan.call_args.args[0])
        self.trial.assert_called_once()
        self.assertIn("--run", self.trial.call_args.args[0])

    def test_absent(self):
        self.devices.return_value = False
        with self.assertRaises(RuntimeError):
            astra.main(["--run"])
        self.plan.assert_not_called()
        self.trial.assert_not_called()

    def test_rejected_sensor_evidence(self):
        self.proof.side_effect = ValueError("broken receipt")
        with self.assertRaisesRegex(ValueError, "broken receipt"):
            astra.main(["--run"])
        self.trial.assert_not_called()

    def test_archive_will_never_authorize_automatic_trial(self):
        def example(timeout):
            self.ready(timeout)
            m = self.root / "plan-rehearsal" / "manifest.json"
            m.write_text(json.dumps(dict(json.loads(m.read_bytes()), source="archive")))
            return 0

        self.child.wait.side_effect = example
        with self.assertRaisesRegex(RuntimeError, "режим"):
            astra.main(["--run"])
        self.trial.assert_not_called()

    def test_preflight_fails(self):
        self.child.wait.side_effect = None
        self.child.wait.return_value = 1
        with self.assertRaises(RuntimeError):
            astra.main(["--run"])
        self.trial.assert_not_called()

    def test_missing_hold_does_not_engage_actuators(self):
        def failed(timeout):
            path = self.root / "plan-cold"
            path.mkdir()
            (path / "failure.json").write_text(
                json.dumps({"error": "Изменилось состояние удержания приводов"})
            )
            return 1

        self.child.wait.side_effect = failed
        with self.assertRaisesRegex(RuntimeError, "удержание"):
            astra.main(["--run"])
        self.plan.assert_called_once()
        self.trial.assert_not_called()

    def test_do_not_retry_if_camera_is_busy(self):
        self.ready(0)
        path = self.root / "plan-rehearsal"
        (path / "failure.json").write_text(json.dumps({"error": "Камера занята"}))
        self.assertIn("Закройте", astra.explain_preflight([path]))
        self.assertNotIn("Закройте", astra.explain_preflight([path, path]))
        self.trial.assert_not_called()

    def test_stopped_preflight(self):
        self.stop.side_effect = [False, True]
        with self.assertRaises(RuntimeError):
            astra.main(["--run"])
        self.trial.assert_not_called()

    def test_rejected_result(self):
        self.bad = True
        with self.assertRaises(RuntimeError):
            astra.main(["--run"])
        self.trial.assert_not_called()

    def test_already(self):
        self.result = "dry_already"
        astra.main(["--run"])
        self.trial.assert_not_called()

    def test_missing_state(self):
        self.child.wait.side_effect = None
        self.child.wait.return_value = 0
        with self.assertRaises(RuntimeError):
            astra.main(["--run"])
        self.trial.assert_not_called()
