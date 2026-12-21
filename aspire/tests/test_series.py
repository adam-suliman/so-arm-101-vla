"""Exercise the launcher with fake outcomes. No CLI, camera, bus, or desktop access."""

from contextlib import ExitStack, redirect_stdout, redirect_stderr
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import MagicMock, patch
import time

import astra
import series
import live_panel


class Series(TestCase):
    def setUp(self):
        ctx = ExitStack()
        self.addCleanup(ctx.close)
        ctx.enter_context(redirect_stdout(StringIO()))
        ctx.enter_context(redirect_stderr(StringIO()))
        self.root = Path(ctx.enter_context(TemporaryDirectory()))
        for dep in (series, live_panel, astra):
            ctx.enter_context(patch.object(dep, "RUNS", self.root))
        self.latch = ctx.enter_context(
            patch.object(series, "StartupStop")
        ).return_value.__enter__.return_value
        self.watch = ctx.enter_context(patch.object(series, "watch", return_value="new_field"))
        self.show = ctx.enter_context(patch.object(live_panel, "show", return_value=False))
        self.index = 0
        self.launch = MagicMock()
        self.software = MagicMock()
        self.devices = MagicMock(return_value=True)

    def run_loop(self):
        return series.run_series(self.launch, self.software, self.devices)

    def record(self, result, **meta):
        self.index += 1
        path = self.root / f"episode-20261220T{self.index:06}"
        path.mkdir()
        m = dict(
            source="real",
            actuate=True,
            nv_session=True,
            system2=True,
            pipeline="observer",
            pickup_area="visible",
            **series.OBSERVER_PROFILE,
        )
        (path / "manifest.json").write_text(json.dumps(dict(m, **meta)))
        (path / "outcome.json").write_text(json.dumps(dict(result=result, view=True)))
        return path

    def test_no_implicit_motion(self):
        for args in (["--continuous"], ["--continuous", "--check"], ["--plan", "--continuous"]):
            with self.assertRaises(SystemExit):
                astra.main(args)

    def test_failure_never_repeats(self):
        self.launch.return_value = 1
        self.assertEqual(self.run_loop(), 1)
        self.launch.assert_called_once_with(True, latch=self.latch)
        self.watch.assert_not_called()

    def test_series_rejects_other_model(self):
        other = (
            "gpt-6.3-astra" if series.OBSERVER_PROFILE["model"] == "gpt-6.2-sol" else "gpt-6.2-sol"
        )
        self.record("released", model=other)
        with self.assertRaisesRegex(RuntimeError, "Не подтверждён"):
            series.finished(set())

    def test_stop_during_trial_latched_even_on_zero_return(self):
        self.latch.check.side_effect = [None, InterruptedError("STOP")]
        self.launch.return_value = 0
        with self.assertRaises(InterruptedError):
            self.run_loop()
        self.launch.assert_called_once()
        self.watch.assert_not_called()

    def test_only_clean_empty_replans_and_new_field_requires_explicit_signal(self):
        results = iter(["empty", "released"])

        def trial(*args, **kwargs):
            self.record(next(results))
            return 0

        self.launch.side_effect = trial
        self.watch.return_value = None
        with self.assertRaises(InterruptedError):
            self.run_loop()
        self.assertEqual(self.launch.call_count, 2)
        self.watch.assert_called_once()
        self.software.assert_called_once()

    def test_new_field_restarts_fresh_preflight(self):
        def action(*args, **kwargs):
            if self.index:
                return 5
            self.record("released")
            return 0

        self.launch.side_effect = action
        self.assertEqual(self.run_loop(), 5)
        self.assertEqual(self.launch.call_count, 2)
        self.devices.assert_called_once()

    def test_refuse_failure_and_archive(self):
        path = self.record("empty", source="archive")
        with self.assertRaises(RuntimeError):
            series.finished(set())
        folder = self.record("empty")
        (folder / "failure.json").touch()
        with self.assertRaises(RuntimeError):
            series.finished({path})

    def test_running_observer_owns_the_port(self):
        path = self.root / "watch-20261220T200000"
        path.mkdir()
        (path / "manifest.json").write_text('{"actuate":false}')
        (path / "latest.json").write_text(json.dumps(dict(t=time.perf_counter(), actuate=False)))
        self.assertEqual(self.run_loop(), 0)
        self.show.assert_called_once_with(path, self.latch, offer_start=True)
        self.launch.assert_not_called()
        (self.root / "STOP").touch()
        self.assertIsNone(live_panel.active())
