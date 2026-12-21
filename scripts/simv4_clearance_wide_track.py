"""Only replace search commands. Keep the forecast, feedback, action and return paths unmodified."""

from __future__ import annotations

import hashlib
import json
import numpy as np

from simv4_clearance_wide_plan import routine, read, digest
from simv4_clearance_run import (
    HZ,
    OUT,
    LOG,
    renderer,
    diagnostics,
    concise,
    progress,
    summarize,
    seal,
)
from simv4_clearance_audit import VisionAudit, header, read_hits, verify_derived
import simv4_horizon_run as native
from src.simv4_features import observed_features


def rollout(sim, case, a, camera, client, folder):
    """The controller sees only its original six measured joint angles and rendered wrist images."""
    if a.profile != "angles":
        return native.rollout(sim, case, a, camera, client, folder)
    _, original, when = routine("original")
    poses, scan, at = routine(a.profile)
    np.testing.assert_array_equal(at, when)
    initial = sim.reset(native.reset_pose(case), poses[0], case["goal"])
    events, commands, parts, forecasts = [], [], [], []
    pos = 0

    def drive(sequence, kind):
        nonlocal pos
        if kind == "scan":
            np.testing.assert_array_equal(sequence, original)
            sequence = scan
        # Only the applied commands enter the track. No synthetic rows or interpolation of measurements.
        measured = sim.step(sequence)
        commands.append(sequence)
        parts.append(measured)
        events.append(dict(name=kind, begin=pos, end=pos + len(sequence)))
        pos += len(sequence)
        return measured[:, :6].copy()

    def observe(indices):
        return [
            (s[:6].copy(), camera.wrist(s[:6], s[6:13], case["goal"])) for s in parts[-1][indices]
        ]

    def ask(frames):
        message = client.step(frames)
        if "actions" in message:
            forecasts.append(message["actions"])
        return message

    decisions = native.controller(drive, observe, ask, a.attempts)
    track = np.vstack(parts)
    assert len(track) == pos
    err = np.abs(np.rad2deg(track[-1, :5] - poses[0, :5]))
    returned = bool(err.max() <= 3.0)
    starts = [ev["end"] for ev in events if ev["name"] == "scan"]
    if decisions[-1]["outcome"] == "no_search":
        metrics = dict(outcome="no_search", success=False, full=False)
    else:
        metrics = native.score(track[starts[-1] :], case["goal"])
    path = folder / (case["id"] + ".npz")
    with path.open("xb") as stream:
        np.savez(
            stream,
            track=track,
            commands=np.vstack(commands),
            outputs=np.asarray(forecasts).reshape(-1, 50, 6),
            initial=initial,
        )
    return dict(
        metrics,
        id=case["id"],
        initial=initial.tolist(),
        track_sha=digest(path),
        scored_seconds=metrics.get("seconds"),
        total_steps=pos,
        decisions=decisions,
        events=events,
        seconds=pos / HZ,
        returned=returned,
        home_error_deg=err.tolist(),
        scans=len(starts),
        n_actions=len(forecasts),
        eval_from=starts[-1],
        completed=metrics["success"] and returned,
        strict=metrics["full"] and returned,
    )


def replay(folder, case, row, camera, args):
    """Verify the actually applied scan against the registered path and every prediction against the controller."""
    if getattr(args, "profile", "original") != "angles":
        from simv4_horizon_audit import replay as baseline

        return baseline(folder, case, row, camera, args)
    from simv4_audit import independent

    path = folder / (case["id"] + ".npz")
    assert digest(path) == row["track_sha"] and case["id"] == row["id"]
    with np.load(path, allow_pickle=False) as saved:
        tr, cmd, outputs = saved["track"], saved["commands"], saved["outputs"]
        assert tr.shape == (row["total_steps"], 21) and cmd.shape == (len(tr), 6)
        assert outputs.shape == (row["n_actions"], native.HORIZON, 6)
        assert all(np.isfinite(t).all() for t in (tr, cmd, outputs))
        np.testing.assert_array_equal(saved["initial"], row["initial"])
    assert len(tr) / HZ == row["seconds"]
    schedule = iter(row["events"])
    messages = iter(
        (part, many)
        for trial in row["decisions"]
        for parts, many in (([trial["scan"]], True), (trial["blocks"], False))
        for part in parts
    )
    spec = read(folder / "run.json")["route"]
    registered = native.scan_motion(np.deg2rad(spec["poses_deg"]))
    np.testing.assert_array_equal(registered[1], spec["ends"])
    assert hashlib.sha256(registered[0]).hexdigest() == spec["scan_sha256"]
    nominal, nominal_ends = native.scan_motion(native.stations())
    np.testing.assert_array_equal(nominal_ends, registered[1])
    tick = n = images = 0
    latest = None

    def drive(planned, kind):
        nonlocal tick, latest
        end = tick + len(planned)
        assert next(schedule) == dict(name=kind, begin=tick, end=end)
        if kind == "scan":
            np.testing.assert_array_equal(planned, nominal)
            actual = cmd[tick:end]
            assert hashlib.sha256(actual).hexdigest() == spec["scan_sha256"]
            np.testing.assert_array_equal(actual, registered[0])
        else:
            np.testing.assert_allclose(cmd[tick:end], planned, atol=1.0e-6, rtol=0.0)
        latest = tr[tick:end]
        tick = end
        return latest[:, :6].copy()

    def observe(indices):
        return [(s[:6].copy(), camera.wrist(s[:6], s[6:13], case["goal"])) for s in latest[indices]]

    def ask(frames):
        nonlocal n, images
        item, many = next(messages)
        reply = dict(item)
        assert len(frames) == (9 if many else 1)
        pixels = hashlib.sha256()
        for _, rgb in frames:
            pixels.update(np.ascontiguousarray(rgb))
        assert pixels.hexdigest() == reply["rgb_sha256"]
        images += len(frames)
        if many:
            if "estimate" in reply:
                np.testing.assert_array_equal(
                    observed_features(reply["estimate"]), reply["features"]
                )
        else:
            reply["actions"] = outputs[n].tolist()
            n += 1
        return reply

    rec = native.controller(drive, observe, ask, args.attempts)
    assert rec == row["decisions"] and len(rec) == row["scans"] <= args.attempts
    assert tick == len(tr) and next(messages, None) is None and next(schedule, None) is None
    assert n == len(outputs) and row["events"][-1]["name"] == "home"
    begin = max(e["end"] for e in row["events"] if e["name"] == "scan")
    assert begin == row["eval_from"]
    err = abs(np.rad2deg(tr[-1, :5] - native.stations()[0, :5]))
    np.testing.assert_allclose(err, row["home_error_deg"], atol=1.0e-8, rtol=0.0)
    assert row["returned"] == bool(err.max() <= 3.0)
    if rec[-1]["outcome"] == "no_search":
        assert row["outcome"] == "no_search" and not row["success"] and not row["full"]
    else:
        assert len(rec[-1]["blocks"]) * native.STRIDE == native.STEPS
        measured = native.score(tr[begin:], case["goal"])
        for key, value in measured.items():
            if key not in ("seconds",):
                assert row[key] == value, key
        assert row["scored_seconds"] == measured.get("seconds")
        result, _ = independent(tr[begin:], case["goal"])
        assert row["success"] == result["success"] and row["full"] == result["full"]
    assert row["completed"] == (row["success"] and row["returned"])
    assert row["strict"] == (row["full"] and row["returned"])
    return images


def audit(a, spec):
    """One CPU pass. Bitwise physics and impulse replay happens in a separate Kit process."""
    if a.profile != "angles":
        from simv4_clearance_audit import audit as baseline

        return baseline(a, spec)
    import cv2
    from simv4_slots_space_audit import check_predictions

    cv2.setNumThreads(1)
    folder, saved = header(a, spec)
    sensor = renderer(a.layout)
    model = read(OUT / a.checkpoint / "info.json")["args"]
    results, summary = [], []
    ticks = scans = images = forecasts = estimates = 0
    with (folder / LOG).open(encoding="utf8") as stream:
        for case, line in zip(spec["cases"], stream, strict=True):
            row = json.loads(line)
            assert all(row[k] == case[k] for k in ("id", "group", "seed"))
            path = folder / (case["id"] + ".npz")
            hits = read_hits(folder, row)
            with np.load(path, allow_pickle=False) as arr:
                assert arr["initial"].shape == (21,) and np.isfinite(arr["initial"]).all()
                verify_derived(
                    diagnostics(case, row, arr["initial"], arr["track"], hits), row["clearance"]
                )
            view = VisionAudit(sensor, row, a.layout)
            count = replay(folder, case, row, view, a)
            assert count == view.expected == view.index and not view.batch
            estimates += view.accepted
            images += count
            forecasts += check_predictions(path, row, a, model)
            scans += row["scans"]
            ticks += row["total_steps"]
            summary.append(concise(row))
            results.append(
                {k: v for k, v in row.items() if k not in ("events", "decisions", "clearance")}
            )
            if len(summary) in (1, a.count) or not len(summary) % 32:
                print("AUDIT", a.run, len(summary), images, forecasts, flush=True)
    assert all(saved[k] == expected for k, expected in progress(results).items())
    assert read(folder / "measurements.json") == summary and saved["summary"] == summarize(summary)
    assert images == 9 * scans + forecasts and saved["query_count"] == scans + forecasts
    report = dict(
        run=a.run,
        n=len(results),
        ticks=ticks,
        images=images,
        forecasts=forecasts,
        rgb6_from_saved_yolo=estimates,
        result=digest(folder / "result.json"),
        transport=digest(folder / "transport.json"),
        rows=saved["rows"],
        spec=saved["spec"],
    )
    seal(folder / "checked.json", report)
    print("VERIFIED", report, flush=True)
