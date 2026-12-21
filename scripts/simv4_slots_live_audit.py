"""Сверка измерений, ранних решений, прогнозов, всех уставок и независимых исходов slots-live."""

from __future__ import annotations

import csv
import io
import json
from types import SimpleNamespace

import numpy as np
import simv4_slots_live_core as c
import simv4_slots_live_spec as s
from simv4_slots_live_spec import OUT, digest, read, fingerprint, seal
from simv4_horizon_run import HZ, SETUP, CELL
from src.simv4_slot_clock import reference

AXES = ("pan", "shoulder", "elbow", "wrist_flex", "wrist_roll", "jaw")
QUANTITIES = (
    "command_delta_deg",
    "command_dps",
    "command_dv_dps",
    "command_peak_dps",
    "command_peak_dv_dps",
    "measured_delta_deg",
    "measured_dps",
    "measured_dv_dps",
    "measured_peak_dps",
    "measured_peak_dv_dps",
)
META = ("id", "attempt", "variant", "stations", "bridge_ticks", "first_predict", "axis")


def handoff(commands, measured, start):
    """Скачок и скорость в начале первого блока. Первая строка сравнивается с предыдущей."""
    assert start >= 2 and start + 10 <= len(commands) == len(measured)
    values = {}
    for group, source in (("command", commands), ("measured", measured)):
        q = np.asarray(source[start - 2 : start + 10, :6], dtype=float)
        deg = np.rad2deg(np.diff(q, axis=0))
        speed = deg * HZ
        change = np.diff(speed, axis=0)
        assert deg.shape == (11, 6) and np.isfinite(speed).all()
        values[group + "_delta_deg"] = deg[1]
        values[group + "_dps"] = speed[1]
        values[group + "_dv_dps"] = change[0]
        values[group + "_peak_dps"] = np.max(np.abs(speed[1:]), axis=0)
        values[group + "_peak_dv_dps"] = np.max(np.abs(change), axis=0)
    return [{key: float(values[key][j]) for key in QUANTITIES} for j in range(6)]


def eligible(reply):
    """Независимая проверка зафиксированного решения по измерениям, без can_finish."""
    if "error" in reply:
        return False
    loc = reply["estimate"]
    return (
        loc["inliers"] >= 2
        and loc["white_mm2"] >= 5600
        and loc["yolo_conf"] >= 0.25
        and loc["side_score"] >= 0.85
    )


def check_search(attempt, decision, variant):
    scans = c.probes(decision)
    n = decision["stations"]
    assert n in c.SEARCH and scans[-1]["count"] == n
    if attempt == 0 and variant != "nine":
        assert [r["count"] for r in scans] == list(range(3, n + 1, 3))
        assert not any(eligible(r) for r in scans[:-1]) and (n == 9 or eligible(scans[-1]))
    else:
        assert [r["count"] for r in scans] == [9]
    assert bool(decision["bridge_ticks"]) == (variant == "bridge" and n != 9)
    assert decision["scan_ticks"] == int(c.h.scan_motion(c.h.stations())[1][n - 1])
    if "error" in scans[-1]:
        assert n == 9 and decision["outcome"] == "no_search" and not decision["blocks"]
    else:
        end = len(decision["blocks"]) * c.h.STRIDE
        if decision["outcome"] == "retry":
            assert attempt == 0 and end in (200, 300) and not decision["monitor"][-1]["held"]
        else:
            assert decision["outcome"] == "end" and end == 450


def close_log(raw, saved):
    if isinstance(raw, dict):
        assert raw.keys() == saved.keys()
        for k in raw:
            close_log(raw[k], saved[k])
    elif isinstance(raw, (list, tuple)):
        assert len(raw) == len(saved)
        for x, y in zip(raw, saved, strict=True):
            close_log(x, y)
    elif isinstance(raw, (float, np.floating)):
        assert np.isfinite([raw, saved]).all()
        np.testing.assert_allclose(raw, saved, atol=1e-6, rtol=0.0)
    else:
        assert raw == saved


def check_observation(q, rgb, item, calibrator):
    clean, fitted, measured = calibrator(list(zip(q, rgb, strict=True)))
    assert len(clean) == item["count"] == len(rgb)
    assert measured["processed_sha256"] == item["processed_sha256"]
    close_log(measured["selfcal"], item["selfcal"])
    close_log(fitted, item["wrist"])
    if "error" in item:
        assert item["error"] in c.MISSES and "features" not in item and "estimate" not in item
        return None
    est = item["estimate"]
    assert est["pose_model"] == "rgb6-1" and 0 <= est["yolo_frame"] < len(q)
    assert len(est["yolo_bbox"]) == 4 and 0.25 <= est["yolo_conf"] <= 1.0
    features = c.h.observed_features(est)
    assert features.shape == (2, 3) and np.isfinite(features).all()
    np.testing.assert_array_equal(features, item["features"])
    return features


def all_requests(row):
    for attempt, seq in enumerate(row["decisions"]):
        for probe in c.probes(seq):
            yield attempt, probe, None
        for i, block in enumerate(seq["blocks"]):
            yield attempt, block, i * c.h.STRIDE


def audit_stream(case, row, data, cam, variant, parameters, session=None, calibrator=c.calibrated):
    """Повтор ветвления по сохранённым входам. С session дополнительно вызываются YOLO и SmolVLA."""
    trace, cmd, output = data["track"], data["commands"], data["outputs"]
    assert trace.shape == (row["total_steps"], 21) and cmd.shape == (len(trace), 6)
    assert output.shape == (row["n_actions"], 50, 6)
    assert trace.dtype == cmd.dtype == np.float32 and output.dtype == np.float64
    assert all(np.isfinite(array).all() for array in (trace, cmd, output))
    np.testing.assert_array_equal(data["initial"], row["initial"])
    assert row["seconds"] == len(trace) / HZ
    assert row["scans"] == len(row["decisions"]) in (1, 2)
    for key, value in c.scan_totals(row["decisions"]).items():
        assert row[key] == value
    for number, decision in enumerate(row["decisions"]):
        check_search(number, decision, variant)
        assert (decision["outcome"] == "retry") == (number + 1 < row["scans"])
    events = iter(row["events"])
    calls = iter(all_requests(row))
    captured = iter(row["captures"])
    section = None
    features = None
    t = forecasts = sent = frames = 0
    joints = []
    largest = 0.0

    def drive(predicted, name):
        nonlocal section, t, largest
        end = t + len(predicted)
        assert next(events) == dict(name=name, begin=t, end=end)
        expected = cmd[t:end]
        assert expected.shape == predicted.shape
        # Isaac и среда аудита используют разные версии NumPy. Физический повтор сверяет
        # записанные команды с треками бит в бит и выполняется отдельно от этого допуска.
        error = float(abs(expected.astype(float) - predicted).max())
        largest = max(largest, error)
        assert error <= 1e-6, (name, t, error)
        section = trace[t:end]
        t = end
        return section[:, :6].copy()

    def observe(indices):
        nonlocal frames
        result = []
        for ix in indices:
            entry = section[ix]
            current = t - len(section) + int(ix) if ix >= 0 else t + int(ix)
            image = cam.wrist(entry[:6], entry[6:13], case["goal"])
            assert next(captured) == dict(row=current, rgb=c.sha(image))
            result.append((entry[:6].copy(), image))
            frames += 1
        return result

    def ask(images):
        nonlocal sent, forecasts, features
        attempt, item, tick = next(calls)
        q, rgb = c.camera_arrays(images)
        assert c.sha(q) == item["q_sha256"] and c.sha(rgb) == item["rgb_sha256"]
        sent += len(images)
        reply = dict(item)
        if tick is None:
            features = check_observation(q, rgb, item, calibrator)
        else:
            assert len(images) == 1 and tick == item["tick"] and features is not None
            np.testing.assert_array_equal(q[0], trace[t - 1, :6])
            encoded = c.state(q[0], features, tick)
            code = reference(encoded, tick, parameters["clock"], parameters["hint"])
            assert not code[:, :6].any() and c.sha(code) == item["initial_sha"]
            assert c.sha(encoded) == item["state_sha256"]
            # windows=1. Все 50 × 6 уставок должны совпасть, включая неисполненный хвост.
            np.testing.assert_array_equal(output[forecasts], item["forecast"])
            reply["actions"] = output[forecasts].tolist()
            forecasts += 1
            if tick == 0:
                d = row["decisions"][attempt]
                for axis, metrics in zip(AXES, handoff(cmd, trace, t), strict=True):
                    joints.append(
                        dict(
                            id=case["id"],
                            attempt=attempt + 1,
                            variant=variant,
                            stations=d["stations"],
                            bridge_ticks=d["bridge_ticks"],
                            first_predict=t,
                            axis=axis,
                            **metrics,
                        )
                    )
        if session is not None:
            fresh = session.answer(q, rgb)

            def deterministic(record):
                return {k: v for k, v in record.items() if k not in ("vision_ms", "ms")}

            close_log(deterministic(fresh), deterministic(reply))
        return reply

    history = c.controller(drive, observe, ask, variant)
    assert history == row["decisions"] and t == len(trace)
    assert next(events, None) is next(calls, None) is next(captured, None) is None
    assert frames == len(row["captures"]) == row["scan_captures"] + forecasts
    assert sent == row["scan_images_sent"] + forecasts and forecasts == len(output)
    if row["conditions"]:
        assert cam.next_frame == frames
    assert row["eval_from"] == max(
        e["end"] for e in row["events"] if e["name"] in ("scan", "bridge")
    )
    assert row["events"][-1]["name"] == "home"
    final = abs(np.rad2deg(trace[-1, :5] - c.h.stations()[0, :5]))
    np.testing.assert_allclose(final, row["home_error_deg"], atol=1e-9, rtol=0.0)
    assert row["returned"] == bool(max(final) <= 3.0)
    assert row["completed"] == (row["returned"] and row["success"])
    assert row["strict"] == (row["returned"] and row["full"])
    return joints, largest


def outcome(track, case, row):
    from simv4_audit import independent
    import simv4_carry as carry

    begin, opening = carry.event(row, len(track))
    if begin is None:
        assert row["decisions"][-1]["outcome"] == row["outcome"] == "no_search"
        assert not row["success"] and not row["full"]
        return dict(carry.EMPTY)
    assert begin == row["eval_from"] and opening == (340, 370)
    physical, pair_streak = independent(track[begin:], case["goal"])
    for key in ("lift", "settled", "success", "full"):
        assert physical[key] == row[key], (case["id"], key)
    if row["success"]:
        assert pair_streak >= 6 and row["release"] and row["settled"]
    at = c.h.score(track[begin:], case["goal"])
    for key, value in at.items():
        saved = row["scored_seconds"] if key == "seconds" else row[key]
        if isinstance(value, (float, list)):
            np.testing.assert_allclose(value, saved, rtol=0.0, atol=0.011)
        else:
            assert value == saved
    return carry.analyze(track[begin:], case["goal"], opening)


def trial(folder, case, row, config, effect, base, models, session=None):
    from simv4_slots_space_audit import drop_check
    import simv4_carry as carry

    path = folder / (case["id"] + ".npz")
    assert row["id"] == case["id"] and row["track_sha"] == digest(path)
    assert row["effect"] == effect
    camera, conditions = s.space.kinds.render_for(
        base, case, SimpleNamespace(effect=effect, level=config.level)
    )
    close_log(conditions, row["conditions"])
    settled = "quaternion_wxyz" not in case or drop_check(folder, case, row)
    with np.load(path, allow_pickle=False) as data:
        if not settled:
            np.testing.assert_array_equal(data["initial"], row["initial"])
            assert set(data.files) == {"initial"} and row["outcome"] in (
                "reset_unstable",
                "reset_outside",
            )
            assert row["events"] == row["decisions"] == row["captures"] == []
            assert (
                row["total_steps"] == row["seconds"] == 0
                and not row["completed"]
                and not row["strict"]
            )
            assert all(row[k] == 0 for k in c.scan_totals([]))
            return [], 0.0, dict(carry.EMPTY)
        joints, largest = audit_stream(
            case, row, data, camera, config.variant, models, session=session
        )
        physical = outcome(data["track"], case, row)
    return joints, largest, physical


def compact(case, row, physical):
    scans = row["decisions"]
    n = scans[0]["stations"] if scans else None
    bridge_ticks = scans[0]["bridge_ticks"] if scans else 0
    initial_ticks = scans[0]["scan_ticks"] + bridge_ticks if scans else 0
    first = next((e["begin"] for e in row["events"] if e["name"] == "predict"), None)
    if first is not None:
        assert first == initial_ticks
    return dict(
        id=case["id"],
        seed=case["seed"],
        initial=row["initial"],
        effect=row["effect"],
        outcome=row["outcome"],
        completed=row["completed"],
        strict=row["strict"],
        returned=row["returned"],
        carry=physical["carried"],
        held_to_release=physical["held_at_open"],
        carry_cycle=bool(row["completed"] and physical["carried"]),
        contact_gap=physical["contact_gap_ticks"],
        contact=bool(row.get("contact")),
        lift=bool(row.get("lift")),
        release=bool(row.get("release")),
        settled=bool(row.get("settled")),
        scans=row["scans"],
        probes=row["n_probes"],
        forecast_count=row["n_actions"],
        first_views=n,
        first_predict=first,
        first_search_ticks=initial_ticks - bridge_ticks,
        first_bridge_ticks=bridge_ticks,
        first_handoff_ticks=initial_ticks,
        total_ticks=row["total_steps"],
        drop_ticks=row.get("drop_steps", 0),
        consulted=sum(len(c.probes(d)) for d in scans),
        cor_queries=sum(bool(r["selfcal"]["applied"]) for d in scans for r in c.probes(d)),
        calibrated=bool(scans and scans[0]["scan"]["selfcal"]["applied"]),
        final_scan_calibrated=bool(scans and scans[-1]["scan"]["selfcal"]["applied"]),
        elapsed_s=row["seconds"],
        wall_s=row["wall"],
        track_sha=row["track_sha"],
        yolo=[d["scan"].get("estimate", {}).get("yolo_conf") for d in scans],
    )


def csv_file(path, names, rows):
    f = io.StringIO(newline="")
    writer = csv.DictWriter(f, fieldnames=names, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    encoded = f.getvalue().encode("utf8")
    if path.exists():
        assert path.read_bytes() == encoded
    else:
        with path.open("xb") as out:
            out.write(encoded)
    return digest(path)


def check_run(name):
    d = OUT / s.checked_name(name)
    config = read(d / "run.json")
    a = SimpleNamespace(**config["args"])
    assert config["schema"] == "slots-live-1" and a.run == d.name
    assert config["setup"] == SETUP and config["cell"] == CELL and config["hz"] == HZ
    cases, effects, files = s.verify(a)
    assert (
        config["hash"] == fingerprint(cases)
        and config["cases"] == cases
        and config["effects"] == effects
    )
    assert config["files"] == files and config["plan"] == digest(s.PLAN)
    assert config["lock"] == (None if a.group in s.DEV else digest(s.CHOICE))
    result = read(d / "result.json")
    assert result["spec"] == digest(d / "run.json") and result["rows"] == digest(
        d / "episodes.jsonl"
    )
    evidence = read(d / "execution.json")
    assert (
        evidence["files"] == files
        and evidence["params"] == vars(a)
        and evidence["model"] == s.WEIGHTS
    )
    assert (
        evidence["result"] == digest(d / "result.json")
        and evidence["calls"] == result["query_count"]
    )
    return d, a, cases, effects, result


def audit(name, requery=False):
    import cv2
    from simv4_audit import interval
    from so101_kinematics import SO101Kinematics
    from src.simv4_render import Renderer

    cv2.setNumThreads(1)
    folder, a, cases, effects, result = check_run(name)
    params = s.verify_model()
    session = None
    if requery:
        from simv4_slots_model import Wrist

        original = read(folder / "checked.json")
        assert original["rows"] == result["rows"] and original["spec"] == result["spec"]
        session = c.Session(s.space.Ensemble(Wrist(a.checkpoint), a), c.Observer())
        assert session.predictor.sha == s.WEIGHTS
    cam = Renderer(SO101Kinematics(), SETUP, fast=True, cache_views=0)
    episodes, slim, handoffs = [], [], []
    worst = 0.0
    with (folder / "episodes.jsonl").open(encoding="utf8") as source:
        for index, (case, effect, line) in enumerate(zip(cases, effects, source, strict=True)):
            row = json.loads(line)
            joints, err, physical = trial(
                folder, case, row, a, effect, cam, params, session=session
            )
            slim.append(c.brief(row))
            episodes.append(compact(case, row, physical))
            handoffs.extend(joints)
            worst = max(worst, err)
            if not index % 16:
                print("SLOTS_LIVE_AUDIT", folder.name, index + 1, len(handoffs) // 6, flush=True)
    expected = c.stats(slim)
    assert all(result[k] == v for k, v in expected.items())
    assert len(episodes) == result["n"] == a.count
    if requery:
        assert (
            original["forecasts"] == result["forecasts"]
            and original["scan_queries"] == result["scan_queries"]
        )
        record = dict(
            schema="slots-live-requery-1",
            audit=digest(folder / "checked.json"),
            model=s.WEIGHTS,
            spec=result["spec"],
            n=a.count,
            queries=result["query_count"],
            forecasts=result["forecasts"],
            scan_queries=result["scan_queries"],
            comparable="Сверяются все поля кроме времени вычислений. Абсолютный допуск для float 1e-6.",
        )
        seal(folder / "requery.json", record)
        return record
    seal(folder / "per-case.json", episodes)
    csv_sha = csv_file(folder / "handoff.csv", [*META, *QUANTITIES], handoffs)
    jumps = [abs(q["command_delta_deg"]) for q in handoffs if q["attempt"] == 1]
    record = dict(
        **result,
        run=folder.name,
        variant=a.variant,
        first_handoff_ticks=sum(q["first_handoff_ticks"] for q in episodes),
        max_first_jump_deg=max(jumps, default=0.0),
        max_command_error_rad=worst,
        first_views={str(k): sum(v["first_views"] == k for v in episodes) for k in c.SEARCH},
        calibrated=sum(v["calibrated"] for v in episodes),
        first_success=sum(v["completed"] and v["scans"] == 1 for v in episodes),
        recovered=sum(v["completed"] and v["scans"] == 2 for v in episodes),
        carry_cycle=sum(v["carry_cycle"] for v in episodes),
        execution=digest(folder / "execution.json"),
        per_case=digest(folder / "per-case.json"),
        handoff=csv_sha,
        completion_ci95=interval(result["completed"], a.count),
        full_ci95=interval(result["full_cycle"], a.count),
    )
    seal(folder / "checked.json", record)
    print(
        "VERIFIED",
        folder.name,
        record["completed"],
        record["full_cycle"],
        record["carry_cycle"],
        record["first_views"],
        record["captures"],
        record["forecasts"],
        flush=True,
    )
    return record
