"""Восстановление каждого входа, решения, прогноза и обеих последовательностей команд."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import simv4_unified_spec as s
import simv4_unified_loss as loss
import simv4_unified_core as core
from simv4_unified_core import live as c
from simv4_unified_spec import OUT, read, digest, fingerprint, seal
from simv4_slots_live_audit import (
    eligible,
    close_log,
    check_observation,
    all_requests,
    handoff,
    AXES,
    META,
    QUANTITIES,
    csv_file,
    outcome,
    compact,
)
from simv4_horizon_run import HZ, SETUP, CELL
from src.simv4_slot_clock import reference

LOSS_KEYS = (
    "bilateral_first",
    "early_release",
    "injected",
    "held_before",
    "separated",
    "above20",
    "fallen",
    "rescanned",
    "located_again",
    "lifted_again",
    "held_again",
    "carried_again",
    "recovered",
    "recovered_full",
    "recovered_on_square",
    "recovered_from_outside",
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
            assert attempt == 0 and end in core.MONITOR and not decision["monitor"][-1]["held"]
        else:
            assert decision["outcome"] == "end" and end == 450


def audit_stream(
    case,
    row,
    data,
    cam,
    variant,
    parameters,
    session=None,
    calibrator=c.calibrated,
    verify_local=None,
):
    """Повтор ветвления по сохранённым входам. С session дополнительно вызываются YOLO и SmolVLA."""
    trace, cmd, output = data["track"], data["issued"], data["outputs"]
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

            def prepared(frames):
                clean, wrist, observed = calibrator(frames)
                if verify_local is not None and "estimate" in item:
                    verify_local(clean, wrist, item["estimate"])
                return clean, wrist, observed

            features = check_observation(q, rgb, item, prepared)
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

    history = core.controller(drive, observe, ask, variant)
    # Повтор расчёта старых команд может дать погрешность до 1e-6 рад. Поэтому округлённые
    # зазоры сверяем отдельно, решения и сроки срабатывания при этом должны точно совпасть.
    assert t == len(trace)
    for replayed, saved in zip(history, row["decisions"], strict=True):
        assert {k: v for k, v in replayed.items() if k != "monitor"} == {
            k: v for k, v in saved.items() if k != "monitor"
        }
        for actual, original in zip(replayed["monitor"], saved["monitor"], strict=True):
            assert actual["at"] == original["at"] and actual["held"] == original["held"]
            assert all(abs(actual[k] - original[k]) < 0.00101 for k in ("gap", "final_gap"))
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


def trial(folder, case, row, config, effect, phase, base, models, robot, session=None):
    from simv4_slots_space_audit import drop_check
    from simv4_bench import render_for
    import simv4_carry as carry

    path = folder / (case["id"] + ".npz")
    assert row["id"] == case["id"] and row["track_sha"] == digest(path)
    assert row["effect"] == effect and row["challenge"]["phase"] == phase
    assert "intervention" not in row
    camera, conditions = render_for(base, case, SimpleNamespace(effect=effect, level=config.level))
    close_log(conditions, row["conditions"])
    settled = "quaternion_wxyz" not in case or drop_check(folder, case, row)
    verify_local = None
    if config.localization == "precision":
        import simv4_precision_local

        def verify_local(clean, wrist, saved):
            simv4_precision_local.verify(robot, clean, wrist, saved)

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
            assert row["challenge"] == dict(phase=phase, changed=[], total=0, skipped=True)
            joints, largest, physical = [], 0.0, dict(carry.EMPTY)
            track = np.empty((0, 21))
        else:
            assert set(data.files) == {"initial", "issued", "commands", "track", "outputs"}
            track = data["track"]
            loss.verify_drive(row, data["issued"], data["commands"], phase)
            loss.verify_monitor(row, track, data["issued"])
            joints, largest = audit_stream(
                case,
                row,
                data,
                camera,
                config.variant,
                models,
                session=session,
                verify_local=verify_local,
            )
            physical = outcome(track, case, row)
    fall = loss.contact_loss(track, row["challenge"])
    fall.update(loss.early_separation(row, track))
    first_overlap = None
    if row["scans"] == 2 and row["decisions"][1]["blocks"]:
        from src.rabbit_placement import overlap
        from src.simv4_cases import vertices

        # На границе обзора и второй попытки, до первого действия следующего захвата.
        hull = vertices(track[row["eval_from"] - 1, 6:13])[0]
        first_overlap = bool(overlap(hull, case["goal"], CELL["goal_size_xy_m"]) > 1e-6)
    details = loss.details(row, fall, physical, second_overlap=first_overlap)
    return joints, largest, physical, details


def aggregate(rows):
    totals = {key: sum(bool(row["loss"][key]) for row in rows) for key in LOSS_KEYS}
    totals["assigned"] = sum(row["loss"]["phase"] != "none" for row in rows)
    assert (
        totals["recovered_full"]
        <= totals["recovered"]
        <= totals["held_again"]
        <= totals["lifted_again"]
    )
    assert totals["recovered_on_square"] + totals["recovered_from_outside"] == totals["recovered"]
    assert (
        totals["recovered"]
        <= totals["carried_again"]
        <= totals["lifted_again"]
        <= totals["located_again"]
    )
    assert totals["located_again"] <= totals["rescanned"] <= totals["fallen"] <= totals["above20"]
    assert totals["above20"] <= totals["separated"] <= totals["held_before"] <= totals["injected"]
    assert totals["injected"] <= totals["assigned"] <= len(rows)
    return totals


def summary(case, row, physical, details):
    record = compact(case, row, physical)
    estimates = [r["estimate"] for d in row["decisions"] for r in c.probes(d) if "estimate" in r]
    record.update(
        loss=details,
        issued=row["challenge"].get("issued_sha256"),
        applied=row["challenge"].get("applied_sha256"),
        extra_detections=sum("yolo_extra" in e for e in estimates),
        adjusted_goals=sum(bool(e.get("square_adjustment")) for e in estimates),
    )
    return record


def check_run(name):
    d = OUT / s.checked_name(name)
    config = read(d / "run.json")
    a = SimpleNamespace(**config["args"])
    assert config["schema"] == "unified-1" and a.run == d.name
    assert config["setup"] == SETUP and config["cell"] == CELL and config["hz"] == HZ
    cases, effects, phases, files = s.verify(a)
    assert config["loss_phases"] == phases
    assert (
        config["hash"] == fingerprint(cases)
        and config["cases"] == cases
        and config["effects"] == effects
    )
    assert config["files"] == files and config["plan"] == digest(s.PLAN)
    assert config["lock"] == (None if a.group == "pilot" else digest(s.CHOICE))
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
    return d, a, cases, effects, phases, result


def audit(name, requery=False):
    import cv2
    from simv4_audit import interval
    from so101_kinematics import SO101Kinematics
    from src.simv4_render import Renderer

    cv2.setNumThreads(1)
    folder, a, cases, effects, phases, result = check_run(name)
    params = s.verify_model()
    session = None
    if requery:
        from simv4_slots_model import Wrist

        original = read(folder / "checked.json")
        assert original["rows"] == result["rows"] and original["spec"] == result["spec"]
        from simv4_slots_run import Ensemble

        session = c.Session(Ensemble(Wrist(a.checkpoint), a), core.observer(a.localization))
        assert session.predictor.sha == s.WEIGHTS
    robot = SO101Kinematics()
    cam = Renderer(robot, SETUP, fast=True, cache_views=0)
    episodes, slim, handoffs = [], [], []
    worst = 0.0
    with (folder / "episodes.jsonl").open(encoding="utf8") as source:
        for index, (case, effect, phase, line) in enumerate(
            zip(cases, effects, phases, source, strict=True)
        ):
            row = json.loads(line)
            joints, err, physical, details = trial(
                folder, case, row, a, effect, phase, cam, params, robot, session
            )
            slim.append(c.brief(row))
            episodes.append(summary(case, row, physical, details))
            handoffs.extend(joints)
            worst = max(worst, err)
            if not index % 16:
                print("UNIFIED_AUDIT", folder.name, index + 1, len(handoffs) // 6, flush=True)
    expected = c.stats(slim)
    assert all(result[k] == v for k, v in expected.items())
    assert len(episodes) == result["n"] == a.count
    if requery:
        assert (
            original["forecasts"] == result["forecasts"]
            and original["scan_queries"] == result["scan_queries"]
        )
        record = dict(
            schema="unified-requery-1",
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
        loss=aggregate(episodes),
        localization=a.localization,
        held_to_release=sum(v["held_to_release"] for v in episodes),
        adjusted_goals=sum(v["adjusted_goals"] for v in episodes),
        extra_detections=sum(v["extra_detections"] for v in episodes),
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
        record["loss"],
        flush=True,
    )
    return record
