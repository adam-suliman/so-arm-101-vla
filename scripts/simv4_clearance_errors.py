"""Read-only, post-evaluation error decomposition of completed 50x6 trials. No labels enter inference."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import io
import json
from pathlib import Path

from simv4_clearance_reference import ROOT, OUT, DOC, REFERENCE, checked, digest, read, seal, tip
from simv4_carry import analyze
from src.simv4_cases import TABLE, labels, vertices
from src.simv4_features import PIVOT
from src.simv4_horizon import ENDS, STEPS, STRIDE
import numpy as np

HERE = Path(__file__).resolve()
TESTS = ("pilot", "test")
POINTS = {"down": int(ENDS[1] - 1), "close": int(ENDS[2] - 1), "lower": int(ENDS[5] - 1)}
MAIN = (
    "perception_mm",
    "axis_deg",
    "goal_mm",
    "before_down_mm",
    "before_pair_mm",
    "peak_scan_mm",
    "down_policy_mm",
    "close_policy_mm",
    "close_policy_z_mm",
    "close_policy_radial_mm",
    "close_lag_mm",
    "close_lag_radial_mm",
    "lower_policy_mm",
    "lower_lag_mm",
    "carried_mm",
    "arrival_mm",
    "after_pair_mm",
    "before_open_mm",
    "after_open_mm",
    "target_final_mm",
    "peak_height_mm",
)
FLAGS = (
    "detected",
    "valid_reference",
    "contact",
    "lift",
    "held_at_open",
    "carried",
    "returned",
    "completed",
    "strict",
    "sustained",
    "sustained_full",
    "retry",
)


def norm(v):
    return float(np.linalg.norm(v))


def frame(xy):
    """Positive radial = towards the far border. Second axis is counter-clockwise."""
    ray = np.asarray(xy) - PIVOT * 1000.0
    ray = ray / max(1.0e-10, norm(ray))
    return np.stack((ray, [-ray[1], ray[0]]))


def score_vector(item, key, v, axes):
    item[key + "_mm"] = norm(v[:2])
    radial, cross = axes @ v[:2]
    item[key + "_radial_mm"] = float(radial)
    item[key + "_cross_mm"] = float(cross)
    if len(v) == 3:
        item[key + "_z_mm"] = float(v[2])


def center(poses):
    p = vertices(poses)
    return (p.min(axis=1) + p.max(axis=1)) * 500.0


def band(radius):
    return (
        "near"
        if radius < 110.0
        else "middle"
        if radius < 330.0
        else "far"
        if radius < 375.0
        else "outer"
    )


def partition(row, steps):
    """Return slices in full journal coordinates, accounting for the home motion on the last try."""
    searches = [e for e in row["events"] if e["name"] == "scan"]
    assert (
        row["scans"] == len(searches) == len(row["decisions"]) and row["events"][-1]["end"] == steps
    )
    assert searches[-1]["end"] == row["eval_from"] and row["events"][-1]["name"] == "home"
    for i, (search, decision) in enumerate(zip(searches, row["decisions"], strict=True)):
        begin = search["end"]
        prediction = len(decision["blocks"]) * STRIDE
        last = i == len(searches) - 1
        assert (decision["outcome"] == "retry") == bool(not last)
        if decision["outcome"] == "no_search":
            assert prediction == 0 and "error" in decision["scan"]
        elif last:
            assert prediction == STEPS
        else:
            assert prediction in (ENDS[3], ENDS[4])
        after = next(e for e in row["events"] if e["begin"] == begin + prediction)
        assert after["name"] == ("home" if last else "retry")
        yield i, search["begin"], begin, prediction, last, decision


def attempt(ref, item, trial, initial, trace, commands, goal):
    index, a, b, n, last, decision = trial
    obj, axis = labels(trace[b - 1, 6:13])
    orig = center((initial if a == 0 else trace[a - 1])[6:13])[0, :2]
    scan = center(trace[a:b, 6:13])[:, :2]
    xy = 1000.0 * obj[0]
    true_goal = 1000.0 * goal
    radius = norm(xy - PIVOT * 1000.0)
    record = dict(
        item,
        attempt=index + 1,
        last=last,
        detected=n > 0,
        status=decision["outcome"],
        scan_begin=a,
        policy_begin=b,
        predictions=n // STRIDE,
        range_mm=radius,
        zone=band(radius),
        scan_x_mm=xy[0],
        scan_y_mm=xy[1],
        goal_range_mm=norm(true_goal - PIVOT * 1000.0),
        peak_scan_mm=float(np.linalg.norm(scan - orig, axis=1).max()),
        end_scan_mm=norm(xy - orig),
    )
    if n == 0:
        return dict(
            record,
            error=decision["scan"]["error"],
            contact=False,
            lift=False,
            held_at_open=False,
            carried=False,
            sustained=False,
            sustained_full=False,
            valid_reference=False,
        )
    loc = decision["scan"]["estimate"]
    mode = loc["approach_mode"]
    features = np.asarray(decision["scan"]["features"])
    np.testing.assert_allclose(loc["aim_features"], features, rtol=0.0, atol=1.0e-12)
    proposed = np.asarray(loc["xy"]) * 1000.0
    square = np.asarray(loc["goal"]) * 1000.0
    aim = 1000.0 * (
        PIVOT + features[1, 0] * np.array([np.cos(features[1, 1]), np.sin(features[1, 1])])
    )
    np.testing.assert_allclose(aim, square - loc["predicted_drift_mm"], rtol=0.0, atol=1.0e-8)
    radial, arrival = frame(xy), frame(true_goal)
    score_vector(record, "perception", proposed - xy, radial)
    score_vector(record, "goal", square - true_goal, arrival)
    score_vector(record, "aim", aim - square, arrival)
    az = abs(float(np.rad2deg((loc["angle"] - axis[0] + np.pi / 2) % np.pi - np.pi / 2)))
    motion = trace[b:] if last else trace[b : b + n]
    centers = center(motion[:, 6:13])
    pair = (motion[:, 19:21].min(1) > 0.005) & (motion[:, 5] < 0.65)
    pair_at = np.flatnonzero(pair)
    release = tuple(map(int, ENDS[5:7])) if last else None
    carry = analyze(motion, goal, release)
    lifted = carry["lift_tick"] is not None
    if last:
        assert (
            lifted == bool(record["logged_lift"]) and bool(pair.any()) == record["logged_contact"]
        )
    record.update(
        mode=mode,
        axis_deg=az,
        yolo_conf=loc["yolo_conf"],
        side=loc["side"],
        views=loc["views"],
        contact=bool(pair.any()),
        lift=lifted,
        lift_at=carry["lift_tick"],
        carried=carry["carried"],
        held_at_open=carry["held_at_open"],
        arrival_mm=carry["arrival_mm"],
        carried_mm=carry["carried_mm"],
        bilateral_fraction=carry["bilateral_fraction"],
        contact_gap_ticks=carry["contact_gap_ticks"],
        free_tick=carry["free_tick"],
        off_early=carry["off_early"],
        last_pair_tick=carry["last_contact_tick"],
        sustained=bool(last and item["completed"] and carry["carried"]),
        sustained_full=bool(last and item["strict"] and carry["carried"]),
        peak_height_mm=float(
            1000.0 * (vertices(motion[:, 6:13])[:, :, 2].min(axis=1).max() - TABLE)
        ),
        before_down_mm=norm(centers[POINTS["down"], :2] - xy),
    )
    if len(pair_at):
        record.update(first_pair=int(pair_at[0]), before_pair_mm=norm(centers[pair_at[0], :2] - xy))
    keys, valid = ref.keys(features, mode)
    imitation = ref.commands(keys)
    record.update(valid_reference=valid, clipped_reference=keys is None)
    for phase, j in POINTS.items():
        if j >= n:
            continue
        z = b + j
        drop = phase == "lower"
        axes = arrival if drop else radial
        q_meas, q_cmd = trace[z, :6], commands[z]
        actual, cmd = tip(ref.rig, q_meas), tip(ref.rig, q_cmd)
        score_vector(record, phase + "_lag", actual - cmd, axes)
        score_vector(record, phase + "_tool", actual[:2] - centers[j, :2], axes)
        record[phase + "_height_mm"] = float(actual[2] - TABLE * 1000.0)
        record[phase + "_jaw_deg"] = float(np.rad2deg(q_meas[5]))
        record[phase + "_peak_lag_deg"] = float(np.rad2deg(abs(q_meas[:5] - q_cmd[:5])).max())
        if drop:
            score_vector(record, "before_open", centers[j, :2] - true_goal, axes)
            score_vector(record, "after_open", centers[-1, :2] - centers[j, :2], axes)
            score_vector(record, "target_final", centers[-1, :2] - true_goal, axes)
            if carry["last_contact_tick"] is not None:
                contact_xy = centers[carry["last_contact_tick"], :2]
                score_vector(record, "after_pair", centers[-1, :2] - contact_xy, axes)
        if imitation is None:
            continue
        nominal = tip(ref.rig, imitation[j])
        score_vector(record, phase + "_policy", cmd - nominal, axes)
        origin = aim if drop else proposed
        score_vector(record, phase + "_nominal", nominal[:2] - origin, axes)
        if drop:
            # Directed vectors, never norms. The final error is the sum of these seven terms.
            terms = (
                square - true_goal,
                aim - square,
                nominal[:2] - aim,
                cmd[:2] - nominal[:2],
                actual[:2] - cmd[:2],
                centers[j, :2] - actual[:2],
                centers[-1, :2] - centers[j, :2],
            )
            np.testing.assert_allclose(
                np.sum(terms, axis=0), centers[-1, :2] - true_goal, atol=1.0e-9, rtol=0.0
            )
        else:
            score_vector(record, phase + "_motion", centers[j, :2] - xy, axes)
            terms = (
                proposed - xy,
                nominal[:2] - proposed,
                cmd[:2] - nominal[:2],
                actual[:2] - cmd[:2],
                xy - centers[j, :2],
            )
            np.testing.assert_allclose(
                np.sum(terms, axis=0), actual[:2] - centers[j, :2], atol=1.0e-9, rtol=0.0
            )
    return record


def episodes(ref, run):
    d = OUT / run
    spec = read(d / "run.json")
    verdict = read(d / "result.json")
    audit = read(d / "checked.json")
    a = spec["args"]
    assert a["run"] == run and a["vision"] == "six" and a["windows"] == 1
    assert verdict["spec"] == audit["spec"] == digest(d / "run.json")
    assert verdict["rows"] == audit["rows"] == digest(d / "episodes.jsonl")
    assert audit["n"] == len(spec["cases"]) == verdict["n"]
    hashes = dict(
        result=digest(d / "result.json"),
        audit=digest(d / "checked.json"),
        log=audit["rows"],
        spec=audit["spec"],
    )
    if run.startswith("tempo-clearance-"):
        physical = read(d / "exact-replay.json")
        assert (
            physical["checked"] == hashes["audit"]
            and physical["exact"]
            and physical["n"] == audit["n"]
        )
        assert audit["result"] == hashes["result"] and physical["ticks"] == audit["ticks"]
        hashes["replay"] = digest(d / "exact-replay.json")
    else:
        assert a["split"] == "extended_dev" and run in names("dev")
    rows = []
    with (d / "episodes.jsonl").open("rb") as lines:
        for case, line in zip(spec["cases"], lines, strict=True):
            row = json.loads(line)
            assert case["id"] == row["id"]
            path = d / (row["id"] + ".npz")
            assert digest(path) == row["track_sha"]
            with np.load(path, allow_pickle=False) as data:
                track, cmd, initial = data["track"], data["commands"], data["initial"]
                assert track.shape == (row["total_steps"], 21) and cmd.shape == (len(track), 6)
                np.testing.assert_array_equal(initial, row["initial"])
            group = case.get("group", case.get("stratum"))
            if group == "corner":
                group = case["edge"]
            basic = dict(
                run=run,
                id=case["id"],
                seed=case["seed"],
                group=group,
                track_sha=row["track_sha"],
                completed=row["completed"],
                strict=row["strict"],
                returned=row["returned"],
                outcome=row["outcome"],
                retry=row["scans"] > 1,
                logged_contact=row.get("contact", False),
                logged_lift=row.get("lift", False),
                margin_mm=row.get("margin_mm"),
            )
            for trial in partition(row, len(track)):
                result = attempt(ref, basic, trial, initial, track, cmd, np.asarray(case["goal"]))
                rows.append(result)
                if result.get("target_final_mm") is not None:
                    assert abs(result["target_final_mm"] - row["distance_mm"]) < 0.000501
    last = [r for r in rows if r["last"]]
    assert len(last) == audit["n"] and sum(r["completed"] for r in last) == verdict["completed"]
    assert sum(r["strict"] for r in last) == verdict["full_cycle"]
    assert sum(r["retry"] for r in last) == len(rows) - len(last)
    return hashes, rows


def describe(rows):
    assert rows
    values = {}
    for key in MAIN:
        data = [r[key] for r in rows if r.get(key) is not None]
        if data:
            quant = np.percentile(data, [0.0, 50.0, 95.0, 100.0])
            values[key] = dict(
                n=len(data),
                minimum=float(quant[0]),
                median=float(quant[1]),
                p95=float(quant[2]),
                maximum=float(quant[3]),
                mean=float(np.mean(data)),
            )
    include = [
        k
        for k in FLAGS
        if k in rows[0]
        and (
            all(r["last"] for r in rows)
            or k not in ("returned", "completed", "strict", "sustained", "sustained_full")
        )
    ]
    return dict(
        n=len(rows),
        counts={k: sum(r[k] for r in rows) for k in include},
        errors=dict(Counter(r["error"] for r in rows if "error" in r)),
        status=dict(Counter(r["status"] for r in rows)),
        values=values,
    )


def brief(rows):
    focus = (
        "id",
        "group",
        "attempt",
        "status",
        "outcome",
        "mode",
        "detected",
        "error",
        "range_mm",
        "peak_scan_mm",
        "perception_mm",
        "axis_deg",
        "down_policy_mm",
        "close_policy_mm",
        "close_lag_mm",
        "contact",
        "lift",
        "held_at_open",
        "arrival_mm",
        "after_pair_mm",
        "target_final_mm",
    )
    return [
        {key: r.get(key) for key in focus}
        for r in rows
        if not r["strict"] or r["retry"] or not r["sustained"]
    ]


def summarize(rows):
    last = [r for r in rows if r["last"]]
    first = [r for r in rows if r["attempt"] == 1]
    assert [r["id"] for r in last] == [r["id"] for r in first]
    return dict(
        n=len(last),
        attempts=len(rows),
        first=describe(first),
        final=describe(last),
        groups={
            k: describe([r for r in last if r["group"] == k])
            for k in sorted({r["group"] for r in last})
        },
        zones={
            k: describe([r for r in last if r["zone"] == k])
            for k in sorted({r["zone"] for r in last})
        },
        notes=brief(rows),
    )


def names(stage):
    if stage == "dev":
        return ["tempo-slots-" + model + "-extended-dev" for model in ("1", "4")]
    if stage in TESTS:
        return [f"tempo-clearance-{stage}-{layout}" for layout in ("original", "shifted")]
    assert stage in {"wide-" + key for key in TESTS}
    return [f"tempo-clearance-{stage}-{profile}" for profile in ("original", "shifted", "angles")]


def report(stage):
    ref = checked()
    prefix = DOC / ("decomposition-" + stage)
    rows, results, files = [], {}, {}
    keys = None
    for name in names(stage):
        hashes, records = episodes(ref, name)
        subset = [(r["id"], r["seed"]) for r in records if r["last"]]
        if keys is None:
            keys = subset
        assert keys == subset
        rows.extend(records)
        files[name] = hashes
        current = summarize(records)
        results[name] = current
        print("DECOMPOSITION", name, current["attempts"], current["final"]["counts"], flush=True)
    table = io.StringIO()
    fields = list(dict.fromkeys(k for r in rows for k in r))
    writer = csv.DictWriter(table, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    encoded = table.getvalue().encode("utf-8-sig")
    csv_path = prefix.with_suffix(".csv")
    if csv_path.exists():
        assert csv_path.read_bytes() == encoded
    else:
        with csv_path.open("xb") as f:
            f.write(encoded)
    sources = [HERE, REFERENCE, HERE.with_name("simv4_carry.py"), ROOT / "src/simv4_features.py"]
    bundle = dict(
        schema="clearance-decomposition-1",
        stage=stage,
        n=len(keys),
        table=digest(csv_path),
        sources={p.relative_to(ROOT).as_posix(): digest(p) for p in sources},
        inputs=files,
        results=results,
    )
    seal(prefix.with_suffix(".json"), bundle)
    print("REPORT", prefix.with_suffix(".json"), flush=True)
    return bundle


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("dev", "pilot", "test", "wide-pilot", "wide-test"))
    args = parser.parse_args()
    if not __debug__:
        parser.error("Проверки обязательны")
    report(args.stage)
