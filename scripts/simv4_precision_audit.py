"""Read-back checks for SimV4 precision. No model or simulator is started by importing it."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import simv4_precision_plan as plan
from simv4_precision_plan import OUT, PLAN, CHOSEN, ext, read, digest, fingerprint, seal
from simv4_precision_service import MISSES
from src.simv4_cases import CELL, SETUP, HZ, labels
from src.simv4_score import score
from simv4_carry import event, analyze
from simv4_audit import interval, stats
import numpy as np

HERE = Path(__file__).resolve()
PAIRED = ("found", "completed", "strict", "first", "returned", "carried_complete", "carried_strict")


def sha(array):
    return hashlib.sha256(np.ascontiguousarray(array)).hexdigest()


def validated(a, rows, files):
    d = OUT / a.run
    spec = read(d / "run.json")
    expected_lock = digest(ext.LOCK) if a.phase in ("test", "known") else None
    assert spec["plan"] == digest(ext.P) and spec["lock"] == expected_lock
    assert spec["args"] == vars(a) and spec["files"] == files and a.precision_sha == digest(PLAN)
    assert spec["cases"] == rows and spec["hash"] == fingerprint(rows)
    assert spec["cell"] == CELL and spec["hz"] == HZ and spec["setup"] == SETUP
    assert a.windows == 1 and a.growth == 0.0 and a.checkpoint == CHOSEN and a.kit
    result = read(d / "result.json")
    assert result["spec"] == digest(d / "run.json") and result["rows"] == digest(
        d / "episodes.jsonl"
    )
    transport = read(d / "transport.json")
    assert transport["model"] == digest(OUT / a.checkpoint / "best.safetensors")
    assert (
        transport["result"] == digest(d / "result.json") and transport["n"] == result["query_count"]
    )
    assert result["n"] == len(rows) == a.count and transport["arm"] == a.precision
    return d, result


def episodes(folder, items):
    with (folder / "episodes.jsonl").open("rb") as stream:
        for case, line in zip(items, stream, strict=True):
            raw = json.loads(line)
            assert raw["id"] == case["id"]
            yield case, raw


def snapshot(model, frames, scan, enhanced, truth, goal):
    """CPU audit verifies the entire estimate downstream of a saved YOLO box."""
    from simv4_precision_local import verify, diagnostics

    assert len(frames) == 9
    summed = hashlib.sha256()
    for _, image in frames:
        summed.update(image)
    assert summed.hexdigest() == scan["rgb_sha256"]
    if "error" in scan:
        assert set(scan) == {"error", "rgb_sha256"} and scan["error"] in MISSES
        return dict(error=scan["error"], sha=scan["rgb_sha256"])
    assert set(scan) == {"features", "estimate", "rgb_sha256"}
    local = verify(model, frames, SETUP["wrist"], scan["estimate"], enhanced=enhanced)
    np.testing.assert_array_equal(ext.control.observed_features(local), scan["features"])
    # Ground truth and the true goal are used only below, after independently reconstructing the reply.
    center, axis = labels(truth)
    angle = (local["angle"] - axis[0] + np.pi / 2.0) % np.pi - np.pi / 2.0
    original = local.get("square_adjustment", {}).get("original", local["goal"])
    return dict(
        diagnostics(local),
        confidence=local["yolo_conf"],
        frame=local["yolo_frame"],
        retry=local["yolo_retry"],
        sha=scan["rgb_sha256"],
        center_mm=float(np.linalg.norm(center[0] - local["xy"]) * 1000.0),
        axis_deg=float(abs(np.rad2deg(angle))),
        before_mm=float(np.linalg.norm(np.subtract(original, goal)) * 1000.0),
        goal_mm=float(np.linalg.norm(np.subtract(local["goal"], goal)) * 1000.0),
    )


class Scans:
    """Tap the nine observation frames during the unmodified horizon_audit.replay pass."""

    def __init__(self, rig, camera, decisions, enhanced):
        self.rig = rig
        self.camera = camera
        self.decisions = iter(decisions)
        self.enhanced = enhanced
        self.block = 0
        self.views = []
        self.info = []

    def wrist(self, q, pose, goal):
        image = self.camera.wrist(q, pose, goal)
        if self.block:
            self.block -= 1
        else:
            self.views.append((np.asarray(q, dtype="<f8"), image))
            if len(self.views) == 9:
                record = next(self.decisions)
                self.info.append(
                    snapshot(self.rig, self.views, record["scan"], self.enhanced, pose, goal)
                )
                self.block = len(record["blocks"])
                self.views = []
        return image

    def finish(self, n):
        assert not self.views and not self.block and next(self.decisions, None) is None
        assert len(self.info) == n
        return self.info


def metrics(case, row, track, outputs, commands, observations):
    assert len(track) == len(commands) == row["total_steps"]
    assert row["n_actions"] == len(outputs) and track.shape == (len(track), 21)
    assert np.isfinite(track).all() and np.isfinite(commands).all()
    raw = [b["forecast"] for d in row["decisions"] for b in d["blocks"]]
    np.testing.assert_array_equal(np.asarray(raw).reshape(-1, 50, 6), outputs)
    if row["outcome"] == "no_search":
        assert "error" in observations[-1] and not row["strict"] and not row["completed"]
        assert not row["success"] and not row["full"]
    else:
        last = score(track[row["eval_from"] :], case["goal"])
        assert row["scored_seconds"] == last.pop("seconds")
        assert all(row[k] == v for k, v in last.items())
    begin, release = event(row, len(track))
    carry = (
        analyze(track[begin:], case["goal"], release) if release is not None else {"carried": False}
    )
    assert row["events"][0]["name"] == "scan" and row["events"][0]["begin"] == 0
    end = row["events"][0]["end"]
    measured = np.vstack([row["initial"], track[:end]])
    center, _ = labels(measured[:, 6:13])
    shift = np.linalg.norm(center - center[0], axis=1)
    return dict(
        id=case["id"],
        seed=case["seed"],
        group=case.get("stratum", "demo"),
        track_sha=row["track_sha"],
        commands_sha=sha(commands),
        initial_sha=sha(np.asarray(row["initial"])),
        first_scan_sha=sha(track[:end]),
        first_center_mm=(center[0] * 1000.0).tolist(),
        scanned_center_mm=(center[-1] * 1000.0).tolist(),
        max_scan_shift_mm=float(shift.max() * 1000.0),
        scans=observations,
        n_actions=len(raw),
        found="error" not in observations[0],
        outcome=row["outcome"],
        distance_mm=row.get("distance_mm"),
        completed=row["completed"],
        strict=row["strict"],
        first=row["completed"] and len(observations) == 1,
        returned=row["returned"],
        carried_complete=row["completed"] and carry["carried"],
        carried_strict=row["strict"] and carry["carried"],
        carry=carry,
    )


def inspect(d, a, case, row, params, rig, camera):
    path = d / (case["id"] + ".npz")
    observer = Scans(rig, camera, row["decisions"], a.precision == "refined")
    images = ext.replay(d, case, row, observer, a)
    predictions = ext.check_predictions(path, row, a, params)
    checks = observer.finish(row["scans"])
    with np.load(path, allow_pickle=False) as data:
        assert set(data.files) == {"initial", "track", "commands", "outputs"}
        result = metrics(case, row, data["track"], data["outputs"], data["commands"], checks)
    assert predictions == row["n_actions"] and images == predictions + 9 * len(checks)
    return result, images, predictions


def summarize(rows):
    seen = [scan for r in rows for scan in r["scans"] if "error" not in scan]
    changed = [s for s in seen if s["adjusted"]]
    return dict(
        n=len(rows),
        **{k: sum(r[k] for r in rows) for k in PAIRED},
        retries=sum(len(r["scans"]) > 1 for r in rows),
        found_scans=len(seen),
        adjusted=len(changed),
        edge=sum(s["edge"] for s in seen),
        projected=sum(s["projected"] for s in seen),
        extended=sum(s["extra_yolo"] for s in seen),
        worsened=sum(s["goal_mm"] > s["before_mm"] + 1.0e-8 for s in changed),
        before_mm=stats([s["before_mm"] for s in seen]),
        goal_mm=stats([s["goal_mm"] for s in seen]),
        center_mm=stats([s["center_mm"] for s in seen]),
        axis_deg=stats([s["axis_deg"] for s in seen]),
        completed_distance_mm=stats([r["distance_mm"] for r in rows if r["completed"]]),
        max_scan_shift_mm=stats([r["max_scan_shift_mm"] for r in rows]),
    )


def audit(a, rows, files):
    import cv2
    from so101_kinematics import SO101Kinematics
    from src.simv4_render import Renderer

    cv2.setNumThreads(1)
    d, result = validated(a, rows, files)
    rig = SO101Kinematics()
    sensor = Renderer(rig, SETUP, cache_views=0, fast=True)
    params = read(OUT / a.checkpoint / "info.json")["args"]
    pool, details = [], []
    images = predictions = 0
    for i, (case, row) in enumerate(episodes(d, rows)):
        record, count, number = inspect(d, a, case, row, params, rig, sensor)
        details.append(record)
        images += count
        predictions += number
        pool.append({k: v for k, v in row.items() if k not in ("events", "decisions")})
        if i % 16 == 0 or i + 1 == len(rows):
            print("PRECISION_AUDIT", a.run, i + 1, images, predictions, flush=True)
    assert all(result[k] == v for k, v in ext.control.stats(pool).items())
    assert images == 9 * sum(r["scans"] for r in pool) + predictions
    assert result["query_count"] == predictions + sum(r["scans"] for r in pool)
    report = dict(
        schema=plan.SCHEMA,
        plan=a.precision_sha,
        run=a.run,
        arm=a.precision,
        summary=summarize(details),
        records=details,
        rows=result["rows"],
    )
    seal(d / "inspection.json", report)
    out = dict(
        **result,
        images=images,
        forecasts=predictions,
        run=a.run,
        script=digest(HERE),
        plan=a.precision_sha,
        inspection=digest(d / "inspection.json"),
        transport=digest(d / "transport.json"),
        completion_ci95=interval(result["completed"], len(pool)),
        full_ci95=interval(result["full_cycle"], len(pool)),
    )
    seal(d / "checked.json", out)
    print("VERIFIED", a.run, out["outcomes"], images, predictions, flush=True)


def checked(a, rows, files):
    d, result = validated(a, rows, files)
    record = read(d / "checked.json")
    assert all(record[k] == v for k, v in result.items())
    assert (
        record["plan"] == digest(PLAN)
        and record["script"] == digest(HERE)
        and record["run"] == a.run
    )
    assert record["inspection"] == digest(d / "inspection.json") and record["transport"] == digest(
        d / "transport.json"
    )
    return d, record


def physical(sim, a, rows, files):
    """Same PhysX instance and exact case order within each run, all event boundaries preserved."""
    from simv4_slots_slip_physical import verify_replay

    d, record = checked(a, rows, files)
    blocks = []
    for i, (case, row) in enumerate(episodes(d, rows)):
        path = d / (case["id"] + ".npz")
        assert digest(path) == row["track_sha"]
        with np.load(path, allow_pickle=False) as data:
            ends = [item["end"] for item in row["events"]]
            initial, track = verify_replay(
                sim, case, data["commands"], ends, data["initial"], data["track"]
            )
        blocks.append(
            dict(id=case["id"], ticks=len(track), initial_sha=sha(initial), track_sha=sha(track))
        )
        if i % 16 == 0 or i + 1 == len(rows):
            print("PRECISION_PHYSICS", a.run, i + 1, flush=True)
    assert len(blocks) == record["n"]
    seal(
        d / "physical.json",
        dict(
            schema=plan.SCHEMA,
            run=a.run,
            n=len(rows),
            checked=digest(d / "checked.json"),
            bitwise=True,
            scalars=sum(21 * (r["ticks"] + 1) for r in blocks),
            records=blocks,
        ),
    )


def redetect(model, views, reply, enhanced):
    """GPU-only optional second inference from the re-rendered scan. No policy or scene parameters."""
    from simv4_precision_local import estimate, v, _agree

    try:
        value = (estimate if enhanced else v.six.localizer)(model, views, SETUP["wrist"])
    except ValueError as err:
        if str(err) not in MISSES:
            raise
        assert str(err) == reply["error"]
        return dict(error=str(err))
    recorded = reply["estimate"]
    variation = {}
    # Allow small GPU convolution roundoff on the same device, never an altered decision.
    for key in ("yolo_conf", "yolo_bbox", "yolo_retry_box", "yolo_retry_poly"):
        if key in recorded:
            diff = float(np.max(np.abs(np.subtract(value[key], recorded[key]))))
            assert np.isfinite(diff) and diff <= (2.0e-5 if key == "yolo_conf" else 0.01), (
                key,
                diff,
            )
            variation[key] = diff
            value[key] = recorded[key]
    _agree(value, recorded)
    return dict(
        variant=value.get("yolo_variant", "direct"), frame=value["yolo_frame"], difference=variation
    )


def confirm(a, rows, files):
    """Separate YOLO-only GPU pass checks both accepted boxes and every recorded failure."""
    import cv2
    from so101_kinematics import SO101Kinematics
    from src.simv4_render import Renderer

    cv2.setNumThreads(1)
    d, record = checked(a, rows, files)
    rig = SO101Kinematics()
    camera = Renderer(rig, SETUP, cache_views=0, fast=True)
    scan, indices = ext.control.scan_motion(ext.control.stations())
    reports = []
    for i, (case, row) in enumerate(episodes(d, rows)):
        path = d / (case["id"] + ".npz")
        assert digest(path) == row["track_sha"]
        with np.load(path, allow_pickle=False) as data:
            track, commands = data["track"], data["commands"]
        events = [e for e in row["events"] if e["name"] == "scan"]
        for j, (scan_event, decision) in enumerate(zip(events, row["decisions"], strict=True)):
            start, end = scan_event["begin"], scan_event["end"]
            np.testing.assert_array_equal(commands[start:end], scan)
            states = track[start:end][indices - 1]
            frames = [
                (r[:6].astype("<f8"), camera.wrist(r[:6], r[6:13], case["goal"])) for r in states
            ]
            pixels = hashlib.sha256()
            for _, image in frames:
                pixels.update(image)
            assert pixels.hexdigest() == decision["scan"]["rgb_sha256"]
            verdict = redetect(rig, frames, decision["scan"], a.precision == "refined")
            reports.append(dict(id=case["id"], index=j, sha=pixels.hexdigest(), **verdict))
            del frames
        if i % 16 == 0 or i + 1 == len(rows):
            print("PRECISION_CONFIRM", a.run, i + 1, len(reports), flush=True)
    assert len(reports) == record["query_count"] - record["forecasts"]
    seal(
        d / "confirmed.json",
        dict(
            schema=plan.SCHEMA,
            run=a.run,
            checked=digest(d / "checked.json"),
            n=len(rows),
            scans=len(reports),
            threshold=0.25,
            records=reports,
        ),
    )


def discordant(rows, key):
    assert rows
    a = sum(pair[0][key] for pair in rows)
    b = sum(pair[1][key] for pair in rows)
    won = [right["id"] for left, right in rows if right[key] and not left[key]]
    lost = [right["id"] for left, right in rows if left[key] and not right[key]]
    n = len(won) + len(lost)
    cutoff = min(len(won), len(lost))
    exact = min(1.0, 2 * sum(math.comb(n, k) for k in range(cutoff + 1)) / 2**n)
    return dict(base=a, refined=b, gained=won, lost=lost, delta=b - a, mcnemar_two_sided=exact)


def compare_group(rows):
    same_start = sum(x["initial_sha"] == y["initial_sha"] for x, y in rows)
    same_scan = sum(x["first_scan_sha"] == y["first_scan_sha"] for x, y in rows)
    same_image = sum(x["scans"][0]["sha"] == y["scans"][0]["sha"] for x, y in rows)
    delta = [
        np.linalg.norm(np.subtract(x["scanned_center_mm"], y["scanned_center_mm"])) for x, y in rows
    ]
    return dict(
        n=len(rows),
        base=summarize([x for x, _ in rows]),
        refined=summarize([y for _, y in rows]),
        paired={k: discordant(rows, k) for k in PAIRED},
        identical_reset=same_start,
        identical_scan=same_scan,
        identical_first_rgb=same_image,
        scanned_center_difference_mm=stats(delta),
        identical_commands=sum(x["commands_sha"] == y["commands_sha"] for x, y in rows),
    )


def comparison(phase):
    packs, items = {}, {}
    requested = None
    for arm in plan.ARMS:
        a, rows, files = plan.setup(phase, arm)
        d, _ = checked(a, rows, files)
        if requested is None:
            requested = rows
        assert requested == rows
        summary = read(d / "inspection.json")
        assert summary["run"] == a.run and summary["arm"] == arm and summary["plan"] == digest(PLAN)
        items[arm] = summary["records"]
        assert [c["seed"] for c in rows] == [r["seed"] for r in items[arm]]
        assert [c["id"] for c in rows] == [r["id"] for r in items[arm]]
        for filename in ("confirmed.json", "physical.json"):
            rec = read(d / filename)
            assert (
                rec["run"] == a.run
                and rec["n"] == len(rows)
                and rec["checked"] == digest(d / "checked.json")
            )
            if filename == "physical.json":
                assert rec["bitwise"] and [x["id"] for x in rec["records"]] == [
                    c["id"] for c in rows
                ]
            else:
                assert rec["threshold"] == 0.25 and rec["scans"] == sum(
                    len(r["scans"]) for r in items[arm]
                )
        packs[arm] = dict(
            run=a.run,
            hashes={
                name: digest(d / name)
                for name in (
                    "run.json",
                    "checked.json",
                    "inspection.json",
                    "physical.json",
                    "confirmed.json",
                )
            },
        )
    pairs = list(zip(items["base"], items["refined"], strict=True))
    assert all(x["id"] == y["id"] and x["group"] == y["group"] for x, y in pairs)
    groups = ("known",) if phase == "known" else plan.GROUPS
    parts = {k: compare_group([p for p in pairs if p[0]["group"] == k]) for k in groups}
    total = compare_group(pairs)
    assert sum(group["n"] for group in parts.values()) == len(pairs)
    summary = dict(
        schema=plan.SCHEMA,
        plan=digest(PLAN),
        phase=phase,
        n=len(pairs),
        verified=True,
        diagnostic=phase == "known",
        runs=packs,
        groups=parts,
        overall=total,
    )
    seal(plan.pair_path(phase), summary)
    print(
        "PRECISION_PAIR",
        phase,
        {key: (val["base"], val["refined"]) for key, val in total["paired"].items()},
        "identical first RGB",
        total["identical_first_rgb"],
        "of",
        len(pairs),
        flush=True,
    )
    return summary
