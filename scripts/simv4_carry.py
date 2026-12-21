"""Вторичный аудит фактического переноса. Никакие пороги исходных экспериментов не меняет."""

from __future__ import annotations
import argparse
import csv
import io
import json
from pathlib import Path
import re
import sys

from simv4_budget import ROOT, OUT, check

sys.path.insert(0, str(ROOT))
import numpy as np
from src.simv4_cases import TABLE, HZ, EXP, vertices, fingerprint
from src.simv4_manifest import digest
from simv4_protocol import seal


def read(path):
    return json.loads(path.read_bytes())


def gap_length(mask):
    at = np.arange(len(mask))
    if not at.size:
        return 0
    return int((at - np.maximum.accumulate(np.where(mask, -1, at))).max())


def event(row, n):
    if "events" not in row:
        e = row["ends"]
        assert len(e) == 8 and e[-1] == n
        return 0, (e[5], e[6])
    events = row["events"]
    assert events[-1]["end"] == n
    if "name" in events[0]:
        # 50×6 variants always use the same fixed clock. No access to teacher actions.
        from src.simv4_horizon import ENDS

        at = int(row["eval_from"])
        last = [e for e in events if e["begin"] >= at and e["name"] == "predict"]
        if not last:
            return None, None
        assert last[0]["begin"] == at
        if last[-1]["end"] < at + int(ENDS[6]):
            return at, None
        return at, (int(ENDS[5]), int(ENDS[6]))
    at = [e["begin"] for e in events if e["phase"] == "align"]
    if not at:
        return None, None
    at = at[-1]
    assert row.get("eval_from", at) == at
    close = [e for e in events if e["phase"] == "release" and e["begin"] >= at]
    if not close:
        return at, None
    assert len(close) == 1
    return at, (close[0]["begin"] - at, close[0]["end"] - at)


def analyze(track, goal, release):
    """Все времена относительно начала последнего подхода, метры и секунды только внутри расчёта."""
    if not (
        isinstance(track, np.ndarray)
        and track.ndim == 2
        and track.shape[1] == 21
        and len(track) >= 6
        and np.isfinite(track).all()
    ):
        raise ValueError("Нужен конечный трек PhysX из 21 канала")
    out = dict(
        lift_tick=None,
        open_tick=None,
        free_tick=None,
        last_contact_tick=None,
        carried=False,
        held_at_open=False,
        arrival_mm=None,
        carried_mm=None,
        start_distance_mm=None,
        progress_fraction=None,
        bilateral_fraction=None,
        contact_gap_ticks=None,
        off_early=False,
    )
    xyz = vertices(track[:, 6:13])
    centers = (xyz[:, :, :2].max(1) + xyz[:, :, :2].min(1)) * 0.5
    near = xyz[:, :, 2].min(1) - TABLE
    forces = track[:, 19:21]
    pair = (forces.min(1) > 0.005) & (track[:, 5] < 0.65)
    empty = forces.max(1) < 0.005
    raised = pair & (near > 0.020)
    high = np.flatnonzero(np.convolve(raised.astype(int), np.ones(6, dtype=int), "valid") == 6)
    dist = float(np.linalg.norm(centers[0] - goal))
    out["start_distance_mm"] = dist * 1000.0
    if not high.size:
        return out
    start = int(high[0])
    out["lift_tick"] = start
    free = np.flatnonzero(empty & (track[:, 5] > 0.8) & (np.arange(len(track)) >= start + 6))
    if free.size:
        out["free_tick"] = int(free[0])
    if release is None:
        return out
    t, end = release
    assert 0 < t < end <= len(track)
    out["open_tick"] = t
    if t < start + 6:
        return out
    block = slice(start, t)
    gap = gap_length(empty[block])
    paired = np.flatnonzero(pair[block])
    last = int(paired[-1]) + start
    arrival = float(np.linalg.norm(centers[last] - goal))
    held = bool(last >= t - 5 and free.size and t <= free[0] < end)
    valid = held and gap < 3
    out.update(
        carried=valid,
        held_at_open=held,
        last_contact_tick=last,
        carried_mm=float(np.linalg.norm(centers[last] - centers[start])) * 1000.0,
        arrival_mm=arrival * 1000.0,
        contact_gap_ticks=gap,
        bilateral_fraction=float(pair[block].mean()),
        off_early=bool(free.size and free[0] < t),
    )
    if dist >= 0.085:
        out["progress_fraction"] = 1.0 - arrival / dist
    return out


EMPTY = dict(
    lift_tick=None,
    open_tick=None,
    free_tick=None,
    last_contact_tick=None,
    carried=False,
    held_at_open=False,
    arrival_mm=None,
    carried_mm=None,
    start_distance_mm=None,
    progress_fraction=None,
    bilateral_fraction=None,
    contact_gap_ticks=None,
    off_early=False,
)


def collect(run):
    d = OUT / run
    index = read(d / "run.json")
    logs = d / "episodes.jsonl"
    audit = next(
        p
        for name in ("adaptive-rgb.json", "online-rgb.json", "checked.json", "audit.json")
        if (p := d / name).exists()
    )
    evidence = read(audit)
    assert digest(logs) == evidence.get("logs", evidence.get("logs_sha256", evidence.get("rows")))
    tracks = {}
    if "tracks_sha256" in evidence:
        tracks = read(d / "tracks.json")
        assert fingerprint(tracks) == evidence["tracks_sha256"]
    rows = []
    with logs.open(encoding="utf8") as lines:
        for case, line in zip(index["cases"], lines, strict=True):
            r = json.loads(line)
            assert case["id"] == r["id"]
            p = d / (r["id"] + ".npz")
            sha = digest(p) if p.exists() else None
            expected = r.get("track_sha256", r.get("track_sha", tracks.get(p.name)))
            if expected is not None:
                assert sha == expected, p
            valid = bool(r.get("success") and r.get("returned", True))
            full = bool(r.get("full") and r.get("returned", True))
            item = dict(EMPTY)
            if p.is_file():
                with np.load(p, allow_pickle=False) as data:
                    if "track" in data:
                        assert expected is not None, p
                        tr = data["track"]
                        a, opening = event(r, len(tr))
                        if a is not None:
                            item = analyze(tr[a:], np.asarray(case["goal"]), opening)
                            assert (item["lift_tick"] is not None) == bool(r.get("lift")), p
            if valid:
                assert item["lift_tick"] is not None and item["free_tick"] is not None, p
            rows.append(
                dict(
                    run=run,
                    id=r["id"],
                    accepted=valid,
                    full=full,
                    returned=r.get("returned"),
                    outcome=r["outcome"],
                    controlled=valid and item["held_at_open"],
                    sustained=valid and item["carried"],
                    sustained_full=full and item["carried"],
                    **item,
                    track=sha,
                )
            )
    assert len(rows) == evidence["n"]
    assert sum(r["accepted"] for r in rows) == evidence.get("completed", evidence.get("success"))

    def stat(name):
        a = [r[name] for r in rows if r["sustained"] and r[name] is not None]
        return (
            dict(n=len(a), p05_p50_p95=np.percentile(a, [5, 50, 95]).round(5).tolist())
            if a
            else None
        )

    total = {
        k: sum(r[k] for r in rows)
        for k in ("accepted", "full", "controlled", "sustained", "sustained_full", "off_early")
    }
    report = dict(
        n=len(rows),
        verified_by=digest(audit),
        logs=digest(logs),
        **total,
        with_home=sum(r["returned"] is not None for r in rows),
        accepted_without_sustained=[r["id"] for r in rows if r["accepted"] and not r["sustained"]],
        sustained_only={
            k: stat(k)
            for k in (
                "arrival_mm",
                "start_distance_mm",
                "carried_mm",
                "progress_fraction",
                "bilateral_fraction",
                "contact_gap_ticks",
            )
        },
    )
    print(
        run, "n", len(rows), total, "mm", stat("carried_mm"), "progress", stat("progress_fraction")
    )
    return report, rows


def report(names, tag):
    if (
        not __debug__
        or len(set(names)) != len(names)
        or not all(re.fullmatch(r"[a-z0-9_-]+", n) for n in [*names, tag])
    ):
        raise ValueError("Требуются уникальные имена запусков и проверки Python")
    groups = {}
    stream = io.StringIO()
    writer = None
    for n in names:
        groups[n], rows = collect(n)
        if writer is None:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
        writer.writerows(rows)
    content = stream.getvalue().encode("utf-8-sig")
    doc = EXP / ("carry-" + tag + ".csv")
    if doc.exists():
        assert doc.read_bytes() == content
    else:
        with doc.open("xb") as f:
            f.write(content)
    seal(
        doc.with_suffix(".json"),
        dict(
            schema="contact-support-v1",
            hz=HZ,
            csv=digest(doc),
            source=digest(Path(__file__)),
            groups=groups,
            rule="Keep every start in the denominator. Inspect the last executed approach. Require original success and, "
            "for cycles, home. Require at least one two-finger contact in the five ticks before scheduled opening, "
            "after a verified lift. First fully free frame must be within the opening interval. "
            "Sustained adds no three consecutive frames with both fingertip forces <0.005 N before opening. "
            "Distance is horizontal displacement between the start of the first 6-tick verified lift and the final "
            "bilateral contact before opening. Progress is fractional reduction in center distance to the goal by that "
            "last contact, only for starts 85 mm or further. It is descriptive and does not change acceptance.",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("runs", nargs="+")
    args = parser.parse_args()
    check(2980, 0, 360, commit=2500)
    report(args.runs, args.tag)
