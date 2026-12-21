"""Exploratory contact timing relative to wrist exposure ticks. Requires the verified scan pair."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

from simv4_clearance_run import (
    DOC,
    LOG,
    OUT,
    LINKS,
    EPS,
    LAYOUTS,
    digest,
    name,
    pair_record,
    read,
    seal,
    stations,
    scan_motion,
)
from src.simv4_cases import labels, TABLE
import numpy as np

HERE = Path(__file__).resolve()
PAIR = DOC / "scan.json"
SCAN, ENDS = scan_motion(stations())


def time_series(initial, trace, touches):
    """Displacement after stabilization, before grip. Contact times are available at four substeps."""
    assert initial.shape == (21,) and trace.shape == (len(SCAN), 21)
    active = touches[(touches[:, 0] >= 0) & (touches[:, 5] > EPS)]
    shoulder = active[active[:, 1] == LINKS.index("shoulder")]
    any_links = sorted({LINKS[int(k)] for k in active[:, 1]})
    xy, theta = labels(np.vstack((initial[6:13], trace[:, 6:13])))
    shift = 1000.0 * np.linalg.norm(xy[1:] - xy[:1], axis=1)
    large = np.flatnonzero(shift > 1.0)
    first_shift = int(large[0]) if large.size else None
    # Index 0 in xy is the initial measurement. ENDS denotes exclusive command ends.
    exposures = xy[ENDS]
    distance = 1000.0 * np.linalg.norm(exposures[:, None, :] - exposures[None, :, :], axis=2)
    da = theta[ENDS, None] - theta[None, ENDS]
    axis_change = abs(np.rad2deg((da + np.pi / 2.0) % np.pi - np.pi / 2.0))
    at = np.unravel_index(distance.argmax(), distance.shape)
    result = dict(
        peak_mm=float(shift.max()),
        final_mm=float(shift[-1]),
        max_exposure_mm=float(distance.max()),
        exposure_pair=[int(v) + 1 for v in at],
        max_axis_change_deg=float(axis_change.max()),
        max_grip_N=float(trace[:, 19:21].max()),
        first_gt1_tick=first_shift,
        links=any_links,
        moved_without_contact=bool(large.size and not len(active)),
    )
    if len(shoulder):
        first = shoulder[np.argmin(shoulder[:, 0])]
        substep = int(first[0])
        tick = substep // 4
        result.update(
            first_shoulder_substep=substep,
            first_shoulder_tick=tick,
            approach_station=int(np.searchsorted(ENDS, tick, side="right")) + 1,
            before_impact_mm=float(shift[:tick].max(initial=0.0)),
            lag_ticks=first_shift - tick if large.size else None,
            peak_contact_Ns=float(shoulder[:, 5].max()),
            first_contact_point_mm=((first[7:10] - [0.0, 0.0, TABLE]) * 1000.0).tolist(),
        )
    return result


def rows(layout):
    folder = OUT / name("scan", layout)
    all_rows = []
    with (folder / LOG).open(encoding="utf8") as lines:
        for line in lines:
            record = json.loads(line)
            uid = record["id"]
            trace = folder / (uid + ".npz")
            contact = folder / "contacts" / (uid + ".npy")
            assert record["track_sha"] == digest(trace) and record["contact_sha"] == digest(contact)
            with np.load(trace, allow_pickle=False) as z:
                np.testing.assert_array_equal(z["commands"], SCAN)
                values = time_series(z["initial"], z["track"], np.load(contact, allow_pickle=False))
            (reported,) = record["clearance"]["phases"]
            assert abs(reported["drift"]["peak_mm"] - values["peak_mm"]) < 1.0e-8
            assert abs(reported["drift"]["end_mm"] - values["final_mm"]) < 1.0e-8
            assert reported["drift"]["first_mm"] == values["first_gt1_tick"]
            assert sorted(reported["contact"]["links"]) == values["links"]
            if "shoulder" in values["links"]:
                assert (
                    reported["contact"]["links"]["shoulder"]["first_tick"]
                    == values["first_shoulder_tick"]
                )
            all_rows.append(dict(id=uid, seed=record["seed"], group=record["group"], **values))
    return all_rows


def stats(data):
    def values(key, records):
        x = [r[key] for r in records if r.get(key) is not None]
        if not x:
            return None
        return dict(
            n=len(x),
            minimum=min(x),
            median=float(np.median(x)),
            p95=float(np.percentile(x, 95)),
            maximum=max(x),
        )

    moved = [r for r in data if r["peak_mm"] > 1.0]
    contacts = [r for r in data if "shoulder" in r["links"]]
    return dict(
        n=len(data),
        moved=len(moved),
        shoulder=len(contacts),
        links=dict(Counter(k for r in data for k in r["links"])),
        shoulder_without_gt1=sum(r["peak_mm"] <= 1.0 for r in contacts),
        gt1_without_shoulder=sum("shoulder" not in r["links"] for r in moved),
        gt1_before_shoulder=sum(
            r.get("lag_ticks") is not None and r["lag_ticks"] < 0 for r in moved
        ),
        silent_fingers_at_gt1=sum(r["max_grip_N"] == 0.0 for r in moved),
        by_first_station=dict(Counter(str(r["approach_station"]) for r in contacts)),
        before_impact_mm=values("before_impact_mm", contacts),
        lag_ticks=values("lag_ticks", contacts),
        max_exposure_mm=values("max_exposure_mm", data),
        moved_exposure_mm=values("max_exposure_mm", moved),
        inconsistent={
            str(threshold): sum(r["max_exposure_mm"] > threshold for r in data)
            for threshold in (1, 5, 10, 20, 40)
        },
        max_axis_change_deg=values("max_axis_change_deg", data),
        axes_gt5=sum(r["max_axis_change_deg"] > 5.0 for r in data),
        worst_exposure=max(data, key=lambda r: r["max_exposure_mm"]),
    )


def report():
    assert read(PAIR) == pair_record("scan")
    views = {layout: rows(layout) for layout in LAYOUTS}
    left, right = views.values()
    assert [(r["seed"], r["id"]) for r in left] == [(r["seed"], r["id"]) for r in right]
    details = {}
    for layout, data in views.items():
        groups = {
            g: stats([r for r in data if r["group"] == g])
            for g in sorted({r["group"] for r in data})
        }
        details[layout] = dict(overall=stats(data), groups=groups)
    return dict(
        schema="clearance-timing-1",
        scope="descriptive, first scan only",
        script=digest(HERE),
        pair=digest(PAIR),
        ends_exclusive=ENDS.tolist(),
        layouts=details,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Проверки обязательны")
    path = DOC / "timing.json"
    seal(path, report())
    print("TIMING", path, digest(path))
