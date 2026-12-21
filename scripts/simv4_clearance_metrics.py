"""Contact and displacement metrics, computed only after the real simulation commands."""

from __future__ import annotations

from collections import Counter
import math
import numpy as np

from simv4_clearance_physics import COLUMNS, EPS, LINKS, HZ, contact_info, displacement
from src.simv4_cases import labels
from src.simv4_action import PHASES
from src.simv4_horizon import ENDS, STRIDE


def sections(events, ticks):
    """Label each 10-command block by its place in the fixed native controller clock."""
    position, clock = 0, 0
    spans = []
    for e in events:
        name, begin, end = e["name"], e["begin"], e["end"]
        assert begin == position and end > begin
        position = end
        if name == "scan":
            clock = 0
        if name == "predict":
            assert end - begin == STRIDE
            phase = int(np.searchsorted(ENDS, clock, side="right"))
            name = PHASES[phase] if phase < len(PHASES) else "settle"
            clock += STRIDE
        if spans and spans[-1]["name"] == name and name != "scan":
            spans[-1]["end"] = end
        else:
            spans.append(dict(name=name, begin=begin, end=end))
    assert spans[0]["name"] == "scan" and position == ticks
    return spans


def diagnostics(case, row, initial, trace, contacts):
    n = len(trace)
    assert contacts.shape == (len(contacts), len(COLUMNS)) and np.isfinite(contacts).all()
    assert np.all((contacts[:, 0] >= -4 * HZ) & (contacts[:, 0] < 4 * n))
    assert np.all((contacts[:, 1] >= 0) & (contacts[:, 1] < len(LINKS)))
    assert np.all(contacts[:, 3] <= contacts[:, 2])
    assert np.array_equal(contacts[:, 3] > 0, contacts[:, 5] > EPS)
    initial_xy = labels(initial[6:13])[0][0]
    start_delta = float(np.linalg.norm(initial_xy - case["start"]) * 1000.0)
    records = sections(row["events"], n)
    scan = 0
    for span in records:
        begin, end = span["begin"], span["end"]
        span["contact"] = contact_info(contacts, begin, end)
        if span["name"] != "scan":
            continue
        pre = initial if not begin else trace[begin - 1]
        span["drift"] = displacement(pre, trace[begin:end])
        if "decisions" in row:
            message = row["decisions"][scan]["scan"]
            if "estimate" in message:
                loc = message["estimate"]
                center, angle = labels(trace[end - 1, 6:13])
                da = (loc["angle"] - angle[0] + np.pi / 2) % np.pi - np.pi / 2
                span["perception"] = dict(
                    rabbit_mm=float(np.linalg.norm(center[0] - loc["xy"]) * 1000),
                    goal_mm=float(np.linalg.norm(np.subtract(case["goal"], loc["goal"])) * 1000),
                    axis_deg=float(np.rad2deg(abs(da))),
                    confidence=loc["yolo_conf"],
                )
            else:
                span["error"] = message["error"]
        scan += 1
    assert scan == row["scans"]
    reset = contact_info(contacts, -HZ, 0)
    return dict(reset_shift_mm=start_delta, reset=reset, phases=records)


def concise(row):
    detail = row["clearance"]
    phases = detail["phases"]
    first = phases[0]
    drift = first["drift"]
    reset = detail["reset"]["links"]
    scans = [p for p in phases if p["name"] == "scan"]

    def shoulder(span):
        return "shoulder" in span["contact"]["links"]

    def any_phase(*names):
        return any(shoulder(p) and p["name"] in names for p in phases)

    info = dict(
        id=row["id"],
        group=row["group"],
        seed=row["seed"],
        reset_shoulder="shoulder" in reset,
        reset_shift_mm=detail["reset_shift_mm"],
        first_shoulder=shoulder(first),
        any_scan_shoulder=any_phase("scan"),
        first_any_contact=bool(first["contact"]["active"]),
        first_finger=any(k in first["contact"]["links"] for k in ("jaw", "gripper")),
        first_peak_mm=drift["peak_mm"],
        first_end_mm=drift["end_mm"],
        first_peak_gt1=drift["peak_mm"] > 1.0,
        first_end_gt1=drift["end_mm"] > 1.0,
        scan_impulse_Ns=max(
            p["contact"]["links"].get("shoulder", {}).get("peak_Ns", 0.0) for p in scans
        ),
        first_mm_tick=drift["first_mm"],
    )
    if "completed" in row:
        info.update(
            completed=row["completed"],
            full_cycle=row["strict"],
            returned=row["returned"],
            first_pass=row["completed"] and row["scans"] == 1,
            retry=row["scans"] > 1,
            outcome=row["outcome"],
            search_failure=any("error" in p for p in scans),
            carrying_shoulder=any_phase("lift", "transfer", "lower"),
            transfer_shoulder=any_phase("transfer"),
            release_shoulder=any_phase("release", "retreat"),
            home_shoulder=any_phase("home"),
            non_scan_shoulder=any(shoulder(p) for p in phases if p["name"] != "scan"),
            clean_completed=bool(
                row["completed"]
                and not reset
                and not any(p["contact"]["active"] for p in scans)
                and drift["peak_mm"] <= 1.0
                and detail["reset_shift_mm"] <= 1.0
            ),
            first_xy_mm=first.get("perception", {}).get("rabbit_mm"),
            first_goal_mm=first.get("perception", {}).get("goal_mm"),
            first_axis_deg=first.get("perception", {}).get("axis_deg"),
        )
    return info


def metrics(rows):
    assert rows

    def percentile(values, percent):
        v = sorted(values)
        i, remainder = divmod((len(v) - 1) * percent, 100)
        return v[i] if remainder == 0 else v[i] + (v[i + 1] - v[i]) * (remainder / 100.0)

    fields = [k for k, v in rows[0].items() if isinstance(v, bool)]
    out = dict(n=len(rows), **{k: sum(int(r[k]) for r in rows) for k in fields})
    for k in (
        "reset_shift_mm",
        "first_peak_mm",
        "first_end_mm",
        "scan_impulse_Ns",
        "first_xy_mm",
        "first_goal_mm",
        "first_axis_deg",
    ):
        values = [r[k] for r in rows if r.get(k) is not None]
        if values:
            out[k] = dict(
                n=len(values),
                median=percentile(values, 50),
                p95=percentile(values, 95),
                maximum=max(values),
            )
    if "outcome" in rows[0]:
        out["outcomes"] = dict(Counter(r["outcome"] for r in rows))
    return out


def summarize(rows):
    return dict(
        overall=metrics(rows),
        groups={
            g: metrics([r for r in rows if r["group"] == g])
            for g in sorted({r["group"] for r in rows})
        },
    )


def discordant(first, second):
    assert len(first) == len(second)
    table = {}
    for k, v in first[0].items():
        if not isinstance(v, bool):
            continue
        counts = Counter((a[k], b[k]) for a, b in zip(first, second, strict=True))
        lost, gained = counts[(True, False)], counts[(False, True)]
        n = lost + gained
        two_sided = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(lost, gained) + 1)) / 2**n)
        table[k] = dict(
            both=counts[(True, True)],
            original_only=lost,
            shifted_only=gained,
            neither=counts[(False, False)],
            delta_count=gained - lost,
            exact_p=float(two_sided),
        )
    return table


def paired(a, b):
    assert a and [(r["seed"], r["id"], r["group"]) for r in a] == [
        (r["seed"], r["id"], r["group"]) for r in b
    ]
    return dict(
        overall=discordant(a, b),
        groups={
            g: discordant([r for r in a if r["group"] == g], [r for r in b if r["group"] == g])
            for g in sorted({r["group"] for r in a})
        },
    )
