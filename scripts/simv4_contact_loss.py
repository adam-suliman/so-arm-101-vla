"""Высота потери контакта по физическому треку. Метрика дополняет зарегистрированную проверку раскрытия."""

import argparse
import csv
import io
from pathlib import Path
import json

import numpy as np

from simv4_budget import check, OUT, ROOT
from simv4_audit import read, stats, interval
from simv4_protocol import seal
from simv4_online_run import PULSES, pulse
from src.simv4_cases import EXP, TABLE, HZ, vertices
from src.simv4_manifest import digest

PLAN = EXP / "contact-loss-protocol.json"
SERIES = {**{k: "live-final-" + k for k in PULSES}, "adaptive": "ad-final-loss"}


def plan():
    return dict(
        schema="physical-loss-supplement-1",
        runs=SERIES,
        original_metric="The original field combines "
        "both contact forces below threshold and joint position >0.65 rad. It can lag until the figure is on the mat.",
        revised="Identify onset independently of finger angle by three consecutive frames without contact "
        "after an earlier bilateral grip of 6 frames. Search from first changed gripper command in the marked "
        "phase through its end. Both contacts must stay below 0.005 N. Declare an airborne fall above 20 mm "
        "only if the lowest hull vertex reaches 12 mm or below within 15 ticks after first contact loss, "
        "with at least 8 mm net descent. Count release at a lower height separately. "
        "Each sample is at a control tick, not a substep.",
        recovery="Report actual second pickups separately from on-target reviews. Only count successes with return.",
        alternate="This analysis is additive. Do not substitute these counts for registered success metrics.",
        development="Diagnostic issue discovered on addevloss, 24 dev shots with forced opening",
        files={
            p.relative_to(ROOT).as_posix(): digest(p)
            for p in [
                Path(__file__).resolve(),
                ROOT / "scripts/simv4_online_run.py",
                ROOT / "src/simv4_cases.py",
                EXP / "hull.json",
            ]
        },
    )


def consecutive(events, n):
    x = np.asarray(events, dtype=np.int64)
    return (
        np.flatnonzero(np.convolve(x, np.ones(n, dtype=int), "valid") == n)
        if len(x) >= n
        else np.empty(0, dtype=int)
    )


def detect(track, cmd, issued, events, kind):
    z = 1000 * (vertices(track[:, 6:13])[:, :, 2].min(1) - TABLE)
    force = track[:, 19:21]
    grip = (force.min(1) > 0.005) & (track[:, 5] < 0.65) & (z > 20.0)
    held = consecutive(grip, 6) + 5
    clear = consecutive((force < 0.005).all(1), 3)
    diff = np.flatnonzero(abs(cmd[:, 5] - issued[:, 5]) > 1.0e-7)
    status = dict(
        command_tick=None,
        contact_tick=None,
        above20=False,
        at_contact_loss_mm=None,
        sustained_release=False,
        fallen=False,
        approached_surface_mm=None,
        delay_ticks=None,
        fall_time_s=None,
    )
    np.testing.assert_allclose(cmd[:, :5], issued[:, :5], rtol=0.0, atol=1.0e-7)
    if not len(diff):
        return status
    first = int(diff[0])
    target = next(e for e in events if e["phase"] == PULSES[kind][0])
    a, b = target["begin"], target["end"]
    assert first >= a and diff[-1] < b
    np.testing.assert_allclose(cmd[a:b], pulse(issued[a:b], kind), rtol=0.0, atol=1.0e-7)
    status["command_tick"] = first
    matches = [int(t) for t in clear if first <= t < b and np.any(held < t)]
    if not matches:
        return status
    k = matches[0]
    last = min(len(track), k + 16)
    near = np.flatnonzero(z[k:last] <= 12.0)
    bottom = float(z[k:last].min())
    airborne = bool(z[k] > 20.0)
    lower = bool(len(near) and bottom <= z[k] - 8.0)
    old = np.flatnonzero((force[a:b] < 0.005).all(1) & (track[a:b, 5] > 0.65))
    return dict(
        status,
        contact_tick=k,
        above20=airborne,
        at_contact_loss_mm=float(z[k]),
        sustained_release=True,
        fallen=airborne and lower,
        approached_surface_mm=bottom,
        delay_ticks=int(a + old[0] - k) if len(old) else None,
        fall_time_s=float(near[0] / HZ) if len(near) else None,
    )


def analyze(name):
    d = OUT / name
    args = read(d / "run.json")["args"]
    audit = read(
        d / ("adaptive-rgb.json" if (d / "adaptive-rgb.json").is_file() else "online-rgb.json")
    )
    assert audit["logs"] == digest(d / "episodes.jsonl")
    records = [json.loads(line) for line in (d / "episodes.jsonl").read_bytes().splitlines()]
    values = []
    for r in records:
        metric = dict(
            command_tick=None,
            contact_tick=None,
            above20=False,
            at_contact_loss_mm=None,
            sustained_release=False,
            fallen=False,
            approached_surface_mm=None,
            delay_ticks=None,
            fall_time_s=None,
        )
        stress = r.get("stress", {})
        p = d / (r["id"] + ".npz")
        if r.get("events"):
            assert digest(p) == r["track_sha256"]
            with np.load(p, allow_pickle=False) as pack:
                metric = detect(
                    pack["track"], pack["commands"], pack["issued"], r["events"], args["pulse"]
                )
        assert bool(stress.get("injected")) == (metric["command_tick"] is not None)
        complete = bool(r.get("completed"))
        decisions = r.get("decisions", [])
        values.append(
            dict(
                run=name,
                id=r["id"],
                kind=args["pulse"],
                completed=complete,
                full=bool(r.get("completed_full")),
                picked_again=bool(complete and r.get("regrasp")),
                rechecked=bool(
                    complete and decisions and decisions[-1]["reason"] == "reobserved_on_target"
                ),
                **metric,
                original_loss=bool(stress.get("physical_loss")),
                original_mm=stress.get("height_on_separation_mm"),
                track_sha=r.get("track_sha256"),
            )
        )

    def total(k):
        return sum(int(v[k]) for v in values)

    def stat(key):
        seq = [v[key] for v in values if v[key] is not None]
        return stats(seq) if seq else None

    loss = [v for v in values if v["fallen"]]
    success = sum(r["completed"] for r in loss)
    info = dict(
        n=len(values),
        completed=total("completed"),
        old=total("original_loss"),
        released=total("sustained_release"),
        release_above20=total("above20"),
        airborne=len(loss),
        recovered=success,
        regrasp=sum(r["picked_again"] for r in loss),
        rechecked=sum(r["rechecked"] for r in loss),
        recovery_ci95=interval(success, len(loss)) if loss else None,
        original_mm=stat("original_mm"),
        height_mm=stat("at_contact_loss_mm"),
        delay_frames=stat("delay_ticks"),
        logs_sha=audit["logs"],
    )
    print(
        "LOSS",
        name,
        info["airborne"],
        info["recovered"],
        info["regrasp"],
        info["rechecked"],
        info["height_mm"],
        "delay",
        info["delay_frames"],
        flush=True,
    )
    return info, values


def report(groups, suffix):
    part = {}
    summary = []
    for phase, folder in groups.items():
        info, rows = analyze(folder)
        summary += rows
        part[phase] = info
    s = io.StringIO()
    writer = csv.DictWriter(s, fieldnames=list(summary[0]))
    writer.writeheader()
    writer.writerows(summary)
    path = EXP / ("results-contact-loss-" + suffix + ".csv")
    data = s.getvalue().encode("utf-8-sig")
    if path.exists():
        assert path.read_bytes() == data
    else:
        with path.open("xb") as f:
            f.write(data)
    seal(path.with_suffix(".json"), dict(parts=part, plan=digest(PLAN), csv=digest(path)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["dev", "freeze", "adaptive", "online"])
    a = p.parse_args()
    if not __debug__:
        raise RuntimeError("Включите assert")
    check(1450, 0, 230, commit=1330)
    if a.stage == "dev":
        analyze("addevloss")
    elif a.stage == "freeze":
        if not PLAN.exists():
            assert all(not (OUT / n).exists() for n in SERIES.values())
        seal(PLAN, plan())
    else:
        assert plan() == read(PLAN)
        report(
            {k: v for k, v in SERIES.items() if (k == "adaptive") == (a.stage == "adaptive")},
            a.stage,
        )
