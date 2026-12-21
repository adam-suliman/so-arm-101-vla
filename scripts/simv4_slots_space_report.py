"""Парные результаты по одним и тем же назначениям сцен для двух способов управления SmolVLA."""

from __future__ import annotations
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
from itertools import repeat

import numpy as np
from simv4_slots_space import (
    SETS,
    P,
    L,
    digest,
    read,
    OUT,
    EXP,
    check,
    freeze,
    options,
    verify,
    fingerprint,
    seal,
)
from simv4_audit import interval

DEST = EXP / "results-slots-space.json"


def cases_from(d):
    with (d / "episodes.jsonl").open(encoding="utf8") as f:
        for line in f:
            yield json.loads(line)


def other(root, expected):
    if root is None:
        return repeat(None, len(expected)), None
    d = OUT / root
    spec = read(d / "run.json")
    assert spec["cases"] == expected and spec["hash"] == fingerprint(expected)
    audit = d / ("square-audit.json" if root.startswith("square-") else "adaptive-rgb.json")
    verified = read(audit)
    if root.startswith("square-"):
        for name, sha in verified["sources"].items():
            assert digest(d / name) == sha
    else:
        assert verified["logs"] == digest(d / "episodes.jsonl")
        assert verified["spec"] == digest(d / "run.json")
    assert read(d / "policy.json")["checkpoint"] == "key4"
    return cases_from(d), digest(audit)


def observed(g):
    a = options(g)
    d = OUT / a.run
    primary, deps = verify(a)
    record = read(d / "run.json")
    assert record["cases"] == primary and record["files"] == deps and record["args"] == vars(a)
    audited = read(d / "checked.json")
    assert audited["spec"] == digest(d / "run.json") and audited["rows"] == digest(
        d / "episodes.jsonl"
    )
    exact = read(d / "exact-replay.json")
    assert (
        exact["original"] == digest(d / "checked.json")
        and exact["exact"]
        and exact["total"] == a.count
    )
    reference, ref_sha = other(a.paired, primary)
    rows = []
    for i, (scene, r, ref) in enumerate(zip(primary, cases_from(d), reference, strict=True)):
        assert r["id"] == scene["id"] and digest(d / (r["id"] + ".npz")) == r["track_sha"]
        good = bool(r["returned"] and r.get("success"))
        inside = bool(r["returned"] and r.get("full"))
        assert good == r["completed"] and inside == r["strict"]
        loc = r["decisions"][0]["scan"].get("estimate") if r["scans"] else None
        v = dict(
            group=g,
            series=a.run,
            index=i,
            seed=scene["seed"],
            id=scene["id"],
            x_mm=round(scene["start"][0] * 1000, 4),
            y_mm=round(scene["start"][1] * 1000, 4),
            goal_x_mm=round(scene["goal"][0] * 1000, 4),
            goal_y_mm=round(scene["goal"][1] * 1000, 4),
            outcome=r["outcome"],
            first=good and r["scans"] == 1,
            completed=good,
            full=inside,
            home=r["returned"],
            scans=r["scans"],
            predictions=r["n_actions"],
            sec=r["seconds"],
            mm=r.get("distance_mm"),
            yolo=loc.get("yolo_conf") if loc else None,
            track_sha256=r["track_sha"],
            paired=a.paired,
            ref_outcome=None,
            ref_success=None,
            ref_full=None,
            ref_sec=None,
            ref_mm=None,
            same_initial=None,
            initial_center_delta_mm=None,
        )
        if ref is not None:
            assert ref["id"] == r["id"]
            trial = OUT / a.paired / (r["id"] + ".npz")
            assert digest(trial) == ref["track_sha256"]
            v.update(
                ref_outcome=ref["outcome"],
                ref_success=bool(ref["returned"] and ref["success"]),
                ref_full=bool(ref["returned"] and ref["full"]),
                ref_sec=ref.get("seconds_total"),
                ref_mm=ref.get("distance_mm"),
                same_initial=r["initial"] == ref["initial"],
                initial_center_delta_mm=float(
                    np.linalg.norm(np.subtract(r["initial"][6:9], ref["initial"][6:9])) * 1000
                ),
            )
        rows.append(v)
    assert len(rows) == audited["n"]
    assert sum(r["completed"] for r in rows) == audited["completed"]
    return dict(
        audit=digest(d / "checked.json"),
        execution=digest(d / "execution.json"),
        paired=ref_sha,
        exact=digest(d / "exact-replay.json"),
        matches=exact["movement_ticks"],
        drops=exact["drop_ticks"],
        images=audited["images"],
        forecasts=audited["forecasts"],
    ), rows


def statistics(rows):
    n = len(rows)
    totals = {
        k: sum(int(r[k]) for r in rows)
        for k in ("first", "completed", "full", "home", "predictions")
    }
    result = dict(
        n=n,
        **totals,
        outcomes=dict(Counter(r["outcome"] for r in rows)),
        retried=sum(r["scans"] > 1 for r in rows),
        completion_ci95=interval(totals["completed"], n),
        full_ci95=interval(totals["full"], n),
    )
    for field, key in (("mm", "center_distance_mm_on_success"), ("sec", "duration_s")):
        x = [r[field] for r in rows if r[field] is not None and (field != "mm" or r["completed"])]
        if x:
            result[key] = dict(
                zip(("median", "p95", "max"), np.quantile(x, [0.5, 0.95, 1.0]).round(4).tolist())
            )
    return result


def paired(rows):
    from scipy.stats import binomtest

    observed = [r for r in rows if r["paired"] is not None]
    if not observed:
        return None
    out = dict(
        n=len(observed),
        same_initial=sum(r["same_initial"] for r in observed),
        max_reset_dist_mm=max(r["initial_center_delta_mm"] for r in observed),
    )
    for k, ref in (("completed", "ref_success"), ("full", "ref_full")):
        win = sum(r[k] and not r[ref] for r in observed)
        loss = sum(r[ref] and not r[k] for r in observed)
        out[k] = dict(
            both=sum(r[k] and r[ref] for r in observed),
            slots_only=win,
            key4_only=loss,
            slots=sum(r[k] for r in observed),
            key4=sum(r[ref] for r in observed),
            two_sided=float(binomtest(win, win + loss).pvalue) if win + loss else 1.0,
        )
    return out


def main():
    if not __debug__:
        raise ValueError("Проверки обязательны")
    check(3500, 0, 350, commit=2720)
    assert read(L) == freeze()
    groups = {}
    all_rows = []
    for g in SETS:
        source, rows = observed(g)
        groups[g] = dict(**source, metrics=statistics(rows), comparison=paired(rows))
        print(g, groups[g]["metrics"], groups[g]["comparison"])
        all_rows.extend(rows)
    assert len(all_rows) == len({r["seed"] for r in all_rows}) == 2048
    assert paired(all_rows)["n"] == 1792
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(all_rows[0]))
    writer.writeheader()
    writer.writerows(all_rows)
    content = stream.getvalue().encode("utf-8-sig")
    target = DEST.with_suffix(".csv")
    if target.exists():
        assert target.read_bytes() == content
    else:
        with target.open("xb") as f:
            f.write(content)
    total = statistics(all_rows)
    comparison = paired(all_rows)
    seal(
        DEST,
        dict(
            protocol=digest(P),
            selection=digest(L),
            summary=total,
            comparison=comparison,
            populations=groups,
            script=digest(Path(__file__).resolve()),
            table=hashlib.sha256(content).hexdigest(),
            interpretation="Fixed mix of six stress groups. Confidence intervals descriptive for this sample. "
            "Paired differences are for the full systems, including their sensing, speeds and retry mechanisms. "
            "The controller does not receive scene identifiers or true coordinates. Results compared after execution.",
        ),
    )
    print(total, comparison)


if __name__ == "__main__":
    main()
