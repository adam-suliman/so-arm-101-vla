"""Парное сравнение смены параметров приводов и контакта в записанной симуляции SO-101."""

from __future__ import annotations

from collections import Counter
import csv
import io
import json
from math import comb
from pathlib import Path
from statistics import median

import simv4_slots_dynamics as d

REPORT = d.EXP / "dynamics-summary.json"
TABLE = REPORT.with_suffix(".csv")


def pairs(baseline, candidate, key):
    """Точное двустороннее сравнение. Разные пары нельзя смешивать по номеру строки."""
    assert len(baseline) == len(candidate) > 0
    only_l = []
    only_r = []
    both = 0
    for a, b in zip(baseline, candidate, strict=True):
        assert (a["id"], a["seed"]) == (b["id"], b["seed"])
        if a[key] and b[key]:
            both += 1
        elif a[key]:
            only_l.append(a["id"])
        elif b[key]:
            only_r.append(b["id"])
    down, up = len(only_l), len(only_r)
    n = down + up
    p = min(1.0, 2.0 * sum(comb(n, k) for k in range(min(up, down) + 1)) / (2**n))
    return dict(
        n=len(baseline),
        gain=up,
        loss=down,
        both=both,
        neither=len(baseline) - n - both,
        net_pp=100 * (up - down) / len(baseline),
        exact_two_sided=p,
        gained=only_r,
        lost=only_l,
    )


def compare(baseline, candidate):
    return {
        m: pairs(baseline, candidate, m)
        for m in ("lift", "completed", "completed_full", "returned")
    }


def summary(rows):
    n = len(rows)
    totals = {
        m: sum(s[m] for s in rows) for m in ("lift", "completed", "completed_full", "returned")
    }
    offsets = [x["distance_mm"] for x in rows if x["completed"]]
    return dict(
        n=n,
        **totals,
        completion_ci95=d.interval(totals["completed"], n),
        full_ci95=d.interval(totals["completed_full"], n),
        error_mm_median_success=median(offsets) if offsets else None,
        misses=dict(Counter(s["outcome"] for s in rows if not s["completed"])),
    )


def reduced(row, scene):
    assert row["id"] == scene["id"]
    if "seed" in row:
        assert row["seed"] == scene["seed"]
    assert bool(row["completed"]) == bool(row.get("success") and row["returned"])
    full = bool(row["completed_full"] if "completed_full" in row else row["strict"])
    assert full == bool(row.get("full") and row["returned"])
    assert not full or row["completed"]
    return dict(
        id=row["id"],
        seed=scene["seed"],
        outcome=row["outcome"],
        lift=bool(row.get("lift")),
        completed=bool(row["completed"]),
        completed_full=full,
        returned=bool(row["returned"]),
        distance_mm=row.get("distance_mm"),
        margin_mm=row.get("margin_mm"),
    )


def native(kind, key, scenes, chosen):
    name = d.label(kind, "test", key)
    root = d.OUT / name
    v = d.read(root / "checked.json")
    spec = d.read(root / "run.json")
    ex = d.read(root / "execution.json")
    replica = d.read(root / "exact.json")
    assert spec["cases"] == scenes and spec["hash"] == d.fingerprint(scenes)
    assert spec["args"]["checkpoint"] == chosen["model"]
    assert v["profile"] == key and v["n"] == len(scenes)
    for item, filename in {
        "spec": "run.json",
        "execution": "execution.json",
        "rows": "episodes.jsonl",
        "exact": "exact.json",
    }.items():
        assert v[item] == d.digest(root / filename)
    assert ex["lock"] == d.digest(d.LOCK) and ex["plan"] == d.digest(d.PLAN)
    assert ex["model"] == chosen["sha"]
    assert ex["profile"] == replica["profile"] == d.digest(root / (kind + ".json"))
    assert replica["manifest"] == d.digest(root / "replica" / (kind + ".json"))
    assert replica["n"] == len(scenes) and replica["movement_ticks"] == v["ticks"]
    rows = []
    with (root / "episodes.jsonl").open(encoding="utf8") as f:
        for line, scene in zip(f, scenes, strict=True):
            row = json.loads(line)
            assert row["track_sha"] == d.digest(root / (scene["id"] + ".npz"))
            rows.append(reduced(row, scene))
    s = summary(rows)
    assert [s[k] for k in ("completed", "completed_full", "returned", "lift")] == [
        v[k] for k in ("completed", "full_cycle", "returned", "lift")
    ]
    return rows, dict(
        **s,
        angles_p95_deg=v["angles_p95_deg"],
        ticks=v["ticks"],
        images=v["images"],
        forecasts=v["forecasts"],
        audit=d.digest(root / "checked.json"),
        run=name,
    )


def panel(kind, chosen, csv_rows):
    root = d.OUT / d.COMPARISONS[kind]
    audit = root / "audit-rgb.json"
    key4 = d.read(audit)
    seq = d.assigned(kind, "test")
    assert key4["cases"] == d.fingerprint(seq) and len(seq) == 64
    assert key4["receipt_sha256"] == d.digest(root / "receipt.json")
    assert not key4["probe_only"] and key4["count"] == len(seq)
    assert len({c["seed"] for c in seq}) == len(seq)
    report = dict(key4_audit=d.digest(audit), cases=key4["cases"], profiles={})
    keys = list(d.suite(kind)["profiles"])
    assert set(keys) == set(key4["per_case"]) - {"reference"}
    baseline = None
    base4 = None
    for key in ["baseline", *(key for key in keys if key != "baseline")]:
        trial, res = native(kind, key, seq, chosen)
        ref = [reduced(row, c) for row, c in zip(key4["per_case"][key], seq, strict=True)]
        refstats = summary(ref)
        for k in ("completed", "completed_full", "returned", "lift"):
            assert refstats[k] == key4["scores"][key][k]
        if key == "baseline":
            baseline = trial
            base4 = ref
        report["profiles"][key] = dict(
            key4=refstats,
            slots=res,
            key4_to_slots=compare(ref, trial),
            nominal_to_profile_slots=compare(baseline, trial),
            nominal_to_profile_key4=compare(base4, ref),
        )
        for q, t in zip(ref, trial, strict=True):
            row = dict(kind=kind, profile=key, id=q["id"], seed=q["seed"])
            for prefix, src in (("key4", q), ("slots", t)):
                row.update({prefix + "_" + k: v for k, v in src.items() if k not in ("id", "seed")})
            csv_rows.append(row)
        print(
            kind,
            key,
            [
                (r["completed"], r["completed_full"], r["lift"], r["returned"])
                for r in (refstats, res)
            ],
            "actuator p95",
            res["angles_p95_deg"],
            flush=True,
        )
    keys = set(k["seed"] for k in seq)
    steady = [
        x
        for x in keys
        if all(r["slots_completed"] for r in csv_rows if r["kind"] == kind and r["seed"] == x)
    ]
    report["all_profiles_completed"] = dict(n=len(steady), of=len(keys), seeds=sorted(steady))
    return report, keys


def main():
    if not __debug__:
        raise ValueError("Проверки Python должны быть активны")
    d.check(3280, 0, 400, commit=2780)
    chosen = d.read(d.LOCK)
    assert chosen["sha"] == d.digest(d.OUT / chosen["model"] / "best.safetensors")
    assert d.read(d.PLAN) == d.proposal() and chosen["plan"] == d.digest(d.PLAN)
    table = []
    reports = {}
    used = set()
    for kind in ("material", "drive"):
        res, seeds = panel(kind, chosen, table)
        assert used.isdisjoint(seeds)
        used.update(seeds)
        reports[kind] = res
    f = io.StringIO()
    w = csv.DictWriter(f, fieldnames=list(table[0]))
    w.writeheader()
    w.writerows(table)
    raw = f.getvalue().encode("utf-8-sig")
    if TABLE.exists():
        assert TABLE.read_bytes() == raw
    else:
        with TABLE.open("xb") as out:
            out.write(raw)
    d.seal(
        REPORT,
        dict(
            model=chosen["model"],
            lock=d.digest(d.LOCK),
            profiles=reports,
            table=d.digest(TABLE),
            distinct=len(used),
            total_comparisons=len(table),
            script=d.digest(Path(__file__)),
            note="Repeated profiles share layouts. Denominator 64 per condition, not the number of "
            "profile trials. Paired tests are descriptive, no correction for multiplicity. Conditions "
            "change the full physical system. The controllers differ in both vision and actions.",
        ),
    )


if __name__ == "__main__":
    main()
