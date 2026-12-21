"""Счёт по всем парным проверкам дообучения на кромках, включая отказы до касания."""

from __future__ import annotations

from collections import Counter
import csv
import io
import json
from pathlib import Path
from statistics import median

import numpy as np
from scipy.stats import binomtest
from simv4_slots_extended import (
    BASE,
    P,
    LOCK,
    TASKS,
    setup,
    scores,
    OUT,
    EXP,
    digest,
    fingerprint,
    read,
    check,
    interval,
    seal,
)
from simv4_carry import event, analyze

R = EXP / "results-slots-extended.json"


def read_run(model, phase):
    cfg, scenes, files = setup(phase, model)
    folder = OUT / cfg.run
    spec = read(folder / "run.json")
    assert spec["files"] == files and spec["cases"] == scenes and spec["args"] == vars(cfg)
    assert spec["plan"] == digest(P) and spec["lock"] == digest(LOCK)
    assert spec["hash"] == fingerprint(scenes)
    proof = read(folder / "checked.json")
    second = read(folder / "exact-replay.json")
    assert proof["spec"] == digest(folder / "run.json") and proof["rows"] == digest(
        folder / "episodes.jsonl"
    )
    assert (
        second["original"] == digest(folder / "checked.json")
        and second["exact"]
        and second["total"] == len(scenes)
    )
    table = []
    with (folder / "episodes.jsonl").open(encoding="utf8") as f:
        for i, (c, line) in enumerate(zip(scenes, f, strict=True)):
            r = json.loads(line)
            path = folder / (r["id"] + ".npz")
            assert c["id"] == r["id"] and r["track_sha"] == digest(path)
            assert r["completed"] == bool(r.get("success") and r["returned"])
            assert r["strict"] == bool(r.get("full") and r["returned"])
            with np.load(path, allow_pickle=False) as data:
                tr = data["track"]
            at, opening = event(r, len(tr))
            movement = analyze(tr[at:], np.asarray(c["goal"]), opening) if at is not None else None
            continued = bool(
                r["completed"]
                and movement is not None
                and movement["carried"]
                and movement["contact_gap_ticks"] is not None
                and movement["contact_gap_ticks"] < 3
            )
            table.append(
                dict(
                    id=r["id"],
                    index=i,
                    seed=c["seed"],
                    stratum=c["stratum"],
                    start_x_mm=round(1000 * c["start"][0], 3),
                    start_y_mm=round(1000 * c["start"][1], 3),
                    goal_x_mm=round(1000 * c["goal"][0], 3),
                    goal_y_mm=round(1000 * c["goal"][1], 3),
                    yaw_deg=round(float(np.rad2deg(c["yaw"])), 3),
                    initial=fingerprint(r["initial"]),
                    rgb=r["decisions"][0]["scan"]["rgb_sha256"],
                    result=r["outcome"],
                    completed=r["completed"],
                    full=r["strict"],
                    first=r["completed"] and r["scans"] == 1,
                    held_until_open=continued,
                    scans=r["scans"],
                    contact=bool(r.get("contact")),
                    lift=bool(r.get("lift")),
                    home=r["returned"],
                    sec=r["seconds"],
                    mm=r.get("distance_mm"),
                    margin_mm=r.get("margin_mm"),
                    track=r["track_sha"],
                )
            )
    assert (
        sum(t["completed"] for t in table) == proof["completed"]
        and sum(t["full"] for t in table) == proof["full_cycle"]
    )
    return table, dict(
        source=cfg.run,
        proof=digest(folder / "checked.json"),
        exact=digest(folder / "exact-replay.json"),
        images=proof["images"],
        forecasts=proof["forecasts"],
        ticks=second["movement_ticks"],
    )


def stats(table):
    distances = [r["mm"] for r in table if r["completed"]]
    n = len(table)
    v = {
        k: sum(r[k] for r in table)
        for k in ("completed", "full", "first", "held_until_open", "contact", "lift", "home")
    }
    return dict(
        n=n,
        **v,
        ci95=interval(v["completed"], n),
        full_ci95=interval(v["full"], n),
        retries=sum(r["scans"] > 1 for r in table),
        errors=dict(Counter(r["result"] for r in table if not r["completed"])),
        median_seconds=median(r["sec"] for r in table),
        median_error_mm=median(distances) if distances else None,
    )


def comparison(a, b):
    assert a and len(a) == len(b)
    pairs = list(zip(a, b, strict=True))
    common = [
        "id",
        "index",
        "seed",
        "stratum",
        "start_x_mm",
        "start_y_mm",
        "goal_x_mm",
        "goal_y_mm",
        "yaw_deg",
    ]
    assert all(baseline[k] == candidate[k] for baseline, candidate in pairs for k in common)
    cmp = dict(
        start_bits=sum(x["initial"] == y["initial"] for x, y in pairs),
        initial_views=sum(x["rgb"] == y["rgb"] for x, y in pairs),
    )
    for key in ("completed", "full", "first", "held_until_open"):
        gain = sum(candidate[key] and not baseline[key] for baseline, candidate in pairs)
        loss = sum(baseline[key] and not candidate[key] for baseline, candidate in pairs)
        cmp[key] = dict(
            gain=gain,
            loss=loss,
            both=sum(baseline[key] and candidate[key] for baseline, candidate in pairs),
            net_pp=round(100 * (gain - loss) / len(a), 4),
            two_sided=float(binomtest(gain, gain + loss).pvalue) if gain + loss else 1.0,
        )
    rows = [
        {
            **{k: candidate[k] for k in common},
            **{
                prefix + k: v
                for x, prefix in ((baseline, "initial_"), (candidate, "tuned_"))
                for k, v in x.items()
                if k not in common
            },
        }
        for baseline, candidate in pairs
    ]
    return dict(baseline=stats(a), candidate=stats(b), paired=cmp), rows


def main():
    if not __debug__:
        raise ValueError("Включите проверки")
    check(3480, 0, 340, commit=2740)
    locked = read(LOCK)
    model = locked["challenger"]
    assert locked["plan"] == digest(P) and locked["base"] == BASE
    assert locked["all"] == {name: scores(name) for name in locked["all"]}
    assert model == max(
        (m for m in locked["all"] if m != BASE), key=lambda x: locked["all"][x]["rank"]
    )
    summaries = {}
    rows = []
    for phase in ("test", "known"):
        a, x = read_run(BASE, phase)
        b, y = read_run(model, phase)
        total, measure = comparison(a, b)
        groups = {}
        if phase == "test":
            for task in TASKS:
                pair = [[r for r in q if r["stratum"] == task] for q in (a, b)]
                groups[task] = comparison(*pair)[0]
            assert sum(part["baseline"]["n"] for part in groups.values()) == len(a)
        rows.extend([dict(phase=phase, **v) for v in measure])
        summaries[phase] = dict(source=x, tuned=y, total=total, groups=groups)
        print(phase, model, total)
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    csv_path = R.with_suffix(".csv")
    raw = output.getvalue().encode("utf-8-sig")
    if csv_path.exists():
        assert raw == csv_path.read_bytes()
    else:
        with csv_path.open("xb") as f:
            f.write(raw)
    seal(
        R,
        dict(
            plan=digest(P),
            lock=digest(LOCK),
            script=digest(Path(__file__).resolve()),
            table=digest(csv_path),
            models=[BASE, model],
            statistics=summaries,
            note="A fixed population stratified across six conditions. The displayed breakdown is exploratory. "
            "Only the 'test' group is an unseen comparison, the 'known' group is a replay of three failures. "
            "CIs and paired tests for subgroups are descriptive, without adjustment for multiplicity.",
        ),
    )


if __name__ == "__main__":
    main()
