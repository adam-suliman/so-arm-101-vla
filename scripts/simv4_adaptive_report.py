"""Новая проверка полного режима. Индексы, конфигурация и файлы замораживаются до старта."""

import argparse
import csv
import io
import json
from pathlib import Path
import re
from types import SimpleNamespace

import numpy as np

from simv4_adaptive import CONFIG, OUT, EXP, deps, scenes, default_scale, fingerprint
from simv4_audit import read, independent, stats
from simv4_protocol import seal
from simv4_budget import check
from src.simv4_manifest import digest
from src.simv4_appearance import RANGES
from src.simv4_cases import CELL, vertices

# Спаренные возмущения используют те же позы при сбросе. Внутри каждой группы все seed различны.
GROUPS = dict(
    field=("test_anywhere", 178000, 512, "clean", "none"),
    flush=("test_flush", 178000, 384, "clean", "none"),
    drop=("test_drop", 178000, 512, "clean", "none"),
    shifted=("test_drop", 178000, 512, "combined", "none"),
    loss=("test_drop", 178000, 128, "combined", "transfer"),
)
P = EXP / "adaptive-protocol.json"
R = EXP / "results-adaptive.json"
C = EXP / "results-adaptive.csv"


def specification(guard):
    paired = None
    index = {}
    seeds = set()
    files = {}
    for name, (split, begin, count, effect, pulse) in GROUPS.items():
        params = dict(
            split=split,
            begin=begin,
            count=count,
            effect=effect,
            level="strong",
            engine="cal",
            pulse=pulse,
            scale=default_scale(),
            attempts=2,
            scene=None,
            full_scan=False,
            **CONFIG,
        )
        obj = SimpleNamespace(**params)
        cases = scenes(obj)
        keys = {c["seed"] for c in cases}
        assert len(keys) == count and len(cases) == count
        if name in ("shifted", "loss"):
            assert paired is not None and cases == paired[:count]
        else:
            assert not keys & seeds
            if name == "drop":
                paired = cases
            seeds.update(keys)
        current = deps(obj)
        for k, v in current.items():
            if k in files:
                assert files[k] == v
            files[k] = v
        index[name] = dict(
            params=params,
            fingerprint=fingerprint(cases),
            files_sha=fingerprint(current),
            run="ad-final-" + name,
        )
    if guard:
        for pattern in ("*/run.json", "*/train-scenes.json", "*/val-scenes.json"):
            for f in OUT.glob(pattern):
                used = set(map(int, re.findall(rb'"seed"\s*:\s*([0-9]+)', f.read_bytes())))
                assert not seeds & used, (f, list(seeds & used)[:3])
    assert len(seeds) == 1408 and sum(g["params"]["count"] for g in index.values()) == 2048
    return dict(
        schema="adaptive-control-1",
        groups=index,
        files=files,
        report_code=digest(Path(__file__)),
        graph="graph4b",
        prior="key4",
        seed_count=len(seeds),
        seeds_sha256=fingerprint(sorted(seeds)),
        test="Primary endpoint on field is completed including return to overview. "
        "All resets, real losses and retries included. At most one retry. No oracle corrections.",
        target=0.90,
        strict="Also count complete containment after release and return",
        camera=json.loads(json.dumps(RANGES["strong"])),
        drop="SO(3) Haar with 10–35 mm clearance. All outcomes retained including unstable initializations.",
        pairing="drop vs shifted on the same 512 launches, loss vs shifted on their first 128. "
        "Separate statistics by group. Do not pool as independent draws.",
        slip="One forced opening in first transverse move. Record actual separation before ground, "
        "successful regrasp and any overlap independently.",
    )


def commands(lock):
    for k, g in lock["groups"].items():
        a = g["params"]
        print(
            "simv4_adaptive.py --run",
            g["run"],
            *(
                f"--{n} {a[n]}"
                for n in ("split", "begin", "count", "effect", "level", "pulse", "engine", "scale")
            ),
        )
        print("simv4_adaptive_audit.py", g["run"])


def summarize(name, group):
    d = OUT / group["run"]
    report = read(d / "adaptive-rgb.json")
    run = read(d / "run.json")
    assert report["spec"] == digest(d / "run.json")
    assert report["manifest"] == digest(d / "transport.json")
    assert report["logs"] == digest(d / "episodes.jsonl")
    assert run["hash"] == fingerprint(run["cases"]) == group["fingerprint"] == report["cases"]
    assert all(run["args"][k] == v for k, v in group["params"].items())
    assert report["run"] == run["args"]["run"] == group["run"]
    assert fingerprint(run["files"]) == group["files_sha"]
    rows = [json.loads(x) for x in (d / "episodes.jsonl").read_bytes().splitlines()]
    assert len(rows) == len(run["cases"]) == report["n"] == group["params"]["count"]
    data = []
    for case, row in zip(run["cases"], rows, strict=True):
        assert row["id"] == case["id"]
        path = d / (case["id"] + ".npz")
        assert row["track_sha256"] == digest(path)
        if "drop_sha256" in row:
            assert row["drop_sha256"] == digest(d / "drops" / path.name)
        g = np.asarray(case["goal"])
        if row.get("eval_from") is not None:
            with np.load(path, allow_pickle=False) as f:
                trace = f["track"][row["eval_from"] :]
            oracle, _ = independent(trace, case["goal"])
            assert row["success"] == oracle["success"] and row["full"] == oracle["full"]
            xy = vertices(trace[-1, 6:13])[0, :, :2]
            dist = float(1e3 * np.linalg.norm((xy.max(0) + xy.min(0)) * 0.5 - g))
            margin = float((np.asarray(CELL["goal_size_xy_m"]) * 0.5 - np.abs(xy - g)).min() * 1e3)
        else:
            dist = margin = None
        st = row.get("stress", {})
        z = st.get("height_on_separation_mm")
        lost = bool(st.get("physical_loss"))
        decisions = row.get("decisions", [])
        ended = bool(row.get("completed"))
        start = vertices(np.asarray(row["initial"][6:13]))[0, :, :2]
        center = (start.min(0) + start.max(0)) * 0.5
        rem = (
            np.asarray(CELL["mat_size_xy_m"]) * 0.5 - np.abs(start - CELL["mat_center_xy_m"])
        ).min() * 1e3
        data.append(
            dict(
                group=name,
                id=row["id"],
                seed=case["seed"],
                x_mm=center[0] * 1000,
                y_mm=center[1] * 1000,
                goal_x_mm=1000 * g[0],
                goal_y_mm=1000 * g[1],
                initial_edge_mm=rem,
                initial_sha=fingerprint(row["initial"]),
                conditions_sha=fingerprint(row["conditions"]),
                outcome=row["outcome"],
                overlap=int(row["success"]),
                completed=int(ended),
                full=int(bool(row.get("completed_full"))),
                first=int(ended and len(decisions) == 1),
                returned=int(bool(row.get("returned"))),
                regrasp=int(bool(row.get("regrasp"))),
                reobserved=int(bool(row.get("reobserved"))),
                prompt_loss=int(bool(st.get("injected"))),
                loss=int(lost),
                above20=int(lost and z is not None and z > 20.0),
                rescued=int(lost and ended and row.get("regrasp", False)),
                at_loss_mm=z,
                first_reason=decisions[0]["reason"] if decisions else None,
                views=row.get("scan_views"),
                seconds=row.get("seconds_total"),
                drop_steps=row.get("drop_steps"),
                error_mm=dist,
                min_margin_mm=margin,
                sha=row["track_sha256"],
            )
        )

    def count(k):
        return int(sum(r[k] for r in data))

    for name_in_csv, field in (
        ("overlap", "success"),
        ("completed", "completed"),
        ("full", "completed_full"),
        ("first", "first_completed"),
        ("returned", "returned"),
        ("loss", "physical_loss"),
        ("rescued", "regrasp_after_fall"),
    ):
        assert count(name_in_csv) == report[field], (name, name_in_csv, field)
    n = len(data)
    summary = dict(
        report,
        table_rows=n,
        sha=digest(d / "adaptive-rgb.json"),
        above20=count("above20"),
        rescued_above20=int(sum(r["rescued"] * r["above20"] for r in data)),
        off_edge=int(sum(r["initial_edge_mm"] < 0 for r in data)),
        failures=[r["id"] for r in data if not r["completed"]],
        partial=[r["id"] for r in data if r["completed"] and not r["full"]],
        final_center_error_mm=stats([r["error_mm"] for r in data if r["completed"]]),
        final_margin_mm=stats([r["min_margin_mm"] for r in data if r["completed"]]),
    )
    print(
        name,
        "n",
        n,
        "complete",
        count("completed"),
        "full",
        count("full"),
        "first",
        count("first"),
        "loss",
        count("loss"),
        "rescued",
        count("rescued"),
        "outcomes",
        report["outcomes"],
        flush=True,
    )
    return summary, data


def compare(x, y, conditions):
    from scipy.stats import binomtest

    assert len(x) >= len(y)
    first = x[: len(y)]
    assert [a["seed"] for a in first] == [b["seed"] for b in y]

    def equal(k):
        return sum(a[k] == b[k] for a, b in zip(first, y, strict=True))

    if conditions:
        assert equal("conditions_sha") == len(y)
    delta = {}
    for score in ("completed", "full", "first"):
        dif = np.array([b[score] - a[score] for a, b in zip(first, y, strict=True)])
        n1, n2 = int((dif > 0).sum()), int((dif < 0).sum())
        delta[score] = dict(
            improve=n1,
            worse=n2,
            equal=len(y) - n1 - n2,
            delta=float(dif.mean()),
            exact_p=float(binomtest(n1, n1 + n2).pvalue) if n1 + n2 else 1.0,
        )
    return dict(
        n=len(y),
        same_state_sha=equal("initial_sha"),
        same_sensor_sha=equal("conditions_sha"),
        scores=delta,
    )


def report(spec):
    summaries = {}
    metrics = {}
    for k, group in spec["groups"].items():
        summaries[k], metrics[k] = summarize(k, group)
    paired = dict(
        shift=compare(metrics["drop"], metrics["shifted"], False),
        slip=compare(metrics["shifted"], metrics["loss"], True),
    )
    csv_file = io.StringIO()
    writer = csv.DictWriter(csv_file, fieldnames=list(metrics["field"][0]))
    writer.writeheader()
    for group in metrics.values():
        writer.writerows(group)
    data = csv_file.getvalue().encode("utf-8-sig")
    if C.exists():
        assert C.read_bytes() == data
    else:
        with C.open("xb") as f:
            f.write(data)
    seal(
        R,
        dict(
            protocol_sha256=digest(P), cases_csv_sha256=digest(C), groups=summaries, paired=paired
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("what", choices=["freeze", "report"])
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Включите assert")
    check(1450, 0, 128, commit=1370)
    lock = specification(args.what == "freeze" and not P.exists())
    if args.what == "freeze":
        seal(P, lock)
        commands(lock)
    else:
        assert read(P) == lock
        report(lock)
