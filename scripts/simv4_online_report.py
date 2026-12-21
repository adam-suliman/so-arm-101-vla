"""Заранее заданная проверка быстрого контроллера на новых сценах."""

import argparse
import csv
import io
from pathlib import Path
import json
import numpy as np
from simv4_protocol import seal, fingerprint, OUT, EXP, ROOT, cases
from simv4_graph_service import validate
from src.simv4_manifest import digest
from simv4_audit import stats, interval, read, independent
from simv4_budget import check

P = EXP / "online-protocol.json"
S = EXP / "online-selection.json"
R = EXP / "results-online.json"
T = EXP / "results-online.csv"
PULSES = ("lift", "transfer", "late", "lower", "release")
GROUPS = dict(
    regular=("test_anywhere", 90000, 256),
    edge=("test_flush", 90000, 192),
    **{n: ("test_anywhere", 91000, 48) for n in PULSES},
)


def protocol():
    stimulus = None
    cohorts = {}
    seeds = set()
    for k, (split, begin, n) in GROUPS.items():
        seq = cases(split, n, begin)
        these = {r["seed"] for r in seq}
        if k in PULSES[1:]:
            assert these == stimulus
        else:
            assert len(these) == n and not these & seeds
            if k == PULSES[0]:
                stimulus = these
        seeds.update(these)
        cohorts[k] = dict(
            split=split,
            begin=begin,
            count=n,
            hash=fingerprint(seq),
            pulse=k if k in PULSES else "none",
        )
    for parent in ("keyset2", "keyset3", "keyset4"):
        for part in ("train", "val"):
            f = OUT / parent / (part + "-scenes.json")
            if f.is_file():
                assert not seeds & {r["seed"] for r in read(f)["cases"]}
    for unit in read(EXP / "protocol.json")["sets"].values():
        assert not seeds & {r["seed"] for r in cases(unit["split"], unit["n"], unit["begin"])}
    return dict(
        schema="online-v2",
        groups=cohorts,
        distinct=len(seeds),
        paired=list(PULSES),
        checkpoint="key4",
        model_sha=validate("key4"),
        graph="graph4b",
        chosen_from=dict(live4bwide=1.0, live4bquick=0.72),
        selection="Use 0.72 only if >=98% completed, no fewer completed than 1.0 and at most one fewer full, "
        "and median simulated time decreases. Otherwise 1.0.",
        density="All starts count, one repeat permitted, 75 s. Do not pool paired interventions.",
        score="Bilateral lift, release, final second settled and overlapping, return within three degrees. "
        "Additional stricter measure with all vertices inside. Primary endpoint regular completed.",
        safety="Simulation only",
        pulses="One open pulse applied on first occurrence of the corresponding phase. "
        "Count verified separation and later reach of surface independently. "
        "Report on all injections plus subset with height at separation above 20mm.",
    )


def verified(name):
    d = OUT / name
    summary = read(d / "online-rgb.json")
    assert (
        summary["run"] == name
        and summary["rgb"]
        and summary["logs"] == digest(d / "episodes.jsonl")
    )
    assert summary["files"] == digest(d / "run.json") and summary["script_sha"] == digest(
        ROOT / "scripts/simv4_online_audit.py"
    )
    spec = read(d / "run.json")
    for key, sha in spec["files"].items():
        assert digest(ROOT / key) == sha, key
    args = spec["args"]
    assert (
        args["graph"] and args["attempts"] == 2 and not args["full_scan"] and not args.get("scene")
    )
    assert args["checkpoint"] == "key4" and read(d / "policy.json")["sha256"] == validate("key4")
    assert args["vision"] == "yolo-gpu-retry-aim"
    return d, summary, spec


def choose():
    p = protocol()
    assert read(P) == p
    evidence = {}
    for name, scale in p["chosen_from"].items():
        folder, info, spec = verified(name)
        args = spec["args"]
        assert (
            args["scale"] == scale and args["split"] == "dev_anywhere" and args["pulse"] == "none"
        )
        assert args["begin"] == 4080 and args["count"] == info["n"] == 96
        assert spec["hash"] == fingerprint(cases(args["split"], 96, 4080))
        evidence[name] = dict(
            scale=scale,
            sha=digest(folder / "online-rgb.json"),
            c=info["completed"],
            f=info["completed_full"],
            seconds=info["duration_p50_s"],
        )
    normal, quick = evidence["live4bwide"], evidence["live4bquick"]
    use = (
        quick["c"] / 96 >= 0.98
        and quick["c"] >= normal["c"]
        and quick["f"] >= normal["f"] - 1
        and quick["seconds"] < normal["seconds"]
    )
    selected = quick if use else normal
    src = read(OUT / "live4bwide/run.json")["files"]
    assert read(OUT / "live4bquick/run.json")["files"] == src
    return dict(protocol_sha=digest(P), scale=selected["scale"], evidence=evidence, files=src)


def commands(selected):
    for k, (split, begin, n) in GROUPS.items():
        a = f"--run live-final-{k} --split {split} --begin {begin} --count {n} --graph --scale {selected['scale']}"
        if k in PULSES:
            a += " --pulse " + k
        print(a)


def present(k, cohort, chosen):
    name = "live-final-" + k
    d, info, spec = verified(name)
    assert spec["files"] == chosen["files"]
    for param in ("split", "count", "begin", "pulse"):
        assert spec["args"][param] == cohort[param]
    assert spec["args"]["scale"] == chosen["scale"]
    rows = [json.loads(x) for x in (d / "episodes.jsonl").read_bytes().splitlines()]
    assert len(rows) == info["n"] == len(spec["cases"]) == cohort["count"]
    assert spec["hash"] == cohort["hash"] == fingerprint(spec["cases"])
    data = []
    for row, case in zip(rows, spec["cases"], strict=True):
        assert row["id"] == case["id"]
        stroke = row.get("stress", {})
        sep = stroke.get("height_on_separation_mm")
        late = bool(stroke.get("physical_loss"))
        airborne = late and sep is not None and sep > 20.0
        timeline = row.get("decisions", [])
        if row.get("track_sha256"):
            path = d / (case["id"] + ".npz")
            assert digest(path) == row["track_sha256"]
            if row.get("eval_from") is not None:
                with np.load(path) as seq:
                    match, _ = independent(seq["track"][row["eval_from"] :], case["goal"])
                    assert match["success"] == row["success"] and match["full"] == row["full"]
        data.append(
            dict(
                group=k,
                id=case["id"],
                seed=case["seed"],
                outcome=row["outcome"],
                completed=int(row.get("completed", False)),
                full=int(row.get("completed_full", False)),
                returned=int(row.get("returned", False)),
                seconds=row.get("seconds_total"),
                views=row.get("scan_views"),
                scans=row.get("scans"),
                regrasp=int(row.get("regrasp", False)),
                rechecked=int(bool(timeline) and timeline[-1]["reason"] == "reobserved_on_target"),
                first_reason=timeline[0]["reason"] if timeline else None,
                intervened=int(stroke.get("injected", False)),
                separation=int(late),
                above20=int(airborne),
                release_height_mm=sep,
                track_sha256=row.get("track_sha256"),
            )
        )

    def count(label):
        return sum(t[label] for t in data)

    n = len(data)
    for f, alias in [
        ("completed", "completed"),
        ("full", "completed_full"),
        ("returned", "returned"),
        ("regrasp", "regrasp"),
        ("separation", "physical_loss"),
    ]:
        assert count(f) == info[alias]
    result = dict(
        n=n,
        success=count("completed"),
        full=count("full"),
        returns=count("returned"),
        ci95=interval(count("completed"), n),
        full_ci95=interval(count("full"), n),
        forced=count("intervened"),
        losses=count("separation"),
        above20=count("above20"),
        recovered_above20=sum(t["above20"] * t["completed"] for t in data),
        regrasp=count("regrasp"),
        rechecked=count("rechecked"),
        view_counts=info["scan_counts"],
        outcomes=info["outcomes"],
        seconds=stats([t["seconds"] for t in data if t["seconds"]]),
        sha=digest(d / "online-rgb.json"),
    )
    print(
        k,
        result["success"],
        result["full"],
        result["returns"],
        result["view_counts"],
        result["outcomes"],
    )
    return result, data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("what", choices=["protocol", "choose", "report"])
    a = p.parse_args()
    if not __debug__:
        raise RuntimeError("Нужны assert")
    check(1350, 0, 200, commit=1300)
    if a.what == "protocol":
        if not P.exists():
            used = set()
            for f in OUT.glob("*/run.json"):
                if f.stat().st_size < 32 * 1024**2:
                    used.update(
                        c.get("seed") for c in read(f).get("cases", []) if isinstance(c, dict)
                    )
            for split, i, n in GROUPS.values():
                assert not used & {c["seed"] for c in cases(split, n, i)}
        seal(P, protocol())
    elif a.what == "choose":
        pick = choose()
        seal(S, pick)
        commands(pick)
    else:
        selected = read(S)
        assert selected == choose()
        groups = {}
        table = []
        for k, v in read(P)["groups"].items():
            report, rows = present(k, v, selected)
            groups[k] = report
            table.extend(rows)
        text = io.StringIO()
        writer = csv.DictWriter(text, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
        blob = text.getvalue().encode("utf-8-sig")
        if T.exists():
            assert T.read_bytes() == blob
        else:
            with T.open("xb") as f:
                f.write(blob)
        seal(
            R,
            dict(
                groups=groups,
                choice_sha=digest(S),
                csv_sha=digest(T),
                script_sha=digest(Path(__file__)),
            ),
        )


if __name__ == "__main__":
    main()
