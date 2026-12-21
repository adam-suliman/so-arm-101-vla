"""Проспективный план и сверка теста 50-командной SmolVLA со зрительной памятью."""

import argparse
import csv
import io
import re
import sys
from pathlib import Path
from types import SimpleNamespace
import json

from simv4_budget import ROOT, OUT, check

sys.path.insert(0, str(ROOT))
from src.simv4_cases import EXP, cases, fingerprint
from src.simv4_manifest import digest
from simv4_horizon_run import dependencies, read
from simv4_protocol import seal
from simv4_audit import stats

B = EXP / "horizon-protocol.json"
S = EXP / "horizon-choice.json"
R = EXP / "results-horizon.json"
C = R.with_suffix(".csv")
SETS = dict(
    selection=("dev_anywhere", 450000, 48),
    field=("test_anywhere", 490000, 256),
    edge=("test_flush", 490000, 96),
)


def plan():
    sets = {}
    seeds = set()
    for stage, (split, begin, n) in SETS.items():
        seq = cases(split, n, begin)
        ordered = [c["seed"] for c in seq]
        assert len(set(ordered)) == n and not (seeds & set(ordered))
        seeds.update(ordered)
        sets[stage] = dict(
            split=split,
            begin=begin,
            count=n,
            sha=fingerprint(seq),
            first=ordered[0],
            last=ordered[-1],
        )
    if not B.exists():
        for pattern in ("*/run.json", "*/train-scenes.json", "*/val-scenes.json"):
            for path in OUT.glob(pattern):
                used = set(map(int, re.findall(rb'"seed"\s*:\s*([0-9]+)', path.read_bytes())))
                assert not seeds & used, (path, sorted(seeds & used)[:1])
    data = OUT / "horizon-1024"
    meta = read(data / "result.json")
    for part, d in meta["parts"].items():
        file = data / (part + ".jsonl")
        assert digest(file) == d["sha"]
        assert not seeds & set(
            json.loads(line)["case"]["seed"] for line in file.read_bytes().splitlines()
        )
    return dict(
        schema="horizon-control-1",
        sets=sets,
        collection=digest(data / "result.json"),
        score="Full physical cycle with successful lift, release, overlap in final second and return within 3 degrees. "
        "Also report strict full enclosure with return for every case. No excluded starts.",
        selection="Select on development field by number of completed cycles, then strictly full, then first attempts, "
        "then smaller median time. Register all submitted candidates before field or edge.",
        contract="Wrist frames + joints only in pipe. Calibrated memory after nine-view search. "
        "Fresh image and 50x6 prediction every ten frames. No expert calls after training.",
        rule="At most one retry with measured gripper feedback. Score on last attempt including return.",
        hashes={
            x.relative_to(ROOT).as_posix(): digest(x)
            for x in [
                Path(__file__).resolve(),
                ROOT / "src/simv4_horizon.py",
                ROOT / "scripts/simv4_horizon_collect.py",
                ROOT / "scripts/simv4_horizon_cache.py",
                ROOT / "scripts/simv4_horizon_train.py",
            ]
        },
    )


def check_run(name, key, choice=None):
    if not re.fullmatch(r"[a-z0-9_-]+", name):
        raise ValueError(name)
    d = OUT / name
    audit = read(d / "checked.json")
    setup = read(d / "run.json")
    a = SimpleNamespace(**setup["args"])
    assert digest(d / "run.json") == audit["spec"] and digest(d / "episodes.jsonl") == audit["rows"]
    assert digest(ROOT / "scripts/simv4_horizon_audit.py") == audit["script"]
    assert (
        name == a.run == audit["run"]
        and (a.split, a.begin, a.count) == SETS[key]
        and a.scene is None
    )
    assert fingerprint(setup["cases"]) == read(B)["sets"][key]["sha"] == setup["hash"]
    assert 1 <= a.attempts <= 2 and setup["files"] == dependencies(a)
    checkpoint = OUT / a.checkpoint
    options = dict(
        vision=a.vision,
        attempts=a.attempts,
        checkpoint=a.checkpoint,
        sha=digest(checkpoint / "best.safetensors"),
        execution=fingerprint(setup["files"]),
    )
    if choice is not None:
        assert choice == options
    rows = [json.loads(b) for b in (d / "episodes.jsonl").read_bytes().splitlines()]
    assert len(rows) == a.count == audit["n"]
    assert [row["id"] for row in rows] == [case["id"] for case in setup["cases"]]
    assert all(digest(d / (row["id"] + ".npz")) == row["track_sha"] for row in rows)
    first = sum(bool(row["scans"] == 1 and row["completed"]) for row in rows)
    t = stats([row["seconds"] for row in rows])
    rank = [audit["completed"], audit["full_cycle"], first, -t["p50"]]
    return dict(
        run=name,
        options=options,
        times=t,
        first=first,
        rank=rank,
        sha=digest(d / "checked.json"),
        audit=audit,
    ), rows


def choose(names):
    assert len(set(names)) == len(names) > 0
    candidates = [check_run(n, "selection")[0] for n in names]
    winner = max(candidates, key=lambda c: c["rank"])
    return dict(candidates=candidates, chosen=winner, lock=digest(B))


def report(choice):
    summary = {}
    rows = []
    for k in ("field", "edge"):
        name = "horizon-final-" + k
        result, data = check_run(name, k, choice["chosen"]["options"])
        summary[k] = result
        for row in data:
            rows.append(
                dict(
                    group=k,
                    id=row["id"],
                    completed=row["completed"],
                    full=row["strict"],
                    outcome=row["outcome"],
                    returned=row["returned"],
                    scans=row["scans"],
                    predictions=row["n_actions"],
                    seconds=row["seconds"],
                    distance_mm=row.get("distance_mm"),
                    track_sha=row["track_sha"],
                )
            )
        print(k, result["rank"], result["audit"]["outcomes"], flush=True)
    stream = io.StringIO()
    w = csv.DictWriter(stream, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    raw = stream.getvalue().encode("utf-8-sig")
    if C.exists():
        assert C.read_bytes() == raw
    else:
        with C.open("xb") as dest:
            dest.write(raw)
    seal(R, dict(groups=summary, choice=digest(S), table=digest(C)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--plan", action="store_true")
    g.add_argument("--choose", nargs="+")
    g.add_argument("--report", action="store_true")
    a = p.parse_args()
    if not __debug__:
        raise RuntimeError("Включите assert")
    check(1350, 0, 140, commit=1430)
    seal(B, plan())
    if a.choose:
        if not S.exists():
            assert not any((OUT / ("horizon-final-" + k)).exists() for k in ("field", "edge"))
        pick = choose(a.choose)
        seal(S, pick)
        print(pick["chosen"]["options"])
    elif a.report:
        previous = read(S)
        assert choose([r["run"] for r in previous["candidates"]]) == previous
        report(previous)
