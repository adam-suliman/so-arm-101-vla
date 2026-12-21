"""Предварительное назначение выборок варианта SmolVLA с кодом тактов и физическая проверка."""

from __future__ import annotations
import argparse
import csv
import io
import json
from pathlib import Path
import re
from types import SimpleNamespace
from simv4_budget import OUT, ROOT, check
from simv4_slots_run import dependency_set, read, digest
from simv4_horizon_run import dependencies, stats
from simv4_protocol import seal
from src.simv4_cases import EXP, cases, fingerprint

P = EXP / "slots-protocol.json"
S = EXP / "slots-choice.json"
R = EXP / "results-slots.json"
SPLITS = {
    "selection": ("dev_anywhere", 450000, 48),
    "field": ("test_anywhere", 535000, 256),
    "edge": ("test_flush", 535000, 96),
}


def design():
    signatures = {}
    used = set()
    for k, (split, begin, count) in SPLITS.items():
        seq = cases(split, count, begin)
        seeds = {i["seed"] for i in seq}
        assert len(seeds) == count and not seeds & used
        if k != "selection":
            used.update(seeds)
        signatures[k] = dict(
            split=split,
            begin=begin,
            count=count,
            hash=fingerprint(seq),
            first=min(seeds),
            last=max(seeds),
        )
    if not P.exists():
        for pattern in ("*/run.json", "*/train-scenes.json", "*/val-scenes.json"):
            for f in OUT.glob(pattern):
                assert used.isdisjoint(
                    map(int, re.findall(rb'"seed"\s*:\s*([0-9]+)', f.read_bytes()))
                ), f
    train = OUT / "horizon-1024"
    source = read(train / "result.json")
    for item, rec in source["parts"].items():
        path = train / (item + ".jsonl")
        assert digest(path) == rec["sha"] and used.isdisjoint(
            json.loads(line)["case"]["seed"] for line in path.read_bytes().splitlines()
        )
    return dict(
        schema="slots-eval-v1",
        cases=signatures,
        demonstrations=digest(train / "result.json"),
        contract="Only q, wrist RGB and fixed task as sensor input. The clock and memory of the measured search "
        "also enter the unused 26 noise channels. First 6 are 0. Current RGB every 10 commands. "
        "No kinematic expert after training. Score requires return to overview and verified lift/release.",
        method="Select on 48 shared development starts only, by completed, then full, then first, then time. "
        "All starts in each field and edge evaluation are counted. At most two attempts.",
        files={
            **dependency_set(),
            **{
                x.relative_to(ROOT).as_posix(): digest(x)
                for x in (
                    Path(__file__).resolve(),
                    ROOT / "scripts/simv4_slots_train.py",
                    ROOT / "scripts/simv4_horizon_run.py",
                    ROOT / "scripts/simv4_horizon_model.py",
                    ROOT / "scripts/simv4_horizon_audit.py",
                )
            },
        },
    )


def check_group(name, key):
    if not re.fullmatch("tempo-slots-[a-z0-9-]+", name):
        raise ValueError(name)
    path = OUT / name
    checked = read(path / "slots-checked.json")
    run = read(path / "run.json")
    b = read(path / "mixture.json")
    a = SimpleNamespace(**run["args"])
    assert (a.split, a.begin, a.count) == SPLITS[key] and a.scene is None and a.run == name
    assert checked["extra"] == digest(path / "slots.json") and checked["mixture"] == digest(
        path / "mixture.json"
    )
    assert read(path / "slots.json")["files"] == dependency_set()
    assert checked["spec"] == digest(path / "run.json") and checked["rows"] == digest(
        path / "episodes.jsonl"
    )
    assert run["files"] == dependencies(a)
    assert fingerprint(run["cases"]) == run["hash"] == read(P)["cases"][key]["hash"]
    rows = list(map(json.loads, (path / "episodes.jsonl").read_bytes().splitlines()))
    assert [r["id"] for r in rows] == [s["id"] for s in run["cases"]]
    assert all(digest(path / (r["id"] + ".npz")) == r["track_sha"] for r in rows)
    assert all(checked[k] == v for k, v in stats(rows).items())
    model = OUT / a.checkpoint
    meta = read(model / "info.json")
    assert meta["schema"] == "simv4-slots-1"
    for file, target in meta["sources"].items():
        assert digest(ROOT / file) == target, file
    options = dict(
        checkpoint=a.checkpoint,
        vision=a.vision,
        attempts=a.attempts,
        windows=b["args"]["windows"],
        growth=b["args"]["growth"],
        model=digest(model / "best.safetensors"),
        files=fingerprint(run["files"]),
    )
    assert options["model"] == read(model / "result.json")["weights_sha256"]
    first = sum(r["completed"] and r["scans"] == 1 for r in rows)
    from statistics import median

    return dict(
        name=name,
        options=options,
        audit=digest(path / "slots-checked.json"),
        scores=checked,
        rank=[
            checked["completed"],
            checked["full_cycle"],
            first,
            -median(r["seconds"] for r in rows),
        ],
    ), rows


def choose(names):
    assert len(set(names)) == len(names) > 0
    candidates = [check_group(n, "selection")[0] for n in names]
    return dict(
        candidates=candidates, chosen=max(candidates, key=lambda x: x["rank"]), lock=digest(P)
    )


def report():
    picked = read(S)
    assert picked == choose([c["name"] for c in picked["candidates"]])
    groups = {}
    data = []
    for k in ("field", "edge"):
        entry, rows = check_group("tempo-slots-final-" + k, k)
        assert entry["options"] == picked["chosen"]["options"]
        print(k, entry["rank"], entry["scores"]["outcomes"])
        groups[k] = entry
        for r in rows:
            data.append(
                dict(
                    group=k,
                    **{
                        f: r.get(f)
                        for f in (
                            "id",
                            "completed",
                            "strict",
                            "returned",
                            "outcome",
                            "scans",
                            "n_actions",
                            "seconds",
                            "distance_mm",
                            "track_sha",
                        )
                    },
                )
            )
    p = R.with_suffix(".csv")
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(data[0]))
    writer.writeheader()
    writer.writerows(data)
    content = stream.getvalue().encode("utf-8-sig")
    if p.is_file():
        assert content == p.read_bytes()
    else:
        with p.open("xb") as f:
            f.write(content)
    seal(R, dict(groups=groups, selection=digest(S), table=digest(p)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    g = parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--plan", action="store_true")
    g.add_argument("--choose", nargs="+")
    g.add_argument("--report", action="store_true")
    a = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Нужны проверки")
    check(2650, 0, 220, commit=2400)
    seal(P, design())
    if a.choose:
        if not S.exists():
            assert all(not (OUT / ("tempo-slots-final-" + s)).exists() for s in ("field", "edge"))
        value = choose(a.choose)
        seal(S, value)
        print(value["chosen"]["name"], value["chosen"]["options"])
    if a.report:
        report()
