"""Проспективный тест SmolVLA с признаками из нейросети по кадрам запястной камеры."""

from pathlib import Path
import argparse
import json
import re
import sys
from types import SimpleNamespace
from simv4_budget import ROOT, OUT, check

sys.path.insert(0, str(ROOT))
from simv4_protocol import seal
from simv4_bench import totals, hashes
from simv4_audit import interval
from src.simv4_cases import cases, fingerprint, EXP
from src.simv4_manifest import digest


PLAN = EXP / "eye-protocol.json"
PICK = EXP / "eye-choice.json"
REPORT = EXP / "results-eye.json"
GROUPS = dict(
    select=("dev_anywhere", 595000, 64),
    field=("test_anywhere", 595000, 256),
    edge=("test_flush", 595000, 96),
)


def read(p):
    return json.loads(p.read_bytes())


def study():
    seen = set()
    groups = {}
    for key, (split, begin, n) in GROUPS.items():
        seq = cases(split, n, begin)
        ids = {c["seed"] for c in seq}
        assert len(ids) == n and not ids & seen
        seen.update(ids)
        groups[key] = dict(split=split, begin=begin, n=n, sha=fingerprint(seq), seeds=sorted(ids))
    if not PLAN.exists():
        pattern = rb'"seed"\s*:\s*([0-9]+)'
        for mask in ("*/run.json", "*/train-scenes.json", "*/val-scenes.json"):
            for p in OUT.glob(mask):
                assert not seen.intersection(int(k) for k in re.findall(pattern, p.read_bytes())), p
    return dict(
        schema="simv4-eye-1",
        groups=groups,
        sources={
            p.relative_to(ROOT).as_posix(): digest(p)
            for p in (
                Path(__file__).resolve(),
                ROOT / "scripts/simv4_bench.py",
                ROOT / "scripts/simv4_bench_audit.py",
                OUT / "marksselect/choice.json",
                OUT / "marks1/index.json",
            )
        },
        score="Reported as completed (lift, release, steady overlap and arm return) and completed_full. "
        "A second search is allowed. All samples retained. Retries count towards one episode.",
        decoder="Wrist frames and q only. Marker heatmaps and pooled image tokens. Joint-space keyframes. "
        "No explicit positions, analytic camera model, YOLO, IK or command teacher in inference.",
        order="Most complete cycles, then most strict cycles, then most first attempts. Stable ties.",
    )


def evaluation(name, part):
    if not re.fullmatch("[a-z0-9_-]+", name):
        raise ValueError(name)
    d = OUT / name
    report = read(d / "bench.json")
    record = read(d / "run.json")
    args = SimpleNamespace(**record["args"])
    config = read(PLAN)["groups"][part]
    assert digest(d / "run.json") == report["hashes"]
    assert (
        args.plugin.startswith("simv4_eye") and args.engine == "custom" and args.vision == "wrist"
    )
    assert (
        args.effect == "clean" and args.mode == "feedback" and not args.slip and args.scene is None
    )
    assert record["hash"] == fingerprint(record["cases"]) == config["sha"]
    assert (args.split, args.begin, args.count) == GROUPS[part]
    assert record["files"] == hashes(args)
    assert digest(d / "episodes.jsonl") == report["logs"]
    rows = [json.loads(s) for s in (d / "episodes.jsonl").read_bytes().splitlines()]
    for r, c in zip(rows, record["cases"], strict=True):
        assert r["id"] == c["id"] and digest(d / (c["id"] + ".npz")) == r["track_sha256"]
        for item in r.get("decisions", []):
            reply = item["prediction"]
            assert "estimate" not in reply and "rgb_sha256" in reply
    assert report["verified_frames"] == 9 * sum(r.get("scans", 0) for r in rows)
    numbers = totals(rows)
    assert all(report[k] == v for k, v in numbers.items())
    model = OUT / args.checkpoint
    for k, sha in read(model / "info.json")["sources"].items():
        assert digest(ROOT / k) == sha, k
    opt = dict(
        checkpoint=args.checkpoint,
        plugin=args.plugin,
        weights=digest(model / "best.safetensors"),
        model=digest(model / "info.json"),
        sources=fingerprint(record["files"]),
    )
    assert read(model / "result.json")["weights_sha256"] == opt["weights"]
    rank = [report["completed"], report["completed_full"], report["first_success"]]
    return dict(
        name=name,
        options=opt,
        summary=report,
        rank=rank,
        sha=digest(d / "bench.json"),
        strict_ci=interval(report["completed_full"], report["n"]),
    )


def choice(names):
    assert len(names) == len(set(names)) > 0
    data = [evaluation(n, "select") for n in names]
    return dict(entries=data, chosen=max(data, key=lambda r: r["rank"]), registration=digest(PLAN))


def main(a):
    seal(PLAN, study())
    if a.choose:
        if not PICK.exists():
            for part in ("field", "edge"):
                assert not (OUT / ("eye-final-" + part)).exists()
        p = choice(a.choose)
        seal(PICK, p)
        print("SELECT", p["chosen"]["options"], p["chosen"]["rank"])
    if a.report:
        old = read(PICK)
        assert old == choice([v["name"] for v in old["entries"]])
        groups = {}
        for part in ("field", "edge"):
            s = evaluation("eye-final-" + part, part)
            assert s["options"] == old["chosen"]["options"]
            groups[part] = s
            print("RESULT", part, s["rank"], s["summary"]["outcomes"])
        seal(REPORT, dict(choice=digest(PICK), groups=groups))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    g = parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--plan", action="store_true")
    g.add_argument("--choose", nargs="+")
    g.add_argument("--report", action="store_true")
    if not __debug__:
        parser.error("Включите assert")
    check(1890, 0, 260, commit=1750)
    main(parser.parse_args())
