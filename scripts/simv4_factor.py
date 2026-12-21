"""Парное сравнение двух экспертов SmolVLA и двух зрительных модулей на новых сценах."""

import argparse
import hashlib
import json
from itertools import combinations
from types import SimpleNamespace
from pathlib import Path
from simv4_protocol import ROOT, OUT, EXP, fingerprint, seal, cases
from simv4_budget import check
from simv4_audit import stats, read
from src.simv4_manifest import files, digest

N = 256
START = 70_000
SPLIT = "test_anywhere"
PLAN = EXP / "factor-protocol.json"
RESULT = EXP / "results-factor.json"
CANDIDATES = {
    f"cross-{ck}-{v}": (ck, view)
    for ck in ["key4", "flow2"]
    for v, view in [("yolo", "yolo-gpu-retry-aim"), ("marks", "landmarks-aim")]
}


def make_plan():
    items = cases(SPLIT, N, START)
    models = {}
    for name, (ck, vision) in CANDIDATES.items():
        cfg = SimpleNamespace(mode="learned", split=SPLIT, checkpoint=ck, vision=vision)
        models[name] = dict(
            checkpoint=ck,
            vision=vision,
            sha=digest(OUT / ck / "best.safetensors"),
            code=fingerprint(files(cfg)),
        )
    return dict(
        version="cross-v1",
        n=N,
        split=SPLIT,
        first=START,
        cases=fingerprint(items),
        models=models,
        objective="One attempt per identical prescribed scene. Every reset counts, no intervention, "
        "no retries. Outcomes evaluated from full physics. Test success and full containment.",
        comparison="These are complete policies trained on different data. Compare the two observation "
        "pipelines within each policy and separately report matched scene differences.",
        motivation="flow2 selected on dev64, key4 inherited from primary, marksnet2 selected on 512 val scenes. "
        "Do not refit. Report nonidentical observations and all failures.",
        audit=digest(ROOT / "scripts/simv4_audit.py"),
    )


def check_disjoint():
    ids = {it["seed"] for it in cases(SPLIT, N, START)}
    assert len(ids) == N
    for file in list(OUT.glob("*/run.json")) + list(OUT.glob("*/*-scenes.json")):
        if file.parent.name in CANDIDATES or file.stat().st_size > 32 * 1024**2:
            continue
        item = read(file)
        if isinstance(item, dict):
            for r in item.get("cases", []) or []:
                if isinstance(r, dict):
                    assert r.get("seed") not in ids, file
    from simv4_online_report import GROUPS

    for name, (split, i, n) in GROUPS.items():
        assert ids.isdisjoint(c["seed"] for c in cases(split, n, i))


def measured(name, s, items, renderer):
    import numpy as np

    d = OUT / name
    a = read(d / "audit.json")
    receipt = read(d / "run.json")
    assert receipt["cases"] == items and receipt["hash"] == fingerprint(items)
    assert a["logs_sha256"] == digest(d / "episodes.jsonl") and a["tracks_sha256"] == fingerprint(
        read(d / "tracks.json")
    )
    assert a["n"] == N and a["run"] == name and a["mode"] == "learned"
    assert read(d / "policy.json")["sha256"] == s["sha"]
    assert fingerprint(receipt["files"]) == s["code"]
    for k, v in receipt["files"].items():
        assert digest(ROOT / k) == v
    args = receipt["args"]
    assert args["vision"] == s["vision"] and args["checkpoint"] == s["checkpoint"]
    assert args["mode"] == "learned" and args["save_tracks"] and not args["slip"]
    tracks = read(d / "tracks.json")
    rows = [json.loads(x) for x in (d / "episodes.jsonl").read_bytes().splitlines()]
    data = []
    for case, row in zip(items, rows, strict=True):
        assert row["id"] == case["id"]
        src = d / (case["id"] + ".npz")
        assert tracks[src.name] == digest(src)
        pred = row.get("prediction", {})
        sha = pred.get("rgb_sha256")
        if sha:
            with np.load(src, allow_pickle=False) as f:
                st = f["scan_track"][f["observations"] - 1]
            assert st.shape == (9, 21)
            h = hashlib.sha256()
            for x in st:
                h.update(renderer.wrist(x[:6], x[6:13], case["goal"]))
            assert h.hexdigest() == sha
        else:
            assert row["outcome"] == "reset_unstable"
        data.append(
            dict(
                id=case["id"],
                rgb=sha,
                outcome=row["outcome"],
                success=int(row["success"]),
                full=int(row["full"]),
                vision=pred.get("vision_ms"),
                policy=pred.get("policy_ms"),
            )
        )
    for key in ("success", "full"):
        assert sum(t[key] for t in data) == a[key]
    pack = dict(
        audit=digest(d / "audit.json"),
        outcomes=a["outcomes"],
        rates=a["rates"],
        failures=[r["id"] for r in data if not r["success"]],
        verified_rgb=sum(bool(x["rgb"]) for x in data),
    )
    for key in ("vision", "policy"):
        pack[key + "_ms"] = stats([x[key] for x in data if x[key] is not None])
    print(name, a["success"], a["full"], a["outcomes"], flush=True)
    return pack, data


def pair(a, b):
    assert len(a) == len(b) == N
    out = dict(same_rgb=sum(r["rgb"] == t["rgb"] and bool(r["rgb"]) for r, t in zip(a, b)))
    for key in ("success", "full"):
        out[key] = dict(
            both=sum(r[key] and t[key] for r, t in zip(a, b)),
            first_only=sum(r[key] > t[key] for r, t in zip(a, b)),
            second_only=sum(r[key] < t[key] for r, t in zip(a, b)),
            neither=sum(not r[key] and not t[key] for r, t in zip(a, b)),
        )
        assert sum(out[key].values()) == N
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["plan", "report"])
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Требуются утверждения Python")
    check(1650, 0, 220, commit=1520)
    plan = make_plan()
    if args.stage == "plan":
        if not PLAN.exists():
            check_disjoint()
        seal(PLAN, plan)
        for name, (ck, vis) in CANDIDATES.items():
            print(
                "scripts/simv4_physx.py --run",
                name,
                "--checkpoint",
                ck,
                "--mode learned --vision",
                vis,
                "--split",
                SPLIT,
                "--begin",
                START,
                "--count",
                N,
                "--save-tracks --snapshots 3",
            )
        return
    assert plan == read(PLAN)
    from src.simv4_render import Renderer
    from src.simv4_cases import SETUP
    from so101_kinematics import SO101Kinematics

    renderer = Renderer(SO101Kinematics(), SETUP, fast=True, cache_views=0)
    items = cases(SPLIT, N, START)
    summary, rows = {}, {}
    for name, s in plan["models"].items():
        summary[name], rows[name] = measured(name, s, items, renderer)
    matched = {a + " vs " + b: pair(rows[a], rows[b]) for a, b in combinations(rows, 2)}
    seal(
        RESULT,
        dict(plan=digest(PLAN), reporting=digest(Path(__file__)), summary=summary, paired=matched),
    )


if __name__ == "__main__":
    main()
