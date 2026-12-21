"""Заранее фиксируем условия и парные проверки робастности камеры, оценка только в симуляции."""

from __future__ import annotations
import argparse
from types import SimpleNamespace
from itertools import combinations
from pathlib import Path
from simv4_protocol import EXP, OUT, seal, cases, fingerprint
from simv4_bench import hashes
from simv4_audit import read, interval
from src.simv4_manifest import digest
from src.simv4_appearance import sample, SCHEMA, RANGES
import json

SPLIT = "test_anywhere"
BEGIN = 145000
N = 128
PROTOCOL = EXP / "appearance-protocol.json"
SELECTION = EXP / "appearance-selection.json"
RESULT = EXP / "results-appearance.json"
GROUPS = {
    "clean": ("clean", "mild"),
    "combined": ("combined", "mild"),
    "combined2": ("combined", "strong"),
}
ENGINES = ("six", "balance", "cal")
GROUPS_WS = {"base": ("combined", "strong"), "marks": ("combined", "strong")}


def recipes():
    for eng in ENGINES:
        for group, (effect, level) in GROUPS.items():
            if group == "clean" and eng == "balance":
                continue
            yield f"camera-{eng}-{group}", eng, effect, level
    for eng, (effect, level) in GROUPS_WS.items():
        yield f"camera-{eng}-combined2", eng, effect, level


def args_for(engine, mode, level):
    return SimpleNamespace(
        engine=engine,
        effect=mode,
        level=level,
        mode="feedback",
        split=SPLIT,
        begin=BEGIN,
        count=N,
        vision="landmarks-aim" if engine == "marks" else "yolo-gpu-retry-aim",
        checkpoint="key4",
        save_tracks=True,
        slip=False,
        scene=None,
    )


def ident(items, mode, level):
    return fingerprint(
        [sample(item["seed"], level, mode).as_dict() if mode != "clean" else {} for item in items]
    )


def protocol():
    seq = cases(SPLIT, N, BEGIN)
    return dict(
        schema="camera-pairs-1",
        split=SPLIT,
        start=BEGIN,
        n=N,
        cases=fingerprint(seq),
        profile=SCHEMA,
        limits=json.loads(json.dumps(RANGES)),
        variants={
            n: dict(engine=e, effect=f, level=level, conditions=ident(seq, f, level))
            for n, e, f, level in recipes()
        },
        evaluation="All starts, same key4 and full 9-view scan, original feedback with at most one retry. "
        "Primary endpoint is physical lift, release, settled overlap and measured return on strong "
        "combined shift with the calibrated visual front end. Secondary full plus return.",
        question="How large is the paired change from illumination balancing, then camera refitting? "
        "Check clean-scene regression and compare to independent learned landmark vision on strong. "
        "Different outcomes can change subsequent solver state. Measure exact first RGB equality.",
        unknowns="Synthetic nuisance distribution only. Does not quantify real robot performance or RTX.",
        primary="camera-cal-combined2",
        selection="Freeze weights and algorithms before first evaluation. "
        "Reference six uses the extended rest-state regressor. Base uses original key4 front end.",
    )


def candidate():
    assert read(PROTOCOL) == protocol()
    return dict(
        protocol=digest(PROTOCOL),
        deps={n: fingerprint(hashes(args_for(e, f, level))) for n, e, f, level in recipes()},
    )


def check_new():
    seeds = {c["seed"] for c in cases(SPLIT, N, BEGIN)}
    assert len(seeds) == N
    for f in list(OUT.glob("*/run.json")) + list(OUT.glob("*/*-scenes.json")):
        if f.stat().st_size > 32 * 1024**2:
            continue
        data = read(f)
        if isinstance(data, dict):
            for r in data.get("cases", []) or []:
                if isinstance(r, dict):
                    assert r.get("seed") not in seeds, f


def verify(n, e, f, level, locked):
    folder = OUT / n
    spec = read(folder / "run.json")
    measured = read(folder / "bench.json")
    assert measured["hashes"] == digest(folder / "run.json") and measured["logs"] == digest(
        folder / "episodes.jsonl"
    )
    assert measured["n"] == N
    args = spec["args"]
    assert all(args[k] == v for k, v in vars(args_for(e, f, level)).items())
    assert spec["hash"] == fingerprint(spec["cases"]) == protocol()["cases"]
    assert locked["deps"][n] == fingerprint(spec["files"])
    obs = [json.loads(line) for line in (folder / "episodes.jsonl").read_bytes().splitlines()]
    assert fingerprint([o["conditions"] for o in obs]) == ident(spec["cases"], f, level)
    rows = []
    for case, r in zip(spec["cases"], obs, strict=True):
        assert case["id"] == r["id"] and digest(folder / (case["id"] + ".npz")) == r["track_sha256"]
        p = r["decisions"][0]["prediction"] if r.get("scans") else {}
        rows.append(
            dict(
                id=case["id"],
                ok=int(r["success"] and r.get("returned", False)),
                full=int(r["full"] and r.get("returned", False)),
                rgb=p.get("rgb_sha256"),
                fit=bool(p.get("selfcal", {}).get("applied")),
                exposure=r["conditions"].get("exposure_ev", 0.0),
                wall=r["wall"],
            )
        )
    assert sum(r["ok"] for r in rows) == measured["completed"]
    assert sum(r["full"] for r in rows) == measured["completed_full"]
    result = dict(
        score=measured["completed"],
        full=measured["completed_full"],
        n=N,
        success95=measured["interval95"],
        full95=interval(measured["completed_full"], N),
        returned=measured["returned"],
        first=measured["first_success"],
        retry=measured["retried"],
        outcomes=measured["outcomes"],
        errors=measured["errors"],
        verified=measured["verified_frames"],
        corrected=sum(r["fit"] for r in rows),
        bench=digest(folder / "bench.json"),
    )
    print(n, result["score"], result["full"], result["outcomes"], flush=True)
    return result, rows


def paired(one, two):
    def wins(key):
        return dict(
            gained=sum(a[key] < b[key] for a, b in zip(one, two, strict=True)),
            lost=sum(a[key] > b[key] for a, b in zip(one, two, strict=True)),
        )

    return dict(
        equal_first_scan=sum(
            bool(a["rgb"]) and a["rgb"] == b["rgb"] for a, b in zip(one, two, strict=True)
        ),
        complete=wins("ok"),
        full=wins("full"),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["protocol", "freeze", "report"])
    a = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Включите assert")
    if a.mode == "protocol":
        if not PROTOCOL.exists():
            check_new()
        seal(PROTOCOL, protocol())
        return
    spec = candidate()
    if a.mode == "freeze":
        if not SELECTION.exists():
            check_new()
        seal(SELECTION, spec)
        for n, e, f, level in recipes():
            print(
                "--run",
                n,
                "--engine",
                e,
                "--effect",
                f,
                "--level",
                level,
                "--split",
                SPLIT,
                "--begin",
                BEGIN,
                "--count",
                N,
            )
        return
    assert read(SELECTION) == spec
    results, obs = {}, {}
    for n, e, f, level in recipes():
        results[n], obs[n] = verify(n, e, f, level, spec)
    plan = protocol()
    pairs = {
        x + " / " + y: paired(obs[x], obs[y])
        for x, y in combinations(obs, 2)
        if plan["variants"][x]["conditions"] == plan["variants"][y]["conditions"]
    }
    seal(
        RESULT,
        dict(
            selection=digest(SELECTION),
            reporting=digest(Path(__file__)),
            groups=results,
            paired=pairs,
        ),
    )


if __name__ == "__main__":
    main()
