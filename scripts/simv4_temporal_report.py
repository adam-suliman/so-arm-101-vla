"""Сопоставление двух способов исполнения одной и той же 50-командной SmolVLA."""

from __future__ import annotations
import argparse
from pathlib import Path
from simv4_horizon_report import B, S, R, EXP, OUT, read, digest, seal, check_run, choose, check
from simv4_temporal_run import hashes

P = EXP / "temporal-protocol.json"
T = EXP / "temporal-choice.json"
FINAL = EXP / "results-temporal.json"


def protocol():
    return dict(
        version="aligned-50-v1",
        base=digest(B),
        groups=read(B)["sets"],
        files=hashes(),
        scorer=digest(Path(__file__)),
        source="https://arxiv.org/pdf/2304.13705",
        design="Same initial cases, same measured wrist observations until first differing command. "
        "Every ten ticks extrapolate 50 commands. Compare raw first ten against a causal weighted average, "
        "reset on every rescan. Negative growth favours old predictions. No call to teacher.",
        rule="Use the exact selected horizon model, vision and attempts. Select windows and growth only "
        "on development scenes. Prefer most completed, then strictly full, then first attempt, "
        "then shorter median. Lock choices before any holdout.",
        paired=True,
    )


def candidate(name, part, base):
    if not name.startswith("tempo-"):
        raise ValueError(name)
    folder = OUT / name
    result, rows = check_run(name, part, base)
    meta = read(folder / "mixture.json")
    assert meta["files"] == hashes() and meta["result"] == digest(folder / "result.json")
    strict = read(folder / "temporal.json")
    assert strict["mixture"] == digest(folder / "mixture.json")
    assert strict["source"] == hashes()
    assert strict["forecasts"] == sum(r["n_actions"] for r in rows)
    assert all(strict[k] == v for k, v in result["audit"].items())
    return dict(
        name=name,
        base=base,
        rank=result["rank"],
        options={k: meta["args"][k] for k in ("windows", "growth")},
        sha=digest(folder / "temporal.json"),
        audit=result["audit"],
    ), rows


def select(names):
    assert len(set(names)) == len(names) > 0
    primary = read(S)
    assert choose([k["run"] for k in primary["candidates"]]) == primary
    base = primary["chosen"]["options"]
    values = [candidate(n, "selection", base)[0] for n in names]
    return dict(
        protocol=digest(P),
        primary=digest(S),
        candidates=values,
        chosen=max(values, key=lambda k: k["rank"]),
    )


def compare(a, b):
    assert [r["id"] for r in a] == [r["id"] for r in b]

    def matrix(key):
        return dict(
            both=sum(bool(v[key] and w[key]) for v, w in zip(a, b)),
            neither=sum(not (v[key] or w[key]) for v, w in zip(a, b)),
            gained=[v["id"] for v, w in zip(a, b) if not v[key] and w[key]],
            lost=[v["id"] for v, w in zip(a, b) if v[key] and not w[key]],
        )

    return dict(
        n=len(a),
        same_scan_hash=sum(
            v["decisions"][0]["scan"]["rgb_sha256"] == w["decisions"][0]["scan"]["rgb_sha256"]
            for v, w in zip(a, b)
        ),
        completed=matrix("completed"),
        strict=matrix("strict"),
    )


def report():
    previous = read(T)
    assert previous == select([k["name"] for k in previous["candidates"]])
    native = read(R)
    assert native["choice"] == previous["primary"]
    best = previous["chosen"]
    groups = {}
    for k in ("field", "edge"):
        old, rows = check_run("horizon-final-" + k, k, best["base"])
        assert native["groups"][k] == old
        entry, other = candidate("tempo-final-" + k, k, best["base"])
        assert best["options"] == entry["options"]
        diff = compare(rows, other)
        groups[k] = dict(**entry, paired=diff, original=old["rank"])
        print(k, old["rank"], entry["rank"], diff["same_scan_hash"], flush=True)
    seal(FINAL, dict(groups=groups, native=digest(R), choice=digest(T)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_mutually_exclusive_group(required=True)
    modes.add_argument("--plan", action="store_true")
    modes.add_argument("--choose", nargs="+")
    modes.add_argument("--report", action="store_true")
    a = p.parse_args()
    if not __debug__:
        raise RuntimeError("Включите assert")
    check(2150, 0, 250, commit=1970)
    if not P.exists() or (a.choose and not T.exists()):
        for prefix in ("horizon", "tempo"):
            assert all(not (OUT / (prefix + "-final-" + k)).exists() for k in ("field", "edge"))
    seal(P, protocol())
    if a.choose:
        final = select(a.choose)
        seal(T, final)
        print("SELECT", final["chosen"]["name"], final["chosen"]["options"])
    if a.report:
        report()


if __name__ == "__main__":
    main()
