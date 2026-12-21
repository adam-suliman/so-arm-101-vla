"""Учёт отказов из-за невозможных команд без подрезания поз или повторного выбора данных."""

from __future__ import annotations
import argparse
from pathlib import Path
import sys

from simv4_ablate import MODES, digest, lines, verified, SOURCE, OUT, check, kit, load, json

STRICT = "zero_visual-limits"


def above(keys):
    import numpy as np
    from src.simv4_action import LIMITS

    assert keys.shape == (8, 6) and np.isfinite(keys).all()
    excess = np.maximum(keys - LIMITS[:, 1], LIMITS[:, 0] - keys)
    return [
        dict(key=int(t), axis=int(i), excess_deg=float(np.rad2deg(excess[t, i])))
        for t, i in zip(*np.where(excess > 0.001))
    ]


def replay(directory, sim):
    import numpy as np
    from src.simv4_cases import reset_pose, save
    from src.simv4_action import scan_motion, motion
    from src.simv4_wrist import stations
    from src.simv4_score import score, summary

    rows, samples, preds = verified(directory)
    old = directory / "zero_visual"
    before = lines(old / "episodes.jsonl") if (old / "episodes.jsonl").exists() else []
    here = directory / STRICT
    here.mkdir(exist_ok=False)
    scan, _ = scan_motion(stations())
    records = []
    with (here / "episodes.jsonl").open("x", encoding="utf8", buffering=1) as stream:
        for i, (row, case, pred) in enumerate(zip(rows, samples, preds, strict=True)):
            initial = sim.reset(reset_pose(case), stations()[0], case["goal"])
            assert np.array_equal(initial, row["initial"]), case["id"]
            first = sim.step(scan)
            with np.load(SOURCE / (case["id"] + ".npz")) as known:
                assert np.array_equal(first, known["scan_track"])
            out = here / (case["id"] + ".npz")
            poses = np.asarray(pred["poses"]["zero_visual"])
            try:
                commands, stops = motion(scan[-1], poses)
            except ValueError as exc:
                assert str(exc) == "Target outside USD" and above(poses)
                metrics = dict(
                    outcome="unreachable", success=False, full=False, violations=above(poses)
                )
                np.savez(out, scan_track=first)
            else:
                assert not above(poses)
                track = sim.step(commands)
                metrics = score(track, case["goal"])
                np.savez(out, commands=commands, ends=stops, track=track, scan_track=first)
                if i < len(before):
                    with np.load(old / out.name) as previous:
                        assert np.array_equal(previous["track"], track)
                        assert np.array_equal(previous["commands"], commands)
            records.append(dict(id=case["id"], sha=digest(out), **metrics))
            stream.write(json.dumps(records[-1], allow_nan=False) + "\n")
            if (i + 1) % 20 == 0:
                print("ZERO", i + 1, summary(records), flush=True)
    save(here / "result.json", summary(records))
    save(
        here / "source.json",
        dict(
            script=digest(Path(__file__)),
            unchanged_prefix=len(before),
            reference=digest(directory / "ready.json"),
            rule="Reject original out-of-USD output. Zero success, no motion.",
        ),
    )


def report(directory):
    import numpy as np
    from src.simv4_cases import save
    from src.simv4_action import scan_motion, motion
    from src.simv4_wrist import stations
    from src.simv4_score import score, summary
    from simv4_audit import independent

    rows, samples, preds = verified(directory)
    source = load(directory / STRICT / "source.json")
    assert source["script"] == digest(Path(__file__)) and source["reference"] == digest(
        directory / "ready.json"
    )
    scan, _ = scan_motion(stations())
    table = {}
    for mode in MODES:
        here = directory / (STRICT if mode == "zero_visual" else mode)
        records = lines(here / "episodes.jsonl")
        assert len(rows) == len(records)
        changes = []
        for case, pred, r in zip(samples, preds, records, strict=True):
            out = here / (case["id"] + ".npz")
            assert digest(out) == r["sha"] and r["id"] == case["id"]
            with np.load(out) as f, np.load(SOURCE / (case["id"] + ".npz")) as base:
                keys = np.array(pred["poses"][mode])
                changes.append(abs(np.degrees(keys - np.array(pred["poses"]["intact"]))))
                assert np.array_equal(base["scan_track"], f["scan_track"])
                if r["outcome"] == "unreachable":
                    assert above(keys) and r["violations"] == above(keys)
                    assert not r["success"] and not r["full"] and f.files == ["scan_track"]
                    continue
                assert not above(keys)
                cmds, ends = motion(scan[-1], keys)
                assert np.array_equal(ends, f["ends"]) and np.array_equal(cmds, f["commands"])
                trace = f["track"]
                assert len(trace) == len(cmds)
                if mode == "intact":
                    assert np.array_equal(trace, base["track"])
                for k, v in score(trace, case["goal"]).items():
                    assert r[k] == v, (k, r[k], v)
                independent_score, _ = independent(trace, case["goal"])
                for k in ("success", "full"):
                    assert independent_score[k] == r[k]
        totals = summary(records)
        assert totals == load(here / "result.json")
        mm = [r["distance_mm"] for r in records if "distance_mm" in r]
        table[mode] = dict(
            **totals,
            executed=len(mm),
            logs=digest(here / "episodes.jsonl"),
            mean_change_deg=float(np.mean(changes)),
            max_change_deg=float(np.max(changes)),
            median_distance_mm=float(np.median(mm)),
            worst_distance_mm=float(max(mm)),
        )
        print("ABLATE", mode, totals, "mean deg", round(float(np.mean(changes)), 4), flush=True)
    result = dict(
        inputs=load(directory / "ready.json"),
        protocol=load(directory / "protocol.json"),
        amendment=source,
        results=table,
    )
    target = directory / "verified.json"
    if target.exists():
        assert result == load(target)
    else:
        save(target, result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kit", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--run", required=True)
    p.add_argument("step", choices=("replay", "report"))
    a = p.parse_args()
    if not __debug__ or not a.run.startswith("ablate-") or Path(a.run).name != a.run:
        p.error("Имя серии ablate-*")
    d = OUT / a.run
    if a.step == "report":
        check(2700, 0, 290, commit=2330)
        return report(d)
    if not a.kit:
        check(3950, 0, 590, commit=3120)
        code = kit(Path(__file__).resolve(), sys.argv[1:])
        if not (d / STRICT / "source.json").is_file():
            raise RuntimeError("Нет результата")
        raise SystemExit(code)
    import simv4_physx

    app = simv4_physx.boot()
    try:
        sim = simv4_physx.Sim()
        try:
            replay(d, sim)
        finally:
            sim.close()
    except BaseException:
        import traceback

        traceback.print_exc()
        raise
    finally:
        app.shutdown()


if __name__ == "__main__":
    main()
