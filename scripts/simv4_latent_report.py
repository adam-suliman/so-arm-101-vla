"""Per-episode disclosure for the single-prediction held-out test. No model execution or scene edits."""

from collections import Counter
import csv
import io
import json
import math
from pathlib import Path
from statistics import median
import numpy as np
import simv4_latent as run
from simv4_scan_shift import analyze
from src.simv4_features import PIVOT


def table(data):
    n = len(data)
    if n == 0:
        return dict(n=0)
    times = [x["latency_ms"] for x in data]
    ok = [r for r in data if r["completed"]]
    full = sum(x["full"] for x in data)
    stable = sum(x["completed"] and not x["shift_above_mm"] for x in data)
    coverage = sum(x["full"] and not x["shift_above_mm"] for x in data)
    return dict(
        n=n,
        completed=len(ok),
        full=full,
        returned=sum(r["returned"] for r in data),
        ci95=run.interval(len(ok), n),
        full_ci95=run.interval(full, n),
        lifted=sum(x["lift"] for x in data),
        median_mm=median([x["distance_mm"] for x in ok]) if ok else None,
        median_latency_ms=median(times),
        p95_latency_ms=float(np.percentile(times, 95)),
        no_scan_drift_completed=stable,
        no_scan_drift_full=coverage,
        moved_over_1mm=sum(x["shift_above_mm"] for x in data),
        maximum_shift_mm=max(x["shift_mm"] for x in data),
        failures=dict(Counter(x["outcome"] for x in data if not x["completed"])),
    )


def extract():
    name = run.NAME + "test"
    folder = run.OUT / name
    test = run.read(folder / "run.json")
    check = run.read(folder / "checked.json")
    assert test["plan"] == run.digest(run.PLAN) and test["lock"] == run.digest(run.LOCK)
    assert test["cases"] == run.read(run.PLAN)["cases"]["test"]
    assert check["spec"] == run.digest(folder / "run.json") and check["rows"] == run.digest(
        folder / "episodes.jsonl"
    )
    rows = []
    with (folder / "episodes.jsonl").open(encoding="utf8") as f:
        for i, (c, line) in enumerate(zip(test["cases"], f, strict=True)):
            r = json.loads(line)
            assert c["id"] == r["id"] and c["seed"] == r["seed"]
            path = folder / (r["id"] + ".npz")
            assert run.digest(path) == r["track_sha"]
            with np.load(path, allow_pickle=False) as a:
                track = a["track"]
                drift = analyze(a["initial"], track, r["events"])
                cmd = a["commands"]
            estimate = r["prediction"]
            center = np.asarray(c["start"]) * 1000.0
            r0 = np.linalg.norm(np.asarray(c["start"]) - PIVOT) * 1000.0
            x, y = center
            gx, gy = np.asarray(c["goal"]) * 1000.0
            roll = float(np.rad2deg(estimate["latent"][1][4]))
            rows.append(
                dict(
                    index=i,
                    id=r["id"],
                    seed=c["seed"],
                    group=c["stratum"],
                    x_mm=x,
                    y_mm=y,
                    yaw_deg=math.degrees(c["yaw"]),
                    goal_x_mm=gx,
                    goal_y_mm=gy,
                    shoulder_radius_mm=r0,
                    roll_deg=roll,
                    roll_near_90=bool(abs(abs(roll) - 90) <= 5.0),
                    near_base=bool(r0 < 71.0),
                    shift_mm=drift["max_during_mm"],
                    shift_above_mm=drift["moved"],
                    lift=r["lift"],
                    contact=r["contact"],
                    completed=r["completed"],
                    full=r["strict"],
                    returned=r["returned"],
                    outcome=r["outcome"],
                    distance_mm=r["distance_mm"],
                    margin_mm=r["margin_mm"],
                    final_x_mm=gx + r["offset_mm"][0],
                    final_y_mm=gy + r["offset_mm"][1],
                    latency_ms=estimate["forward_ms"],
                    scan_rgb=estimate["rgb_sha256"],
                    track_sha=r["track_sha"],
                    wrist_peak_step_deg=float(np.abs(np.rad2deg(np.diff(cmd[:, 4]))).max()),
                )
            )
    total = table(rows)
    assert (
        total["n"] == check["n"]
        and total["full"] == check["full_cycle"]
        and total["completed"] == check["completed"]
    )
    assert total["returned"] == check["returned"]
    metrics = dict(
        check=run.digest(folder / "checked.json"),
        model=test["args"]["checkpoint"],
        overall=total,
        subsets={k: table([r for r in rows if r["group"] == k]) for k in check["groups"]},
        diagnostic={
            k: table([r for r in rows if r[k]])
            for k in ("roll_near_90", "near_base", "shift_above_mm")
        },
        failed=[r["index"] for r in rows if not r["completed"]],
        note="Diagnostic groups are exploratory and may overlap. Roll is the predicted second wrist code. "
        "The 71 mm shoulder radius uses the requested start. Shift refers to the maximum 2D footprint "
        "center displacement during the first nine images. Controls never receive these measures.",
    )
    return rows, metrics


def main():
    if not __debug__:
        raise ValueError("Keep checks on")
    run.check(3230, 0, 250, commit=2560)
    rows, metrics = extract()
    dest = run.DOC / "test.csv"
    buf = io.StringIO()
    f = csv.DictWriter(buf, fieldnames=list(rows[0]))
    f.writeheader()
    f.writerows(rows)
    data = buf.getvalue().encode("utf-8-sig")
    if dest.exists():
        assert data == dest.read_bytes()
    else:
        with dest.open("xb") as t:
            t.write(data)
    run.seal(
        run.DOC / "results.json",
        dict(**metrics, table=run.digest(dest), script=run.digest(Path(__file__))),
    )
    print("OUTCOMES", metrics["overall"], flush=True)
    print("MISSES", metrics["failed"], flush=True)


if __name__ == "__main__":
    main()
