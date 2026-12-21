"""Сместился ли предмет до первой команды SmolVLA. Оценка по записям без модели и симулятора."""

from __future__ import annotations
import argparse
import csv
import io
import json
import re
import sys
from pathlib import Path
import numpy as np

from simv4_budget import ROOT, OUT, check

sys.path.insert(0, str(ROOT))
from src.simv4_cases import EXP, CELL, HZ, fingerprint, vertices
from src.simv4_manifest import digest
from simv4_protocol import seal

HERE = Path(__file__).resolve()


def read(p):
    return json.loads(p.read_bytes())


def analyze(init, track, events):
    """Последний такт стабилизации задаёт отсчёт. Не смешивать с начальным сбросом и перезахватом."""
    stop = 0
    for ev in events:
        if ev["name"] not in ("scan", "bridge"):
            break
        assert ev["begin"] == stop and stop < ev["end"] <= len(track)
        stop = ev["end"]
    if not stop:
        raise ValueError("Отсутствует первый обзор")
    frames = np.vstack([init, track[:stop]])
    hull = vertices(frames[:, 6:13])[:, :, :2] * 1000.0
    low = hull.min(1)
    high = hull.max(1)
    bbox = (low + high) * 0.5
    shift = np.linalg.norm(bbox - bbox[0], axis=1)
    origin = np.linalg.norm(frames[:, 6:8] - frames[0, 6:8], axis=1) * 1000.0
    center = np.asarray(CELL["mat_center_xy_m"]) * 1000.0
    half = np.asarray(CELL["mat_size_xy_m"]) * 500.0
    clearance = np.minimum(low - center + half, center + half - high).min(1)
    # A transient displacement which reverses during the scan is still a change.
    moved = np.flatnonzero(shift > 1.0)
    return dict(
        ticks=stop,
        start_x_mm=float(bbox[0, 0]),
        start_y_mm=float(bbox[0, 1]),
        max_during_mm=float(shift.max()),
        end_mm=float(shift[-1]),
        peak_body_origin_mm=float(origin.max()),
        first_above_mm=int(moved[0]) if moved.size else None,
        start_margin_mm=float(clearance[0]),
        final_margin_mm=float(clearance[-1]),
        minimum_margin_mm=float(clearance.min()),
        max_pad_n=float(frames[1:, 19:21].max()),
        moved=bool(moved.size),
        outside=bool(clearance[-1] < -0.1),
    )


def process(name):
    if not re.fullmatch(r"tempo-slots-[a-z0-9-]+", name):
        raise ValueError(name)
    d = OUT / name
    meta = read(d / "run.json")
    result = read(d / "result.json")
    assert result["spec"] == digest(d / "run.json") and result["rows"] == digest(
        d / "episodes.jsonl"
    )
    assert meta["hash"] == fingerprint(meta["cases"]) and meta["hz"] == HZ and meta["cell"] == CELL
    rows = []
    with (d / "episodes.jsonl").open(encoding="utf8") as f:
        for i, (c, line) in enumerate(zip(meta["cases"], f, strict=True)):
            r = json.loads(line)
            assert r["id"] == c["id"]
            path = d / (r["id"] + ".npz")
            assert digest(path) == r["track_sha"]
            out = dict(
                run=name,
                index=i,
                uid=r["id"],
                outcome=r["outcome"],
                completed=r["completed"],
                full=r["strict"],
            )
            if r["events"]:
                with np.load(path, allow_pickle=False) as z:
                    trace = z["track"]
                    init = z["initial"]
                    np.testing.assert_array_equal(init, r["initial"])
                    assert np.isfinite(trace).all() and np.isfinite(init).all()
                out.update(analyze(init, trace, r["events"]))
            else:
                assert not r["completed"] and r["outcome"] in ("reset_unstable", "reset_outside")
            rows.append(out)
    scanned = [r for r in rows if "ticks" in r]
    clean = [r for r in scanned if not r["moved"]]
    assert len(rows) == result["n"] and sum(r["completed"] for r in rows) == result["completed"]
    tally = dict(
        n=len(rows),
        scanned=len(scanned),
        completion=result["completed"],
        full=result["full_cycle"],
        moved=sum(r["moved"] for r in scanned),
        end_gt1=sum(r["end_mm"] > 1.0 for r in scanned),
        end_gt5=sum(r["end_mm"] > 5.0 for r in scanned),
        peak_mm=max((r["max_during_mm"] for r in scanned), default=None),
        pad_contacts=sum(r["max_pad_n"] > 0.005 for r in scanned),
        outside=sum(r["outside"] for r in scanned),
        moved_success=sum(r["completed"] and r["moved"] for r in scanned),
        clean_completed=sum(r["completed"] for r in clean),
        clean_full=sum(r["full"] for r in clean),
        source=digest(d / "result.json"),
    )
    return rows, tally


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tag", required=True)
    p.add_argument("runs", nargs="+")
    a = p.parse_args()
    if not __debug__ or not re.fullmatch("[a-z0-9-]+", a.tag):
        p.error("Нужно короткое имя отчёта")
    check(2760, 0, 280, commit=2330)
    groups = {}
    total = []
    for name in a.runs:
        assert name not in groups
        data, groups[name] = process(name)
        total.extend(data)
        print(name, groups[name], flush=True)
    csv_path = EXP / ("shift-" + a.tag + ".csv")
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(dict.fromkeys(k for r in total for k in r)))
    w.writeheader()
    w.writerows(total)
    raw = buf.getvalue().encode("utf-8-sig")
    if csv_path.is_file():
        assert raw == csv_path.read_bytes()
    else:
        with csv_path.open("xb") as f:
            f.write(raw)
    seal(
        csv_path.with_suffix(".json"),
        dict(
            groups=groups,
            csv=digest(csv_path),
            source=digest(HERE),
            rule="At any tick of initial search or bridge, center of axis-aligned XY bounds of the actual convex "
            "hull changed by >1 mm relative to its settled starting position. Outside at handoff uses 0.1mm "
            "tolerance. Both clean counts use all scenes as the denominator. Descriptive secondary analysis.",
        ),
    )


if __name__ == "__main__":
    main()
