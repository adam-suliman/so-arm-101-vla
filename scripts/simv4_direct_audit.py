"""Диагностика отдельной dev-выборки. Файлы обучения и контрольный sector24 не открываются."""

import argparse
from collections import Counter
import json
from pathlib import Path

from simv4_chunk_extra import memory_check
from simv4_chunk_train import OUT, read, require, sha
from simv4_chunk_extra_audit import timing, paired
from simv4_direct_data import folder, generated, start_plan, STRIDE, HORIZON, TICKS
from src.simv4_cases import EXP, SETUP, HZ, TABLE, fingerprint, vertices
from src.simv4_score import summary, score
from simv4_audit import independent, stats
import numpy as np


def evaluate(name):
    d = folder(name)
    spec = read(d / "run.json")
    a = spec["args"]
    cases = generated("dev", 24)
    require(
        a["mode"] == "native"
        and a["split"] == "sector"
        and a["begin"] == 700000
        and a["count"] == 24,
        name,
    )
    require(a["handoff"] == "direct-dev24" and a["save_tracks"] and spec["cases"] == cases, name)
    require(
        spec["hash"] == fingerprint(cases) and spec["horizon"] == STRIDE and spec["hz"] == HZ == 30,
        name,
    )
    require(spec["setup"] == SETUP and spec["source_sha"] == spec["hash"], name)
    model = a["checkpoint"]
    saved = OUT / model if model == "chunk-extra-raw" else folder(model)
    require(read(saved / "info.json")["schema"] == "simv4-raw-50", name)
    require(
        sha(saved / "best.safetensors")
        == spec["sha256"]
        == read(saved / "result.json")["weights_sha256"],
        name,
    )
    rows = [json.loads(line) for line in (d / "episodes.jsonl").read_bytes().splitlines()]
    total = summary(rows)
    result = read(d / "result.json")
    require(len(rows) == 24 and all(result[k] == v for k, v in total.items()), name)
    starts = folder(a["handoff"]) / "initial.npz"
    with np.load(starts, allow_pickle=False) as z:
        require(list(z["uid"]) == [c["id"] for c in cases], name)
        home = z["home"]
    details, offsets = [], []
    for j, (row, case) in enumerate(zip(rows, cases, strict=True)):
        if not j % 6:
            memory_check(2600)
        uid = case["id"]
        require(row["id"] == uid and row["initial_mae"] < 1, uid)
        path = d / (uid + ".npz")
        with np.load(path, allow_pickle=False) as z:
            raw, track, cmd = [z[k] for k in ("raw", "track", "commands")]
        require(
            raw.shape == (TICKS // STRIDE, HORIZON, 6)
            and cmd.shape == (TICKS, 6)
            and track.shape == (TICKS, 21),
            uid,
        )
        plan = start_plan(home[j])
        issued = np.asarray([q for block in raw for q, _, _ in plan.block(block, STRIDE)])
        np.testing.assert_allclose(issued, cmd, rtol=0, atol=1e-7)
        physical = score(track, case["goal"])
        verify, _ = independent(track, case["goal"])
        require(
            all(physical[k] == row[k] for k in physical)
            and all(row[k] == v for k, v in verify.items()),
            uid,
        )
        t = timing(raw, cmd, track, row)
        verts = vertices(track[:, 6:13])
        center = (verts.max(1) + verts.min(1)) * 0.5
        dist = np.linalg.norm(center[:, :2] - case["goal"], axis=1) * 1000.0
        height = (verts[:, :, 2].min(1) - TABLE) * 1000.0
        contact = (track[:, 19:].min(1) > 0.005) & (track[:, 5] < 0.65)
        pair = np.flatnonzero(contact)
        delta = np.rad2deg(abs(track[-30:, :5] - track[-60:-30, :5])).max()
        t.update(
            id=uid,
            outcome=row["outcome"],
            sha256=sha(path),
            offset_mm=physical["offset_mm"],
            last_contact=int(pair[-1]) if len(pair) else None,
            terminal_height_mm=round(float(height[-1]), 2),
            terminal_distance_mm=round(float(dist[-1]), 2),
            terminal_motion_deg=round(float(delta), 2),
            closest_while_gripped_mm=round(float(dist[pair].min()), 2) if len(pair) else None,
        )
        if row["release"]:
            offsets.append(physical["offset_mm"])
        details.append(t)
    total.update(
        checkpoint=model,
        sha256=spec["sha256"],
        run_sha256=sha(d / "run.json"),
        trace_sha256=sha(d / "episodes.jsonl"),
        initial_sha256=sha(starts),
        seed_digest=spec["hash"],
        phases=dict(Counter(r["phase"] for r in details)),
        release_xy_median_mm=np.median(offsets, axis=0).round(2).tolist() if offsets else None,
        contact_time=stats([r["contact_at"] for r in details if r["contact_at"] is not None]),
        lift_time=stats([r["lift_confirmed"] for r in details if r["lift_confirmed"] is not None]),
        release_time=stats([r["free_open_at"] for r in details if r["free_open_at"] is not None]),
        first_rgb_max_mae=max(r["initial_mae"] for r in rows),
        timing=details,
    )
    print(
        "DEV",
        name,
        total["success"],
        total["full"],
        total["phases"],
        total["release_xy_median_mm"],
        flush=True,
    )
    return total, rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    p.add_argument("--compare", nargs="*", default=[])
    a = p.parse_args()
    memory_check(2600)
    new, rows = evaluate(a.run)
    report = dict(script_sha256=sha(Path(__file__)), name=a.run, result=new, comparisons={})
    for name in a.compare:
        baseline, baseline_rows = evaluate(name)
        np.testing.assert_allclose(
            [x["initial"] for x in baseline_rows], [x["initial"] for x in rows], atol=1e-6, rtol=0
        )
        changes = paired(rows, baseline_rows)
        report["comparisons"][name] = dict(sha256=baseline["sha256"], delta=changes)
    path = EXP / (a.run + "-audit.json")
    if path.exists():
        require(read(path) == report, "Другая проверка по этому адресу")
    else:
        with path.open("x", encoding="utf8") as f:
            json.dump(report, f, ensure_ascii=False, allow_nan=False, indent=2)
    print("VERIFIED", path, memory_check(2600), flush=True)


if __name__ == "__main__":
    main()
