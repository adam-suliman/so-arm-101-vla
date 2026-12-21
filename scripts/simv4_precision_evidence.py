"""Small independent CPU checks. Old dev tracks and 32 empty reference scans only."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import os
from pathlib import Path
from types import SimpleNamespace

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["SIMV4_RTX_WHITE"] = "0"

from simv4_precision_probe import DOC, OUT, ROOT, digest, read, robot, camera, seal, vision, SETUP
from src.simv4_render import LABELS
import cv2
import numpy as np


def guard(start=False):
    if os.name != "nt":
        return
    memory = ctypes.create_string_buffer(64)
    ctypes.c_uint32.from_buffer(memory).value = ctypes.sizeof(memory)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)):
        raise OSError("GlobalMemoryStatusEx")
    margin = ctypes.c_uint64.from_buffer(memory, 32).value // 2**20
    import psutil

    peak = psutil.Process().memory_info().peak_pagefile / 2**20
    if margin < (2450 if start else 2110) or peak >= 145.0:
        raise MemoryError((margin, peak))


def blank(model, render, index):
    name = f"dev-{800096 + index:06d}-blank"
    path = OUT.parent / "rabbit-sim-v4-yolo" / "control" / (name + ".json")
    data = read(path)
    assert data["empty"] and len(data["records"]) == 9
    frames = []
    total = hashlib.sha256()
    for q, record in zip(data["q"], data["records"], strict=True):
        joints = np.asarray(q, dtype="<f8")
        outside = np.array([0.0, 0.0, 2.0, 1.0, 0.0, 0.0, 0.0])
        rgb, mask, _ = render.debug(joints, outside, data["case"]["goal"])
        assert not np.any(mask == LABELS["rabbit"])
        assert hashlib.sha256(rgb).hexdigest() == record["rgb_sha256"]
        total.update(rgb)
        frames.append((joints, rgb))
    proposals = vision.prepare(model, frames, SETUP["wrist"], vision.EXPLORATORY)
    return dict(id=name, source=digest(path), sha256=total.hexdigest(), proposals=len(proposals))


def run_blank():
    model = robot()
    render = camera(model)("original")
    results = []
    for i in range(32):
        guard()
        results.append(blank(model, render, i))
    report = dict(
        schema="precision-empty-proposals-1",
        images=9 * len(results),
        scans_with_proposals=sum(r["proposals"] > 0 for r in results),
        scans=results,
        note="Eligibility for secondary confirmation only. This CPU check does not execute YOLO.",
    )
    return DOC / "empty-proposals.json", report, []


def run_dev():
    """Recheck old input, forecast and control hashes. Never treat these as refined observations."""
    import simv4_precision_audit as audit

    d = OUT / "tempo-slots-4-extended-dev"
    spec = read(d / "run.json")
    proof = read(d / "checked.json")
    assert proof["spec"] == digest(d / "run.json") and proof["rows"] == digest(d / "episodes.jsonl")
    assert proof["n"] == 96
    cfg = SimpleNamespace(**spec["args"], precision="base")
    assert (
        cfg.vision == "six"
        and cfg.windows == 1
        and cfg.growth == 0.0
        and cfg.checkpoint == "slots-4"
    )
    params = read(OUT / cfg.checkpoint / "info.json")["args"]
    model = robot()
    render = camera(model)("original")
    rows = []
    images = forecasts = 0
    for index, (case, row) in enumerate(audit.episodes(d, spec["cases"])):
        guard()
        checked, n, pred = audit.inspect(d, cfg, case, row, params, model, render)
        images += n
        forecasts += pred
        rows.append(
            dict(
                id=checked["id"],
                track=checked["track_sha"],
                queries=pred,
                scans=len(checked["scans"]),
                frame_hashes=[s["sha"] for s in checked["scans"]],
            )
        )
        if not index % 16:
            print("DEV_REPLAY", index + 1, images, forecasts, flush=True)
    assert proof["images"] == images and proof["forecasts"] == forecasts and len(rows) == 96
    report = dict(
        schema="precision-old-dev-readback-1",
        images=images,
        forecasts=forecasts,
        records=rows,
        scans=sum(r["scans"] for r in rows),
        checked=digest(d / "checked.json"),
        note="Unmodified previous development comparison. No YOLO or policy invocation.",
    )
    paths = [
        "scripts/simv4_" + n + ".py"
        for n in (
            "precision_audit",
            "precision_local",
            "precision_plan",
            "precision_service",
            "slots_space_audit",
            "horizon_audit",
            "carry",
        )
    ]
    return DOC / "old-dev-readback.json", report, paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("blank", "dev"))
    mode = parser.parse_args().mode
    if not __debug__:
        parser.error("Enable assertions")
    cv2.setNumThreads(1)
    guard(start=True)
    path, record, more = (run_blank if mode == "blank" else run_dev)()
    own = Path(__file__).resolve().relative_to(ROOT).as_posix()
    paths = [
        own,
        "scripts/simv4_precision_vision.py",
        "scripts/simv4_precision_probe.py",
        "scripts/simv4_clearance_rgb_check.py",
        "src/simv4_yolo_retry.py",
        "src/simv4_render.py",
        "src/simv4_rgb.py",
        "src/simv4_multiface.py",
        "src/simv4_wrist.py",
        *more,
    ]
    record["files"] = {k: digest(ROOT / k) for k in paths}
    seal(path, record)
    print(
        "EVIDENCE",
        mode,
        {k: v for k, v in record.items() if isinstance(v, int)},
        digest(path),
        flush=True,
    )


if __name__ == "__main__":
    main()
