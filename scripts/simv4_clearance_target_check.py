"""Evaluate square localization on prior train and development data only. One CPU worker, no hardware."""

from __future__ import annotations

import argparse
from collections import Counter
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import simv4_clearance_rgb_check as oc
from simv4_clearance_plan import ROOT, DOC, OUT, read, digest, seal
from simv4_clearance_target import correct, refine
from src.simv4_rgb import load, measurements
from src.simv4_wrist import stations, _target
from src.simv4_cases import SETUP
from src.simv4_action import scan_motion
import cv2
import numpy as np

HERE = Path(__file__).resolve()
TRAIN = OUT / "horizon-extreme"
DEV = OUT / "tempo-slots-4-extended-dev"
AT = scan_motion(stations())[1] - 1


def memory():
    if os.name == "nt":
        block = (ct.c_uint64 * 8)()
        block[0] = 64
        if not ct.windll.kernel32.GlobalMemoryStatusEx(ct.byref(block)):
            raise OSError("GlobalMemoryStatusEx")
        return block[4] // 2**20
    return float("inf")


def samples(part):
    root = DEV if part == "dev" else TRAIN
    spec = read(root / "run.json")
    journal = root / ("episodes.jsonl" if part == "dev" else "train.jsonl")
    result = read(root / "result.json")
    assert result["spec"] == digest(root / "run.json")
    if part == "dev":
        assert spec["args"]["split"] == "extended_dev"
        assert result["rows"] == digest(journal) == read(root / "checked.json")["rows"]
    else:
        assert result["schema"] == "horizon-1" and result["parts"]["train"]["sha"] == digest(
            journal
        )
    with journal.open("rb") as lines:
        for index, line in enumerate(lines):
            row = json.loads(line)
            if part == "dev":
                case = spec["cases"][index]
                assert case["id"] == row["id"] and row["events"][0]["name"] == "scan"
                expected = row["decisions"][0]["scan"]
                sha, source = row["track_sha"], "track"
            else:
                case = row["case"]
                assert case["seed"] == 181_000_000 + index
                if case["design"] != "near":
                    continue
                expected = dict(rgb_sha256=row["rgb"]["scan"]) if row.get("rgb") else {}
                sha, source = row["sha256"], "scan"
            path = root / (case["id"] + ".npz")
            assert digest(path) == sha
            with np.load(path, allow_pickle=False) as data:
                track = data[source][AT]
            yield case, track, expected, sha


def inspect(camera, model, case, track, expected, sha):
    frames = [(state[:6], camera.wrist(state[:6], state[6:13], case["goal"])) for state in track]
    signature = hashlib.sha256()
    for _, im in frames:
        signature.update(im)
    value = signature.hexdigest()
    if "rgb_sha256" in expected:
        assert value == expected["rgb_sha256"]
    _, white = measurements(model, frames, SETUP["wrist"], load())
    row = dict(
        id=case["id"],
        seed=case["seed"],
        source_sha=sha,
        rgb_sha=value,
        verified="rgb_sha256" in expected,
        group=case.get("group", case.get("stratum")),
        edge=case.get("target"),
    )
    try:
        start, index, area = _target(white)
    except ValueError as err:
        assert str(err) == "target_missing" and "estimate" not in expected
        return dict(row, error=str(err))
    if "estimate" in expected:
        actual = expected["estimate"]
        np.testing.assert_allclose(
            start, np.asarray(actual["goal"]) * 1000.0, rtol=0.0, atol=1.0e-6
        )
        assert actual["goal_frame"] == index and area == actual["white_mm2"]
    position, details = correct(white, start)
    if details["changed"]:
        proposed, out = refine(model, frames, SETUP["wrist"], dict(goal=(start / 1000.0).tolist()))
        assert out["changed"]
        np.testing.assert_allclose(
            position, np.asarray(proposed["goal"]) * 1000.0, rtol=0.0, atol=1.0e-6
        )
    true = np.asarray(case["goal"]) * 1000.0
    original = float(np.linalg.norm(start - true))
    refined = float(np.linalg.norm(position - true))
    return dict(
        row, truth_mm=true.tolist(), before_mm=original, after_mm=refined, area=area, **details
    )


def summary(rows):
    ok = [r for r in rows if "error" not in r]
    out = dict(
        n=len(rows),
        found=len(ok),
        verified=sum(r["verified"] for r in rows),
        groups=dict(Counter(r["group"] for r in rows)),
        changes=sum(r["changed"] for r in ok),
        improved=sum(r["after_mm"] < r["before_mm"] - 1.0e-8 for r in ok),
        degraded=sum(r["after_mm"] > r["before_mm"] + 1.0e-8 for r in ok),
    )
    for label in ("before_mm", "after_mm"):
        values = np.array([r[label] for r in ok])
        out[label] = dict(
            median=float(np.median(values)),
            p95=float(np.percentile(values, 95.0)),
            maximum=float(values.max()),
            above1=int((values > 1.0).sum()),
            above3=int((values > 3.0).sum()),
        )
    return out


def trial(part):
    if memory() < 2350:
        raise MemoryError("low commit")
    assert os.environ.get("SIMV4_RTX_WHITE", "0") != "1"
    cv2.setNumThreads(1)
    model = oc.robot()
    camera = oc.camera(model)("original")
    rows = []
    for sample in samples(part):
        if len(rows) % 24 == 0 and memory() < 2150:
            raise MemoryError("low commit")
        rows.append(inspect(camera, model, *sample))
        if len(rows) % 64 == 0:
            print(part, len(rows), flush=True)
    assert len(rows) == {"dev": 96, "train": 384}[part]
    assert len({r["seed"] for r in rows}) == len(rows)
    src = [
        HERE,
        HERE.with_name("simv4_clearance_target.py"),
        Path(oc.__file__),
        oc.CAL,
        oc.vis.DEFAULT,
        ROOT / ".cache/simv4-render/scene.npz",
        ROOT / ".cache/simv4-render/raster_fast.dll",
        ROOT / "configs/sim_rabbit_vla_smooth.json",
        ROOT / "src/simv4_render.py",
        ROOT / "src/simv4_wrist.py",
        ROOT / "src/simv4_rgb.py",
        (DEV if part == "dev" else TRAIN) / "result.json",
    ]
    report = dict(
        schema="mat-target-edges-1",
        part=part,
        files={p.relative_to(ROOT).as_posix(): digest(p) for p in src},
        summary=summary(rows),
        observations=rows,
    )
    path = DOC / ("square-edges-" + part + ".json")
    seal(path, report)
    print("SQUARE", part, report["summary"], digest(path))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=("train", "dev"))
    a = parser.parse_args()
    if not __debug__:
        parser.error("Проверки обязательны")
    trial(a.part)
