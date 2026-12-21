"""Two known detector misses only, kept out of every prospective comparison. No policy or Kit."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ.update(NVIDIA_TF32_OVERRIDE="0", SIMV4_RTX_WHITE="0")

import simv4_precision_vision as vision
from simv4_budget import check, ROOT, OUT
from simv4_clearance_plan import read, seal, digest
from simv4_clearance_rgb_check import robot, camera
from src.simv4_cases import SETUP, labels
from src.simv4_action import scan_motion
from src.simv4_wrist import stations
import cv2
import numpy as np

DOC = ROOT / "experiments/rabbit-sim-v4-precision"
SOURCE = OUT / "tempo-slots-1-extended-test"
KNOWN = {
    "test_flush-861012": "aa61df78806b344f00af5e8953b96dce7d45a58ee1cfc097a7f858faa9d04a70",
    "test_anywhere-861040": "ce612bbd1ca78ca90d52a2a338d358a79125a2a858370f350900a16650a7c2a4",
}


def load(uid):
    if uid not in KNOWN:
        raise ValueError("Only two previously identified cases are allowed")
    spec = read(SOURCE / "run.json")
    (case,) = [r for r in spec["cases"] if r["id"] == uid]
    with (SOURCE / "episodes.jsonl").open("rb") as stream:
        token = ('"id": "' + uid + '"').encode()
        row = json.loads(next(line for line in stream if token in line))
    path = SOURCE / (uid + ".npz")
    assert row["id"] == uid and row["track_sha"] == digest(path) and row["outcome"] == "no_search"
    assert row["decisions"][0]["scan"] == dict(error="yolo_missing", rgb_sha256=KNOWN[uid])
    with np.load(path, allow_pickle=False) as data:
        route, ends = scan_motion(stations())
        np.testing.assert_array_equal(data["commands"][: len(route)], route)
        states = data["track"][ends - 1]
    return case, states, row["track_sha"]


def frames_for(renderer, uid, blank=False):
    case, states, file = load(uid)
    digest = hashlib.sha256()
    images = []
    for r in states:
        pose = np.array(r[6:13], dtype=float)
        if blank:
            pose[:2] = [-5.0, -5.0]
        image = renderer.wrist(r[:6], pose, case["goal"])
        images.append((r[:6].astype("<f8"), image))
        digest.update(image)
    if not blank:
        assert digest.hexdigest() == KNOWN[uid], "Cannot reproduce original wrist frames"
    base = dict(id=uid, source_track_sha=file, blank=blank, sha256=digest.hexdigest())
    return images, base, states


def geometry(model, frames, variants):
    results = []
    names = set()
    for p in vision.prepare(model, frames, SETUP["wrist"], variants):
        at = vision.old.apply(p.source.center, p.affine)
        np.testing.assert_allclose(at, [319.5, 239.5], atol=1.0e-5)
        assert p.name not in names
        names.add(p.name)
        assert p.matches(p.roi) and not p.matches([0.0, 0.0, 63.0, 63.0])
        box, polygon = p.register(p.roi)
        back = vision.old.apply(polygon, p.affine)
        np.testing.assert_allclose(np.r_[back.min(0), back.max(0)], p.roi, atol=1.0e-6)
        assert np.all(box[:2] <= p.source.center) and np.all(box[2:] >= p.source.center)
        rgb = p.image(frames)
        assert rgb.dtype == np.uint8 and rgb.shape == (480, 640, 3)
        results.append(
            dict(
                name=p.name,
                frame=p.source.index,
                roi=p.roi.tolist(),
                registered=box.tolist(),
                input_sha=hashlib.sha256(rgb).hexdigest(),
            )
        )
        del rgb
    return results


def inference(model, frames, states, variants, blank):
    prior = None
    try:
        base = vision.six.estimate(model, frames, SETUP["wrist"])
    except ValueError as exc:
        prior = str(exc)
        if prior not in vision.MISSES:
            raise
    else:
        if blank:
            raise AssertionError("False positive from the baseline detector")
        return dict(initial="found", baseline=base)
    tests = []
    report = dict(initial=prior, tests=tests)
    try:
        raw = vision.extra(model, frames, SETUP["wrist"], prior, variants=variants, audit=tests)
    except ValueError as exc:
        if str(exc) not in vision.MISSES:
            raise
        return dict(report, error=str(exc))
    if blank:
        raise AssertionError("False positive in additional confirmation")
    loc = vision.finish(model, frames, SETUP["wrist"], raw)
    center, axes = labels(states[-1, 6:13])
    axis = np.rad2deg((loc["angle"] - axes[0] + np.pi / 2.0) % np.pi - np.pi / 2.0)
    return dict(
        report,
        estimate=loc,
        axis_deg=float(abs(axis)),
        xy_mm=float(np.linalg.norm(loc["xy"] - center[0]) * 1000.0),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--geometry", action="store_true")
    mode.add_argument("--gpu", action="store_true")
    p.add_argument("--sweep", action="store_true")
    p.add_argument("--tag", default=None)
    args = p.parse_args()
    if not __debug__:
        p.error("Checks required")
    tag = args.tag or ("geometry" if args.geometry else "gpu") + (
        "-all" if args.sweep else "-chosen"
    )
    if not re.fullmatch("[a-z0-9_-]{1,48}", tag):
        p.error("Use a short unique --tag")
    path = DOC / ("known-" + tag + ".json")
    if args.gpu:
        if path.exists():
            raise FileExistsError(path)
        check(4000, 1900, 200, commit=4170)
    cv2.setNumThreads(1)
    rig = robot()
    render = camera(rig)("original")
    variants = vision.EXPLORATORY if args.sweep else vision.PROBES
    observations = []
    for uid in KNOWN:
        for blank in (False, True):
            frames, info, states = frames_for(render, uid, blank)
            if args.geometry:
                items = geometry(rig, frames, variants)
                assert len(items) == (0 if blank else len(variants))
                print("GEOMETRY", uid, "empty" if blank else "positive", len(items), flush=True)
                observations.append(dict(info, inputs=items))
            else:
                result = inference(rig, frames, states, variants, blank)
                observations.append(dict(info, **result))
                found = [v for v in result.get("tests", []) if v["matched"]]
                print(
                    "DETECT",
                    uid,
                    "empty" if blank else "positive",
                    result.get("initial"),
                    result.get("error", result.get("estimate", {}).get("yolo_variant")),
                    len(found),
                    sorted(((round(v["score"], 3), v["name"]) for v in found), reverse=True)[:8],
                    flush=True,
                )
            del frames
    paths = [
        Path(__file__).resolve(),
        Path(vision.__file__),
        ROOT / "scripts/simv4_clearance_goal.py",
        ROOT / "scripts/simv4_clearance_target.py",
        ROOT / "scripts/simv4_clearance_rgb_check.py",
        ROOT / "src/simv4_rgb6.py",
        ROOT / "src/simv4_yolo.py",
        ROOT / "src/simv4_yolo_torch.py",
        ROOT / "src/simv4_yolo_retry.py",
        ROOT / "experiments/rabbit-sim-v4-yolo/torchscript.json",
    ]
    out = dict(
        schema="precision-known-probe-1",
        kind="geometry" if args.geometry else "gpu",
        files={f.relative_to(ROOT).as_posix(): digest(f) for f in paths},
        variants=[list(v) for v in variants],
        threshold=vision.CONF,
        observations=observations,
    )
    seal(path, out)
    print("PROBE", path, digest(path))


if __name__ == "__main__":
    main()
