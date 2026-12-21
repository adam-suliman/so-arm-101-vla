"""Девять исходных запястных кадров g4pilot и 32 пустых сцены.

--geometry проверяет только воспроизведение и регистрацию, без запуска детектора.
--cuda повторяет детекции. При --sweep сохраняются ответы всех вариантов повтора.
"""

from pathlib import Path
import argparse
from collections import Counter
import ctypes
import gc
import hashlib
import json
import os
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "outputs/rabbit-sim-v4/g4pilot"
OUT = ROOT / "outputs/rabbit-sim-v4-yolo"
sys.path.insert(0, str(ROOT))
sys.path.append(str(ROOT / ".cache/simv4-extra"))
os.environ.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")


def budget(cpu, start=False):
    import psutil

    info = psutil.Process().memory_info()
    peak = getattr(info, "peak_pagefile", info.rss) >> 20
    free = 99999
    if os.name == "nt":
        m = (ctypes.c_ulonglong * 8)(64)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
            raise OSError("GlobalMemoryStatusEx")
        free = m[4] >> 20
    if (cpu and peak >= 230) or free <= (2300 if cpu and start else 1350):
        raise RuntimeError(f"Peak commit {peak}, free {free} MiB")
    return dict(peak_mib=peak, free_commit_mib=free)


def read(path):
    return json.loads(path.read_bytes())


def model_from_joints():
    import numpy as np
    from so101_kinematics import SO101Kinematics

    joints = read(OUT.parent / "rabbit-sim-v4-rgb/joints.json")
    model = SO101Kinematics.__new__(SO101Kinematics)
    model.base = np.array(joints["base"])
    model.links = [
        (a, b, np.array(c), np.array(d), np.array(e)) for a, b, c, d, e in joints["links"]
    ]
    return model


def views(key):
    import numpy as np

    with np.load(RUN / (key + ".npz"), allow_pickle=False) as z:
        return z["scan_track"][z["observations"] - 1]


def feed_positive(model, indices):
    import numpy as np
    import cv2
    from src.simv4_render import Renderer, LABELS
    from src.simv4_cases import SETUP

    run = read(RUN / "run.json")
    assert run["args"]["split"] == "dev_flush" and run["args"]["mode"] == "learned"
    assert run["setup"]["wrist"] == SETUP["wrist"]
    logs = {
        row["id"]: row
        for row in map(json.loads, (RUN / "episodes.jsonl").read_bytes().splitlines())
    }
    renderer = Renderer(model, SETUP, fast=True, cache_views=2)
    # Состояние для кэша неизменной относительно камеры части захвата.
    first = views("dev_flush-000000")[0]
    renderer.wrist(first[:6], first[6:13], run["cases"][0]["goal"])
    for i in indices:
        case = run["cases"][i]
        key = case["id"]
        assert key == f"dev_flush-{i:06}"
        measured = views(key)
        snapshot = RUN / (key + "-frames.npz")
        original = None
        if i < 3:
            with np.load(snapshot, allow_pickle=False) as z:
                original = z["rgb"]
                np.testing.assert_array_equal(z["q_rad"], measured[:, :6])
        frames = []
        boxes = []
        digest = hashlib.sha256()
        for k, p in enumerate(measured):
            image, label, _ = renderer.debug(p[:6], p[6:13], case["goal"])
            if original is not None:
                if not np.array_equal(original[k], image):
                    raise RuntimeError(f"Renderer and snapshot differ {key} frame {k}")
                image = original[k]
            x, y, w, h = cv2.boundingRect((label == LABELS["rabbit"]).astype(np.uint8))
            boxes.append([x, y, x + w, y + h])
            frames.append((p[:6].copy(), image))
            digest.update(image)
        row = logs[key]["prediction"]
        if digest.hexdigest() != row["rgb_sha256"]:
            raise RuntimeError(f"RGB failed replay verification {key}")
        yield (
            key,
            frames,
            dict(
                stored_error=row.get("error"),
                target=case["goal"],
                boxes=boxes,
                pose=measured[:, 6:13],
                sha256=digest.hexdigest(),
            ),
        )
        del frames, original


def feed_blank(model, count):
    import numpy as np
    from src.simv4_render import Renderer, LABELS
    from src.simv4_cases import SETUP

    renderer = Renderer(model, SETUP, fast=True, cache_views=2)
    reference = read(OUT / "control/dev-800096-positive.json")
    outside = np.array([0.0, 0.0, 2.0, 1.0, 0.0, 0.0, 0.0])
    renderer.wrist(np.asarray(reference["q"][0]), outside, reference["case"]["goal"])
    for i in range(count):
        key = f"dev-{800096 + i:06}-blank"
        rec = read(OUT / "control" / (key + ".json"))
        assert rec["empty"]
        frames = []
        digest = hashlib.sha256()
        for q, old in zip(rec["q"], rec["records"], strict=True):
            joints = np.asarray(q)
            image, mask, _ = renderer.debug(joints, outside, rec["case"]["goal"])
            if (
                np.any(mask == LABELS["rabbit"])
                or hashlib.sha256(image).hexdigest() != old["rgb_sha256"]
            ):
                raise RuntimeError(f"Negative replay mismatch {key}")
            frames.append((joints, image))
            digest.update(image)
        yield key, frames, dict(stored_error="yolo_missing", sha256=digest.hexdigest())
        del frames


def geometry(model, frames, wrist):
    import numpy as np
    from src import simv4_yolo_retry as retry

    proposals = retry.prepare(model, frames, wrist)
    details = []
    for p in proposals:
        image = p.image(frames)
        u = retry.apply(p.source.center, p.affine)
        assert np.allclose(u, [319.5, 239.5], atol=1.0e-5)
        assert image.shape == (480, 640, 3) and image.dtype == np.uint8
        assert p.matches(p.roi) and not p.matches([0.0, 0.0, 80.0, 80.0])
        box, polygon = p.register(p.roi)
        projected = retry.apply(polygon, p.affine)
        assert np.allclose(np.r_[projected.min(0), projected.max(0)], p.roi)
        assert np.all(box[:2] <= p.source.center) and np.all(box[2:] >= p.source.center)
        details.append(
            dict(name=p.name, frame=p.source.index, box=box.tolist(), roi=p.roi.tolist())
        )
    return details


def evaluate(model, frames, wrist, ref, args):
    from src import simv4_yolo_retry as retry

    variants = retry.DEFAULT
    if args.grid:
        variants = variants + tuple(
            (f"v{rank}_{angle}_{width}_{gain}", rank, angle, width, gain)
            for rank in (0, 1)
            for angle in (-90, 0, 90, 180)
            for width in (150, 210, 260)
            for gain in (1.0, 1.45)
        )
    initial = None
    result = None
    attempts = [] if args.sweep else None
    try:
        result = retry.backend.estimate(model, frames, wrist, args.confidence)
    except ValueError as error:
        initial = str(error)
        if initial not in ("yolo_missing", "yolo_unmatched"):
            return dict(initial=initial, error=initial)
    if result is None:
        try:
            result = retry.retry(
                model,
                frames,
                wrist,
                args.confidence,
                previous=initial,
                variants=variants,
                audit=attempts,
            )
        except ValueError as error:
            return dict(initial=initial, error=str(error), attempts=attempts)
    report = dict(initial=initial, result=result, attempts=attempts)
    if "boxes" in ref:
        import numpy as np
        from src.simv4_cases import labels

        k = result["yolo_frame"]
        xy, phi = labels(ref["pose"][k])
        d = 2 * (result["angle"] - phi[0])
        report.update(
            iou=float(retry.yolo.iou(result["yolo_bbox"], ref["boxes"][k])),
            xy_mm=float(1000 * np.linalg.norm(result["xy"] - xy[0])),
            axis_deg=float(abs(np.rad2deg(np.arctan2(np.sin(d), np.cos(d)))) * 0.5),
            goal_mm=float(1000 * np.linalg.norm(np.subtract(result["goal"], ref["target"]))),
        )
    return report


def summarize(rows, cpu):
    positive = [r for r in rows if not r["empty"]]
    blank = [r for r in rows if r["empty"]]
    missed = [r for r in positive if r["stored_error"]]
    out = dict(positive=len(positive), empty=len(blank), previously_missing=len(missed))
    if cpu:
        out.update(
            with_proposals=sum(bool(r["geometry"]) for r in positive),
            missing_with_proposals=sum(bool(r["geometry"]) for r in missed),
            blank_with_proposals=sum(bool(r["geometry"]) for r in blank),
            missing_no_proposals=[r["id"] for r in missed if not r["geometry"]],
        )
    else:
        matched = Counter()
        variants = {}
        for row in rows:
            for test in row.get("attempts") or ():
                if test["matched"]:
                    matched[test["name"]] += 1
                    variants.setdefault(test["name"], []).append(row["id"])
        recovered = [r for r in positive if r["initial"] and "result" in r]
        out.update(
            initial_returned=sum(not r["initial"] for r in positive),
            changed_initial=[r["id"] for r in positive if r["initial"] != r["stored_error"]],
            returned=sum("result" in r for r in positive),
            recovered=len(recovered),
            recovered_iou50=sum(r["iou"] >= 0.50 for r in recovered),
            recovered_by=dict(Counter(r["result"]["yolo_variant"] for r in recovered)),
            recovered_good_pose=sum(
                r["xy_mm"] < 3 and r["axis_deg"] < 4 and r["goal_mm"] < 3 for r in recovered
            ),
            misses=[r["id"] for r in positive if "error" in r],
            false_positives=[r["id"] for r in blank if "result" in r],
            sweep_counts=dict(matched.most_common()),
            sweep_matches=variants,
        )
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--geometry", action="store_true")
    mode.add_argument("--cuda", action="store_true")
    parser.add_argument("--indices", nargs="+", type=int)
    parser.add_argument("--negatives", type=int, default=32)
    parser.add_argument("--only-missed", action="store_true")
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument(
        "--grid", action="store_true", help="Also evaluate 48 more transforms per miss"
    )
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--name", default="")
    args = parser.parse_args()
    if not 0 <= args.negatives <= 32 or not 0.05 <= args.confidence < 1:
        parser.error("Invalid --negatives or --confidence")
    if args.grid:
        args.sweep = True
    if args.geometry and args.sweep:
        parser.error("Sweep requires --cuda")
    which = args.indices or list(range(96))
    if not all(0 <= i < 96 for i in which) or len(set(which)) != len(which):
        parser.error("Expected distinct indices 0..95")
    if args.only_missed:
        logs = {
            row["id"]: row
            for row in map(json.loads, (RUN / "episodes.jsonl").read_bytes().splitlines())
        }
        which = [i for i in which if "error" in logs[f"dev_flush-{i:06}"]["prediction"]]
    run = args.name or (
        "geometry" if args.geometry else "grid" if args.grid else "sweep" if args.sweep else "cuda"
    )
    if not run.replace("-", "").replace("_", "").isalnum():
        parser.error("Invalid --name")
    print("BUDGET", budget(args.geometry, True), flush=True)
    if args.cuda:
        os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
        from simv4_budget import check

        check(3100, 1500, commit=3900)
        import torch

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import cv2

    cv2.setNumThreads(1)
    from src.simv4_cases import SETUP, save

    model = model_from_joints()
    path = OUT / ("retry-" + run + ".json")
    records = []
    for empty, source in (
        (False, feed_positive(model, which)),
        (True, feed_blank(model, args.negatives)),
    ):
        for i, (key, frames, reference) in enumerate(source):
            tic = time.perf_counter()
            if args.geometry:
                outcome = dict(geometry=geometry(model, frames, SETUP["wrist"]))
            else:
                outcome = evaluate(model, frames, SETUP["wrist"], reference, args)
            row = dict(
                id=key,
                empty=empty,
                sha256=reference["sha256"],
                stored_error=reference["stored_error"],
                elapsed_ms=(time.perf_counter() - tic) * 1000.0,
                **outcome,
            )
            records.append(row)
            del frames
            current = budget(args.geometry)
            if (i + 1) % 8 == 0:
                print("SCANS", len(records), key, current, flush=True)
                save(path, dict(args=vars(args), complete=False, rows=records))
        gc.collect()
    summary = summarize(records, args.geometry)
    if args.geometry:
        assert not set(sys.modules).intersection(("torch", "onnxruntime", "isaacsim"))
    else:
        summary["peak_cuda_reserved_mib"] = torch.cuda.max_memory_reserved() // 2**20
    save(
        path,
        dict(
            args=vars(args),
            complete=True,
            memory=budget(args.geometry),
            summary=summary,
            rows=records,
        ),
    )
    print("RESULT", path, {k: v for k, v in summary.items() if k != "sweep_matches"}, flush=True)


if __name__ == "__main__":
    main()
