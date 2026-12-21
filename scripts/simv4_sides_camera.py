"""Сравнение зрительных узлов на тех же физических обзорах четырёх опор. Только разработка."""

from collections import Counter
import argparse
import json
import sys
import os
import numpy as np
from simv4_budget import ROOT, OUT, check, free

sys.path.insert(0, str(ROOT))
from src.simv4_cases import save, SETUP, labels, fingerprint, cases
from src.simv4_manifest import digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    p.add_argument("--obs", default="side-obs")
    a = p.parse_args()
    os.environ.update(NVIDIA_TF32_OVERRIDE="0", SIMV4_RTX_WHITE="0")
    initial = check(4150, 2900, 600, commit=4550)
    import torch
    import cv2
    from src.simv4_render import Renderer
    from src.simv4_multiface import estimate as multi
    from src.simv4_yolo_retry import estimate as yolo
    from simv4_marks_net import MarksDetector
    from simv4_yolo_retry_check import model_from_joints, feed_blank

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(
        1700 * 2**20 / torch.cuda.get_device_properties(0).total_memory
    )
    dest = OUT / a.run
    dest.mkdir(exist_ok=False)
    m = model_from_joints()
    root = OUT / a.obs
    meta = json.loads((root / "run.json").read_bytes())
    assert meta["cases"] == cases("sides_dev", 128)
    assert meta["hash"] == fingerprint(meta["cases"]) and meta["args"]["mode"] == "scan"
    renderer = Renderer(m, SETUP, fast=True, cache_views=3)
    choices = json.loads((OUT / "marksselect/choice.json").read_bytes())
    marks = choices["selected"]
    nets = {
        "multi": multi,
        "yolo-retry": yolo,
        "landmarks": MarksDetector(OUT / marks["network"], marks["threshold"]),
    }
    records = []

    def sample(ident, frames, side=None, truth=None, goal=None):
        results = {}
        for name, fn in nets.items():
            try:
                loc = fn(m, frames, SETUP["wrist"])
                out = dict(location=loc)
                if truth is not None:
                    xy, angle = truth
                    out.update(
                        delta=[
                            float(np.linalg.norm(xy - loc["xy"]) * 1000.0),
                            float(
                                abs(
                                    np.degrees(
                                        (loc["angle"] - angle + np.pi / 2) % np.pi - np.pi / 2
                                    )
                                )
                            ),
                            float(np.linalg.norm(np.asarray(goal) - loc["goal"]) * 1000.0),
                        ]
                    )
                results[name] = out
            except ValueError as err:
                results[name] = dict(error=str(err))
        records.append(dict(id=ident, side=side, answers=results))

    for i, item in enumerate(meta["cases"]):
        with np.load(root / (item["id"] + ".npz")) as f:
            q, pose, goal = f["q"], f["pose"], f["goal"]
        frames = [(s, renderer.wrist(s, b, goal)) for s, b in zip(q, pose, strict=True)]
        xy, angle = labels(pose[-1])
        sample(item["id"], frames, item["side"], (xy[0], angle[0]), goal)
        if i % 16 == 0:
            av = free()
            print("FRAME", i, av, flush=True)
            if av["vram"] < 1100 or av.get("commit", 9999) < 1200:
                raise RuntimeError("memory")
    for ident, frames, _ in feed_blank(m, 32):
        sample(ident, frames)
    stats = {}
    for side in [0, 1, 2, 3, None]:
        subset = [r["answers"] for r in records if r["side"] == side]
        assert len(subset) == 32
        stats[str(side)] = {}
        for name in nets:
            group = [r[name] for r in subset]
            errors = Counter(r["error"] for r in group if "error" in r)
            got = [r["delta"] for r in group if "delta" in r]
            stats[str(side)][name] = dict(
                detected=32 - sum(errors.values()),
                errors=dict(errors),
                p50_p95_max=np.percentile(got, [50, 95, 100], axis=0).round(3).tolist()
                if got
                else [],
            )
            print(
                "METRIC",
                side,
                name,
                32 - sum(errors.values()),
                stats[str(side)][name]["p50_p95_max"][:2],
                flush=True,
            )
    save(
        dest / "result.json",
        dict(
            stats=stats,
            before=initial,
            after=free(),
            source=digest(root / "run.json"),
            script=digest(__file__ and ROOT / "scripts/simv4_sides_camera.py"),
            records=records,
        ),
    )


if __name__ == "__main__":
    main()
