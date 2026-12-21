"""96 новых dev-сцен, только CPU. Метки формируются отдельно от наблюдений."""

from simv4_rgb_data import (
    ROOT,
    guard,
    Calibration,
    SETUP,
    Renderer,
    scan,
    truth,
    cases,
    fingerprint,
    save,
    LABELS,
)
from src.simv4_multiface import estimate
import numpy as np
import cv2
import hashlib
import json

OUT = ROOT / "outputs/rabbit-sim-v4-yolo"
CACHE = OUT / "dev96"


def main():
    budget = guard()
    print("BUDGET", budget, flush=True)
    if budget[3] < 2700:
        raise RuntimeError("Малый резерв")
    CACHE.mkdir(exist_ok=True, parents=True)
    seq = cases("dev", 96, 800000)
    model = Calibration()
    renderer = Renderer(model, SETUP, fast=True, cache_views=9)
    q = scan()
    rows = []
    for i, c in enumerate(seq):
        path = CACHE / (c["id"] + ".npz")
        if path.exists() and path.with_suffix(".json").exists():
            rec = json.loads(path.with_suffix(".json").read_bytes())
            if rec["case"] != c:
                raise RuntimeError("Другая сцена")
            rows.append(rec)
            continue
        pose, ref = truth(c)
        frames, labels = [], []
        for j in q:
            rgb, seg, _ = renderer.debug(j, pose, c["goal"])
            frames.append((j, rgb))
            mask = (seg == LABELS["rabbit"]).astype(np.uint8)
            x, y, w, h = cv2.boundingRect(mask)
            labels.append(
                dict(
                    xyxy=[x, y, x + w, y + h],
                    pixels=int(mask.sum()),
                    clipped=bool(w and (x == 0 or y == 0 or x + w == 640 or y + h == 480)),
                )
            )
        loc = estimate(model, frames, SETUP["wrist"])
        array = np.stack([im for _, im in frames])
        np.savez(path, q=q, rgb=array)
        rec = dict(
            case=c,
            truth_mm=ref.tolist(),
            multi=loc,
            labels=labels,
            rgb_sha256=hashlib.sha256(array).hexdigest(),
        )
        rows.append(rec)
        save(path.with_suffix(".json"), rec)
        del frames, array
        if not (i + 1) % 16:
            print("DEV", i + 1, guard(), flush=True)
    save(OUT / "dev96.json", dict(cases_sha256=fingerprint(seq), rows=rows))


if __name__ == "__main__":
    main()
