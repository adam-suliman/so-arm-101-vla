"""Оценить проекцию по размеченным учебным изображениям без загрузки USD при инференсе."""

import argparse
import sys
import json
import numpy as np
from simv4_budget import check, ROOT, OUT

sys.path.insert(0, str(ROOT))
from src.simv4_marks import fit, decode
from src.simv4_manifest import digest
from src.simv4_cases import save


def get(folder, split):
    records = []
    for path in sorted(folder.glob(split + "-*.npz")):
        with np.load(path) as f:
            records.append(
                [
                    f["point"],
                    np.tile(f["q"][None], (len(f["point"]), 1, 1)),
                    f["world"],
                    f["quality"],
                ]
            )
    return [np.vstack(t) for t in zip(*records)]


def stats(pred, real, visible):
    total = {}
    for name, ix, j in [("body", slice(0, 3), 0), ("goal", slice(3, 4), 1)]:
        dist = np.linalg.norm(pred[:, :, ix, :] - real[:, None, ix, :], axis=-1)
        mask = visible[:, :, j] > 0.55
        errors = dist[mask].reshape(-1)
        total[name] = dict(
            p50=float(np.median(errors)),
            p95=float(np.percentile(errors, 95)),
            worst=float(errors.max()),
            n=int(len(errors)),
        )
    return total


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="marks1")
    a = ap.parse_args()
    check(2100, 0, 512, commit=2200)
    d = OUT / a.data
    assert (d / "index.json").is_file()
    nominal = np.asarray(json.loads((d / "meta.json").read_bytes())["views"])
    p, q, w, _ = get(d, "train")
    weights = fit(p, q, w, nominal)
    p, q, w, quality = get(d, "val")
    result = stats(decode(p, q, nominal, weights), w, quality)
    print("MAPPING_QUALITY_IN_MM", result)
    path = d / "mapping.npz"
    with path.open("xb") as f:
        np.savez(f, nominal=nominal, weights=weights)
    save(
        d / "mapping.json",
        dict(sha256=digest(path), source=digest(d / "index.json"), validation=result),
    )


if __name__ == "__main__":
    main()
