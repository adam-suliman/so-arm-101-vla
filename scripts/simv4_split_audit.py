"""Read-only split inspection for the three completed SO-101 protocols. Writes one digest report."""

import argparse
import hashlib
import json
from pathlib import Path

from simv4_budget import ROOT, OUT, check


def read(p):
    return json.loads(p.read_bytes())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--verify", action="store_true", help="Verify the existing report without writing"
    )
    args = p.parse_args()
    if not __debug__:
        p.error("Python assertions must be enabled")
    check(3400, 0, 220, commit=2630)
    import numpy as np
    from scipy.spatial import cKDTree

    sources = {}

    def path(relative):
        file = OUT / relative
        sources[relative] = sha(file)
        return file

    def runs(name):
        return read(path(name + "/run.json"))["cases"]

    def successful(folder, partitions):
        selected = []
        for split in partitions:
            with path(folder + "/" + split + ".jsonl").open(encoding="utf8") as stream:
                for line in stream:
                    if line.strip():
                        row = json.loads(line)
                        if row["success"]:
                            selected.append(row["case"])
        return selected

    def seeds(data):
        return {int(row["seed"]) for row in data}

    def xy(data):
        v = np.asarray([[*row["start"], *row["goal"]] for row in data], dtype=np.float64)
        assert v.shape == (len(data), 4) and np.isfinite(v).all()
        return v * 1000.0

    def overlap(target, reference):
        query, base = xy(target), xy(reference)
        dist, i = cKDTree(base).query(query, p=float("inf"))
        k = int(dist.argmin())
        count = len(seeds(target) & seeds(reference))
        return dict(
            seeds=count,
            exact_xy=int((dist == 0).sum()),
            all_four_within_1_mm=int((dist <= 1.0).sum()),
            all_four_within_5_mm=int((dist <= 5.0).sum()),
            closest_max_axis_mm=round(float(dist[k]), 6),
            closest=[target[k]["id"], reference[int(i[k])]["id"]],
        )

    data = {}
    eye = read(path("eye-data/index.json"))["sets"]
    with np.load(path("latent-basis/readout.npz"), allow_pickle=False) as latent:
        for part in ("train", "val"):
            cache = read(path(f"marks1/{part}-scenes.json"))
            assert eye[part]["cases"] == cache["sha256"] and eye[part]["valid"] == len(
                cache["cases"]
            )
            data["eye_" + part] = cache["cases"]
            data["slots_" + part] = successful("horizon-mixed-ready", [part])
            partitions = ("train", "edges") if part == "train" else ("val",)
            basis = [
                r
                for name in ("horizon-1024", "horizon-extreme")
                for r in successful(name, partitions)
            ]
            actual = latent["train" if part == "train" else "validation"].tolist()
            assert actual == [row["seed"] for row in basis]
            data["decoder_" + part] = basis
    for k in ("eye", "slots", "decoder"):
        assert not seeds(data[k + "_train"]) & seeds(data[k + "_val"])
    data["slots_dev"] = runs("tempo-slots-4-extended-dev")
    data["eye_dev"] = runs("eye-dev2")
    data["latent_dev"] = runs("tempo-latent-dev-eye1")
    assert data["slots_dev"] == runs("tempo-slots-1-extended-dev")
    assert data["eye_dev"] == runs("eye-dev1")
    assert data["latent_dev"] == runs("tempo-latent-dev-eye2")
    tests = dict(
        slots=runs("tempo-slots-4-extended-test"),
        latent=runs("tempo-latent-test"),
        eye=runs("eye-final-field") + runs("eye-final-edge"),
    )
    assert tests["slots"] == runs("tempo-slots-1-extended-test")
    assert [len(t) for t in tests.values()] == [768, 768, 352]
    for k, v in {**data, **tests}.items():
        assert len(v) == len(seeds(v)), k
    comparisons = {}
    for key, test in tests.items():
        comparisons[key] = {k: overlap(test, v) for k, v in data.items()}
        for other, other_test in tests.items():
            if key < other:
                comparisons[key]["test_" + other] = overlap(test, other_test)
    report = dict(
        schema="so101-split-audit-1",
        program=sha(Path(__file__)),
        sources=sources,
        training_and_development={k: len(v) for k, v in data.items()},
        test={k: len(v) for k, v in tests.items()},
        comparisons=comparisons,
        scope="Post hoc. Counts are target scenes with at least one matching reference. "
        "Metric is max of four absolute deviations in requested start and goal XY, in mm. "
        "Orientation and support side are ignored. Not a comparison of images or pretrained corpora.",
    )
    dest = ROOT / "experiments/rabbit-sim-v4/split-audit.json"
    if args.verify or dest.exists():
        assert read(dest) == report
    else:
        with dest.open("x", encoding="utf8") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write(chr(10))
    for name, entries in comparisons.items():
        print(
            name,
            {
                key: (
                    v["seeds"],
                    v["exact_xy"],
                    v["all_four_within_1_mm"],
                    v["all_four_within_5_mm"],
                )
                for key, v in entries.items()
            },
        )
    print("VERIFIED", dest, sha(dest))


if __name__ == "__main__":
    main()
