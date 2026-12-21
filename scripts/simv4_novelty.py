"""Отдельная проверка геометрического сходства 1 504 контрольных и 9 272 учебных расстановок key4."""

import csv
import io
import json
from pathlib import Path
import sys

from simv4_budget import ROOT, OUT, check

sys.path.insert(0, str(ROOT))
from src.simv4_cases import EXP, fingerprint
from src.simv4_manifest import digest
from simv4_protocol import seal
import numpy as np


def read(p):
    return json.loads(p.read_bytes())


def points(cases):
    xy = np.array([[c["start"], c["goal"]] for c in cases]) * 1000.0
    assert xy.shape == (len(cases), 2, 2) and np.isfinite(xy).all()
    return xy


def nearest(train, item):
    d2 = ((train - item) ** 2).sum(2)
    rank = d2.max(1)
    i = int(np.argmin(rank))
    return i, float(np.sqrt(rank[i])), np.sqrt(d2[i]).tolist()


def group(rows):
    distance = np.array([x["pair_mm"] for x in rows])
    masks = [
        ("all", np.ones(len(rows), bool)),
        ("within_5", distance <= 5.0),
        ("over_5", distance > 5.0),
        ("over_10", distance > 10.0),
        ("over_20", distance > 20.0),
    ]
    info = {}
    for name, ok in masks:
        info[name] = dict(
            n=int(ok.sum()),
            success=sum(x["success"] for x, k in zip(rows, ok) if k),
            full=sum(x["full"] for x, k in zip(rows, ok) if k),
        )
    return dict(
        mm_min_p25_p50_p75_p95_max=np.percentile(distance, [0, 25, 50, 75, 95, 100])
        .round(4)
        .tolist(),
        exact=int((distance < 1.0e-6).sum()),
        bands=info,
    )


def run():
    study = EXP / "results-primary.json"
    receipt = read(study)
    assert receipt["checkpoint"] == "key4"
    hashes = {}
    for path in (study, Path(__file__).resolve()):
        hashes[path.relative_to(ROOT).as_posix()] = digest(path)
    train = []
    held = []
    for split, collection in (("train", train), ("val", held)):
        path = OUT / "keyset4" / (split + "-scenes.json")
        data = read(path)
        assert fingerprint(data["cases"]) == data["sha256"]
        hashes[path.relative_to(ROOT).as_posix()] = digest(path)
        collection.extend(data["cases"])
    assert (len(train), len(held)) == (9272, 640)
    train_seeds = set(int(c["seed"]) for c in train)
    val_seeds = set(int(c["seed"]) for c in held)
    assert not train_seeds & val_seeds
    xy = points(train)
    all_rows = []
    groups = {}
    seen = set()
    for tag, candidate in receipt["sets"].items():
        d = OUT / candidate["run"]
        setup, proof, log = [d / name for name in ("run.json", "audit.json", "episodes.jsonl")]
        audit = read(proof)
        assert digest(log) == audit["logs_sha256"]
        cases = read(setup)["cases"]
        assert fingerprint(cases) == audit["cases"]
        records = [json.loads(line) for line in log.read_bytes().splitlines()]
        for p in (setup, proof, log):
            hashes[p.relative_to(ROOT).as_posix()] = digest(p)
        batch = []
        for c, r, where in zip(cases, records, points(cases), strict=True):
            assert c["id"] == r["id"]
            k = c["seed"]
            assert k not in train_seeds and k not in val_seeds and k not in seen
            seen.add(k)
            idx, radius, offset = nearest(xy, where)
            batch.append(
                dict(
                    series=tag,
                    id=c["id"],
                    seed=k,
                    train_id=train[idx]["id"],
                    pair_mm=radius,
                    rabbit_mm=offset[0],
                    goal_mm=offset[1],
                    success=r["success"],
                    full=r["full"],
                )
            )
        stats = group(batch)
        assert all(stats["bands"]["all"][k] == candidate[k] for k in ("n", "success", "full"))
        groups[tag] = stats
        all_rows.extend(batch)
    assert len(all_rows) == len(seen) == 1504
    ordinary = [x for x in all_rows if x["series"] in ("random", "anywhere")]
    assert len(ordinary) == 640
    info = dict(
        schema="key4-start-distance-v1",
        files=hashes,
        train=len(train),
        validation=len(held),
        unique_train_seeds=len(train_seeds),
        unique_validation_seeds=len(val_seeds),
        independent_test_seeds=len(seen),
        seed_overlap=0,
        definition="For each test case minimize max(rabbit XY distance, target XY distance) over "
        "individual training rows, in mm. No yaw, height, settling, images or joint data. "
        "Positions are requested start centres before settling. Descriptive post-hoc analysis. "
        "Distance subgroups are nested, never pooled.",
        all=group(all_rows),
        ordinary=group(ordinary),
        groups=groups,
    )
    stream = io.StringIO()
    w = csv.DictWriter(stream, fieldnames=list(all_rows[0]))
    w.writeheader()
    w.writerows(all_rows)
    b = stream.getvalue().encode("utf-8-sig")
    table = EXP / "key4-start-distance.csv"
    if table.exists():
        assert table.read_bytes() == b
    else:
        with table.open("xb") as f:
            f.write(b)
    info["csv_sha256"] = digest(table)
    seal(EXP / "key4-start-distance.json", info)
    print("ORDINARY", info["ordinary"])
    print("ALL", info["all"])


if __name__ == "__main__":
    if not __debug__:
        raise ValueError("Требуется режим assert")
    check(2170, 0, 134, commit=1900)
    run()
