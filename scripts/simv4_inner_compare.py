"""Независимая сверка медиан, входов, команд и парных эффектов эксперимента inner_aim."""

from __future__ import annotations

from collections import defaultdict
import json
import os
import sys

from simv4_budget import OUT, ROOT, check

os.environ.setdefault("PXR_WORK_THREAD_LIMIT", "2")
sys.path[:0] = [str(ROOT), str(ROOT / ".cache/simv4-extra")]
import numpy as np

from src.simv4_aim import world_axes
from src.simv4_cases import labels, save
from src.simv4_features import spatial
from src.simv4_inner import inner_mode
from simv4_inner_train import inner_anchors
from simv4_inner_validate import compare


def main():
    d = OUT / "inner_aim"
    train = OUT / "inner_train"
    result = json.loads((d / "result.json").read_bytes())
    published = json.loads((ROOT / "experiments/rabbit-sim-v4/inner_aim.json").read_bytes())
    assert result == published
    audit = json.loads((train / "audit.json").read_bytes())
    for mode in range(3):
        estimation = audit["offsets"][str(mode)]
        np.testing.assert_allclose(
            result["median_mm"][mode], estimation["median_mm"], atol=1e-8, rtol=0
        )
        assert result["n"][mode] == estimation["train"]["n"]
    profile = json.loads((train / "result.json").read_bytes())
    source = set(profile["fit_seeds"]) | set(profile["confirm"]["seeds"])
    assert not source.intersection(result["confirm"]["seeds"])
    grouped = defaultdict(dict)
    for line in (d / "episodes.jsonl").read_text().splitlines():
        row = json.loads(line)
        assert int(row["id"].split("-")[1]) == row["seed"] - 60000000 >= 39000
        assert row["index"] not in grouped[row["seed"]]
        grouped[row["seed"]][row["index"]] = row
    assert len(grouped) == 32 and set(grouped) == set(result["confirm"]["seeds"])
    delta = []
    outcomes = []
    for index in range(2):
        rows = [pair[index] for pair in grouped.values()]
        x = np.asarray([r["f"] for r in rows])
        y = np.asarray([r["adjusted"] for r in rows])
        np.testing.assert_array_equal(x[:, 0], y[:, 0])
        poses = np.asarray([r["scan_pose"] for r in rows])
        goals = np.asarray([r["goal"] for r in rows])
        xy, axis = labels(poses)
        np.testing.assert_allclose(x, spatial(xy, axis, goals), atol=1e-7, rtol=0)
        mode = inner_mode(x, profile)
        np.testing.assert_array_equal(mode, [r["mode"] for r in rows])
        actual_keys, _ = inner_anchors(y, profile)
        np.testing.assert_allclose(actual_keys, [r["keys"] for r in rows], atol=2e-6, rtol=0)

        def xy_polar(z):
            radius, angle = z[:, 1, :2].T
            return radius[:, None] * np.stack([np.cos(angle), np.sin(angle)], axis=1)

        expected = np.asarray(result["median_mm"])[mode] * (mode > 0)[:, None] * index
        applied = np.einsum("nij,nj->ni", world_axes(x), 1000 * (xy_polar(x) - xy_polar(y)))
        np.testing.assert_allclose(expected, applied, atol=1e-8, rtol=0)
        np.testing.assert_allclose(world_axes(x), world_axes(y), atol=1e-8, rtol=0)
        outcomes.append(rows)
    a, b = outcomes
    for i, j in zip(a, b, strict=True):
        if i["success"] and j["success"]:
            delta.append([i["distance_mm"], j["distance_mm"]])
    raw = np.asarray(delta)
    extra = compare(a, b)
    extra.update(
        full_gained=sum(not i["full"] and j["full"] for i, j in zip(a, b, strict=True)),
        full_lost=sum(i["full"] and not j["full"] for i, j in zip(a, b, strict=True)),
        paired_success_n=len(raw),
        paired_center_mean_mm=raw.mean(0).tolist(),
        paired_center_median_mm=np.median(raw, axis=0).tolist(),
        enabled=result["enabled"],
    )
    save(d / "audit.json", extra)
    print(json.dumps(extra, indent=2))


if __name__ == "__main__":
    check(1500, 0, disk=256, commit=1400)
    main()
