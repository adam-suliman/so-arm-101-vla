"""Офлайн-проверка эксперимента на train_flush и выгрузка сканов только для обучения."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from math import comb
import os
import sys

from simv4_budget import ROOT, OUT, check

os.environ.setdefault("PXR_WORK_THREAD_LIMIT", "2")
sys.path[:0] = [str(ROOT), str(ROOT / ".cache/simv4-extra")]
import numpy as np

from src.simv4_cases import HZ, save, labels
from src.simv4_features import spatial
from src.simv4_inner import inner_mode
from simv4_inner_train import inner_anchors, metrics, candidate_keys


def compare(a, b):
    """
    Парные различия на одинаковых seed. Двусторонний точный тест по несовпадениям.
    """

    def forces(rows):
        stat = metrics(rows)
        duration = np.array([r["ends"][3] / HZ for r in rows])
        strength = np.array([r["mean"] for r in rows])
        peak = np.array([r["peak"] for r in rows])
        return dict(
            stat,
            weighted_N=float(np.average(strength, weights=duration)),
            p90_of_peak_N=float(np.percentile(peak, 90)),
            mean_integral_Ns=float(np.mean(duration * strength)),
            peak_below_10N=int((peak < 10.0).sum()),
            outcomes=dict(Counter(r["outcome"] for r in rows)),
            modes=dict(Counter(str(r["mode"]) for r in rows)),
        )

    def distance(x, y):
        return float(np.linalg.norm(np.array(x["scan_pose"][:3]) - y["scan_pose"][:3]) * 1000)

    wins = sum((not i["success"]) and j["success"] for i, j in zip(a, b, strict=True))
    losses = sum(i["success"] and not j["success"] for i, j in zip(a, b, strict=True))
    n = wins + losses
    p = min(1.0, 2 * sum(comb(n, k) for k in range(min(wins, losses) + 1)) / (2**n))
    return dict(
        control=forces(a),
        proposed=forces(b),
        gained=wins,
        lost=losses,
        sign_test_p=p,
        post_scan_max_xyz_delta_mm=max(distance(i, j) for i, j in zip(a, b, strict=True)),
        lower_peak_count=sum(i["peak"] > j["peak"] for i, j in zip(a, b, strict=True)),
    )


def offsets(lookup, poses, selected, profile):
    """Ошибки укладки по успешным эпизодам. Геометрический остаток не заменяет физический опыт."""
    from simv4_inner_train import CANDIDATES
    from src.simv4_aim import world_axes, predicted_mm, load, DEFAULT

    groups = {i: [] for i in (0, 1, 2)}
    for row in poses:
        trials = lookup[row["seed"]]
        keys = (
            [0, 1, 2]
            if row["phase"] == "fit"
            else [0] + [CANDIDATES.index(spec) + 1 for spec in profile["modes"]]
        )
        for i, key in enumerate(keys):
            r = trials[key]
            if r["success"]:
                groups[i].append(r)

    def local(rows):
        f = np.array([r["f"] for r in rows])
        y = np.array([r["offset_mm"] for r in rows])
        return f, np.einsum("nij,nj->ni", world_axes(f), y)

    def stats(rows, bias):
        if not rows:
            return {"n": 0}
        f, y = local(rows)

        def loss(v):
            return float(np.linalg.norm(v, axis=1).mean())

        out = dict(n=len(y), original_mm=loss(y), bias_residual_mm=loss(y - bias))
        if DEFAULT.is_file():
            prediction = predicted_mm(f, load())
            out["existing_aim_residual_mm"] = loss(
                y - np.einsum("nij,nj->ni", world_axes(f), prediction)
            )
        return out

    result = {
        "type": "purely geometric subtraction on successful trials, no physical rollout of adjusted goal"
    }
    for i, rows in groups.items():
        if not rows:
            continue
        _, y = local(rows)
        bias = np.median(y, axis=0)
        extra = [r for r in selected if r["success"] and r["mode"] == i]
        result[str(i)] = dict(
            median_mm=bias.tolist(),
            q25_q75_mm=np.percentile(y, [25, 75], axis=0).tolist(),
            train=stats(rows, bias),
            confirm=stats(extra, bias),
        )
    return result


def run(directory):
    def read(path):
        return json.loads((directory / path).read_bytes())

    profile, result, spec = read("frozen.json"), read("result.json"), read("run.json")
    args = spec["args"]
    rows = [json.loads(line) for line in (directory / "episodes.jsonl").read_text().splitlines()]
    assert spec["split"] == "train_flush" and len(rows) == result["attempts"]
    assert spec["base_sha256"] == result["base_sha256"]
    lookup = defaultdict(dict)
    for r in rows:
        assert r["id"] == f"train_flush-{r['seed'] - 60000000:06d}" and r["seed"] >= 60014000
        assert r["scan_steps"] == spec["views"][-1] and r["index"] not in lookup[r["seed"]]
        lookup[r["seed"]][r["index"]] = r
    phases = {"pick": 7, "fit": 3, "confirm": 2}
    control = []
    selected = []
    poses = []
    for seed, items in lookup.items():
        phase = items[0]["phase"]
        assert len(items) == phases[phase] and all(row["phase"] == phase for row in items.values())
        if phase == "confirm":
            control.append(items[0])
            selected.append(items[1])
        else:
            poses.append(items[0])
    a = {r["seed"] for r in control}
    b = {r["seed"] for r in poses}
    assert len(a) == args["confirm"] and len(b) == args["pick"] + args["fit"]
    assert b == set(profile["fit_seeds"]) and a == set(result["confirm"]["seeds"]) and not a & b
    all_pose = np.asarray([r["scan_pose"] for r in rows])
    all_goal = np.asarray([r["goal"] for r in rows])
    centers, angles = labels(all_pose)
    actual = spatial(centers, angles, all_goal)
    np.testing.assert_allclose(actual, [r["f"] for r in rows], atol=2e-7, rtol=0)
    for group in [selected, control]:
        x = np.asarray([r["f"] for r in group])
        if group is selected:
            keys, mode = inner_anchors(x, profile)
            np.testing.assert_array_equal(mode, inner_mode(x[:, 0], profile))
            np.testing.assert_array_equal(mode, [r["mode"] for r in group])
        else:
            keys, _ = candidate_keys(x)
        np.testing.assert_allclose(keys, np.asarray([r["keys"] for r in group]), atol=2e-6, rtol=0)
    # По одному состоянию на уникальный seed, всегда со стандартной ветви. Отбор по успеху не применяется.
    x = np.asarray([r["f"] for r in poses])
    pose = np.asarray([r["scan_pose"] for r in poses])
    goal = np.asarray([r["goal"] for r in poses])
    seeds = np.asarray([r["seed"] for r in poses])
    keys, mode = inner_anchors(x, result)
    standard, _ = candidate_keys(x)
    np.testing.assert_allclose(standard[:, 4:], keys[:, 4:], atol=2e-7, rtol=0)
    nominal = x.copy()
    nominal[:, 0, 0] = 0.115
    nominal_keys, nominal_modes = inner_anchors(nominal, result)
    assert not nominal_modes.any()
    np.testing.assert_allclose(candidate_keys(nominal)[0], nominal_keys, atol=2e-7, rtol=0)
    dest = directory / "train_poses.npz"
    np.savez(dest, seed=seeds, f=x, pose_wxyz=pose, goal_xy=goal, keys=keys, mode=mode)
    with np.load(dest) as data:
        assert len(data["seed"]) == len(b) and set(data["seed"]) == b
        assert all(np.isfinite(data[k]).all() for k in data.files)
    stat = compare(control, selected)
    audit = dict(
        confirm=stat,
        protocol="train_flush comparison only, no held-out benchmark",
        force_measurement="max of the two finger-object forces per tick from start to end of lift, incl zero",
        scan_rejected=dict(
            Counter(
                json.loads(s)["reason"]
                for s in (directory / "scan_only.jsonl").read_text().splitlines()
            )
        ),
        poses=dict(
            path=dest.name,
            sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
            n=len(poses),
            mode_counts=dict(Counter(map(str, mode))),
            required_order="xyz,wxyz, goal_xy, radians",
        ),
        enabled=result["enabled"],
    )
    audit["offsets"] = offsets(lookup, poses, selected, profile)
    save(directory / "audit.json", audit)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", default="inner_train")
    args = p.parse_args()
    assert args.run.startswith("inner_train") and args.run.replace("_", "").isalnum()
    check(1400, 0, disk=256, commit=1300)
    run(OUT / args.run)
