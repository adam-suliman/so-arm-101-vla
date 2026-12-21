"""Робастная поправка цели по локальной медиане успешно завершённых обучающих попыток."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import sys
import time

from simv4_budget import check, kit, ROOT, OUT

sys.path.insert(0, str(ROOT))
os.environ.setdefault("PXR_WORK_THREAD_LIMIT", "2")
TRAIN = OUT / "inner_train"
DEST = ROOT / "experiments/rabbit-sim-v4/inner_aim.json"


def read(p):
    return json.loads(p.read_bytes())


def save(p, data):
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")
    tmp.replace(p)


def fit():
    import numpy as np
    from src.simv4_aim import world_axes

    frozen = read(TRAIN / "frozen.json")
    source = read(TRAIN / "run.json")
    modes = frozen["modes"]
    lookup = [0] + [source["candidates"].index(a) + 1 for a in modes]
    included = set(frozen["fit_seeds"])
    data = defaultdict(list)
    observed = [set() for _ in range(3)]
    with (TRAIN / "episodes.jsonl").open(encoding="utf8") as stream:
        for line in stream:
            trial = json.loads(line)
            if trial["phase"] == "confirm":
                break
            assert trial["phase"] in ("pick", "fit")
            assert trial["seed"] in included and trial["id"].startswith("train_flush-")
            i = trial["index"]
            if trial["phase"] == "pick":
                if i not in lookup:
                    continue
                i = lookup.index(i)
            assert trial["seed"] not in observed[i]
            observed[i].add(trial["seed"])
            if trial["success"]:
                data[i].append(trial)
    assert all(observed_i == included for observed_i in observed)
    raw = dict(
        schema=1,
        enabled=False,
        status="frozen",
        n=[],
        median_mm=[],
        sources=[],
        train="inner_train",
        frame="world_axes(f)",
        correction="subtract median_mm[mode] @ world_axes(f)",
        fit_seeds=sorted(included),
        selector_sha256=hashlib.sha256((TRAIN / "frozen.json").read_bytes()).hexdigest(),
        modes=modes,
    )
    for i in range(3):
        group = data[i]
        f = np.asarray([row["f"] for row in group])
        y = np.asarray([row["offset_mm"] for row in group])
        local = np.einsum("nij,nj->ni", world_axes(f), y)
        raw["median_mm"].append(np.median(local, axis=0).tolist())
        raw["n"].append(len(group))
        raw["sources"].append([r["seed"] for r in group])
    if DEST.exists():
        if read(DEST) != raw:
            raise FileExistsError(DEST)
    else:
        save(DEST, raw)
    print("MEDIANS", raw["n"], raw["median_mm"], flush=True)


def adjust(f, modes, raw):
    import numpy as np
    from src.simv4_aim import world_axes

    original = np.asarray(f, dtype=float)
    shifted = original.copy()
    sel = np.asarray(modes) > 0
    if not np.any(sel):
        return shifted
    subset = original[sel]
    g, c, d = subset[:, 1].T
    delta = np.asarray(raw["median_mm"], float)[np.asarray(modes)[sel]]
    world = np.einsum("ni,nij->nj", delta, world_axes(subset))
    target = g[:, None] * np.stack([np.cos(c), np.sin(c)], axis=1) - 0.001 * world
    bearing = np.arctan2(target[:, 1], target[:, 0])
    shifted[sel, 1, 0] = np.linalg.norm(target, axis=1)
    shifted[sel, 1, 1] = bearing
    shifted[sel, 1, 2] = d + c - bearing
    return shifted


def run(sim, folder, args, profile, raw):
    import numpy as np
    from src.simv4_action import motion, scan_motion
    from src.simv4_cases import cases, labels, reset_pose, HZ
    from src.simv4_features import spatial, PIVOT
    from src.simv4_score import score
    from src.simv4_wrist import stations
    from simv4_inner_train import inner_anchors, metrics

    t0 = time.perf_counter()
    deadline = datetime.fromisoformat(args.until).timestamp()
    home = stations()[0]
    scan, obs = scan_motion(stations())
    order = np.random.default_rng(907734)
    log = (folder / "episodes.jsonl").open("x", encoding="utf8", buffering=1)
    rejects = (folder / "scan_only.jsonl").open("x", encoding="utf8", buffering=1)
    settings = dict(
        args=vars(args),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        order_seed=907734,
        split="train_flush",
        begin=39000,
        count=32,
        scan_steps=obs.tolist(),
        profile=profile,
        frozen=raw,
    )
    save(folder / "run.json", settings)

    def observe(case):
        if time.time() > deadline or (folder / "STOP").exists():
            raise InterruptedError("No time for another trial")
        ini = sim.reset(reset_pose(case), home, case["goal"])
        delay = 0
        while (
            np.linalg.norm(ini[13:16]) > 0.025 or np.linalg.norm(ini[16:19]) > 0.5
        ) and delay < 90:
            ini = sim.step(np.tile(home, (15, 1)))[-1]
            delay += 15
        if np.linalg.norm(ini[13:16]) > 0.025 or np.linalg.norm(ini[16:19]) > 0.5:
            return None
        search = sim.step(scan)
        xy, angle = labels(search[-1, 6:13])
        f = spatial(xy[0], angle[0], case["goal"])
        return dict(
            f=f.tolist(),
            seed=case["seed"],
            id=case["id"],
            scan_pose=search[-1, 6:13].tolist(),
            settle=delay,
            search_peak=float(search[:, 19:].max()),
            scan_steps=len(scan),
            goal=case["goal"],
            start=case["start"],
            yaw=case["yaw"],
        )

    def trial(row, index):
        f = np.asarray(row["f"])[None]
        keys, modes = inner_anchors(f, profile)
        x = adjust(f, modes, raw) if index else f
        if index:
            shifted, mode2 = inner_anchors(x, profile)
            np.testing.assert_array_equal(mode2, modes)
            np.testing.assert_allclose(shifted[:, :4], keys[:, :4], rtol=0, atol=1e-8)
            keys = shifted
        commands, ends = motion(scan[-1], keys[0])
        if len(commands) + len(scan) > 75 * HZ:
            raise ValueError("timeout")
        track = sim.step(commands)
        row.update(score(track, row["goal"]))
        forces = track[: ends[3], 19:]
        row.update(
            index=index,
            mode=int(modes[0]),
            peak=float(forces.max()),
            mean=float(forces.max(axis=1).mean()),
            force_peaks=forces.max(axis=0).tolist(),
            keys=keys[0].tolist(),
            ends=ends.tolist(),
            adjusted=x[0].tolist(),
        )
        log.write(json.dumps(row, allow_nan=False) + "\n")
        return row

    seen = set(profile["fit_seeds"]) | set(profile["confirm"]["seeds"])
    paired, tested = [], 0
    for start in range(39000, 45000, 256):
        for case in cases("train_flush", 256, start):
            if np.linalg.norm(np.asarray(case["start"]) - PIVOT) > 0.073:
                continue
            assert case["seed"] not in seen
            seen.add(case["seed"])
            tested += 1
            state = observe(case)
            if state is None or state["f"][0][0] >= profile["radius"]:
                rejects.write(
                    json.dumps(
                        dict(
                            seed=case["seed"],
                            id=case["id"],
                            reason="unstable" if state is None else "outside",
                        )
                    )
                    + "\n"
                )
                continue
            group = [None, None]
            for step, j in enumerate(order.permutation(2).tolist()):
                if step:
                    state = observe(case)
                if state is None:
                    raise ValueError("Unstable second reset")
                group[j] = trial(state, j)
            paired.append(group)
            if len(paired) % 4 == 0:
                info = dict(n=len(paired), scans=tested, time=time.perf_counter() - t0)
                print("INNER_AIM", info, flush=True)
                save(folder / "progress.json", info)
            if len(paired) == 32:
                break
        if len(paired) == 32:
            break
    assert len(paired) == 32
    control, adjusted = map(list, zip(*paired))

    def stats(rows):
        distances = [r["distance_mm"] for r in rows if r["success"]]
        return dict(metrics(rows), success_center_mean_mm=float(np.mean(distances)))

    base, alternative = stats(control), stats(adjusted)
    enabled = (
        alternative["success"] >= base["success"]
        and alternative["full"] >= base["full"]
        and (alternative["success"], alternative["full"]) != (base["success"], base["full"])
    )
    report = dict(
        original=base,
        corrected=alternative,
        seeds=[r["seed"] for r in control],
        changes=sum(r["mode"] != s["mode"] for r, s in paired),
        attempts=64,
        scans=tested,
        wall=time.perf_counter() - t0,
        run=args.run,
    )
    result = dict(
        raw, enabled=enabled, status="confirmed" if enabled else "keep-control", confirm=report
    )
    save(folder / "result.json", result)
    save(DEST, result)
    print("INNER_AIM_RESULT", enabled, base, alternative, report["wall"], flush=True)
    log.close()
    rejects.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--fit", action="store_true", help="Estimate medians offline without loading Kit"
    )
    p.add_argument("--kit", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--run", default="inner_aim")
    p.add_argument("--until", default=None)
    args = p.parse_args()
    if args.fit:
        check(1200, 0, disk=256, commit=1500)
        return fit()
    if not args.run.startswith("inner_aim") or not args.run.replace("_", "").isalnum():
        p.error("Expected inner_aim...")
    if args.until is None or time.time() > datetime.fromisoformat(args.until).timestamp():
        p.error("Need future --until timestamp")
    raw = read(DEST)
    profile = read(TRAIN / "result.json")
    if raw["status"] != "frozen" or not profile["enabled"] or profile["modes"] != raw["modes"]:
        raise ValueError("No frozen medians or rejected selector")
    folder = OUT / args.run
    if not args.kit:
        check(2600, 0, disk=512, commit=3800)
        folder.mkdir(exist_ok=False)
        code = kit(Path(__file__).resolve(), sys.argv[1:])
        if not (folder / "result.json").is_file():
            raise RuntimeError("Incomplete inner aim")
        raise SystemExit(code)
    from simv4_physx import boot, Sim

    app = boot()
    try:
        sim = Sim()
        try:
            run(sim, folder, args, profile, raw)
        finally:
            sim.close()
    except BaseException:
        import traceback

        traceback.print_exc()
        raise
    finally:
        app.shutdown()


if __name__ == "__main__":
    main()
