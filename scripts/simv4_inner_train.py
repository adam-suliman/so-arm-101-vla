"""Обучение выбора ближнего захвата исключительно на train_flush после физического скана."""

from __future__ import annotations

from datetime import datetime
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

from simv4_budget import OUT, ROOT, check, kit

sys.path.insert(0, str(ROOT))
os.environ.setdefault("PXR_WORK_THREAD_LIMIT", "2")
EXP = ROOT / "experiments/rabbit-sim-v4"
BASE = json.loads((EXP / "local7.json").read_bytes())
BASE_SHA = hashlib.sha256((EXP / "local7.json").read_bytes()).hexdigest()
CANDIDATES = [
    dict(angle=sign * deg, radial=delta, minimum=minimum, raised=raised)
    for sign in (-1, 1)
    for deg, delta, minimum, raised in [
        (112, 0.003, 0.085, 0.078),
        (126, 0.004, 0.087, 0.079),
        (137, 0.006, 0.087, 0.079),
    ]
]


def candidate_keys(f, spec=None):
    """Вариант влияет только на первые четыре позы. Вторая половина принадлежит local7."""
    import numpy as np
    from simv4_teacher import anchors

    base, ok = anchors(f, **BASE)
    if spec is not None:
        x = np.array(f, dtype=float, copy=True)
        x[:, 0, 0] += spec["radial"]
        x[:, 0, 2] = np.deg2rad(spec["angle"])
        alternate, valid = anchors(x, **dict(BASE, minimum=spec["minimum"], raised=spec["raised"]))
        base[:, :4] = alternate[:, :4]
        ok = ok & valid
    return base, ok


def inner_anchors(f, profile=None):
    """(N,2,3) в метрах и радианах → ((N,8,6) радианы USD, (N,) id 0/1/2)."""
    import numpy as np
    from src.simv4_inner import inner_mode, load_profile

    x = np.asarray(f, float)
    if x.ndim != 3 or x.shape[1:] != (2, 3) or not np.isfinite(x).all():
        raise ValueError("Expected spatial features (N,2,3)")
    profile = load_profile() if profile is None else profile
    if profile["base_sha256"] != BASE_SHA:
        raise ValueError("Изменился профиль local7")
    modes = inner_mode(x, profile)
    keys = np.empty((len(x), 8, 6), dtype=float)
    for label in (0, 1, 2):
        select = modes == label
        if select.any():
            variant = None if label == 0 else profile["modes"][label - 1]
            keys[select], _ = candidate_keys(x[select], variant)
    if not np.isfinite(keys).all():
        raise ValueError("Нечисловые уставки")
    return keys, modes


def utility(r):
    # Выше всего оценивается пересечение, далее — полное попадание и мягкий захват.
    return (
        2.0 * r["success"]
        + 0.35 * r["full"]
        + 0.1 * r["lift"]
        - 0.32 * min(1.0, max(0.0, r["peak"] - 10.0) / 30.0)
        - 0.10 * min(1.0, r["mean"] / 3.0)
    )


def metrics(rows):
    import numpy as np

    if not rows:
        return dict(n=0)
    return dict(
        n=len(rows),
        success=sum(r["success"] for r in rows),
        full=sum(r["full"] for r in rows),
        lift=sum(r["lift"] for r in rows),
        mean_N=float(np.mean([r["mean"] for r in rows])),
        peak_mean_N=float(np.mean([r["peak"] for r in rows])),
        peak_N=max(r["peak"] for r in rows),
        high_25N=sum(r["peak"] > 25.0 for r in rows),
        quality=float(np.mean([utility(r) for r in rows])),
    )


def choose(traces):
    import numpy as np

    rewards = np.asarray([[utility(r) for r in group] for group in traces])
    ranks = []
    for i in (1, 2, 3):
        for j in (4, 5, 6):
            vals = rewards[:, [i, j]]
            joint = 0.6 * np.maximum(vals.max(1), rewards[:, 0]).mean() + 0.4 * vals.mean()
            ranks.append((float(joint), i, j))
    _, i, j = max(ranks)
    return [CANDIDATES[i - 1], CANDIDATES[j - 1]], [[g[0], g[i], g[j]] for g in traces], ranks


def tree(x, y, depth, leaf):
    import numpy as np

    total = y.sum(axis=0)
    side = dict(mode=int(total.argmax()), n=len(y))
    if depth == 0 or len(x) < 2 * leaf:
        return side
    best = float(total.max()) + 0.12
    split = None
    for j in range(x.shape[1]):
        order = x[:, j].argsort()
        points = x[order, j]
        prefix = np.cumsum(y[order], axis=0)
        values = np.max(prefix, axis=1) + np.max(total - prefix, axis=1)
        values[: leaf - 1] = -np.inf
        values[len(x) - leaf :] = -np.inf
        values[:-1][np.diff(points) < 1e-7] = -np.inf
        idx = int(values.argmax())
        if values[idx] > best:
            split = (j, float(0.5 * (points[idx] + points[idx + 1])))
            best = float(values[idx])
    if split is None:
        return side
    j, threshold = split
    left = x[:, j] <= threshold
    return dict(
        feature=j,
        threshold=threshold,
        n=len(x),
        left=tree(x[left], y[left], depth - 1, leaf),
        right=tree(x[~left], y[~left], depth - 1, leaf),
    )


def fit(groups, modes):
    import numpy as np
    from src.simv4_inner import channels, inner_mode

    f = np.asarray([g[0]["f"][0] for g in groups])
    y = np.asarray([[utility(row) for row in g] for g in groups])
    folds = np.random.default_rng(907174).permutation(len(f)) % 5
    options = []
    for depth in (0, 1, 2, 3):
        for radius in (0.070, 0.071):
            for leaf in (6, 10) if depth else (6,):
                picks = np.zeros(len(f), dtype=int)
                for fold in range(5):
                    use = (folds != fold) & (f[:, 0] < radius)
                    if not use.any():
                        continue
                    root = tree(channels(f[use]), y[use], depth, leaf)
                    picks[folds == fold] = inner_mode(
                        f[folds == fold], dict(radius=radius, enabled=True, tree=root)
                    )
                stat = metrics([g[k] for g, k in zip(groups, picks)])
                options.append(dict(stat, depth=depth, leaf=leaf, radius=radius))
    best = max(options, key=lambda d: d["quality"] - 0.008 * d["depth"])
    use = f[:, 0] < best["radius"]
    root = tree(channels(f[use]), y[use], best["depth"], best["leaf"])
    profile = dict(
        schema=1, enabled=True, base_sha256=BASE_SHA, radius=best["radius"], tree=root, modes=modes
    )
    return profile, options, best


def run(sim, args, folder):
    import numpy as np
    from src.simv4_action import motion, scan_motion
    from src.simv4_cases import cases, labels, reset_pose, save, HZ
    from src.simv4_features import spatial, PIVOT
    from src.simv4_score import score
    from src.simv4_wrist import stations
    import simv4_teacher

    t0 = time.perf_counter()
    deadline = datetime.fromisoformat(args.until).timestamp() if args.until else float("inf")
    scan, obs = scan_motion(stations())
    home = stations()[0]
    order = np.random.default_rng(607732)
    seen = set()
    count = 0
    raw = (folder / "episodes.jsonl").open("x", encoding="utf8", buffering=1)
    rejected = (folder / "scan_only.jsonl").open("x", encoding="utf8", buffering=1)
    spec = dict(
        args=vars(args),
        candidates=CANDIDATES,
        base=BASE,
        base_sha256=BASE_SHA,
        seed=607732,
        views=obs.tolist(),
        split="train_flush",
        dt=1 / HZ,
        train_only=True,
        source={
            f.name: hashlib.sha256(f.read_bytes()).hexdigest()
            for f in [
                Path(__file__),
                Path(simv4_teacher.__file__),
                ROOT / "src/simv4_inner.py",
                ROOT / "src/simv4_score.py",
                ROOT / "scripts/simv4_physx.py",
                ROOT / "src/simv4_action.py",
            ]
        },
    )
    save(folder / "run.json", spec)

    def guard():
        if time.time() >= deadline or (folder / "STOP").exists():
            raise InterruptedError("Остановка текущего CPU эксперимента")

    def observe(c):
        guard()
        init = sim.reset(reset_pose(c), home, c["goal"])
        delay = 0
        while (
            np.linalg.norm(init[13:16]) > 0.025 or np.linalg.norm(init[16:19]) > 0.5
        ) and delay < 90:
            init = sim.step(np.tile(home, (15, 1)))[-1]
            delay += 15
        if np.linalg.norm(init[13:16]) > 0.025 or np.linalg.norm(init[16:19]) > 0.5:
            return None
        search = sim.step(scan)
        xy, a = labels(search[-1, 6:13])
        f = spatial(xy[0], a[0], c["goal"])
        details = dict(
            seed=c["seed"],
            id=c["id"],
            start=c["start"],
            goal=c["goal"],
            yaw=c["yaw"],
            scan_pose=search[-1, 6:13].tolist(),
            f=f.tolist(),
            settle=delay,
            search_peak=float(search[:, 19:].max()),
            scan_steps=len(scan),
        )
        return f, details

    def trial(stage, c, state, j, variant, selector):
        nonlocal count
        f, row = state
        if selector:
            keys, labels_out = inner_anchors(f[None], selector)
            keys, label = keys[0], int(labels_out[0])
            valid = True
        else:
            labels_out, ok = candidate_keys(f[None], variant)
            keys, label, valid = labels_out[0], j, bool(ok[0])
        cmd, ends = motion(scan[-1], keys)
        if len(cmd) + len(scan) > 75 * HZ:
            raise ValueError("timeout")
        t = sim.step(cmd)
        stats = score(t, c["goal"])
        forces = t[: ends[3], 19:]
        row.update(
            stats,
            phase=stage,
            index=j,
            mode=label,
            valid=valid,
            peak=float(forces.max()),
            mean=float(forces.max(axis=1).mean()),
            force_peaks=forces.max(axis=0).tolist(),
            keys=keys.tolist(),
            ends=ends.tolist(),
        )
        count += 1
        raw.write(json.dumps(row, allow_nan=False) + "\n")
        return row

    def sample(stage, start, n, variants, selector=None):
        collected = []
        passed = 0
        for b in range(start, start + 6000, 256):
            for c in cases("train_flush", 256, b):
                if np.linalg.norm(np.array(c["start"]) - PIVOT) > 0.073:
                    continue
                if c["seed"] in seen:
                    raise RuntimeError("Пересечение групп")
                seen.add(c["seed"])
                passed += 1
                state = observe(c)
                if state is None or state[0][0, 0] >= 0.071:
                    reason = "unstable" if state is None else "outside"
                    rejected.write(
                        json.dumps(
                            dict(
                                phase=stage,
                                id=c["id"],
                                reason=reason,
                                radius=None if state is None else float(state[0][0, 0]),
                            )
                        )
                        + "\n"
                    )
                    continue
                rows = [None] * len(variants)
                for position, j in enumerate(order.permutation(len(variants)).tolist()):
                    if position:
                        state = observe(c)
                    if state is None:
                        raise RuntimeError(("Повторный сброс нестабилен", c["id"]))
                    rows[j] = trial(stage, c, state, j, variants[j], selector if j == 1 else None)
                collected.append(rows)
                if len(collected) % 4 == 0 or len(collected) == n:
                    stamp = dict(
                        phase=stage,
                        groups=len(collected),
                        scans=passed,
                        n=count,
                        wall=round(time.perf_counter() - t0, 2),
                        id=c["id"],
                    )
                    print("INNER_TRAIN", stamp, flush=True)
                    save(folder / "progress.json", stamp)
                if len(collected) == n:
                    return collected
        raise ValueError(("Недостаточно ближних сцен", stage, len(collected)))

    def compare(groups):
        return [metrics(list(col)) for col in zip(*groups)]

    pool = sample("pick", 14000, args.pick, [None] + CANDIDATES)
    modes, selected, ranks = choose(pool)
    save(
        folder / "selection.json",
        dict(groups=args.pick, stats=compare(pool), modes=modes, ranks=ranks),
    )
    print("INNER_MODES", modes, flush=True)
    training = sample("fit", 22000, args.fit, [None] + modes)
    candidate, options, best = fit(selected + training, modes)
    candidate.update(
        run=args.run, split="train_flush", fit_seeds=[g[0]["seed"] for g in selected + training]
    )
    save(folder / "frozen.json", candidate)
    save(folder / "fit.json", dict(groups=args.fit, stats=compare(training), cv=options, best=best))
    print("INNER_FROZEN", best, candidate["tree"], flush=True)
    audit = sample("confirm", 31000, args.confirm, [None, None], candidate)
    base, chosen = compare(audit)
    passed = (
        chosen["success"] > base["success"]
        and chosen["mean_N"] < base["mean_N"]
        and chosen["peak_N"] < base["peak_N"]
        and chosen["peak_mean_N"] < base["peak_mean_N"]
    )
    final = dict(
        candidate,
        enabled=passed,
        confirm=dict(ordinary=base, selected=chosen, seeds=[g[0]["seed"] for g in audit]),
    )
    result = dict(final, attempts=count, wall=time.perf_counter() - t0)
    save(folder / "result.json", result)
    save(EXP / (args.run + ".json"), final)
    print("INNER_RESULT", passed, base, chosen, result["wall"], flush=True)
    raw.close()
    rejected.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kit", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--run", default="inner_train")
    parser.add_argument("--pick", type=int, default=16)
    parser.add_argument("--fit", type=int, default=40)
    parser.add_argument("--confirm", type=int, default=32)
    parser.add_argument("--wait-until", help="Stop waiting for commit at this UTC time")
    parser.add_argument("--until", help="UTC stop time ISO 8601, example 2026-12-19T19:26:48+00:00")
    args = parser.parse_args()
    if not args.run.startswith("inner_train") or not args.run.replace("_", "").isalnum():
        parser.error("Use an inner_train... name")
    if min(args.pick, args.fit, args.confirm) < 5:
        parser.error("Too few unique scenes")
    folder = OUT / args.run
    if not args.kit:
        if (EXP / (args.run + ".json")).exists():
            raise FileExistsError(args.run)
        while True:
            try:
                check(2500, 0, 512, commit=3101)
                break
            except RuntimeError:
                if (
                    args.wait_until is None
                    or time.time() >= datetime.fromisoformat(args.wait_until).timestamp()
                ):
                    raise
                time.sleep(4)
        folder.mkdir(exist_ok=False)
        code = kit(Path(__file__).resolve(), sys.argv[1:])
        if not (folder / "result.json").exists():
            raise RuntimeError("Incomplete inner train")
        raise SystemExit(code)
    from simv4_physx import boot, Sim

    app = boot()
    try:
        sim = Sim()
        try:
            run(sim, args, folder)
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
