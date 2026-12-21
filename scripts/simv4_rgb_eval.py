"""Независимая проверка восприятия. Только vision[10000:] и отдельный архив RTX."""

from __future__ import annotations

from simv4_rgb_data import (
    Calibration,
    setup,
    guard,
    OUT,
    EXP,
    ROOT,
    Renderer,
    SETUP,
    save,
    scan,
    sha,
    cases,
    truth,
    jitter,
    fingerprint,
)
from contextlib import contextmanager, ExitStack
from unittest.mock import patch
from time import perf_counter
import argparse
import json
import numpy as np

from src import simv4_rgb as learned
from src import simv4_wrist as baseline
from src import simv4_cases
from src.simv4_rgb import wrap, hypotheses, consensus


@contextmanager
def isolate():
    """Гарантируем, что путь предсказания не заимствует форму объекта у эксперта."""

    def deny(*args, **kwargs):
        raise AssertionError("Обращение к учителю или меткам сцены во время предсказания")

    with ExitStack() as checks:
        for fn in (
            "_pigment",
            "_blob",
            "_coarse",
            "_candidate",
            "_contour",
            "_refine",
            "_shape",
            "_white",
            "estimate",
            "estimate_object",
        ):
            checks.enter_context(patch.object(baseline, fn, deny))
        for fn in ("hull", "reset_pose", "vertices", "labels"):
            checks.enter_context(patch.object(simv4_cases, fn, deny))
        for fn in ("debug", "wrist", "side", "top", "_frame"):
            checks.enter_context(patch.object(Renderer, fn, deny))
        yield


def evaluate_one(model, frames, weights, *, only_object=False, baseline_mode=False):
    start = perf_counter()
    try:
        if baseline_mode:
            fn = baseline.estimate_object if only_object else baseline.estimate
            estimate = fn(model, frames, SETUP["wrist"])
        else:
            fn = learned.estimate_object if only_object else learned.estimate
            with isolate():
                estimate = fn(model, frames, SETUP["wrist"], weights=weights)
    except ValueError as exc:
        return dict(error=str(exc))
    return dict(estimate=estimate, latency_ms=1000 * (perf_counter() - start))


def score(row, truth_mm):
    if "estimate" not in row:
        return row
    est = row["estimate"]
    row["xy_mm"] = float(np.linalg.norm(1000 * np.asarray(est["xy"]) - truth_mm[:2]))
    if len(truth_mm) >= 4:
        if truth_mm[2] is not None:
            d = est["angle"] - truth_mm[2]
            row["axis_deg"] = float(0.5 * abs(np.rad2deg(wrap(2 * d))))
            row["directed_deg"] = float(abs(np.rad2deg(wrap(d))))
        row["yaw_deg"] = float(abs(np.rad2deg(wrap(est["yaw"] - truth_mm[3]))))
    if len(truth_mm) == 6 and "goal" in est:
        row["goal_mm"] = float(np.linalg.norm(1000 * np.asarray(est["goal"]) - truth_mm[4:6]))
    return row


def cached(data, weights):
    metadata = json.loads(data.with_suffix(".json").read_bytes())
    if (
        metadata["split"] != "vision"
        or metadata["begin"] < 10000
        or metadata["data_sha256"] != sha(data)
    ):
        raise ValueError("Не разрешена оценка на данном наборе")
    table = learned.load(weights)
    if (
        metadata["color_sha256"]
        != json.loads(weights.with_suffix(".json").read_bytes())["color_sha256"]
    ):
        raise ValueError("Неверная цветовая модель")
    with np.load(data, allow_pickle=False) as d:
        x, v, ref, target = [d[k] for k in ("x", "views", "ref", "target")]
    valid = np.isfinite(v[:, :, 0])
    p = np.zeros(v.shape[:2] + (3,), np.float32)
    sd = np.zeros_like(p)
    p[valid], sd[valid] = hypotheses(x[valid], v[valid], table)
    rows = []
    for i, label in enumerate(ref):
        row = dict(id=f"vision-{metadata['begin'] + i:06d}", true_mm=label.tolist())
        use = valid[i]
        if use.any():
            try:
                pos, f, c = consensus(p[i, use], sd[i, use], v[i, use, 3], table)
                frame = int(np.flatnonzero(use)[f])
                row["estimate"] = dict(
                    xy=(pos[:2] / 1000.0).tolist(),
                    angle=float(pos[2]),
                    yaw=float(wrap(pos[2] + table["yaw_offset"])),
                    frame=frame,
                    inliers=c,
                )
                if np.isfinite(target[i]).all():
                    row["estimate"].update(
                        goal=(target[i, :2] / 1000.0).tolist(), goal_frame=int(target[i, 2])
                    )
                elif metadata["n_goal"]:
                    row.pop("estimate")
                    row["error"] = "target_missing"
            except ValueError as exc:
                row["error"] = str(exc)
        else:
            row["error"] = "rabbit_missing"
        rows.append(score(row, label))
    return rows


def legacy(model, weights):
    folder = ROOT / "outputs/sim/vla-ir9vav0j"
    rows = []
    for episode in sorted(folder.glob("episode-*")):
        result = json.loads((episode / "result.json").read_bytes())
        t = result["handoff"]
        if t is None:
            continue
        obs = json.loads((episode / "trajectory.jsonl").read_bytes().splitlines()[t])
        n = 480 * 640 * 3
        with (episode / "wrist.rgb").open("rb") as f:
            f.seek(t * n)
            rgb = np.frombuffer(f.read(n), dtype=np.uint8).reshape(480, 640, 3)
        frames = [(np.asarray(obs["q_rad"]), rgb)]
        # Угол в этом архиве известен только при сбросе. В момент handoff есть XY.
        ref = [1000 * obs["center_m"][0], 1000 * obs["center_m"][1], None, result["reset"][2]]
        row = dict(id=episode.name, handoff=t, true_mm=ref)
        row.update(evaluate_one(model, frames, weights, only_object=True))
        row["geometry"] = score(
            evaluate_one(model, frames, weights, only_object=True, baseline_mode=True), ref
        )
        rows.append(score(row, ref))
    if not rows:
        raise ValueError("Нет архивных handoff-кадров")
    return rows


def live(model, weights, args):
    if args.begin < 10000 or args.count <= 0 or args.group <= 0:
        raise ValueError("Нужна новая выборка vision")
    base = scan()
    examples = cases("vision", args.count, args.begin)
    stamp = fingerprint(
        dict(
            args=vars(args),
            weights=sha(weights),
            code=sha(ROOT / "src/simv4_rgb.py"),
            cases=fingerprint(examples),
        )
    )
    directory = OUT / (args.name + "-chunks")
    directory.mkdir(exist_ok=True)
    r = Renderer(model, SETUP, cache_views=9, fast=True)
    rows = []
    for start in range(0, args.count, 32):
        chunk = directory / f"{start:06d}.json"
        if chunk.exists():
            part = json.loads(chunk.read_bytes())
            if stamp != part["hash"]:
                raise ValueError("Идентификатор предыдущего прогона отличается")
            rows.extend(part["rows"])
            continue
        for i in range(start, min(start + 32, len(examples))):
            case = examples[i]
            pose, ref = truth(case)
            q = jitter(base, examples[i - i % args.group]["seed"], args.jitter)
            frames = [(v, r.wrist(v, pose, case["goal"])) for v in q]
            row = dict(id=case["id"], true_mm=ref.tolist())
            row.update(evaluate_one(model, frames, weights))
            if args.compare:
                row["geometry"] = score(
                    evaluate_one(model, frames, weights, baseline_mode=True), ref
                )
            rows.append(score(row, ref))
            del frames
            if not i % 4:
                guard()
        save(chunk, dict(hash=stamp, rows=rows[start:]))
        print("LIVE", len(rows), args.count, guard(), flush=True)
    return rows


def stats(rows, field):
    values = np.array([r[field] for r in rows if field in r], float)
    if not values.size:
        return None
    return dict(
        n=len(values),
        median=float(np.median(values)),
        p95=float(np.percentile(values, 95)),
        p99=float(np.percentile(values, 99)),
        max=float(values.max()),
    )


def summarize(rows):
    scores = dict(n=len(rows), n_ok=sum("estimate" in r for r in rows))
    for field in ("xy_mm", "goal_mm", "axis_deg", "directed_deg", "yaw_deg", "latency_ms"):
        result = stats(rows, field)
        if result:
            scores[field] = result
    if "axis_deg" in scores:
        scores["within_3mm_4deg"] = sum(
            r.get("xy_mm", 1.0e9) < 3 and r.get("axis_deg", 1.0e9) < 4 and r.get("goal_mm", 0.0) < 3
            for r in rows
        )
        if "true_mm" in rows[0]:
            scores["branch_change"] = int(
                sum(
                    abs(
                        local_angle(r["estimate"]["xy"], r["estimate"]["angle"])
                        - local_angle(np.asarray(r["true_mm"][:2]) / 1000, r["true_mm"][2])
                    )
                    > np.pi / 2
                    for r in rows
                    if "axis_deg" in r
                )
            )
    if rows and "geometry" in rows[0]:
        scores["geometry"] = summarize([row["geometry"] for row in rows])
        pairs = [
            (r["estimate"], r["geometry"]["estimate"])
            for r in rows
            if "estimate" in r and "estimate" in r["geometry"]
        ]
        if pairs:
            scores.update(
                n_pairs=len(pairs),
                same_rabbit_frame=sum(a["frame"] == b["frame"] for a, b in pairs),
                same_goal_frame=sum(
                    a.get("goal_frame", -1) == b.get("goal_frame", -2) for a, b in pairs
                ),
            )
    return scores


def local_angle(xy, angle):
    x, y = np.asarray(xy) - [0.0230745, 0.0207909]
    return (angle - np.arctan2(y, x) + np.pi / 2) % np.pi - np.pi / 2


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["cached", "legacy", "live"])
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", default="weights")
    ap.add_argument("--data", default="visionA")
    ap.add_argument("--begin", type=int, default=10000)
    ap.add_argument("--count", type=int, default=256)
    ap.add_argument("--group", type=int, default=64)
    ap.add_argument("--jitter", type=float, default=0.0)
    ap.add_argument("--compare", action="store_true")
    ap.add_argument(
        "--publish",
        action="store_true",
        help="Сохранить проверенную модель отдельно в experiments/rabbit-sim-v4-rgb",
    )
    args = ap.parse_args()
    if not all(
        s.replace("-", "").replace("_", "").isalnum() for s in (args.name, args.data, args.model)
    ):
        ap.error("Неверное имя набора")
    setup()
    weights = (EXP if args.model == "weights" else OUT) / (args.model + ".npz")
    started = perf_counter()
    if args.mode == "cached":
        rows = cached(OUT / (args.data + ".npz"), weights)
    elif args.mode == "legacy":
        rows = legacy(Calibration(), weights)
    else:
        rows = live(Calibration(), weights, args)
    summary = summarize(rows)
    report = dict(
        args=vars(args),
        summary=summary,
        model_sha256=sha(weights),
        inference_sha256=sha(ROOT / "src/simv4_rgb.py"),
        rows=rows,
        seconds=perf_counter() - started,
    )
    if args.mode != "legacy":
        dist = np.linalg.norm(
            np.array([r["true_mm"][:2] for r in rows]) - [23.0745, 20.7909], axis=1
        )
        for key, subset in (("base", dist < 113), ("tip", dist > 310)):
            report[key] = summarize([r for r, use in zip(rows, subset) if use])
    save(OUT / (args.name + ".json"), report)
    if args.publish and args.model != "weights":
        import shutil

        target = EXP / "weights.npz"
        if target.exists() and sha(weights) != sha(target):
            raise FileExistsError(f"Сохраненная модель {target.name} уже существует")
        meta = EXP / "weights.json"
        if meta.exists() and json.loads(meta.read_bytes())["weights_sha256"] != sha(weights):
            raise FileExistsError("Файл метаданных относится к другой модели")
        for suffix in (".npz", ".json"):
            source = weights.with_suffix(suffix)
            target = EXP / ("weights" + suffix)
            if not target.exists():
                shutil.copyfile(source, target)
                if sha(target) != sha(source):
                    raise ValueError("Ошибка сохранения весов")
    for key in ("summary", "base", "tip"):
        if key in report:
            group = report[key]
            print(
                "RESULT",
                key,
                group["n_ok"],
                "/",
                group["n"],
                {
                    field: [round(stat[q], 3) for q in ("median", "p95", "max")]
                    for field, stat in group.items()
                    if isinstance(stat, dict) and "p95" in stat
                },
                group.get("within_3mm_4deg"),
                flush=True,
            )
    print("FINISHED", args.name, guard(), flush=True)


if __name__ == "__main__":
    main()
