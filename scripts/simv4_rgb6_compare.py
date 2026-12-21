"""Парное сравнение RGB3 и RGB6 на новой синтетике и строго 64 разрешённых падениях dev."""

from __future__ import annotations

from simv4_rgb6_data import (
    ROOT,
    start,
    budget,
    sha,
    save,
    directory,
    multi,
    rgb,
    Calibration,
    CAL,
    Renderer,
    SETUP,
    Rotation,
    supports,
)
from simv4_rgb6_fit import blocks, versions
from src import simv4_rgb6 as rgb6
from src.simv4_cases import labels
from src.simv4_intent import prepare_observation
from src.simv4_online import can_finish
from src.simv4_yolo import associate
import argparse
import hashlib
import json
import numpy as np
from pathlib import Path
from time import perf_counter

TUMBLE = ("tumble4pilot", "tumble4rest")
STOPS = (3, 6, 9)
QUANTILES = [50, 95, 100]


def errors(est, ref):
    if "error" in est:
        return dict(error=est["error"])
    delta = 2 * (est["angle"] - ref[2])
    result = dict(
        xy_mm=float(np.linalg.norm(1000 * np.asarray(est["xy"]) - ref[:2])),
        axis_deg=float(abs(np.rad2deg(rgb.wrap(delta))) / 2),
        side=est["side"],
        score=est["side_score"],
        frame=est["frame"],
        inliers=est["inliers"],
        xy=est["xy"],
        angle=est["angle"],
    )
    if "goal" in est:
        result.update(
            goal_mm=float(np.linalg.norm(1000 * np.asarray(est["goal"]) - ref[4:6])),
            goal_frame=est["goal_frame"],
        )
    return result


def compare_pair(old, new, ref):
    return dict(old=errors(old, ref), new=errors(new, ref))


def synthetic(data, weights):
    rows = []
    for first, x, v, refs, groups in blocks(data, "dev"):
        for i, ref in enumerate(refs):
            obs = [
                dict(
                    frame=f,
                    origin=u[:2],
                    phi=u[2],
                    priority=u[3],
                    clear=u[4],
                    fraction=u[5],
                    features=x[i, f],
                )
                for f, u in enumerate(v[i])
                if np.isfinite(u[0])
            ]
            row = dict(seed=first + i, group=int(groups[i]))
            for n in STOPS:
                subset = [o for o in obs if o["frame"] < n]
                pred = []
                for path in (multi.DEFAULT, weights):
                    try:
                        pred.append(multi.solve(subset, path))
                    except ValueError as ex:
                        if str(ex) != "rabbit_missing":
                            raise
                        pred.append(dict(error=str(ex)))
                row[str(n)] = compare_pair(*pred, ref)
            rows.append(row)
    return rows


def predict(model, frames, saved, weights):
    """Повторить сопоставление настоящей первой рамки с кадром и пересчитать обе локализации."""
    k = saved["yolo_frame"]
    if k >= len(frames) or (saved["yolo_retry"] and len(frames) < 9):
        raise ValueError("no_stored_yolo_at_prefix")
    box = dict(score=saved["yolo_conf"], xyxy=saved["yolo_bbox"])
    old = associate(model, frames, SETUP["wrist"], [(k, [box])], confidence=saved["yolo_threshold"])
    begin = perf_counter()
    revised = rgb6.refine(model, frames, SETUP["wrist"], old, weights=weights)
    duration = 1000.0 * (perf_counter() - begin)
    for key in ("goal", "goal_frame", "white_mm2", "yolo_frame", "yolo_conf", "yolo_bbox"):
        if old[key] != revised[key]:
            raise ValueError("Изменилась метка цели или YOLO")
    return old, revised, duration


def replay(model, render, folder, row, case, weights, normals):
    path = folder / (row["id"] + ".npz")
    if sha(path) != row["track_sha256"]:
        raise ValueError("Изменился физический трек")
    with np.load(path, allow_pickle=False) as z:
        states = z["track"][z["observations"][:9] - 1]
    pred = row["decisions"][0]["prediction"]
    frames = [(s[:6], render.wrist(s[:6], s[6:13], case["goal"])) for s in states]
    h = hashlib.sha256()
    for _, image in frames:
        h.update(image)
    if len(frames) != 9 or h.hexdigest() != pred["rgb_sha256"]:
        raise ValueError("Не воспроизводится RGB первого обзора " + row["id"])
    loc = pred["estimate"]
    if loc["yolo_strategy"] != "confirm" or loc["yolo_threshold"] != 0.25:
        raise ValueError("Использован другой протокол YOLO")
    pair, ms = {}, {}
    for n in STOPS:
        try:
            old, new, ms[n] = predict(model, frames[:n], loc, weights)
        except ValueError as ex:
            if n == 9 or str(ex) not in (
                "target_missing",
                "rabbit_missing",
                "no_stored_yolo_at_prefix",
            ):
                raise
            old = new = dict(error=str(ex))
        pair[n] = [old, new]
    del frames
    old, new = pair[9]
    for k in (
        "xy",
        "angle",
        "goal",
        "side",
        "side_score",
        "frame",
        "goal_frame",
        "white_mm2",
        "inliers",
    ):
        np.testing.assert_allclose(old[k], loc[k], atol=1.0e-6, rtol=0)
    for k in ("approach_mode", "aim_features", "predicted_drift_mm"):
        np.testing.assert_allclose(
            prepare_observation(old.copy(), True, True)[k], loc[k], atol=1.0e-6, rtol=0
        )
    revised = prepare_observation(new.copy(), True, True)
    if not np.isfinite(revised["aim_features"]).all():
        raise ValueError("Входы прицеливания не определены")

    # Физические метки участвуют только в подсчёте ошибок, после получения обеих оценок.
    ref, normals_deg = {}, {}
    for n in STOPS:
        pose = states[n - 1, 6:13]
        center, angle = labels(pose)
        ref[n] = np.r_[center[0] * 1000.0, angle[0], 0.0, 1000.0 * np.asarray(case["goal"])]
        normal = Rotation.from_quat(np.roll(pose[3:], -1)).as_matrix()[2]
        normals_deg[n] = np.rad2deg(np.arccos(np.clip(normals @ normal, -1.0, 1.0)))
    group = int(normals_deg[9].argmin())
    out = dict(
        id=row["id"],
        group=group,
        tilt_deg=float(normals_deg[9][group]),
        baseline_full=row["full"],
        baseline_margin_mm=row["margin_mm"],
        baseline_offset_mm=row["offset_mm"],
        rgb_sha256=h.hexdigest(),
        track_sha256=sha(path),
        ref=ref[9].tolist(),
        yolo_frame=loc["yolo_frame"],
        yolo_conf=loc["yolo_conf"],
        yolo_retry=loc["yolo_retry"],
        refine_ms=ms[9],
        modes=[loc["approach_mode"], revised["approach_mode"]],
    )
    for n in STOPS:
        out[str(n)] = compare_pair(*pair[n], ref[n])
    # При ранней остановке рамка из полного поиска используется только внутри уже видимого префикса.
    # Не моделируем возможные дополнительные срабатывания повторной YOLO на 3/6 станциях.
    out["early"] = {}
    for j, key in enumerate(("old", "new")):
        n = next(
            n
            for n in STOPS
            if n == 9 or ("error" not in pair[n][j] and can_finish({"estimate": pair[n][j]}))
        )
        out["early"][key] = dict(stations=n, **out[str(n)][key])
    return out


def measured(weights):
    model = Calibration(CAL)
    render = Renderer(model, SETUP, fast=True, cache_views=9)
    rows, sources = [], {}
    normals = np.asarray([s["normal"] for s in supports()])
    for run in TUMBLE:
        folder = ROOT / "outputs/rabbit-sim-v4" / run
        config = json.loads((folder / "run.json").read_bytes())
        if config["args"]["split"] != "dev" or config["args"]["run"] != run:
            raise ValueError("Допускается только tumble dev")
        sources[run] = {name: sha(folder / name) for name in ("run.json", "episodes.jsonl")}
        with (folder / "episodes.jsonl").open(encoding="utf-8") as stream:
            for case, line in zip(config["cases"], stream, strict=True):
                budget()
                row = json.loads(line)
                i = len(rows)
                if (
                    row["id"] != case["id"]
                    or case["id"] != f"tumble_dev-{i:06}"
                    or case["seed"] != 74_000_000 + i
                ):
                    raise ValueError("Непредусмотренный порядок или источник эпизодов")
                rows.append(replay(model, render, folder, row, case, weights, normals))
                if len(rows) % 8 == 0:
                    print("REPLAY", len(rows), budget(), flush=True)
    if len(rows) != 64:
        raise ValueError("Неверный размер выборки")
    return rows, sources


def summary(rows, tag):
    result = dict(n=len(rows))
    for version in ("old", "new"):
        pairs = [(r, r[tag][version]) for r in rows if "error" not in r[tag][version]]
        if not pairs:
            result[version] = dict(recognized=0)
            continue
        scores = dict(
            recognized=len(pairs),
            side=sum(r["group"] == pred["side"] for r, pred in pairs),
            within=sum(pred["xy_mm"] < 3 and pred["axis_deg"] < 4 for _, pred in pairs),
            weak=sum(pred["score"] < 0.85 for _, pred in pairs),
        )
        for key in ("xy_mm", "axis_deg", "goal_mm"):
            values = [pred[key] for _, pred in pairs if key in pred]
            if values:
                scores[key] = np.percentile(values, QUANTILES).tolist()
        if tag == "early":
            scores["stops"] = {str(n): sum(p["stations"] == n for r, p in pairs) for n in STOPS}
        result[version] = scores
    result["changed_frames"] = sum(
        r[tag]["old"].get("frame") != r[tag]["new"].get("frame") for r in rows
    )
    return result


def report(rows):
    groups = dict(
        all=rows,
        prior=[r for r in rows if r["group"] < 3],
        extra=[r for r in rows if r["group"] >= 3],
    )
    groups.update({str(i): [r for r in rows if r["group"] == i] for i in range(6)})
    if "baseline_full" in rows[0]:
        groups["partial"] = [r for r in rows if not r["baseline_full"]]
    tags = ["3", "6", "9"] + (["early"] if "early" in rows[0] else [])
    return {t: {k: summary(subset, t) for k, subset in groups.items() if subset} for t in tags}


def compare(data, name, out):
    if Path(out).name != out or not out.replace("-", "").isalnum():
        raise ValueError("Недопустимое имя отчёта")
    folder = directory(name)
    weights = folder / "weights.npz"
    digest = rgb6.validate(weights)
    target = folder / (out + ".json")
    if target.exists():
        raise FileExistsError("Отчёт уже сохранён " + str(target))
    t = perf_counter()
    synth = synthetic(data, weights)
    print("SYNTH", len(synth), budget(), flush=True)
    phys, sources = measured(weights)
    files = [
        Path(__file__),
        ROOT / "src/simv4_rgb6.py",
        ROOT / "src/simv4_multiface.py",
        ROOT / "src/simv4_yolo.py",
        ROOT / "src/simv4_online.py",
        ROOT / "src/simv4_intent.py",
        ROOT / "src/simv4_rgb.py",
        multi.DEFAULT,
        rgb.DEFAULT,
        directory(data) / "dev/index.json",
    ]
    summaries = {key: report(rows) for key, rows in (("synthetic", synth), ("measured", phys))}
    for key, values in summaries.items():
        for g, s in values["9"].items():
            print(
                key,
                g,
                s["n"],
                *[
                    (
                        m,
                        s[m]["side"],
                        s[m]["within"],
                        np.round(s[m]["xy_mm"], 3).tolist(),
                        np.round(s[m]["axis_deg"], 3).tolist(),
                    )
                    for m in ("old", "new")
                ],
            )
    save(
        target,
        dict(
            schema="rgb6-compare-1",
            weights_sha256=digest,
            versions=versions(),
            quantiles=QUANTILES,
            sources=sources,
            files={p.relative_to(ROOT).as_posix(): sha(p) for p in files},
            seconds=perf_counter() - t,
            budget=budget(),
            summary=summaries,
            measured=phys,
            synthetic=synth,
        ),
    )
    print("COMPARED", sha(target), target.name, round(perf_counter() - t, 2), budget())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="first")
    p.add_argument("--name", default="first")
    p.add_argument("--report", default="comparison")
    a = p.parse_args()
    start()
    compare(a.data, a.name, a.report)
