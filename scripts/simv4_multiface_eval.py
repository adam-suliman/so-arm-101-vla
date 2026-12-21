"""Сравнение распознавания разных опорных положений. Только незапечатанные выборки."""

from __future__ import annotations

from simv4_multiface_data import (
    OUT,
    RGB,
    LOGS,
    EXP,
    sha,
    check,
    setup,
    save,
    simv4_rgb,
    initial_templates,
    Calibration,
    SETUP,
    Renderer,
    labels,
    Rotation,
)
from simv4_rgb_eval import isolate
from src import simv4_multiface as multi
import argparse
import numpy as np
import time
import json
import hashlib


def errors(est, target):
    d = 1000 * np.asarray(est["xy"]) - target[:2]
    delta = 2 * (est["angle"] - target[2])
    res = dict(
        xy_mm=float(np.linalg.norm(d)),
        axis_deg=float(abs(np.rad2deg(simv4_rgb.wrap(delta))) / 2),
        center=est["xy"],
        angle=est["angle"],
        frame=est["frame"],
    )
    if "goal" in est:
        res["goal_mm"] = float(np.linalg.norm(1000 * np.asarray(est["goal"]) - target[4:6]))
    return res


def cached(name, weights):
    path = (RGB if name == "visionA" else OUT) / (name + ".npz")
    report = json.loads(path.with_suffix(".json").read_bytes())
    if report["split"] != "vision" or report["begin"] < 10000:
        raise ValueError("Разрешена только отладочная выборка vision")
    if sha(path) != report.get("data_sha256", report.get("sha256")):
        raise ValueError("Массивы изменены")
    with np.load(path, allow_pickle=False) as z:
        raw = {k: z[k] for k in ("x", "ref", "views", "target")}
        ids = z["ids"] if "ids" in z else np.zeros(len(raw["ref"]), int)
        groups = z["groups"] if "groups" in z else np.zeros(len(raw["ref"]), int)
    rows = []
    for i, y in enumerate(raw["ref"]):
        obs = []
        for f, v in enumerate(raw["views"][i]):
            if not np.isfinite(v[0]):
                continue
            obs.append(
                dict(
                    frame=f,
                    origin=v[:2],
                    phi=v[2],
                    priority=v[3],
                    clear=v[4],
                    fraction=v[5],
                    features=raw["x"][i, f],
                )
            )
        row = dict(
            id=f"vision-{report['begin'] + i:06d}", group=int(groups[i]), side_id=int(ids[i])
        )
        try:
            old = simv4_rgb.solve(obs, simv4_rgb.load())
            row["old"] = errors(old, y)
        except ValueError as exc:
            row["old_error"] = str(exc)
        try:
            est = multi.solve(obs, weights)
            if not np.isfinite(raw["target"][i]).all():
                raise ValueError("target_missing")
            est["goal"] = (raw["target"][i, :2] / 1000.0).tolist()
            row.update(predicted=est["side"], support=est["side_score"], current=errors(est, y))
        except ValueError as exc:
            row["error"] = str(exc)
        rows.append(row)
    return rows


def feedback(run, weights):
    if run != "feedback1":
        raise ValueError("Неизвестная серия")
    ref = initial_templates()
    folder = LOGS / run
    config = json.loads((folder / "run.json").read_bytes())
    if not config["args"]["split"].startswith("dev"):
        raise ValueError("Разрешён только dev")
    model = Calibration()
    renderer = Renderer(model, SETUP, fast=True, cache_views=9)
    outputs = []
    with (folder / "episodes.jsonl").open(encoding="utf8") as fp:
        for case, line in zip(config["cases"], fp, strict=True):
            row = json.loads(line)
            if row["id"] != case["id"]:
                raise ValueError("Сдвиг идентификаторов")
            if row.get("scans", 0) < 2:
                continue
            with np.load(folder / (row["id"] + ".npz"), allow_pickle=False) as z:
                states = z["track"][z["observations"][-9:] - 1]
            frames = [(s[:6], renderer.wrist(s[:6], s[6:13], case["goal"])) for s in states]
            actual = hashlib.sha256()
            for q, image in frames:
                actual.update(image)
            recorded = row["decisions"][-1]["prediction"]
            if actual.hexdigest() != recorded["rgb_sha256"]:
                raise ValueError("Несовпадение RGB для " + row["id"])
            out = dict(id=row["id"], sha256=actual.hexdigest())
            with isolate():
                before = simv4_rgb.estimate(model, frames, SETUP["wrist"])
                try:
                    t = time.perf_counter()
                    est = multi.estimate(model, frames, SETUP["wrist"], weights=weights)
                    out["elapsed_ms"] = (time.perf_counter() - t) * 1000.0
                except ValueError as exc:
                    out["error"] = str(exc)
            # Метки и вид опоры для оценки доступны только после завершения предсказания.
            pose = states[-1, 6:13]
            world_up = Rotation.from_quat(np.roll(pose[3:], -1)).as_matrix()[2]
            near = int(np.argmin([np.linalg.norm(world_up - v["basis"][2]) for v in ref]))
            center, angle = labels(pose)
            truth = np.r_[center[0] * 1000.0, angle[0], 0.0, np.asarray(case["goal"]) * 1000.0]
            out.update(
                group=ref[near]["group"],
                side_id=near,
                normal=world_up.tolist(),
                old=errors(before, truth),
                true_xy=center[0].tolist(),
                true_axis=float(angle[0]),
            )
            if "estimate" in recorded:
                out["source"] = errors(recorded["estimate"], truth)
            if "error" not in out:
                out.update(
                    predicted=est["side"], support=est["side_score"], current=errors(est, truth)
                )
            outputs.append(out)
            del frames
            check()
    return outputs


def summarize(rows):
    result = dict(
        n=len(rows),
        recognized=sum("current" in r for r in rows),
        matched=sum(r.get("predicted") == r["group"] for r in rows),
        same_frame=sum(
            r.get("old", {}).get("frame") == r.get("current", {}).get("frame", -1) for r in rows
        ),
    )
    for key in ("source", "old", "current"):
        items = [r[key] for r in rows if key in r]
        if not items:
            continue
        result[key] = dict(within=sum(r["xy_mm"] < 3 and r["axis_deg"] < 4 for r in items))
        for feature in ("xy_mm", "axis_deg", "goal_mm"):
            values = [r[feature] for r in items if feature in r]
            if values:
                result[key][feature] = np.percentile(values, [50, 95, 99, 100]).tolist()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="modelA")
    parser.add_argument("--data", nargs="+", default=["visionA", "sideDev", "feedback1"])
    parser.add_argument(
        "--publish", action="store_true", help="Сохранить проверенные веса в experiments"
    )
    args = parser.parse_args()
    if not all(p.replace("-", "").isalnum() for p in [args.model, *args.data]):
        parser.error("Некорректное имя")
    setup()
    weights = (EXP if args.model == "weights" else OUT) / (args.model + ".npz")
    for name in args.data:
        rows = feedback(name, weights) if name.startswith("feedback") else cached(name, weights)
        summary = dict(all=summarize(rows))
        for side in sorted(set(r["side_id"] for r in rows)):
            summary[str(side)] = summarize([r for r in rows if r["side_id"] == side])
        report = dict(
            model=weights.name,
            sha256=sha(weights),
            dataset=name,
            quantiles=[50, 95, 99, 100],
            summary=summary,
            rows=rows,
        )
        save(OUT / f"{args.model}-{name}.json", report)
        print("DATA", name, check(), flush=True)
        for side, m in summary.items():
            print(
                "SIDE",
                side,
                m["recognized"],
                m["matched"],
                "/",
                m["n"],
                "within",
                m.get("current", {}).get("within"),
                "xy/angle med p95 max",
                [
                    (np.array(m["current"][f])[[0, 1, 3]].round(3)).tolist()
                    for f in ("xy_mm", "axis_deg")
                    if "current" in m
                ],
                flush=True,
            )
    if args.publish:
        import shutil

        final = EXP / "weights.npz"
        if final.exists() and sha(final) != sha(weights):
            raise FileExistsError("Ранее опубликованные веса отличаются")
        for ext in (".npz", ".json"):
            target = final.with_suffix(ext)
            if not target.exists():
                shutil.copyfile(weights.with_suffix(ext), target)
        if sha(final) != json.loads(final.with_suffix(".json").read_bytes())["sha256"]:
            raise ValueError("Ошибка копирования")
        print("PUBLISHED", final, sha(final))


if __name__ == "__main__":
    main()
