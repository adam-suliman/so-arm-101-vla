"""Прямая проверка замороженной модели из RGB и q без доступа к цветам разметки."""

from __future__ import annotations

from simv4_multiface_data import (
    OUT,
    Calibration,
    Renderer,
    SETUP,
    sha,
    save,
    setup,
    check,
    cases,
    place,
    scan,
    jitter,
    initial_templates,
    ROOT,
    fingerprint,
)
from simv4_multiface_eval import multi, simv4_rgb, isolate, errors, summarize
from time import perf_counter
import numpy as np
import json
import argparse


def validate(model, renderer, args):
    rows = []
    q0 = scan()
    templates = initial_templates()
    records = cases("vision", args.count, args.begin)
    signature = fingerprint(
        dict(
            seeds=fingerprint(records),
            weights=sha(multi.DEFAULT),
            src=sha(ROOT / "src/simv4_multiface.py"),
            args=vars(args),
            templates=templates,
        )
    )
    path = OUT / (args.name + "-parts")
    path.mkdir(exist_ok=True)
    for start in range(0, args.count, 32):
        group = path / f"{start:06d}.json"
        if group.exists():
            cached = json.loads(group.read_bytes())
            if cached["hash"] != signature:
                raise ValueError("Изменились параметры предыдущего теста")
            rows.extend(cached["rows"])
            continue
        q = jitter(q0, records[start]["seed"], args.jitter)
        for i in range(start, min(start + 32, args.count)):
            case = records[i]
            face = i % len(templates)
            ref = templates[face]
            pose, truth = place(case, np.asarray(ref["basis"]))
            images = [(v, renderer.wrist(v, pose, case["goal"])) for v in q]
            row = dict(
                id=case["id"],
                group=ref["group"],
                side_id=face,
                radius_mm=float(np.linalg.norm(truth[:2] - [23.0745, 20.7909])),
            )
            with isolate():
                try:
                    t = perf_counter()
                    pred = multi.estimate(model, images, SETUP["wrist"])
                    row["latency_ms"] = (perf_counter() - t) * 1000.0
                    row.update(predicted=pred["side"], support=pred["side_score"])
                except ValueError as exc:
                    row["error"] = str(exc)
                    pred = None
                if ref["group"] == 0:
                    old = simv4_rgb.estimate(model, images, SETUP["wrist"])
                    row["unchanged"] = bool(
                        pred
                        and all(
                            pred[k] == old[k]
                            for k in ("xy", "angle", "frame", "goal", "goal_frame")
                        )
                    )
                if i < 16 and pred:
                    reverse = multi.estimate(model, images[::-1], SETUP["wrist"])
                    for key in ("xy", "angle", "goal"):
                        np.testing.assert_allclose(pred[key], reverse[key], atol=1.0e-6, rtol=0.0)
                    for key in ("frame", "goal_frame"):
                        if pred[key] != 8 - reverse[key]:
                            raise ValueError("При перестановке изменился выбранный ракурс")
                    row["reversed_ok"] = True
            if pred:
                row["current"] = errors(pred, truth)
            rows.append(row)
            del images
            if i % 4 == 0:
                check()
        save(group, dict(hash=signature, rows=rows[start:]))
        if len(rows) % 128 == 0:
            print("AUDIT", len(rows), args.count, check(), flush=True)
    return rows


def summary(rows):
    out = summarize(rows)
    out.pop("same_frame", None)
    out["unchanged"] = sum(r.get("unchanged", False) for r in rows)
    out["reversed_ok"] = sum(r.get("reversed_ok", False) for r in rows)
    return out


def legacy(model):
    rows = []
    for episode in sorted((ROOT / "outputs/sim/vla-ir9vav0j").glob("episode-*")):
        saved = json.loads((episode / "result.json").read_bytes())
        t = saved["handoff"]
        if t is None:
            continue
        state = json.loads((episode / "trajectory.jsonl").read_bytes().splitlines()[t])
        sz = 480 * 640 * 3
        with (episode / "wrist.rgb").open("rb") as f:
            f.seek(t * sz)
            image = np.frombuffer(f.read(sz), np.uint8).reshape(480, 640, 3)
        frames = [(np.asarray(state["q_rad"]), image)]
        with isolate():
            old = simv4_rgb.estimate_object(model, frames, SETUP["wrist"])
            pred = multi.estimate_object(model, frames, SETUP["wrist"])
        row = dict(
            id=episode.name,
            predicted=pred["side"],
            support=pred["side_score"],
            xy_mm=1000 * float(np.linalg.norm(np.subtract(pred["xy"], state["center_m"][:2]))),
            unchanged=pred["xy"] == old["xy"] and pred["angle"] == old["angle"],
        )
        rows.append(row)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", default="verification")
    p.add_argument("--count", type=int, default=1024)
    p.add_argument("--begin", type=int, default=22000)
    p.add_argument("--jitter", type=float, default=1.0)
    args = p.parse_args()
    if args.count < 4 or args.begin < 22000 or not args.name.replace("-", "").isalnum():
        p.error("Нужна новая серия vision")
    setup()
    model = Calibration()
    archive = legacy(model)
    print("LEGACY", len(archive), sum(r["unchanged"] for r in archive), check(), flush=True)
    renderer = Renderer(model, SETUP, fast=True, cache_views=9)
    rows = validate(model, renderer, args)
    del renderer
    report = dict(
        args=vars(args),
        model_sha256=sha(multi.DEFAULT),
        base_sha256=sha(simv4_rgb.DEFAULT),
        archive=archive,
        rows=rows,
        quantiles=[50, 95, 99, 100],
        summary=dict(all=summary(rows)),
    )
    for side in sorted(set(r["side_id"] for r in rows)):
        report["summary"][str(side)] = summary([r for r in rows if r["side_id"] == side])
    for name, mask in (("base", lambda d: d < 113), ("tip", lambda d: d > 310)):
        report["summary"][name] = summary([r for r in rows if mask(r["radius_mm"])])
    report["latency_ms"] = np.percentile(
        [r["latency_ms"] for r in rows if "latency_ms" in r], [50, 95, 99, 100]
    ).tolist()
    save(OUT / (args.name + ".json"), report)
    for key, m in report["summary"].items():
        print(
            "GROUP",
            key,
            m["n"],
            m["recognized"],
            m["matched"],
            m["unchanged"],
            m["current"]["within"],
            np.round(m["current"]["xy_mm"], 3),
            np.round(m["current"]["axis_deg"], 3),
            flush=True,
        )
    print("FINISHED", check(), flush=True)


if __name__ == "__main__":
    main()
