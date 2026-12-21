"""Независимая проверка парных прогонов, без исполнения политик и без загрузки PyTorch."""

from __future__ import annotations
import argparse
import json
import math
import numpy as np
import simv4_piwide_base as b
from simv4_piwide_base import read, sha, need
import simv4_piwide_sim as sim
from src.simv4_action import motion, scan_motion
from src.simv4_cases import cases, fingerprint
from src.simv4_wrist import stations
from src.simv4_score import score, summary
from simv4_audit import independent, interval

ARMS = ("key4", "geometry", "pi0", "pi05", "pi0-blind", "pi05-blind")
FIELDS = ("contact", "lift", "release", "success", "full")


def paired(a, c, field):
    support = [x["id"] for x in a]
    need(support == [x["id"] for x in c] and len(set(support)) == len(support))
    old = {r["id"] for r in a if r.get(field)}
    new = {r["id"] for r in c if r.get(field)}
    rescued = sorted(new - old)
    lost = sorted(old - new)
    n = len(rescued) + len(lost)
    p = min(1.0, 2.0 * sum(math.comb(n, j) for j in range(min(len(rescued), len(lost)) + 1)) / 2**n)
    return dict(
        n=len(a),
        before=len(old),
        after=len(new),
        delta_pp=round(100.0 * (len(new) - len(old)) / len(a), 4),
        improved=rescued,
        lost=lost,
        both_succeed=len(old & new),
        both_fail=len(a) - len(new | old),
        mcnemar_p=p,
    )


def metadata(stage, variant):
    root = b.OUT / stage / variant
    cfg = read(root / "run.json")
    result = read(root / "result.json")
    archive = read(b.source(stage) / "index.json")
    data_sha = sha(b.source(stage) / "index.json")
    need(
        result["stage"] == stage
        and result["variant"] == variant
        and result["input_sha256"] == data_sha
        and result["run_sha256"] == sha(root / "run.json")
        and result["episodes_sha256"] == sha(root / "episodes.jsonl"),
        variant,
    )
    episodes = [json.loads(line) for line in (root / "episodes.jsonl").read_bytes().splitlines()]
    need(
        len(episodes) == result["n"] == b.COUNTS[stage]
        and all(result[k] == v for k, v in summary(episodes).items())
    )
    need(cfg["variant"] == variant and cfg["split"] == b.split(stage) and cfg["physics"] == b.SETUP)
    need(cfg["search"] == b.VISION and cfg["ids"] == [r["id"] for r in episodes])
    need(archive["stage"] == stage and archive["origin"] == b.VISION)
    need(
        [r["source"] for r in archive["rows"]] == [r["id"] for r in episodes if "input_sha256" in r]
    )
    return root, cfg, result, episodes, archive


def result_proof(stage, variant, require_rgb=False):
    root, cfg, result, rows, archive = metadata(stage, variant)
    path = root / ("audit-rgb.json" if require_rgb else "audit.json")
    record = read(path)
    need(record["source"] == sha(__file__) and record["result_sha256"] == sha(root / "result.json"))
    need(record["input_sha256"] == result["input_sha256"] and record["verified"] == result["n"])
    need(record["metrics"] == summary(rows))
    return record, rows


def sensor_check(root, case, spec, ref, row, scan, marks, renderer):
    uid = case["id"]
    if not row["stable"]:
        need(row["outcome"] == "reset_unstable" and ref is None, uid)
        return
    q = scan[marks - 1, :6]
    need(sim.raw_hash(q) == row["q_sha256"], uid)
    rgb = None
    if renderer:
        rgb = np.stack([renderer.wrist(s[:6], s[6:13], case["goal"]) for s in scan[marks - 1]])
        need(sim.raw_hash(rgb) == row["rgb_sha256"], uid)
    if ref is None:
        need(row["outcome"] == "no_search" and "search_error" in row, uid)
        return
    path = root / (ref["key"] + ".npz")
    need(sha(path) == ref["sha256"] == row["input_sha256"] and ref["source"] == uid)
    with np.load(path, allow_pickle=False) as z:
        need(set(z.files) == {"rgb", "q_rad", "x"})
        need(z["rgb"].dtype == np.uint8 and z["rgb"].shape == (2, 240, 320, 3), uid)
        observation = row["estimate"]
        ids = [observation["frame"], observation["goal_frame"]]
        need(ids == row["selected"] and np.array_equal(q[ids], z["q_rad"]), uid)
        from src.simv4_features import observed_features

        need(np.array_equal(observed_features(observation).astype("f"), z["x"]), uid)
        if rgb is not None:
            chosen, ids2 = sim.handoff(q, rgb, observation)
            need(ids == ids2 and all(np.array_equal(chosen[k], z[k]) for k in z.files), uid)


def check_motion(row, case, keys, start, commands, ends, track):
    uid = row["id"]
    need(np.isfinite(keys).all() and np.isfinite(commands).all() and np.isfinite(track).all(), uid)
    if not len(keys):
        need(
            not len(track)
            and not len(commands)
            and row["outcome"] in ("reset_unstable", "no_search")
        )
        need(not row["success"] and not row["full"], uid)
        return
    try:
        cmd, stop = motion(start, keys)
        if len(cmd) + row["scan_steps"] > 75 * 30:
            raise ValueError("timeout")
    except ValueError as error:
        need(not len(track) and row["outcome"] == "unreachable" and str(error) == row["detail"])
        need(not row["success"] and not row["full"], uid)
        return
    need(
        np.array_equal(cmd, commands)
        and np.array_equal(stop, ends)
        and track.shape == (len(cmd), 21),
        uid,
    )
    physical = score(track, case["goal"])
    alternative, _ = independent(track, case["goal"])
    for k, v in {**physical, **alternative}.items():
        if isinstance(v, float):
            need(math.isclose(v, row[k], abs_tol=0.0001, rel_tol=1.0e-5), (uid, k, v, row[k]))
        else:
            need(v == row[k], (uid, k, v, row[k]))


def provenance(stage, variant, metadata):
    details = metadata["details"]
    need(metadata["stage"] == stage and metadata["variant"] == variant)
    if variant == "geometry":
        geometry = b.OUT / "geometry"
        need(
            details == read(geometry / "fit.json")
            and details["sha256"] == sha(geometry / "model.npz")
        )
        need(details["train_sha256"] == sha(b.source("train") / "index.json"))
        return
    from simv4_piwide_fit import fit_proof

    model = variant.split("-")[0]
    fit, record = fit_proof(model)
    need(details["model"] == model and details["adapter_sha256"] == record["adapter_sha256"])
    need(details["cache_sha256"] == sha(b.cached(model, stage) / "index.json"))
    if variant.endswith("-blind"):
        need(
            details["reference_sha256"] == sha(b.cached(model, "train") / "index.json")
            and details["context"] == "fixed first train pair per role"
        )
    else:
        need(details["reference_sha256"] is None and details["context"] == "observed")


def audit(stage, variant, rgb=False):
    if rgb:
        b.reserve(0, 3500)
    else:
        b.light()
    root, cfg, result, rows, archive = metadata(stage, variant)
    spec = b.split(stage)
    data = cases(spec["split"], spec["count"], spec["begin"])
    need(cfg["files"] == sim.dependencies() and fingerprint(data) == cfg["scene_sha256"])
    path = b.source(stage)
    physical = None
    if variant != "key4":
        config, reference, action, pred = sim.replay_data(stage, variant)
        need(config == dict(cfg, variant="key4") and pred["sha256"] == result["prediction_sha256"])
        provenance(stage, variant, pred)
        physical = b.OUT / stage / "key4"
    elif rgb:
        from src.simv4_render import Renderer
        from so101_kinematics import SO101Kinematics

        scene = Renderer(SO101Kinematics(), b.SETUP, fast=True)
    else:
        scene = None
    references = {r["source"]: r for r in archive["rows"]}
    scan_command, observations = scan_motion(stations())
    need(sim.raw_hash(scan_command) == cfg["scan_sha256"] == archive["scan_sha256"])
    need(observations.tolist() == cfg["marks"])
    verified = []
    total_commands = 0
    for j, (row, case) in enumerate(zip(rows, data, strict=True)):
        if j % 8 == 0:
            b.reserve(0, 1800) if rgb else b.light()
        uid = row["id"]
        track_path = root / (uid + ".npz")
        need(uid == case["id"] and sha(track_path) == row["track_sha256"])
        with np.load(track_path, allow_pickle=False) as z:
            initial, scan, keys, commands, ends, track = (
                z[k] for k in ("initial", "scan", "keys", "commands", "ends", "track")
            )
            need(
                np.array_equal(z["scan_commands"], scan_command)
                and np.array_equal(z["marks"], observations)
            )
        need(sim.raw_hash(np.vstack([initial, scan])) == row["physical_prefix"])
        need(
            scan.shape == (len(scan_command) if row["stable"] else 0, 21)
            and np.isfinite(scan).all()
        )
        ref = references.get(uid)
        if physical is None:
            sensor_check(path, case, archive, ref, row, scan, observations, scene)
            if ref is not None:
                need(keys.shape == (8, 6), uid)
        else:
            need(row["physical_prefix"] == reference[j]["physical_prefix"], uid)
            sim.inspect_prefix(physical / track_path.name, reference[j], initial, scan)
            if uid in action:
                need(
                    ref["sha256"] == row["input_sha256"] and np.array_equal(keys, action[uid]), uid
                )
            else:
                need(ref is None and not len(keys), uid)
        check_motion(row, case, keys, scan_command[-1], commands, ends, track)
        total_commands += len(track) + len(scan)
        verified.append(
            dict(
                id=uid,
                physical_prefix=row["physical_prefix"],
                track_sha256=row["track_sha256"],
                input_sha256=row.get("input_sha256"),
                outcome=row["outcome"],
                time_steps=len(track),
            )
        )
    metrics = summary(rows)
    info = dict(
        stage=stage,
        variant=variant,
        source=sha(__file__),
        result_sha256=sha(root / "result.json"),
        input_sha256=result["input_sha256"],
        scene_sha256=cfg["scene_sha256"],
        verified=len(verified),
        frames=total_commands,
        recomputed_rgb=bool(rgb),
        metrics=metrics,
        ci95={k: interval(metrics[k], len(rows)) for k in FIELDS},
        recovered_history=sum(r["history_rebuilt"] for r in rows),
        peak=b.memory()["peak_private_mib"],
    )
    b.save(
        root / ("audit-rgb.json" if rgb else "audit.json"),
        dict(**info, episodes=verified),
        replace=True,
    )
    b.log("PIWIDE_AUDIT", **info)
    return info


def join(stage):
    b.light()
    table = {}
    rows = {}
    for variant in ARMS:
        table[variant], rows[variant] = result_proof(stage, variant)
    need(len({v["scene_sha256"] for v in table.values()}) == 1)
    need(len({v["input_sha256"] for v in table.values()}) == 1)
    contrasts = [("key4", a) for a in ARMS if a != "key4"]
    contrasts.extend(
        [
            ("geometry", "pi0"),
            ("geometry", "pi05"),
            ("pi0", "pi05"),
            ("pi0-blind", "pi0"),
            ("pi05-blind", "pi05"),
        ]
    )
    paired_effect = {
        a + "_to_" + c: {k: paired(rows[a], rows[c], k) for k in FIELDS} for a, c in contrasts
    }
    for a in ARMS:
        need(
            all(
                ref["physical_prefix"] == item["physical_prefix"]
                for ref, item in zip(rows["key4"], rows[a], strict=True)
            )
        )
    directory = b.OUT / stage
    summary_rows = [
        dict(id=item["id"], **{k: rows[k][i]["outcome"] for k in ARMS})
        for i, item in enumerate(rows["key4"])
    ]
    report = dict(
        schema="piwide-compare-v1",
        stage=stage,
        n=len(summary_rows),
        arms=table,
        paired=paired_effect,
        results=summary_rows,
        source=sha(__file__),
    )
    b.save(directory / "comparison.json", report, replace=True)
    print("PIWIDE_COMPARE", stage, {k: v["metrics"] for k, v in table.items()}, flush=True)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", required=True, choices=b.COUNTS)
    p.add_argument("--variant", choices=(*ARMS, "all", "join"), default="all")
    p.add_argument("--rgb", action="store_true")
    a = p.parse_args()
    if a.variant == "join":
        join(a.stage)
    elif a.variant == "all":
        for arm in ARMS:
            audit(a.stage, arm, a.rgb and arm == "key4")
        if not a.rgb:
            join(a.stage)
    else:
        b.need(not a.rgb or a.variant == "key4", "Повторный рендер выполняется для общего обзора")
        audit(a.stage, a.variant, a.rgb)
