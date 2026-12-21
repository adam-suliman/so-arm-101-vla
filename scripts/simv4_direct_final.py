"""Проверка исходного старта, полного тракта команд и физических итогов замороженной серии Native."""

from __future__ import annotations
import argparse
from collections import Counter
import itertools
import json
import os
from pathlib import Path
import zipfile

os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
from simv4_chunk_train import ROOT, OUT, sha, read, require
from simv4_chunk_extra import memory_check
from simv4_chunk_extra_audit import timing, paired
from simv4_direct_register import CHOICE, PROTOCOL, LISTING, verify
from simv4_direct_data import start_plan, STRIDE, HORIZON, TICKS
from simv4_audit import independent, interval, stats
from src.simv4_cases import EXP, HZ, TABLE, SETUP, vertices, fingerprint
from src.simv4_score import summary, score
import numpy as np

SEAL_SHA = "cc51eea1961531fbece74c8be36ae3b9719688e1cdc49e870af85ffe01b41f1b"
RUNS = {"test": "direct-policy128", "comparison": "direct-policy24"}


def registered(split):
    from src.benchmark_sources import matches_source

    listing = verify()
    require(sha(CHOICE) == SEAL_SHA, "Изменился выбранный адаптер")
    choice = read(CHOICE)
    require(
        choice["protocol_sha256"] == sha(PROTOCOL) and choice["case_list_sha256"] == sha(LISTING),
        "Неверный протокол",
    )
    for path, digest in choice["runtime"].items():
        require(matches_source(path, sha(ROOT / path), digest), path)
    selected = choice["chosen"]
    model = OUT / selected["checkpoint"]
    require(sha(model / "best.safetensors") == selected["sha256"], "Изменение весов")
    require(
        sha(model / "info.json") == selected["adapter_info_sha256"]
        and sha(model / "result.json") == selected["adapter_result_sha256"],
        "Изменение метаданных",
    )
    plan = read(PROTOCOL)[split]
    start = OUT / plan["handoff"]
    handoff = read(start / "run.json")
    request = listing["splits"][split]
    require(
        fingerprint(handoff["cases"]) == handoff["hash"] == request["case_sha256"],
        "Сменились сцены",
    )
    with np.load(start / "input.npz", allow_pickle=False) as z:
        require(z["uid"].tolist() == request["ids"], "Изменение входов")
        q = z["q_rad"]
    with np.load(start / "initial.npz", allow_pickle=False) as z:
        require(z["uid"].tolist() == request["ids"], "Изменение сброса")
        poses, home = z["pose_wxyz"], z["home"]
    require(
        q.shape == home.shape == (plan["count"], 6) and poses.shape == (len(q), 7), "Форма входов"
    )
    return selected, plan, handoff, q, poses, home


def rgb_frames(handoff, count):
    """Читает только нужный префикс RGB из архива, не выделяя память под все 128 кадров."""
    with zipfile.ZipFile(OUT / handoff / "input.npz") as source, source.open("rgb.npy") as f:
        version = np.lib.format.read_magic(f)
        header = {
            (1, 0): np.lib.format.read_array_header_1_0,
            (2, 0): np.lib.format.read_array_header_2_0,
        }
        shape, order, dtype = header[version](f)
        require(
            shape[0] >= count and shape[1:] == (480, 640, 3) and not order and dtype == np.uint8,
            "Формат RGB",
        )
        for _ in range(count):
            yield np.frombuffer(f.read(480 * 640 * 3), dtype="u1").reshape(480, 640, 3)


def start_run(split, prefix=False):
    selected, plan, source, q, poses, home = registered(split)
    name = RUNS[split]
    base = OUT / name
    spec = read(base / "run.json")
    args = spec["args"]
    require(args["run"] == name and args["mode"] == "native" and args["save_tracks"], name)
    require(
        args["checkpoint"] == selected["checkpoint"] and selected["sha256"] == spec["sha256"], name
    )
    require(all(args[k] == plan[k] for k in ("count", "begin", "split", "handoff")), name)
    require(
        spec["hash"] == source["hash"] == spec["source_sha"] and spec["cases"] == source["cases"],
        name,
    )
    require(
        spec["setup"] == SETUP and spec["hz"] == HZ == 30 and spec["horizon"] == STRIDE == 10, name
    )
    n = 3 if prefix else plan["count"]
    with (base / "episodes.jsonl").open("rb") as f:
        rows = [json.loads(line) for line in itertools.islice(f, n if prefix else n + 1)]
    require(len(rows) == n, "Записи ещё не завершились либо появились дополнительные эпизоды")
    if prefix:
        require(
            split == "test" and [r["id"] for r in rows] == read(PROTOCOL)["video"]["ids"],
            "Не те три эпизода",
        )
    else:
        summary_file = read(base / "result.json")
        require(
            all(summary_file[k] == v for k, v in summary(rows).items()), "Изменение общей сводки"
        )
    return dict(
        name=name,
        base=base,
        plan=plan,
        spec=spec,
        selected=selected,
        rows=rows,
        home=home,
        q=q,
        poses=poses,
    )


def audit_episode(run, j):
    case = run["spec"]["cases"][j]
    row = run["rows"][j]
    uid = case["id"]
    initial = np.asarray(row["initial"], dtype=np.float32)
    require(initial.shape == (21,) and np.isfinite(initial).all(), uid)
    require(row["id"] == uid and row["queries"] == 60 and row["initial_mae"] < 1.0, uid)
    np.testing.assert_allclose(initial[:6], run["q"][j], atol=1e-6, rtol=0)
    np.testing.assert_allclose(initial[6:13], run["poses"][j], atol=1e-6, rtol=0)
    path = run["base"] / (uid + ".npz")
    with np.load(path, allow_pickle=False) as z:
        trace, raw, commands = z["track"], z["raw"], z["commands"]
    require(
        trace.shape == (TICKS, 21)
        and raw.shape == (TICKS // STRIDE, HORIZON, 6)
        and commands.shape == (TICKS, 6),
        uid,
    )
    require(all(np.isfinite(a).all() for a in (trace, raw, commands)), uid)
    plan = start_plan(run["home"][j])
    sent = np.stack([q for block in raw for q, _, _ in plan.block(block, STRIDE)])
    np.testing.assert_allclose(sent, commands, atol=1e-7, rtol=0)
    calculated = score(trace, case["goal"])
    control, streak = independent(trace, case["goal"])
    require(
        all(row[k] == v for k, v in calculated.items())
        and all(row[k] == v for k, v in control.items()),
        uid,
    )
    phase = timing(raw, commands, trace, row)
    if not calculated["lift"]:
        phase["phase"] = calculated["outcome"]
    physical = vertices(trace[:, 6:13])
    height = (physical[:, :, 2].min(1) - TABLE) * 1000.0
    contacts = trace[:, 19:21] > 0.005
    first = np.flatnonzero(contacts.any(1))
    item = dict(
        id=uid,
        seed=case["seed"],
        track_sha256=sha(path),
        outcome=calculated["outcome"],
        raw_error_rad=float(np.abs(sent - commands).max()),
        margin_mm=calculated["margin_mm"],
        distance_mm=calculated["distance_mm"],
        offset_mm=calculated["offset_mm"],
        height_mm=round(float(height.max()), 3),
        overlap_mm2=calculated["overlap_mm2"],
        first_touch_tick=int(first[0] + 1) if len(first) else None,
        max_lift_ticks=streak,
        last_force_n=trace[-1, 19:21].tolist(),
        peak_force_n=trace[:, 19:21].max(0).tolist(),
        timing=phase,
    )
    return item, np.vstack([initial, trace]), case


def report(split):
    memory_check(2400)
    run = start_run(split)
    name = run["name"]
    rows = run["rows"]
    details = []
    for j in range(len(rows)):
        if not j % 8:
            memory_check(2400)
        info, _, _ = audit_episode(run, j)
        details.append(info)
    total = summary(rows)
    n = len(rows)
    conditions = run["spec"]["cases"]
    radius = np.array([np.linalg.norm(np.array(c["start"]) - [0.005, 0.020]) for c in conditions])
    yaw = np.rad2deg([case["yaw"] for case in conditions])
    azimuth = np.rad2deg(
        [np.arctan2(c["start"][1] - 0.020, c["start"][0] - 0.005) for c in conditions]
    )

    def group(index):
        return summary([r for r, active in zip(rows, index, strict=True) if active])

    subsets = dict(
        inner=group(radius < 0.22),
        outer=group(radius >= 0.22),
        yaw_below_zero=group(yaw < 0),
        yaw_above_zero=group(yaw >= 0),
        near_left=group(azimuth < 13.5),
        near_right=group(azimuth >= 13.5),
    )
    folder = run["base"]
    handoff = OUT / run["plan"]["handoff"]
    result = dict(
        name=name,
        schema="direct-audit-v1",
        split=split,
        script_sha256=sha(Path(__file__)),
        selection_sha256=SEAL_SHA,
        model=run["selected"]["checkpoint"],
        model_sha256=run["spec"]["sha256"],
        cases_digest=run["spec"]["hash"],
        run_sha256=sha(folder / "run.json"),
        log_sha256=sha(folder / "episodes.jsonl"),
        result_sha256=sha(folder / "result.json"),
        handoff_sha256=sha(handoff / "input.npz"),
        reset_sha256=sha(handoff / "initial.npz"),
        total=total,
        subsets=subsets,
        first_rgb_max_mae=max(r["initial_mae"] for r in rows),
        blocks=n * 60,
        ticks=n * TICKS,
        wilson95={k: interval(total[k], n) for k in ("success", "full", "lift", "release")},
        median_inference_ms=stats([r["inference_ms"][0] for r in rows]),
        final_distance_mm=stats([r["distance_mm"] for r in details]),
        overlap_mm2=stats([r["overlap_mm2"] for r in details]),
        raw_error_max_rad=max(r["raw_error_rad"] for r in details),
        actor_wall_s=read(folder / "result.json")["wall"],
        timing_unit="zero-based track index except first_touch_tick",
        timings={
            k: stats([r["timing"][k] + 1 for r in details if r["timing"][k] is not None])
            for k in ("contact_at", "lift_confirmed", "free_open_at")
        },
        phases=dict(Counter(r["timing"]["phase"] for r in details)),
        failures=[r["id"] for r in rows if not r["success"]],
        episodes=details,
    )
    if split == "comparison":
        previous = OUT / "chunkextra24"
        baseline = [
            json.loads(line) for line in (previous / "episodes.jsonl").read_bytes().splitlines()
        ]
        require(read(previous / "run.json")["hash"] == result["cases_digest"], name)
        np.testing.assert_allclose(
            [r["initial"] for r in rows], [r["initial"] for r in baseline], atol=1e-6, rtol=0
        )
        result["comparison"] = dict(
            run=previous.name,
            episodes_sha256=sha(previous / "episodes.jsonl"),
            baseline=summary(baseline),
            changed=paired(rows, baseline),
        )
    if split == "test":
        linked = OUT.parent / "rabbit-sim-v4-video" / "direct-brisk" / "index.json"
        if linked.exists():
            details_by_id = {r["id"]: r for r in details}
            for clip in read(linked)["episodes"]:
                require(
                    clip["track_sha256"] == details_by_id[clip["id"]]["track_sha256"], clip["id"]
                )
    path = EXP / (name + "-audit.json")
    if path.exists():
        require(read(path) == result, "Изменение результатов после повторной проверки")
    else:
        with path.open("x", encoding="utf8") as stream:
            json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
    print(
        "VERIFIED",
        name,
        total,
        result["wilson95"],
        result["failures"],
        result["raw_error_max_rad"],
        result["first_rgb_max_mae"],
        memory_check(2400),
        flush=True,
    )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=("test", "comparison", "both"), default="both")
    a = p.parse_args()
    for split in RUNS if a.split == "both" else [a.split]:
        report(split)


if __name__ == "__main__":
    main()
