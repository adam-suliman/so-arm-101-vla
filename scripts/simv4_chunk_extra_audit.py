"""Проверка уже сохранённых симуляционных треков Native без Torch, Kit и записи в исходные каталоги."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import sys

os.environ.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
from simv4_chunk_extra import CONSUMED, OVERLAP, STRIDE, memory_check
from simv4_chunk_train import HORIZON, OUT, read, sha, require


def first(mask):
    import numpy as np

    ix = np.flatnonzero(mask)
    return int(ix[0]) if len(ix) else None


def timing(raw, commands, track, row):
    """Отличает отсутствие намерения раскрыть захват от потери этой команды на следующем перепланировании."""
    import numpy as np
    from src.simv4_cases import SETUP, TABLE, vertices

    lo, hi = SETUP["gripper_deg"]
    opening = np.deg2rad(lo + raw[:, :, 5] * (hi - lo) / 100.0) > 0.8
    forced = track[:, 19:21]
    contact = (forced.min(1) > 0.005) & (track[:, 5] < 0.65)
    clear = forced.max(1) < 0.005
    bottom = vertices(track[:, 6:13])[:, :, 2].min(1) - TABLE
    streaks = np.convolve((contact & (bottom > 0.020)).astype(int), np.ones(6, int), "valid")
    lift = first(streaks == 6)
    require((lift is not None) == row["lift"] and bool(contact.any()) == row["contact"], row["id"])
    rec = dict(
        contact_at=first(contact),
        lift_confirmed=None,
        terminal_any_force=bool(not clear[-1]),
        terminal_pair=bool(contact[-1]),
        forecast_open_at=None,
        first10_open_at=None,
        command_open_at=None,
        actual_open_at=None,
        free_open_at=None,
        phase="no_lift",
    )
    if lift is None:
        return rec
    end = lift + 5
    rec["lift_confirmed"] = end
    future = np.arange(len(raw))[:, None] * STRIDE + np.arange(HORIZON)
    projected = opening & (future > end) & (future < len(track))
    committed = projected[:, :STRIDE]
    offsets = np.flatnonzero(projected.any(0))
    rec["earliest_open_window_index"] = int(offsets[0]) if len(offsets) else None
    rec["forecast_count"] = int(projected.any(1).sum())
    rec["in_motionplan_count"] = int(projected[:, :CONSUMED].any(1).sum())
    rec["in_prefix_count"] = int(committed.any(1).sum())
    rec["open_jaw_max_rad"] = (
        round(float(track[end + 1 :, 5].max()), 5) if end + 1 < len(track) else None
    )
    # Все времена измеряются от начала эпизода, включая прогнозируемые будущие такты.
    rec["forecast_open_at"] = int(future[projected].min()) if projected.any() else None
    rec["first10_open_at"] = first(committed.ravel())
    later = np.arange(len(track)) > end
    rec["command_open_at"] = first(later & (commands[:, 5] > 0.8))
    rec["actual_open_at"] = first(later & (track[:, 5] > 0.8))
    rec["free_open_at"] = first(later & (track[:, 5] > 0.8) & clear)
    require((rec["free_open_at"] is not None) == row["release"], row["id"])
    rec["phase"] = row["outcome"]
    if not row["release"]:
        for key, reason in (
            ("forecast_open_at", "no_open_in_50"),
            ("first10_open_at", "deferred"),
            ("command_open_at", "no_open_command"),
            ("actual_open_at", "did_not_open"),
            ("free_open_at", "contact_during_opening"),
        ):
            if rec[key] is None:
                rec["phase"] = reason
                break
    return rec


def series(name, home, reference):
    import numpy as np
    from src.simv4_action import LIMITS
    from src.simv4_cases import SETUP, HZ, cases, fingerprint
    from src.simv4_score import score, summary
    from src.rabbit_sim import MotionPlan
    from simv4_audit import interval, independent, stats

    folder = OUT / name
    spec = read(folder / "run.json")
    args = spec["args"]
    require(args["mode"] == "native" and args["save_tracks"] and args["split"] == "sector", name)
    require(
        args["count"] == 24
        and args["begin"] == 0
        and args.get("handoff", "sector24") == "sector24",
        name,
    )
    require(spec["horizon"] == STRIDE and spec["hz"] == HZ == 30 and spec["setup"] == SETUP, name)
    require(
        spec["cases"] == cases("sector", 24) and spec["hash"] == fingerprint(spec["cases"]), name
    )
    model = args.get("checkpoint")
    if model and model != "real-v3-native":
        require(Path(model).name == model and model not in (".", ".."), model)
        require(read(OUT / model / "info.json")["schema"] == "simv4-raw-50", model)
        require(spec["sha256"] == read(OUT / model / "result.json")["weights_sha256"], model)
    rows = [json.loads(line) for line in (folder / "episodes.jsonl").read_bytes().splitlines()]
    require(len(rows) == len(home) == len(reference) == 24, name)
    starts = np.array([row["initial"] for row in rows])
    np.testing.assert_allclose(starts, reference, atol=1e-6, rtol=0)
    saved = read(folder / "result.json")
    total = summary(rows)
    require(all(saved[k] == v for k, v in total.items()), name)
    records, arm, grip, active_arm, active_grip = [], [], [], [], []
    for k, (row, case) in enumerate(zip(rows, spec["cases"], strict=True)):
        if k % 4 == 0:
            memory_check(2600)
        require(row["id"] == case["id"] and row["queries"] == 60 and row["steps"] == 600, name)
        require(row["initial_mae"] < 1.0, row["id"])
        file = folder / (row["id"] + ".npz")
        with np.load(file, allow_pickle=False) as f:
            raw, commands, track = f["raw"], f["commands"], f["track"]
        require(
            raw.shape == (60, HORIZON, 6)
            and commands.shape == (600, 6)
            and track.shape == (600, 21),
            name,
        )
        require(all(np.isfinite(x).all() for x in (raw, commands, track)), row["id"])
        # Та же проверка команд, что в simv4_chunk_report.check_run. Существующие audit.json не меняем.
        plan = MotionPlan(SETUP, LIMITS, home[k])
        played = np.stack([q for block in raw for q, _, _ in plan.block(block, STRIDE)])
        np.testing.assert_allclose(played, commands, atol=1e-7, rtol=0)
        done = score(track, case["goal"])
        control, _ = independent(track, case["goal"])
        require(
            all(
                done[m] == row[m]
                for m in ("success", "lift", "contact", "full", "release", "settled", "outcome")
            ),
            name,
        )
        require(all(v == row[m] for m, v in control.items()), row["id"])
        delta = np.abs(raw[:-1, STRIDE:CONSUMED] - raw[1:, :OVERLAP])
        arm.append(delta[:, :, :5].mean((1, 2)))
        grip.append(delta[:, :, 5].mean(1))
        phases = timing(raw, commands, track, row)
        if phases["lift_confirmed"] is not None:
            boundary = np.arange(1, len(raw)) * STRIDE
            stop = phases["free_open_at"] if phases["free_open_at"] is not None else len(track)
            active = (boundary > phases["lift_confirmed"]) & (boundary <= stop)
            active_arm.extend(arm[-1][active])
            active_grip.extend(grip[-1][active])
        records.append(
            dict(
                id=row["id"],
                outcome=row["outcome"],
                track_sha256=sha(file),
                overlap_mm2=done["overlap_mm2"],
                height_mm=done["height_mm"],
                arm_replan_mae_deg=float(arm[-1].mean()),
                grip_replan_mae=float(grip[-1].mean()),
                **phases,
            )
        )
    total.update(
        sha256=spec["sha256"],
        checkpoint=model,
        episodes_sha256=sha(folder / "episodes.jsonl"),
        run_sha256=sha(folder / "run.json"),
        input_cases_sha256=spec["hash"],
        success_wilson_pct=interval(total["success"], len(rows)),
        wall=saved["wall"],
        native_p50_ms=stats([r["inference_ms"][0] for r in rows])["p50"],
        first_rgb_max_mae=max(r["initial_mae"] for r in rows),
        blocks=len(rows) * 60,
        boundaries=len(rows) * 59,
        arm_replan_mae_deg=stats(arm),
        grip_replan_mae=stats(grip),
        carry_boundaries=len(active_arm),
        carry_arm_replan_mae_deg=stats(active_arm),
        carry_grip_replan_mae=stats(active_grip),
        after_lift=dict(Counter(r["phase"] for r in records if r["lift_confirmed"] is not None)),
        timing=records,
    )
    print(
        "AUDITED",
        name,
        total["success"],
        total["after_lift"],
        total["arm_replan_mae_deg"],
        flush=True,
    )
    return total, rows


def paired(new, baseline):
    result = {}
    for field in ("contact", "lift", "release", "success", "full"):
        gain, loss = [], []
        for a, b in zip(new, baseline, strict=True):
            require(a["id"] == b["id"], "Порядок сцен различается")
            if a[field] != b[field]:
                (gain if a[field] else loss).append(a["id"])
        n = len(gain) + len(loss)
        p = 2.0 * sum(math.comb(n, j) for j in range(min(len(gain), len(loss)) + 1)) / 2**n
        result[field] = dict(gained=gain, lost=loss, exact_two_sided_p=min(1.0, p))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    p.add_argument("--compare", nargs="+", default=["chunkmixed24"])
    a = p.parse_args()
    names = [a.run, *a.compare]
    require(
        all(Path(n).name == n and n not in ("", ".", "..") for n in names),
        "Нужны имена существующих серий",
    )
    require(len(set(names)) == len(names), "Повторные серии")
    memory_check(2600)
    import numpy as np
    from src.simv4_cases import EXP

    fixed = OUT / "sector24/initial.npz"
    with np.load(fixed, allow_pickle=False) as f:
        home, uid = f["home"], f["uid"]
    rows = [
        json.loads(line) for line in (OUT / "chunkmixed24/episodes.jsonl").read_bytes().splitlines()
    ]
    require(uid.tolist() == [r["id"] for r in rows], "Другие старты")
    reference = np.asarray([r["initial"] for r in rows])
    audits = [series(name, home, reference) for name in names]
    results = dict(
        script_sha256=sha(Path(__file__)),
        initial_sha256=sha(fixed),
        cmd=sys.argv[1:],
        series={name: result[0] for name, result in zip(names, audits, strict=True)},
        paired={
            n: paired(audits[0][1], result[1])
            for n, result in zip(a.compare, audits[1:], strict=True)
        },
    )
    path = EXP / ("extra-" + a.run + "-audit.json")
    if path.exists():
        require(read(path) == results, "Результаты расходятся с сохранёнными")
    else:
        with path.open("x", encoding="utf8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False, allow_nan=False)
            f.write("\n")
    print("VERIFIED", path, memory_check(2600), flush=True)


if __name__ == "__main__":
    main()
