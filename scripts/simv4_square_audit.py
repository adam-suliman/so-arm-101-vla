"""Независимая сверка стартов, всех RGB, углов, команд и физических исходов испытания цели."""

from __future__ import annotations

from collections import Counter
from types import SimpleNamespace
import argparse
import hashlib
import json

import simv4_square_run as sq
from simv4_adaptive_audit import verify_trial
from simv4_audit import stats, interval, independent
from src.simv4_cases import CELL, HZ, TABLE, SETUP, vertices, reset_pose, fingerprint, save
from src.simv4_manifest import digest
from src.simv4_score import score
from src.simv4_square import CORNERS, SIDES, CLOSE, measure
from src.simv4_wrist import stations
import numpy as np


def check_geometry(case):
    nominal = measure(reset_pose(case), case["goal"])
    assert nominal["center_mm"] >= 0 and nominal["figure_min_mm"] >= 0
    target = case["target"]
    for side, margin in nominal["square_mat_mm"].items():
        assert margin == 0 if side in target else margin >= 5.0
    group = case["group"]
    if group in CLOSE:
        assert nominal["center_mm"] < 84.000001 and nominal["initial_group"] == group
        if group == "clear":
            assert 0.999999 <= nominal["distance_mm"] <= 17.000001
        if group == "low":
            assert 14.99999 <= nominal["body_pct"] <= 40.00001
        if group == "high":
            assert 59.99999 <= nominal["body_pct"] <= 85.00001
    else:
        assert nominal["initial_group"] == "clear" and nominal["center_mm"] >= 85.0
        if group == "flush":
            assert nominal["figure_mat_mm"][case["figure_edge"]] == 0.5
        else:
            assert group == "interior" and nominal["figure_min_mm"] >= 5.0
    return nominal


def check_reset(row, case, initial, trace):
    np.testing.assert_allclose(initial, reset_pose(case), rtol=0.0, atol=1.0e-12)
    assert trace.shape == (30 + row["extra_settle_steps"], 21) and np.isfinite(trace).all()
    assert len(trace) in range(30, 121, 15)
    np.testing.assert_array_equal(trace[-1], row["initial"])
    np.testing.assert_allclose(np.linalg.norm(trace[:, 9:13], axis=1), 1.0, atol=1.0e-4)
    speeds = np.linalg.norm(trace[29::15, 13:16], axis=1)
    spins = np.linalg.norm(trace[29::15, 16:19], axis=1)
    stable = (speeds <= 0.025) & (spins <= 0.5)
    assert not stable[:-1].any()
    assert bool(stable[-1]) == (row["outcome"] != "reset_unstable")
    assert stable[-1] or len(trace) == 120
    return measure(trace[-1, 6:13], case["goal"])


def check_q(row, track, indices):
    q = track[np.asarray(indices) - 1, :6]
    cursor = 0
    checks = []
    for scan in row["decisions"]:
        for item in scan["observations"]:
            view = q[cursor : cursor + item["count"]]
            assert len(view) == item["count"]
            checks.append(hashlib.sha256(view.astype("<f8", order="C").tobytes()).hexdigest())
        cursor += scan["stations"]
    assert cursor == len(indices) and checks == row["q_sha256"]


def verify_motion(track, row, goal):
    """Отдельный детектор парного удержания и освобождения только после подтверждённого подъёма."""
    home_err = np.abs(np.degrees(track[-1, :5] - stations()[0, :5]))
    assert track.shape[1] == 21 and np.isfinite(track).all()
    np.testing.assert_allclose(home_err, row["actual_home_error_deg"], atol=1.0e-6, rtol=0.0)
    returned = (
        row["events"][-1]["phase"] in ("home", "scan_ready", "back_from_scan")
        and home_err.max() <= 3.0
    )
    assert row["returned"] == bool(returned)
    begins = [ev["begin"] for ev in row["events"] if ev["phase"] == "align"]
    result = dict(
        attempts=len(begins),
        paired_ticks=0,
        held_high_ticks=0,
        release_tick=None,
        home_error_deg=float(home_err.max()),
        controlled=False,
        controlled_full=False,
        held_at_release=False,
        lift_tick=None,
        transport_mm=None,
        release_cmd_tick=None,
    )
    if not begins:
        assert row["eval_from"] is None and not row["success"] and not row["full"]
        assert not any(
            row.get(k) for k in ("contact", "lift", "release", "completed", "completed_full")
        )
        assert row["outcome"] == row["decisions"][-1]["reason"]
        return result

    first = begins[-1]
    assert row["eval_from"] == first
    tail = track[first:]
    assert len(tail) >= HZ
    # Сверяем все численные значения исходной метрики, затем проверяем двустороннюю
    # нагрузку, момент отрыва, открытие, покой и площадь отдельным методом.
    for key, value in score(tail, goal).items():
        assert row[key] == value, (row["id"], key, value, row[key])
    verified, held = independent(tail, goal)
    assert all(row[key] == value for key, value in verified.items())
    xyz = vertices(tail[:, 6:13])
    low = xyz[:, :, 2].min(1) - TABLE
    pair = (tail[:, 19] > 0.005) & (tail[:, 20] > 0.005) & (tail[:, 5] < 0.65)
    raised = pair & (low > 0.020)
    counts = np.logical_and.reduce(np.lib.stride_tricks.sliding_window_view(raised, 6), axis=1)
    lift = np.flatnonzero(counts)
    assert bool(lift.size) == row["lift"] and int(pair.sum()) == row["pair_steps"]
    result.update(paired_ticks=int(pair.sum()), held_high_ticks=held)
    if len(lift):
        after = int(lift[0]) + 6
        clear = (tail[:, 19] < 0.005) & (tail[:, 20] < 0.005) & (tail[:, 5] > 0.8)
        free = np.flatnonzero(clear[after:])
        assert bool(free.size) == row["release"]
        result["lift_tick"] = first + after - 1
        if len(free):
            release = int(free[0]) + after
            result["release_tick"] = first + release
            centers = (xyz[:, :, :2].min(1) + xyz[:, :, :2].max(1)) / 2
            result["transport_mm"] = float(
                np.linalg.norm(centers[release] - centers[lift[0]]) * 1000
            )
        commands = [ev for ev in row["events"] if ev["phase"] == "release" and ev["begin"] >= first]
        if commands:
            assert len(commands) == 1
            t = commands[0]["begin"] - first
            result["release_cmd_tick"] = t + first
            # Дополнительная строгая метрика. Подъём состоялся до команды,
            # двусторонний контакт был в 5 предыдущих отсчётах и раскрытие случилось по команде.
            commanded = (
                t >= after
                and pair[t - 5 : t].any()
                and len(free) > 0
                and t <= release < commands[0]["end"] - first
            )
            result["held_at_release"] = bool(commanded)
    else:
        assert not row["release"]

    for key, k in (("success", "completed"), ("full", "completed_full")):
        assert bool(verified[key] and row["release"] and returned) == row[k]
    executed = result["held_at_release"] and row["decisions"][-1]["reason"] in (
        "placed_command",
        "reobserved_on_target",
    )
    result["controlled"] = bool(executed and row["completed"])
    result["controlled_full"] = bool(executed and row["completed_full"])
    return result


def inspect(folder, case, row):
    nominal = check_geometry(case)
    f = case["id"] + ".npz"
    reset_file = folder / "resets" / f
    assert row["reset_sha256"] == digest(reset_file)
    with np.load(reset_file, allow_pickle=False) as data:
        actual = check_reset(row, case, data["pose"], data["track"])
    fields = (
        "contact",
        "lift",
        "release",
        "settled",
        "success",
        "full",
        "returned",
        "completed",
        "completed_full",
        "reobserved",
        "regrasp",
    )
    metric = dict(
        id=case["id"],
        seed=case["seed"],
        target=case["target"],
        group=case["group"],
        figure_edge=case["figure_edge"],
        nominal=nominal,
        measured=actual,
        outcome=row["outcome"],
        scan_views=row.get("scan_views"),
        queries=row.get("queries", 0),
        **{key: bool(row.get(key)) for key in fields},
    )
    scans = row.get("decisions", [])
    metric.update(
        reasons=[s["reason"] for s in scans],
        errors=[
            str(item["response"]["error"])
            for s in scans
            for item in s["observations"]
            if "error" in item["response"]
        ],
        no_search=any(s["reason"] == "no_search" for s in scans),
        unreachable=any(s["reason"] == "unreachable" for s in scans),
        stratum_changed=nominal["initial_group"] != actual["initial_group"],
        off_mat=actual["figure_min_mm"] < 0.0,
    )
    with np.load(folder / f, allow_pickle=False) as data:
        if row["outcome"] == "reset_unstable":
            np.testing.assert_array_equal(data["reset"], row["initial"])
            assert not scans and not metric["queries"] and not row["q_sha256"]
            assert not any(metric[k] for k in fields)
            metric.update(
                attempts=0, controlled=False, controlled_full=False, held_at_release=False
            )
        else:
            assert row["reobserved"] == (len(scans) == 2)
            assert row["late_check"] == (scans[0]["reason"] == "lost_before_release")
            assert not row["intervention"] and not row["stress"]["injected"]
            track = data["track"]
            check_q(row, track, data["observations"])
            metric.update(verify_motion(track, row, case["goal"]))
    return metric


def reduce_group(records):
    n = len(records)
    assert n
    flags = (
        "contact",
        "lift",
        "release",
        "settled",
        "success",
        "full",
        "returned",
        "completed",
        "completed_full",
        "reobserved",
        "regrasp",
        "controlled",
        "controlled_full",
        "held_at_release",
        "off_mat",
        "stratum_changed",
        "no_search",
        "unreachable",
    )
    counts = {k: sum(r[k] for r in records) for k in flags}
    intervals = {
        k: interval(counts[k], n)
        for k in ("completed", "completed_full", "controlled", "controlled_full")
    }
    geom = {}
    for source in ("nominal", "measured"):
        g = [r[source] for r in records]
        fields = (
            "center_mm",
            "area_mm2",
            "body_pct",
            "square_pct",
            "target_margin_mm",
            "distance_mm",
            "figure_min_mm",
            "square_min_mm",
        )
        geom[source] = dict(
            initial=dict(Counter(e["initial_group"] for e in g)),
            **{f: stats([e[f] for e in g]) for f in fields},
        )
    reasons = Counter(x for r in records for x in r["reasons"])
    failures = [r["id"] for r in records if not r["completed"]]
    return dict(
        n=n,
        **counts,
        ci95_pct=intervals,
        geometry=geom,
        failure_ids=failures,
        outcomes=dict(Counter(r["outcome"] for r in records)),
        decisions=dict(reasons),
        attempts=sum(r["attempts"] for r in records),
        queries=sum(r["queries"] for r in records),
        no_attempt=sum(not r["attempts"] for r in records),
        errors=dict(Counter(e for r in records for e in r["errors"])),
        transport_mm=stats(
            [r["transport_mm"] for r in records if r.get("transport_mm") is not None]
        ),
        home_error_deg=stats(
            [r["home_error_deg"] for r in records if r.get("home_error_deg") is not None]
        ),
    )


def breakdown(records):
    selectors = {
        "planned": lambda r: r["group"],
        "initial": lambda r: r["measured"]["initial_group"],
        "target": lambda r: r["target"],
        "location": lambda r: (
            "corner" if r["target"] in CORNERS else "side" if r["target"] in SIDES else "inside"
        ),
        "figure_edge": lambda r: r["figure_edge"] or "free",
        "combined": lambda r: r["target"] + "/" + r["group"],
    }
    out = {}
    for name, select in selectors.items():
        groups = sorted(set(map(select, records)))
        part = {k: reduce_group([r for r in records if select(r) == k]) for k in groups}
        assert sum(v["n"] for v in part.values()) == len(records)
        out[name] = part
    return out


def markdown(report):
    lines = [
        f"# Целевая площадка · {report['name']}",
        "",
        "Все старты учтены. В столбцах с укладкой требуется возврат в обзор по измеренным углам.",
        "Управляемое отпускание дополнительно требует парного контакта до команды и освобождения в фазе раскрытия.",
        "Доля перекрытия относится к физической проекции зайца после стабилизации. Зазоры даны в мм.",
        "",
        "| Группа | N | Поиск не удался | Подъём | Отпускание | Возврат | Укладка | Целиком | Управляемая укладка |",
        "|:--|--:|--:|--:|--:|--:|--:|--:|--:|",
    ]
    groups = [("Все", report["all"])]
    for tag in ("planned", "location", "target", "initial"):
        groups.extend((tag + " / " + key, v) for key, v in report["groups"][tag].items())
    for key, row in groups:
        nums = [
            row[k]
            for k in (
                "n",
                "no_search",
                "lift",
                "release",
                "returned",
                "completed",
                "completed_full",
                "controlled",
            )
        ]
        lines.append("| " + key + " | " + " | ".join(map(str, nums)) + " |")
    lines.extend(
        [
            "",
            "## Фактическое начало",
            "",
            "| Группа | Перекрытие p50, % | Расстояние центров p50 | Мин. зазор зайца до края | "
            "Мин. зазор цели до края | Вне коврика |",
            "|:--|--:|--:|--:|--:|--:|",
        ]
    )
    for key, row in groups:
        m = row["geometry"]["measured"]
        nums = [
            m["body_pct"]["p50"],
            m["center_mm"]["p50"],
            m["figure_min_mm"]["min"],
            m["square_min_mm"]["min"],
        ]
        lines.append(
            "| " + key + " | " + " | ".join(f"{v:.2f}" for v in nums) + f" | {row['off_mat']} |"
        )
    for metric, title in (
        ("completed", "Пересечение с возвратом"),
        ("completed_full", "Полное вхождение с возвратом"),
    ):
        item = report["all"]
        lo, hi = item["ci95_pct"][metric]
        lines.extend(
            ["", f"{title} — {item[metric]}/{item['n']}. Интервал Уилсона 95% от {lo}% до {hi}%."]
        )
    lines.extend(
        [
            "",
            "Независимые проверки полного цикла выполнены по всем трекам. "
            "Проверены входные RGB, обработанные кадры, углы, команды, силы и итоговые позы. "
            "Предсказания взяты из журнала. Повторного запуска сети при аудите нет.",
            "",
            f"Сверено кадров — {report['rgb_verified']}. Запросов — {report['queries']}.",
            "",
            "Списки неудач, причины, распределения и подробные значения находятся в square-audit.json.",
        ]
    )
    return "\n".join(lines) + "\n"


def audit(name):
    import cv2
    from src.simv4_render import Renderer
    from so101_kinematics import SO101Kinematics

    cv2.setNumThreads(1)
    d = sq.folder(name)
    sources = {
        key: digest(d / key)
        for key in ("run.json", "episodes.jsonl", "result.json", "policy.json", "transport.json")
    }
    spec, info, output, receipt = [
        sq.read(d / f) for f in ("run.json", "policy.json", "result.json", "transport.json")
    ]
    assert (
        receipt["files"] == sources["run.json"]
        and receipt["logs"] == sources["episodes.jsonl"] == output["rows_sha256"]
    )
    a = SimpleNamespace(**spec["args"])
    assert vars(a) == vars(sq.options(a.suite, name, a.pilot))
    assert (
        spec["schema"] == "adaptive-1"
        and spec["hz"] == HZ
        and spec["cell"] == CELL
        and spec["setup"] == SETUP
    )
    assert spec["square_plan"] == digest(sq.PLAN) and spec["files"] == sq.deps(a)
    assert spec["pilot_audit"] == (sq.approved(a.pilot) if a.pilot else None)
    assert info["engine"] == a.engine and info["checkpoint"] == a.checkpoint
    assert info["sha256"] == spec["files"]["outputs/rabbit-sim-v4/key4/best.safetensors"]
    np.testing.assert_array_equal(stations(), info["views"])
    cases = sq.locked(a.suite)
    assert spec["cases"] == cases and spec["hash"] == fingerprint(cases)
    rows = [json.loads(line) for line in (d / "episodes.jsonl").read_bytes().splitlines()]
    assert len(rows) == len(cases) == a.count == len(set(r["id"] for r in rows))
    assert all(output[k] == v for k, v in sq.ad.totals(rows).items())
    base = Renderer(SO101Kinematics(), SETUP, fast=True, cache_views=0)
    frames, checks = 0, []
    for i, (case, row) in enumerate(zip(cases, rows, strict=True)):
        assert case["id"] == row["id"] and row["conditions"] == {}
        frames += verify_trial(d, a, base, case, row)
        checks.append(inspect(d, case, row))
        if i % 32 == 0:
            print("SQUARE_REPLAY", name, i + 1, frames, flush=True)
    all_rows = reduce_group(checks)
    for k in ("lift", "release", "success", "returned", "completed", "completed_full"):
        assert output[k] == all_rows[k]
    assert receipt["n"] == all_rows["queries"] and all(
        digest(d / f) == sha for f, sha in sources.items()
    )
    report = dict(
        schema="square-audit-v1",
        name=name,
        suite=a.suite,
        sources=sources,
        plan=digest(sq.PLAN),
        case_hash=spec["hash"],
        rgb_verified=frames,
        queries=receipt["n"],
        all=all_rows,
        groups=breakdown(checks),
        rows=checks,
    )
    path = d / "square-audit.json"
    if path.exists():
        assert sq.read(path) == report
    else:
        save(path, report)
    text = markdown(report)
    md = d / "square-audit.md"
    if md.exists():
        assert md.read_text("utf8") == text
    else:
        md.write_text(text, encoding="utf8")
    print(
        "SQUARE_VERIFIED",
        name,
        all_rows["n"],
        all_rows["completed"],
        all_rows["completed_full"],
        all_rows["controlled"],
        all_rows["outcomes"],
        "views",
        frames,
        flush=True,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Включите проверки Python")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+")
    opts = parser.parse_args()
    sq.ad.check(1850, 0, 220, commit=1680)
    for name in opts.runs:
        audit(name)
