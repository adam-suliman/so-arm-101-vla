"""Проверка фактических коэффициентов и сигналов PhysX, команд и парных исходов."""

from __future__ import annotations

import argparse
import json
import os
from types import SimpleNamespace

from simv4_drive_run import OUT, read, prefix, setup, options, cpu_guard, compare_reference, digest
from simv4_material_audit import replay_trial, compare

JOINTS = ("shoulder_lift", "elbow_flex")
STAGES = {
    "search": {"scan"},
    "approach": {"align", "descend"},
    "grasp": {"close", "lift"},
    "transfer": {"transfer"},
    "place": {"lower", "release"},
    "return": {"retreat", "home", "reopen", "to_scan", "scan_ready", "back_from_scan"},
}


def verify_gains(log, scheme, group):
    """Независимый расчёт из протокола. Операции установки привода не импортируются."""
    import numpy as np

    before, after = log["nominal"], log["effective"]
    assert after == log["after"]
    assert before["joints"] == after["joints"] == scheme["joint_order"]
    assert tuple(after["joints"][1:3]) == JOINTS
    assert before["types"] == after["types"] and all(t in (1, 2) for t in before["types"][1:3])
    assert before["contacts"] == after["contacts"]
    assert set(after["properties"]) == set(before["properties"]) == set(scheme["nominal"])
    k, d, lag = scheme["profiles"][group]
    assert lag == log["lag_substeps"]
    for name, basis in scheme["nominal"].items():
        original = np.array(basis, dtype=np.float64)
        received = np.array(after["properties"][name])
        expected = original.copy()
        expected[1:3] *= {"stiffness": k, "damping": d}.get(name, 1.0)
        np.testing.assert_allclose(before["properties"][name], original, rtol=1.0e-6, atol=1.0e-6)
        np.testing.assert_allclose(received, expected, rtol=1.0e-6, atol=1.0e-6)
        keep = original == expected
        np.testing.assert_array_equal(received[keep], np.array(before["properties"][name])[keep])
    return dict(
        axes=list(JOINTS),
        drive_types=after["types"][1:3],
        delay_ticks=lag,
        delay_ms=1000.0 * lag / 120.0,
        stiffness=after["properties"]["stiffness"][1:3],
        damping=after["properties"]["damping"][1:3],
    )


def expected_targets(request, lag):
    """Сдвиг единым непрерывным рядом. В начале повтора задержка заполнена обзорной позой."""
    import numpy as np

    assert request.ndim == 2 and request.shape[1] == 6 and lag in (0, 1, 2)
    values = np.repeat(request, 4, axis=0)
    if lag:
        values[lag:, 1:3] = values[:-lag, 1:3].copy()
    return values.reshape(-1, 4, 6)


def read_trace(path, receipt, lag):
    import numpy as np

    assert digest(path) == receipt["sha256"], path
    with np.load(path, allow_pickle=False) as p:
        arrays = {k: p[k] for k in p.files}
    n = receipt["steps"]
    assert 30 <= n <= 30 * 80
    assert all(arrays[k].shape == (n, 4, 6) for k in ("target", "q", "dq"))
    assert arrays["request"].shape == (n, 6)
    assert all(v.dtype == np.float32 and np.isfinite(v).all() for v in arrays.values())
    # Сверка всех шести суставов на каждом физическом шаге. Нельзя задержать кисть вместе с локтем.
    expected = expected_targets(arrays["request"], lag)
    np.testing.assert_allclose(arrays["target"], expected, rtol=0.0, atol=1.0e-6, err_msg=str(path))
    return arrays


def verify_probe(folder, probe, lag, spec):
    import numpy as np
    from src.simv4_wrist import stations

    a = read_trace(folder / "drive-probe.npz", probe, lag)
    assert set(a) == {"request", "target", "q", "dq", "probe_track"}
    hold, L = spec["hold_before"], spec["control_ticks_per_plateau"]
    home = stations()[0].astype(np.float32)
    request = np.tile(home, (hold + 4 * L, 1))
    request[hold : hold + L, 1] = np.float32(stations()[0, 1] + np.deg2rad(spec["step_deg"][0]))
    request[hold + 2 * L : hold + 3 * L, 2] = np.float32(
        stations()[0, 2] + np.deg2rad(spec["step_deg"][1])
    )
    np.testing.assert_array_equal(a["request"], request)
    p = a["probe_track"]
    assert p.shape == (4 * L, 21) and np.max(p[:, 19:]) < 0.005
    np.testing.assert_array_equal(p[:, :6], a["q"][hold:, -1])
    response = {}
    for j, key in enumerate(JOINTS, 1):
        t = hold + 2 * (j - 1) * L
        effective = a["target"][t : t + L, :, j].ravel()
        target = request[t, j]
        assert np.flatnonzero(abs(effective - target) < 1.0e-6)[0] == lag
        angle = a["q"][t : t + L, :, j].ravel().astype(float)
        origin = float(a["q"][t - 1, -1, j])
        delta = np.degrees(angle - origin)
        response[key] = delta
        sign = np.sign(spec["step_deg"][j - 1])
        assert sign * delta[-1] > 0.5, ("Нет отклика на индивидуальную ступень", key, delta[-1])
    report = {}
    for key, delta in response.items():
        motion = np.flatnonzero(np.abs(delta) > 0.02)
        report[key] = dict(
            first_motion_ms=(int(motion[0]) + 1) * 1000.0 / 120.0,
            step_100ms_deg=float(delta[11]),
            step_final_deg=float(delta[-1]),
        )
    return report, response


def readback(folder, g, spec):
    log = read(folder / "drive.json")
    assert log["schema"] == "drive-profile-1" and log["profile"] == g
    assert log["files"] == spec["files"] and log["probe_only"] == spec["probe"]
    scheme = spec["protocol"]
    gains = verify_gains(log, scheme, g)
    gains["probe_response"], deltas = verify_probe(
        folder, log["probe"], gains["delay_ticks"], scheme["probe"]
    )
    return log, gains, deltas


def groups(events, length):
    import numpy as np

    masks = {"all": np.ones(length, bool)}
    filled = 0
    for event in events:
        start, end = event["begin"], event["end"]
        assert start == filled and start < end <= length
        phase = event["phase"].removeprefix("confirm_")
        names = [k for k, v in STAGES.items() if phase in v]
        assert len(names) == 1, phase
        if names[0] not in masks:
            masks[names[0]] = np.zeros(length, bool)
        masks[names[0]][start:end] = True
        filled = end
    assert filled == length
    return masks


def errors(a, events):
    """На такте 30 Гц команда сравнивается с измерением в конце четвёртого подшага."""
    import numpy as np

    post = np.degrees((a["q"][:, -1] - a["request"]).astype(float))
    applied = np.degrees((a["q"] - a["target"]).astype(float))
    requested = np.degrees((a["q"] - a["request"][:, None]).astype(float))
    subvel = np.degrees(a["dq"].astype(float))
    q = np.degrees(a["q"][:, -1].astype(float))
    masks = groups(events, len(post))
    result = {}
    for i, key in enumerate(JOINTS, 1):
        e = post[:, i]
        phases = {}
        for phase, idx in masks.items():
            phase_errors = e[idx]
            v = abs(phase_errors)
            phases[phase] = dict(
                ticks=len(v),
                mae_deg=float(v.mean()),
                p95_deg=float(np.percentile(v, 95)),
                peak_deg=float(v.max()),
                last_deg=float(phase_errors[-1]),
            )
        jerk = np.diff(q[:, i], n=2)
        result[key] = dict(
            post_by_phase=phases,
            bias_deg=float(e.mean()),
            rmse_deg=float(np.sqrt(np.mean(e**2))),
            mean_abs_request_120hz_deg=float(np.mean(abs(requested[:, :, i]))),
            mean_abs_solver_120hz_deg=float(np.mean(abs(applied[:, :, i]))),
            p95_speed_deg_s=float(np.percentile(abs(subvel[:, :, i]), 95)),
            rms_second_difference_deg_per_frame2=float(np.sqrt(np.mean(jerk**2)))
            if len(jerk)
            else None,
        )
    return result


def check_episode(folder, case, row, record, lag):
    import numpy as np
    from src.simv4_wrist import stations

    file = case["id"] + ".npz"
    history = read_trace(folder / "drives" / file, record, lag)
    assert set(history) == {"request", "target", "q", "dq"}
    reset = 30 + row["extra_settle_steps"]
    assert reset in range(30, 121, 15)
    home = np.tile(stations()[0].astype(np.float32), (reset, 1))
    np.testing.assert_array_equal(history["request"][:reset], home)
    np.testing.assert_array_equal(history["q"][reset - 1, -1], row["initial"][:6])
    count = len(history["request"]) - reset
    if row["outcome"] == "reset_unstable":
        assert count == 0
        return None
    current = {k: v[reset:] for k, v in history.items()}
    with np.load(folder / file, allow_pickle=False) as pack:
        np.testing.assert_array_equal(current["request"], pack["commands"].astype(np.float32))
        np.testing.assert_array_equal(current["q"][:, -1], pack["track"][:, :6])
    assert count == row["total_steps"]
    return errors(current, row["events"])


def describe_tracking(details):
    """На каждый эпизод приходится одно значение. Эпизод с повтором не получает больший вес."""
    import numpy as np

    report = {}
    for key in JOINTS:
        entries = [x["tracking"][key] for x in details if x["tracking"]]
        if not entries:
            report[key] = dict(n=0)
            continue
        phases = {}
        for phase in ("all", *STAGES.keys()):
            rows = [t["post_by_phase"][phase] for t in entries if phase in t["post_by_phase"]]
            if not rows:
                continue
            maes = np.array([v["mae_deg"] for v in rows])
            phases[phase] = dict(
                n=len(rows),
                mae_p50_deg=float(np.median(maes)),
                mae_p95_deg=float(np.percentile(maes, 95)),
                median_case_p95_deg=float(np.median([v["p95_deg"] for v in rows])),
                median_last_abs_deg=float(np.median([abs(v["last_deg"]) for v in rows])),
                peak_deg=max(v["peak_deg"] for v in rows),
            )
        means = {}
        for field in (
            "bias_deg",
            "rmse_deg",
            "mean_abs_request_120hz_deg",
            "mean_abs_solver_120hz_deg",
            "p95_speed_deg_s",
            "rms_second_difference_deg_per_frame2",
        ):
            vals = [v[field] for v in entries if v[field] is not None]
            means[field] = float(np.median(vals)) if vals else None
        report[key] = dict(n=len(entries), medians=means, post_by_phase=phases)
    return report


def first_decision(row):
    """Только для оценки. Новое положение руки способно изменить обзор и прогноз контроллера."""
    if not row.get("decisions"):
        return None
    first = row["decisions"][0]
    reply = first["prediction"]
    est = reply.get("estimate", {})
    return dict(
        stations=first["stations"],
        raw_sha256=reply["rgb_sha256"],
        actions=reply.get("actions"),
        chosen=[est.get(k) for k in ("frame", "goal_frame", "yolo_frame")],
        first_reason=first["reason"],
        xy=est.get("xy"),
        goal=est.get("goal"),
    )


def compare_decisions(details, reference):
    """Изменения первого обзора и первого блока поз на совпадающих стартах."""
    import numpy as np

    different_views = changed_inputs = changed_choice = identical = 0
    with_both = 0
    action_changes = []
    predicted = []
    for row, base in zip(details, reference, strict=True):
        a, b = row.get("first"), base.get("first")
        if not a or not b:
            continue
        with_both += 1
        different_views += int(a["stations"] != b["stations"])
        changed_inputs += int(a["raw_sha256"] != b["raw_sha256"])
        if a["actions"] is None or b["actions"] is None:
            continue
        changed_choice += int(a["chosen"] != b["chosen"])
        current, ref = (np.asarray(x["actions"]) for x in (a, b))
        assert current.shape == ref.shape == (8, 6)
        identical += int(np.array_equal(current, ref))
        action_changes.append(float(np.abs(np.degrees(current[:, :5] - ref[:, :5])).mean()))
        if a["xy"] is not None and b["xy"] is not None:
            predicted.append(
                float(1000.0 * np.linalg.norm(np.asarray(a["xy"]) - np.asarray(b["xy"])))
            )
    return dict(
        both_scanned=with_both,
        changed_station_count=different_views,
        changed_rgb_hash=changed_inputs,
        changed_chosen_frames=changed_choice,
        both_predicted=len(action_changes),
        equal_predictions=identical,
        median_keypose_mae_deg=float(np.median(action_changes)) if action_changes else None,
        median_estimated_xy_difference_mm=float(np.median(predicted)) if predicted else None,
    )


def paired_metrics(details, reference):
    import numpy as np

    data = compare(details, reference)
    tracking = {}
    for key in JOINTS:
        phases = {}
        for phase in ("all", *STAGES.keys()):
            change = []
            for current, base in zip(details, reference, strict=True):
                if not current["tracking"] or not base["tracking"]:
                    continue
                a, b = [d["tracking"][key]["post_by_phase"] for d in (current, base)]
                if phase in a and phase in b:
                    change.append(a[phase]["mae_deg"] - b[phase]["mae_deg"])
            if change:
                phases[phase] = dict(
                    pairs=len(change),
                    median_delta_mae_deg=float(np.median(change)),
                    lower_mae=sum(x < 0.0 for x in change),
                    higher_mae=sum(x > 0.0 for x in change),
                )
        tracking[key] = phases
    data["tracking"] = tracking
    data["first_decision"] = compare_decisions(details, reference)
    return data


def verify_run(folder, g, spec, renderer, drive):
    import numpy as np
    import simv4_adaptive as online
    from simv4_audit import interval
    from src.simv4_cases import fingerprint

    run = read(folder / "run.json")
    opts = options(SimpleNamespace(**spec), g)
    cases = online.scenes(opts)
    assert run["schema"] == "adaptive-1" and run["args"] == vars(opts)
    assert run["cases"] == cases and run["hash"] == spec["cases"] == fingerprint(cases)
    assert run["cell"] == online.CELL and run["setup"] == online.SETUP and run["hz"] == 30
    assert run["files"] == online.deps(opts)
    policy = read(folder / "policy.json")
    assert policy["sha256"] == run["files"]["outputs/rabbit-sim-v4/key4/best.safetensors"]
    assert policy["engine"] == opts.engine and policy["checkpoint"] == "key4"
    np.testing.assert_array_equal(online.stations(), policy["views"])
    source = read(folder / "transport.json")
    result = read(folder / "result.json")
    assert source["files"] == digest(folder / "run.json")
    assert source["logs"] == result["rows_sha256"] == digest(folder / "episodes.jsonl")
    if drive:
        assert list(drive["traces"]) == [case["id"] for case in cases]
    rows, details = [], []
    with (folder / "episodes.jsonl").open("rb") as stream:
        for case, line in zip(cases, stream, strict=True):
            row = json.loads(line)
            detail = replay_trial(folder, opts, case, row, renderer)
            detail["first"] = first_decision(row)
            if drive:
                detail["tracking"] = check_episode(
                    folder, case, row, drive["traces"][case["id"]], drive["lag_substeps"]
                )
            details.append(detail)
            rows.append(
                {k: v for k, v in row.items() if k not in ("events", "decisions", "initial")}
            )
    totals = online.totals(rows)
    assert all(result[k] == v for k, v in totals.items()) and len(details) == spec["count"]
    assert sum(r.get("queries", 0) for r in rows) == source["n"]
    for field in ("lift", "success", "returned", "full", "completed", "completed_full"):
        assert sum(d[field] for d in details) == totals[field]
    totals.update(
        verified_rgb=sum(d["rgb"] for d in details),
        queries=source["n"],
        completed_ci95_pct=interval(totals["completed"], len(rows)),
        completed_full_ci95_pct=interval(totals["completed_full"], len(rows)),
    )
    return totals, details


def credentials(name):
    root = OUT / prefix(name)
    suite = read(root / "suite.json")
    manifest = read(root / "receipt.json")
    assert suite["prefix"] == name and manifest["schema"] == "drive-receipt-1"
    assert setup(SimpleNamespace(**suite)) == suite
    assert manifest["suite"] == digest(root / "suite.json")
    assert list(manifest["runs"]) == suite["groups"]
    for group, entry in manifest["runs"].items():
        assert group == "reference" or group in suite["protocol"]["profiles"]
        folder = OUT / (name + "-" + group)
        files = (
            set()
            if suite["probe"]
            else {"run.json", "policy.json", "episodes.jsonl", "transport.json", "result.json"}
        )
        if group != "reference":
            files |= {"drive.json", "drive-probe.npz"}
        assert set(entry) == files
        for file, sha in entry.items():
            assert digest(folder / file) == sha, file
    return root, suite, manifest


def legacy_check(name):
    _, spec, manifest = credentials(name)
    assert spec["split"] == "dev_anywhere" and not spec["probe"]
    match = compare_reference(OUT / (name + "-reference"), OUT / (name + "-baseline"))
    assert manifest["legacy"] == match
    return dict(run=name, **match)


def summary_text(report):
    def num(v):
        return "—" if v is None else f"{v:.3f}".replace(".", ",")

    lines = [
        "# Проверка приводов SO-101 в PhysX",
        "",
        "Серия «" + report["suite"] + "». Изменены только виртуальные оси плеча и локтя.",
        "Значения относятся к симулятору и не определяют настройки реального двигателя.",
        "",
        "## Отклик на отдельные шаги в 4°",
        "",
        "В парных столбцах первым указано плечо, вторым локоть.",
        "",
        "| Профиль | Жёсткость | Демпфирование | Задержка, мс | Плечо через 100 мс, ° | Локоть через 100 мс, ° |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for group, info in report["drives"].items():
        s, e = [num(info["probe_response"][key]["step_100ms_deg"]) for key in JOINTS]
        k, d = [" / ".join(num(v) for v in info[name]) for name in ("stiffness", "damping")]
        lines.append(f"| {group} | {k} | {d} | {num(info['delay_ms'])} | {s} | {e} |")
    if report["probe_only"]:
        lines += ["", "Контроллер в этой серии не запускался."]
    else:
        lines += [
            "",
            "## Перенос и возврат",
            "",
            f"Проверены одинаковые {report['count']} расстановки в каждой группе. Включены все сбросы.",
            "Последние две колонки показывают медиану средней абсолютной ошибки слежения по эпизодам.",
            "Каждая команда сравнивается с углом в конце четырёх физических шагов.",
            "",
            "| Профиль | Подъём | Пересечение и возврат | Целиком и возврат | Возврат | Плечо, ° | Локоть, ° |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for g, m in report["scores"].items():
            values = [str(m[k]) for k in ("lift", "completed", "completed_full", "returned")]
            joints = report["tracking"].get(g, {})
            values += [
                num(joints.get(k, {}).get("post_by_phase", {}).get("all", {}).get("mae_p50_deg"))
                for k in JOINTS
            ]
            lines.append("| " + " | ".join([g, *values]) + " |")
        if "legacy" in report:
            lines += [
                "",
                f"Побитное совпадение с исходным циклом проверено для {report['legacy']['records']} стартов пилота.",
            ]
        if report["paired"]:
            lines += [
                "",
                "## Изменения на тех же стартах относительно baseline",
                "",
                "| Профиль | Новые пересечения с возвратом | Потерянные | Новые полные укладки с возвратом | Потерянные |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
            for g, effect in report["paired"].items():
                vals = [
                    str(len(effect[field][item]))
                    for field in ("completed", "completed_full")
                    for item in ("gained", "lost")
                ]
                lines.append("| " + " | ".join([g, *vals]) + " |")
            lines += [
                "",
                "## Изменения первого решения",
                "",
                "Отличие углов относится к прогнозу восьми ключевых поз пяти осей без раскрытия губок.",
                "Показана медиана средней абсолютной разности с базовым прогнозом на тех же стартах.",
                "",
                "| Профиль | Оба поиска начаты | Изменилось число станций | Выбраны другие кадры | Оба прогноза получены | Разность углов, ° |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
            for g, effect in report["paired"].items():
                rec = effect["first_decision"]
                fields = [
                    "both_scanned",
                    "changed_station_count",
                    "changed_chosen_frames",
                    "both_predicted",
                ]
                values = [str(rec[name]) for name in fields] + [num(rec["median_keypose_mae_deg"])]
                lines.append("| " + " | ".join([g, *values]) + " |")
        count = sum(m["verified_rgb"] for m in report["scores"].values())
        lines += [
            "",
            f"Пересчитано снимков камеры по трекам во всех проверяемых группах — {count}."
            if count
            else "В этой проверке использованы треки и журналы без повторной растеризации RGB.",
        ]
        lines += [
            "",
            "Интервалы Уилсона, списки стартов и статистика слежения по фазам сохранены в JSON.",
        ]
    return "\n".join(lines) + "\n"


def audit(name, rgb=False, pilot=None):
    import numpy as np
    import simv4_adaptive as online
    from src.simv4_cases import save

    root, spec, manifest = credentials(name)
    renderer = None
    if rgb and not spec["probe"]:
        import cv2
        from src.simv4_render import Renderer
        from so101_kinematics import SO101Kinematics

        cv2.setNumThreads(1)
        renderer = Renderer(SO101Kinematics(), online.SETUP, fast=True, cache_views=0)
    report = dict(
        schema="drive-audit-1",
        suite=name,
        probe_only=spec["probe"],
        split=spec["split"],
        begin=spec["begin"],
        count=0 if spec["probe"] else spec["count"],
        cases=spec["cases"],
        receipt_sha256=digest(root / "receipt.json"),
        drives={},
        scores={},
        tracking={},
        paired={},
    )
    if pilot or "legacy" in manifest:
        report["legacy"] = legacy_check(pilot or name)
    nominal = None
    all_rows, responses = {}, {}
    for g in spec["groups"]:
        folder = OUT / (name + "-" + g)
        drive = None
        if g != "reference":
            drive, gains, responses[g] = readback(folder, g, spec)
            if nominal is None:
                nominal = drive["nominal"]
            assert nominal == drive["nominal"]
            report["drives"][g] = gains
            print("DRIVE_VERIFIED", g, gains, flush=True)
        if not spec["probe"]:
            totals, details = verify_run(folder, g, spec, renderer, drive)
            report["scores"][g], all_rows[g] = totals, details
            if drive:
                report["tracking"][g] = describe_tracking(details)
            print(
                "TRACES_VERIFIED",
                g,
                totals["completed"],
                totals["completed_full"],
                totals["returned"],
                totals["outcomes"],
                totals["verified_rgb"],
                flush=True,
            )
    if "baseline" in responses:
        for g, pulse in responses.items():
            if g == "baseline":
                continue
            deviations = {
                k: float(np.abs(pulse[k] - responses["baseline"][k]).max()) for k in JOINTS
            }
            assert min(deviations.values()) > 1.0e-4, (
                "Нет измеримого изменения отклика",
                g,
                deviations,
            )
            report["drives"][g]["max_probe_delta_deg"] = deviations
    if "baseline" in all_rows:
        report["paired"] = {
            g: paired_metrics(rows, all_rows["baseline"])
            for g, rows in all_rows.items()
            if g not in ("reference", "baseline")
        }
    report["per_case"] = all_rows
    stem = "audit-rgb" if renderer else "audit"
    target = root / (stem + ".json")
    if target.exists():
        assert read(target) == report, "Есть другой результат проверки, исходный файл сохранён"
    else:
        save(target, report)
    md = root / (stem + ".md")
    text = summary_text(report)
    if md.exists():
        assert md.read_text("utf8") == text
    else:
        with md.open("x", encoding="utf-8") as stream:
            stream.write(text)
    print("DRIVE_AUDIT_COMPLETE", target, flush=True)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prefix", type=prefix)
    p.add_argument(
        "--rgb", action="store_true", help="Пересчитать исходные и обработанные снимки по трекам"
    )
    p.add_argument(
        "--pilot", type=prefix, help="Ранее завершённый пилот для сверки исходного режима"
    )
    a = p.parse_args()
    if not __debug__:
        p.error("Включите проверки")
    for k in (
        "PXR_WORK_THREAD_LIMIT",
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
    ):
        os.environ[k] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    cpu_guard()
    audit(a.prefix, a.rgb, a.pilot)


if __name__ == "__main__":
    main()
