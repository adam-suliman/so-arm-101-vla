"""Сводки и диаграмма из проверенных физических серий. Задачи и политики не запускаются."""

from __future__ import annotations
from pathlib import Path
from xml.etree import ElementTree
import argparse
import csv
import io
import math
import statistics

import simv4_piwide_base as b
from simv4_piwide_base import read, sha, need
import simv4_piwide_audit as audit
import simv4_piwide_register as protocol
from src.simv4_cases import cases, fingerprint


def write_bytes(name, blob):
    target = b.EXP / name
    temp = target.with_suffix(target.suffix + ".temporary")
    temp.write_bytes(blob)
    temp.replace(target)
    return sha(target)


def csv_export(name, rows):
    f = io.StringIO()
    writer = csv.DictWriter(f, list(rows[0]), lineterminator="\r\n")
    writer.writeheader()
    writer.writerows(rows)
    table = f.getvalue().encode("utf-8-sig")
    need(len(list(csv.DictReader(io.StringIO(table.decode("utf-8-sig"))))) == len(rows))
    return write_bytes(name, table)


def middle(values):
    return round(statistics.median(values), 3) if values else None


def monitor():
    records = []
    for p in sorted((b.OUT / "logs").glob("*.json")):
        log = read(p)
        if not log.get("cmd"):
            continue
        need(log["log_sha256"] == sha(p.with_suffix(".log")), p)
        view = Path(log["cmd"][5]).stem
        records.append(
            dict(
                phase=p.stem,
                script=view,
                rc=log["exit_code"],
                wall_s=log["wall_s"],
                peak_private_mib=log["max_private_mib"],
                sum_peak_private_mib=log["sum_reported_peaks_mib"],
                minimum_commit_mib=log["min_commit_mib"],
                minimum_ram_mib=log["min_ram_mib"],
                pause=log["requested_pause"],
                trace_sha256=log["log_sha256"],
            )
        )
    return records, dict(
        jobs=len(records),
        failed=sum(x["rc"] != 0 for x in records),
        pause_requests=sum(x["pause"] for x in records),
        wall_s=round(sum(x["wall_s"] for x in records), 2),
        sampled_private_mib=max(x["peak_private_mib"] for x in records),
        minimum_commit_mib=min(x["minimum_commit_mib"] for x in records),
        minimum_ram_mib=min(x["minimum_ram_mib"] for x in records),
    )


def training():
    from simv4_piwide_fit import fit_proof

    facts = {}
    for tag in ("pi0", "pi05"):
        base, fit = fit_proof(tag)
        cfg = read(base / "config.json")
        cache = b.OUT / tag / "cache"
        warm = read(cache / "smoke/timing.json")
        predictions = [
            read(b.OUT / phase / "predictions" / (tag + "-blind.json"))["details"]
            for phase in ("dev", "test")
        ]
        actual = [read(cache / phase / "timing.json") for phase in ("train", "dev", "test")]
        unique = {b.fingerprint(t): t for t in actual}.values()
        measured = [x["resources"] for x in [*unique, *predictions, fit]]
        need(fit["restored_delta_rad"] < 1.0e-6 and fit["history"][-1]["step"] == cfg["steps"])
        facts[tag] = dict(
            model_sha256=cfg["model_sha256"],
            adapter_sha256=fit["adapter_sha256"],
            gpu=fit["system"]["card"],
            torch=fit["system"]["torch"],
            cuda=fit["system"]["cuda"],
            parameters=cfg["trainable"],
            batch=cfg["batch"],
            steps=cfg["steps"],
            lr=cfg["lr"],
            demonstration_count=cfg["samples"],
            epochs=cfg["steps"] * cfg["batch"] / (2 * cfg["samples"]),
            fit_s=fit["seconds"],
            cache_s=sum(t["elapsed_s"] for t in unique),
            prediction_s=sum(t["elapsed_s"] for t in predictions),
            median_step_ms=fit["history"][-1]["median_ms"],
            restore_abs_rad=fit["restored_delta_rad"],
            training_mae_deg=fit["training_mae_deg"],
            pilot_parity=warm["errors"],
            peak_cuda_mib=max(t["peak_cuda_mib"] for t in measured),
            peak_private_mib=max(t["peak_private_mib"] for t in measured),
        )
    return facts


def stage_summary(stage):
    spec = b.split(stage)
    truth = cases(spec["split"], spec["count"], spec["begin"])
    actual = read(b.OUT / stage / "comparison.json")
    need(actual["source"] == sha(audit.__file__) and len(truth) == actual["n"])
    rgb, observed = audit.result_proof(stage, "key4", require_rgb=True)
    need(rgb["recomputed_rgb"] and rgb["scene_sha256"] == fingerprint(truth))
    dataset = {}
    table = []
    entries = []
    for variant in audit.ARMS:
        record, rows = audit.result_proof(stage, variant)
        need(record == actual["arms"][variant] and record["scene_sha256"] == rgb["scene_sha256"])
        need(record["input_sha256"] == rgb["input_sha256"] and len(rows) == len(truth))
        dataset[variant] = rows
        metrics = record["metrics"]
        n = len(rows)
        clean = [r for r in rows if r["success"]]
        min_ci, max_ci = record["ci95"]["success"]
        named = metrics["outcomes"]
        need(
            metrics["contact"]
            >= metrics["lift"]
            >= metrics["release"]
            >= metrics["success"]
            >= metrics["full"]
        )
        need(metrics["success"] == named.get("full", 0) + named.get("partial", 0) == len(clean))
        need(n == sum(named.values()))
        table.append(
            dict(
                split=stage,
                variant=variant,
                n=n,
                contact=metrics["contact"],
                lift=metrics["lift"],
                release=metrics["release"],
                success=metrics["success"],
                full=metrics["full"],
                partial=named.get("partial", 0),
                success_pct=round(100 * metrics["success"] / n, 3),
                full_pct=round(100 * metrics["full"] / n, 3),
                wilson_low_pct=min_ci,
                wilson_high_pct=max_ci,
                median_offset_success_mm=middle([r["distance_mm"] for r in clean]),
                no_scan=named.get("no_search", 0) + named.get("reset_unstable", 0),
                unreachable=named.get("unreachable", 0),
                no_contact=named.get("no_contact", 0),
                no_lift=named.get("no_lift", 0),
                not_released=named.get("not_released", 0),
                unstable=named.get("unstable", 0),
                miss=named.get("miss", 0),
                total_frames=record["frames"],
                recovered_history=record["recovered_history"],
            )
        )
        for case, observation, r, summary in zip(
            truth, observed, rows, actual["results"], strict=True
        ):
            need(case["id"] == observation["id"] == r["id"] == summary["id"])
            need(
                r["outcome"] == summary[variant]
                and r["physical_prefix"] == observation["physical_prefix"]
            )
            need(r.get("input_sha256") == observation.get("input_sha256"))
            entries.append(
                dict(
                    split=stage,
                    id=case["id"],
                    seed=case["seed"],
                    variant=variant,
                    x_mm=round(case["start"][0] * 1000, 3),
                    y_mm=round(case["start"][1] * 1000, 3),
                    yaw_deg=round(math.degrees(case["yaw"]), 3),
                    goal_x_mm=round(case["goal"][0] * 1000, 3),
                    goal_y_mm=round(case["goal"][1] * 1000, 3),
                    transfer_mm=round(1000 * math.dist(case["goal"], case["start"]), 3),
                    status=r["outcome"],
                    contact=int(r.get("contact", False)),
                    lift=int(r.get("lift", False)),
                    release=int(r.get("release", False)),
                    success=int(r["success"]),
                    full=int(r["full"]),
                    end_distance_mm=r.get("distance_mm"),
                    overlap_mm2=r.get("overlap_mm2"),
                    clearance_mm=r.get("margin_mm"),
                    max_raise_mm=r.get("height_mm"),
                    physical_prefix=r["physical_prefix"],
                    input_sha256=r.get("input_sha256"),
                    track_sha256=r["track_sha256"],
                )
            )
    contrasts = []
    for name, fields in actual["paired"].items():
        before, after = name.split("_to_")
        for field in audit.FIELDS:
            effect = audit.paired(dataset[before], dataset[after], field)
            need(effect == fields[field])
            contrasts.append(
                dict(
                    split=stage,
                    reference=before,
                    alternative=after,
                    field=field,
                    n=effect["n"],
                    initial=effect["before"],
                    final=effect["after"],
                    delta_pp=effect["delta_pp"],
                    improved=len(effect["improved"]),
                    lost=len(effect["lost"]),
                    both_succeed=effect["both_succeed"],
                    both_fail=effect["both_fail"],
                    mcnemar_p=effect["mcnemar_p"],
                )
            )
    return table, entries, contrasts


def diagram(table):
    from html import escape

    title = "Перенос зайца на квадрат в разных точках коврика"
    names = {
        "key4": "SmolVLA key4",
        "geometry": "Геометрия",
        "pi0": "π0",
        "pi05": "π0.5",
        "pi0-blind": "π0, постоянный контекст",
        "pi05-blind": "π0.5, постоянный контекст",
    }
    rows = [r for r in table if r["split"] == "test"]
    order = ("key4", "geometry", "pi0", "pi0-blind", "pi05", "pi05-blind")
    by_key = {r["variant"]: r for r in rows}
    need(set(by_key) == set(order))
    plots = [
        '<svg xmlns="http://www.w3.org/2000/svg" role="img" width="1460" height="816" viewBox="0 0 1460 816">',
        "<title>" + title + "</title>",
        "<desc>Сравнение шести систем на одинаковых сценах PhysX. Синим показано полное попадание, зелёным добавлено частичное.</desc>",
    ]

    def label(x, y, value, size=20, weight=400, color="#152C43", anchor="start"):
        plots.append(
            f'<text font-family="Segoe UI, Arial, sans-serif" fill="{color}" x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{escape(str(value))}</text>'
        )

    def rect(x, y, w, h, color, r=0):
        if w > 0:
            plots.append(
                f'<rect x="{x:.2f}" y="{y:.2f}" rx="{r}" width="{w:.2f}" height="{h:.2f}" fill="{color}"/>'
            )

    def fmt(number):
        return f"{number:.1f}".replace(".", ",")

    neutral = "#496176"
    dark = "#244D99"
    light = "#19AF95"
    rect(0, 0, 1460, 816, "#FAFCFE")
    label(44, 46, "SO-101   /   СИМУЛЯЦИЯ PHYSX   /   128 НОВЫХ СЦЕН", 17, 700, neutral)
    label(44, 102, title, 41, 700)
    label(
        44,
        142,
        "Одна попытка на сцену. Для всех методов одинаковые кадры и общий поиск по девяти ракурсам.",
        22,
        400,
        neutral,
    )
    for x, color, description in [
        (46, dark, "Целиком"),
        (207, light, "Частично"),
        (384, "#DCE6EF", "Без успешной укладки"),
    ]:
        rect(x, 175, 27, 16, color, 2)
        label(x + 38, 190, description, 19, 500)
    left = 350
    width = 566
    label(44, 248, "Система", 17, 700, neutral)
    for frac in (0, 0.25, 0.5, 0.75, 1):
        node = left + frac * width
        label(node, 248, f"{int(frac * 100)} %", 16, 600, neutral, "middle")
        rect(node, 262, 1, 407, "#D9E4EE")
    label(1025, 248, "Всего", 17, 700, neutral, "middle")
    label(1175, 248, "Целиком", 17, 700, neutral, "middle")
    label(1340, 248, "95 % ДИ успеха", 17, 700, neutral, "middle")
    for i, model in enumerate(order):
        y = 296 + i * 67
        r = by_key[model]
        n = r["n"]
        need(n == 128 and n >= r["success"] >= r["full"] >= 0)
        label(44, y + 7, names[model], 21, 400 if model.endswith("blind") else 650)
        rect(left, y - 12, width, 24, "#DCE6EF")
        rect(left, y - 12, width * r["full"] / n, 24, dark)
        rect(left + width * r["full"] / n, y - 12, width * r["partial"] / n, 24, light)
        label(1025, y + 7, f"{r['success']}  ({fmt(r['success_pct'])} %)", 21, 650, anchor="middle")
        label(1175, y + 7, r["full"], 21, 650, dark, "middle")
        label(
            1340,
            y + 7,
            fmt(r["wilson_low_pct"]) + " – " + fmt(r["wilson_high_pct"]) + " %",
            19,
            400,
            neutral,
            "middle",
        )
    rect(44, 688, 1372, 1, "#CBD9E7")
    label(
        44,
        729,
        "Успех требует подъёма, отпускания и устойчивого пересечения фигурки с квадратом за последнюю секунду.",
        19,
        400,
        neutral,
    )
    label(
        44,
        761,
        "SmolVLA обучали на 9 272 сценах, π и геометрию — на 256. Контроль заменяет контекст VLM первой учебной парой.",
        19,
        400,
        neutral,
    )
    label(
        44,
        793,
        "Положение квадрата меняется между сценами. Интервалы для доли успеха рассчитаны методом Уилсона.",
        19,
        400,
        neutral,
    )
    plots.append("</svg>")
    data = ("\n".join(plots) + "\n").encode()
    ElementTree.fromstring(data)
    return data


def make():
    b.light()
    conclusion = protocol.conclusion()
    stages = [stage_summary(k) for k in ("dev", "test")]
    table = [x for stage, _, _ in stages for x in stage]
    cases_table = [x for _, stage, _ in stages for x in stage]
    differences = [x for _, _, stage in stages for x in stage]
    jobs, resources = monitor()
    fits = training()
    need(len(table) == 12 and len(cases_table) == (64 + 128) * 6 and len(differences) == 100)
    summary = dict(
        schema="piwide-report-v1",
        selected=conclusion["selected"],
        effect=conclusion["primary_effect"],
        study=sha(protocol.PLAN),
        selection=sha(b.LOCK),
        protocol={k: sha(b.OUT / k / "comparison.json") for k in ("dev", "test")},
        auditor=sha(audit.__file__),
        reporter=sha(__file__),
        resources=resources,
        training=fits,
        outcomes=table,
        files={},
    )
    for name, entries in (
        ("comparison.csv", table),
        ("results-by-scene.csv", cases_table),
        ("paired-tests.csv", differences),
        ("resources.csv", jobs),
    ):
        summary["files"][name] = csv_export(name, entries)
    summary["files"]["results.svg"] = write_bytes("results.svg", diagram(table))
    b.save(b.EXP / "report.json", summary, replace=True)
    return verify()


def verify():
    b.light()
    persisted = read(b.EXP / "report.json")
    need(persisted["reporter"] == sha(__file__))
    for path, digest in persisted["files"].items():
        need(sha(b.EXP / path) == digest, path)
    summary = protocol.conclusion()
    need(
        summary["selected"] == persisted["selected"]
        and persisted["effect"] == summary["primary_effect"]
    )
    for phase in ("dev", "test"):
        need(persisted["protocol"][phase] == sha(b.OUT / phase / "comparison.json"))
        need([r for r in persisted["outcomes"] if r["split"] == phase] == stage_summary(phase)[0])
    jobs, resources = monitor()
    need(resources == persisted["resources"] and training() == persisted["training"])
    return dict(
        selection=persisted["selected"],
        effects=persisted["effect"],
        files=persisted["files"],
        resources=resources,
        verified=b.light(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    print("PIWIDE_REPORT", verify() if parser.parse_args().verify else make())
