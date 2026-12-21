"""Аудит вмешательства только в RGB после штатного обзора и ровно одной попытки."""

from __future__ import annotations

from contextlib import ExitStack
from math import comb
import csv
import io
import json
import numpy as np

import simv4_feedback_slots as f
from simv4_feedback_slots import sha, read, seal, digest, fingerprint
from src.simv4_cases import vertices
from src.simv4_horizon import state


def same(x, y):
    return x.shape == y.shape and x.dtype == y.dtype and sha(x) == sha(y)


class Tape:
    """Независимо от клиента восстанавливаем и истинный снимок, и предъявленный модели."""

    def __init__(self, base, frozen):
        self.base, self.frozen = base, frozen
        self.records = []

    def wrist(self, q, pose, goal):
        raw = self.base.wrist(q, pose, goal)
        i = len(self.records)
        if i == 9:
            self.first = raw.copy()
        index = min(9, i) if self.frozen else i
        pixels = raw if index == i else self.first
        self.records.append(
            dict(q=sha(np.asarray(q, dtype="<f8")), raw=sha(raw), sent=sha(pixels), source=index)
        )
        return pixels


def confirm(d, case, row, a, camera, params):
    from simv4_horizon_audit import replay
    from simv4_slots_space_audit import check_predictions
    import simv4_carry as carry

    tape = Tape(camera, a.branch == "frozen")
    images = replay(d, case, row, tape, a)
    assert tape.records == row["observations"] and row["scans"] == 1
    file = d / (case["id"] + ".npz")
    n = check_predictions(file, row, a, params)
    assert images == n + 9 and n == row["n_actions"] in (0, 45)
    assert row["events"][0] == dict(name="scan", begin=0, end=row["eval_from"])
    with np.load(file, allow_pickle=False) as z:
        initial, track, commands, output = (
            z[k] for k in ("initial", "track", "commands", "outputs")
        )
    assert row["forecast_sha"] == [sha(p) for p in output]
    blocks = row["decisions"][0]["blocks"]
    for i, block in enumerate(blocks):
        assert block["rgb_sha256"] == tape.records[i + 9]["sent"]
        assert same(output[i], np.asarray(block["forecast"], dtype="<f8"))
    assert np.isfinite(commands).all()
    start, release = carry.event(row, len(track))
    held = start is not None and carry.analyze(track[start:], case["goal"], release)["carried"]
    return dict(
        row=row, initial=initial, track=track, commands=commands, pred=output, held=bool(held)
    )


def channels(data):
    """Прямой вход x[:6] маскирует state_proj. Сравниваем остальные 26 каналов и весь код слотов."""
    row = data["row"]
    d = row["decisions"][0]
    origin = row["eval_from"]
    active, code = [], []
    for i, block in enumerate(d["blocks"]):
        q = data["track"][origin + 10 * i - 1, :6].astype("<f8")
        active.append(sha(state(q, np.asarray(d["scan"]["features"]), 10 * i)[6:]))
        code.append(block["initial_sha"])
    return active, code


def endpoint(track):
    p = vertices(track[-1, 6:13])[0, :, :2]
    return (p.min(0) + p.max(0)) / 2


def pair(case, left, right):
    a, b = left["row"], right["row"]
    assert a["id"] == b["id"] == case["id"]
    x, y = a["observations"], b["observations"]
    start = a["eval_from"]
    both = len(left["pred"]) == len(right["pred"]) == 45
    comparable = len(left["pred"]) == len(right["pred"])
    # До второго прогноза включительно входные кадры камеры сверяются ДО подмены.
    checks = dict(
        initial=same(left["initial"], right["initial"]),
        scan_9=all(x[i]["raw"] == y[i]["raw"] for i in range(9)),
        scan_q6=all(x[i]["q"] == y[i]["q"] for i in range(9)),
        localization=a["decisions"][0]["scan"] == b["decisions"][0]["scan"],
        scan_commands=start == b["eval_from"]
        and same(left["commands"][:start], right["commands"][:start]),
        scan_track=same(left["track"][:start], right["track"][:start]),
        matched_search=comparable,
    )
    if both:
        checks.update(
            first_rgb=x[9] == y[9],
            first_q6=x[9]["q"] == y[9]["q"],
            first_forecast=same(left["pred"][0], right["pred"][0]),
            first_ten=same(
                left["commands"][start : start + 10], right["commands"][start : start + 10]
            ),
            first_ten_q6=same(
                left["track"][start : start + 10, :6], right["track"][start : start + 10, :6]
            ),
            first_ten_physics=same(
                left["track"][start : start + 10], right["track"][start : start + 10]
            ),
            t10_observed=x[10]["raw"] == y[10]["raw"] and x[10]["q"] == y[10]["q"],
            memory_clock=channels(left) == channels(right),
        )
    r = dict(
        id=case["id"],
        seed=case["seed"],
        distance_mm=float(np.linalg.norm(np.subtract(case["goal"], case["start"])) * 1000),
        matched=all(checks.values()),
        exposed=both,
        failures=" ".join(k for k, v in checks.items() if not v),
        final_xy_delta_mm=float(
            1000 * np.linalg.norm(endpoint(left["track"]) - endpoint(right["track"]))
        ),
    )
    r.update({"match_" + k: v for k, v in checks.items()})
    for group, item in zip(f.BRANCHES, (left, right), strict=True):
        row = item["row"]
        r.update(
            {group + "_" + k: bool(row.get(k)) for k in ("lift", "completed", "strict", "returned")}
        )
        r[group + "_carry"] = item["held"] and row["completed"]
        r[group + "_outcome"] = row["outcome"]
        r[group + "_first_sha"] = row["forecast_sha"][0] if row["forecast_sha"] else ""
        r[group + "_distance_mm"] = row.get("distance_mm")
    if both:
        t = slice(start + 10, start + 450)
        cmd = np.rad2deg(abs(left["commands"][t].astype(float) - right["commands"][t]))
        actual = np.rad2deg(abs(left["track"][t, :6].astype(float) - right["track"][t, :6]))
        out = np.rad2deg(abs(left["pred"][1:] - right["pred"][1:]))
        assert cmd.shape == actual.shape == (440, 6) and out.shape == (44, 50, 6)
        changed = np.flatnonzero(cmd.max(1) > 0.1)
        r.update(
            replaced=sum(item["source"] != j for j, item in enumerate(y)),
            changed_rgb=sum(item["raw"] != item["sent"] for item in y),
            t10_changed_rgb=x[10]["sent"] != y[10]["sent"],
            t10_forecast_max_deg=float(out[0].max()),
            t10_cmd_max_deg=float(cmd[:10].max()),
            forecast_mae_deg=float(out.mean()),
            command_mae_deg=float(cmd.mean()),
            command_max_deg=float(cmd.max()),
            measured_mae_deg=float(actual.mean()),
            command_ticks_over_point1=len(changed),
            first_over_point1_tick=int(changed[0]) + 10 if len(changed) else None,
        )
        for i, axis in enumerate(f.JOINTS):
            r[axis + "_mae_deg"] = float(cmd[:, i].mean())
    return r


def outcome(rows, key):
    fresh = [r["fresh_" + key] for r in rows]
    frozen = [r["frozen_" + key] for r in rows]
    gain = sum(a and not b for a, b in zip(fresh, frozen))
    loss = sum(b and not a for a, b in zip(fresh, frozen))
    n = gain + loss
    exact = min(1.0, 2 * sum(comb(n, k) for k in range(min(gain, loss) + 1)) / 2**n)
    return dict(
        fresh=sum(fresh),
        frozen=sum(frozen),
        fresh_only=gain,
        frozen_only=loss,
        both=sum(fresh) - gain,
        neither=len(rows) - sum(fresh) - loss,
        mcnemar_two_sided=exact,
    )


def summarize(records):
    clean = [r for r in records if r["matched"] and r["exposed"]]

    def dist(key):
        arr = [x[key] for x in clean]
        if arr:
            return dict(mean=float(np.mean(arr)), median=float(np.median(arr)), max=float(max(arr)))
        return None

    keys = (
        "t10_forecast_max_deg",
        "t10_cmd_max_deg",
        "forecast_mae_deg",
        "command_mae_deg",
        "command_max_deg",
        "measured_mae_deg",
        "final_xy_delta_mm",
        *(k + "_mae_deg" for k in f.JOINTS),
    )
    return dict(
        n=len(records),
        matched=sum(r["matched"] for r in records),
        eligible=len(clean),
        replaced=sum(r["replaced"] for r in clean),
        changed_rgb=sum(r["changed_rgb"] for r in clean),
        changed_t10=sum(r["t10_changed_rgb"] for r in clean),
        command_over_point1=sum(r["command_ticks_over_point1"] > 0 for r in clean),
        total_ticks_over_point1=sum(r["command_ticks_over_point1"] for r in clean),
        ticks=440 * len(clean),
        metrics={k: dist(k) for k in keys},
        outcomes={
            k: outcome(records, k) for k in ("completed", "strict", "lift", "carry", "returned")
        },
    )


def verify_run(a, plan):
    d = f.OUT / a.run
    spec, after, summary = [read(d / key) for key in ("run.json", "execution.json", "result.json")]
    assert spec["setup"] == f.SETUP and spec["cell"] == f.CELL and spec["hz"] == f.HZ
    assert (
        spec["args"] == vars(a)
        and spec["cases"] == plan["cases"]
        and spec["hash"] == fingerprint(spec["cases"])
    )
    assert spec["files"] == plan["files"] and spec["plan"] == after["plan"] == digest(f.PLAN)
    assert (
        after["sha"] == f.SHA
        and after["branch"] == a.branch
        and after["result"] == digest(d / "result.json")
    )
    assert after["projection"]["nonzero_by_column"] == plan["projection"]["nonzero_by_column"]
    assert summary["spec"] == digest(d / "run.json") and summary["rows"] == digest(
        d / "episodes.jsonl"
    )
    assert after["calls"] == summary["query_count"] and summary["n"] == f.COUNT
    return d, summary


def write_once(path, text):
    data = text.encode("utf8")
    if path.exists():
        assert path.read_bytes() == data
    else:
        with path.open("xb") as file:
            file.write(data)


def markdown(summary):
    n = summary["n"]
    lines = [
        "# Влияние обновления запястного RGB у slots-4",
        "",
        f"Проверено {n} пар. Сравнение до подмены прошло в {summary['matched']}/{n}. "
        f"В {summary['eligible']} совпавших парах состоялись обе попытки.",
        "",
        "Первые девять снимков и начальный прогноз штатные. Затем в frozen вместо каждого следующего "
        "RGB нейросеть получает исходный снимок t=0. Измерения q6 сохранены. У проекции состояния "
        "все 5760 весов для шести суставов равны нулю. Полярная память поиска и часы работают в обеих ветках.",
        "",
        "| Исход | Свежий | Замороженный | Только свежий | Только замороженный |",
        "|---|---:|---:|---:|---:|",
    ]
    names = dict(
        completed="Пересечение и возврат",
        strict="Полная укладка и возврат",
        lift="Подъём",
        carry="Цикл с удержанием до раскрытия",
        returned="Возврат",
    )
    for key, value in summary["outcomes"].items():
        lines.append(
            f"| {names[key]} | {value['fresh']}/{n} | {value['frozen']}/{n} | "
            f"{value['fresh_only']} | {value['frozen_only']} |"
        )
    if summary["matched"] != n:
        lines.extend(
            [
                "",
                "**Есть несовпадения до вмешательства.** Общая таблица описательная. "
                "По ней нельзя приписывать изменение результата одной лишь замене RGB. "
                "Список нарушений находится в столбце failures файла pairs.csv.",
            ]
        )
    if summary["eligible"]:
        metrics = summary["metrics"]
        lines.extend(
            [
                "",
                f"При t=10 входные изображения различались в {summary['changed_t10']} парах. "
                f"Максимальная разница первых десяти исполняемых команд второго блока составила "
                f"{metrics['t10_cmd_max_deg']['max']:.5f}°. Это первое сравнение при ещё одинаковом "
                "физическом состоянии. Впоследствии различия траекторий могут накапливаться.",
                "",
                f"После подмены по {summary['eligible']} совпавшим парам средняя абсолютная разница "
                f"уставок равна {metrics['command_mae_deg']['mean']:.5f}°, измеренных углов "
                f"{metrics['measured_mae_deg']['mean']:.5f}°. Хотя бы на одной оси разница уставок "
                f"превысила 0,1° на {summary['total_ticks_over_point1']}/{summary['ticks']} тактах. "
                f"Медианное расхождение конечных центров фигурки составило "
                f"{metrics['final_xy_delta_mm']['median']:.3f} мм.",
            ]
        )
    lines.extend(
        [
            "",
            "Проверяется вклад обновления RGB после уже выполненного обзора на восстановленных "
            "траекториях симулятора. Обзор и полярная память остаются доступны. При равных исходах "
            "может сохраняться разница команд. Это испытание не доказывает устойчивость к перемещению "
            "фигурки человеком или к её падению.",
            "",
        ]
    )
    return "\n".join(lines)


def audit():
    from so101_kinematics import SO101Kinematics
    from src.simv4_render import Renderer
    from simv4_audit import interval

    plan = read(f.PLAN)
    assert plan == f.protocol()
    params = read(f.OUT / f.ACTOR / "info.json")["args"]
    options = [f.options(b) for b in f.BRANCHES]
    dirs, summary = zip(*(verify_run(a, plan) for a in options))
    cam = Renderer(SO101Kinematics(), f.SETUP, cache_views=0, fast=True)
    records, slim = [], [[], []]
    with ExitStack() as stack:
        streams = [stack.enter_context((d / "episodes.jsonl").open(encoding="utf8")) for d in dirs]
        for i, (case, *lines) in enumerate(zip(plan["cases"], *streams, strict=True)):
            data = []
            for j, (d, a, line) in enumerate(zip(dirs, options, lines, strict=True)):
                row = json.loads(line)
                data.append(confirm(d, case, row, a, cam, params))
                slim[j].append(
                    {
                        k: v
                        for k, v in row.items()
                        if k not in ("events", "decisions", "observations", "forecast_sha")
                    }
                )
            records.append(pair(case, *data))
            if i % 8 == 0:
                print("RGB_PAIR", i + 1, records[-1]["matched"], flush=True)
    for d, r, rows in zip(dirs, summary, slim, strict=True):
        assert all(r[k] == v for k, v in f.h.stats(rows).items())
        forecasts = sum(x["n_actions"] for x in rows)
        check = dict(
            **r,
            run=d.name,
            execution=digest(d / "execution.json"),
            forecasts=forecasts,
            images=forecasts + len(rows) * 9,
            completion_ci95=interval(r["completed"], len(rows)),
            full_ci95=interval(r["full_cycle"], len(rows)),
        )
        seal(d / "checked.json", check)
    assert len(records) == f.COUNT
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(
        buf, fieldnames=list(dict.fromkeys(k for r in records for k in r)), lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(records)
    write_once(f.FOLDER / "pairs.csv", buf.getvalue())
    total = summarize(records)
    total.update(
        plan=digest(f.PLAN),
        csv=digest(f.FOLDER / "pairs.csv"),
        projection=plan["projection"],
        checked={d.name: digest(d / "checked.json") for d in dirs},
    )
    seal(f.FOLDER / "results.json", total)
    write_once(f.FOLDER / "results.md", markdown(total))
    print(
        "FEEDBACK_CHECKED",
        total["matched"],
        total["eligible"],
        total["outcomes"]["completed"],
        total["metrics"]["command_mae_deg"],
        flush=True,
    )
    if total["matched"] != f.COUNT:
        raise RuntimeError("Префикс не совпал во всех парах. Диагностика сохранена в pairs.csv.")
