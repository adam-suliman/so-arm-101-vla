"""Парные метрики нового поиска. Отдельная команда сравнения с уже проверенными большими сериями."""

from __future__ import annotations

import csv
from itertools import islice
import json
from math import comb

import numpy as np
import simv4_slots_live_spec as s
from simv4_slots_live_spec import OUT, FOLDER, digest, read, seal
from simv4_slots_live_audit import AXES, QUANTITIES, csv_file
from simv4_audit import interval, stats
from src.simv4_cases import HZ, fingerprint

METRICS = (
    "command_delta_deg",
    "command_dv_dps",
    "command_peak_dps",
    "measured_delta_deg",
    "measured_dv_dps",
    "measured_peak_dps",
)


def describe(values):
    if not values:
        return None
    return dict(stats(values), n=len(values), mean=round(float(np.mean(values)), 5))


def matrix(rows, metric):
    # Парный точный двусторонний тест на несовпадающих исходах, без отбрасывания неудач.
    a = [bool(x[metric]) for x, y in rows]
    b = [bool(y[metric]) for x, y in rows]
    gain = sum(x and not y for x, y in zip(a, b))
    loss = sum(y and not x for x, y in zip(a, b))
    d = gain + loss
    p = min(1.0, 2 * sum(comb(d, j) for j in range(min(gain, loss) + 1)) / (2**d))
    return dict(
        candidate=sum(a),
        reference=sum(b),
        gained=gain,
        lost=loss,
        both=sum(a) - gain,
        neither=len(rows) - sum(a) - loss,
        change_pp=round((gain - loss) * 100 / len(rows), 4),
        mcnemar_exact_two_sided=p,
    )


def compare_rows(left, right):
    rows = list(zip(left, right, strict=True))
    assert rows and all(x["id"] == y["id"] and x["seed"] == y["seed"] for x, y in rows)
    common = [
        (x, y) for x, y in rows if x["first_predict"] is not None and y["first_predict"] is not None
    ]
    drift = [
        float(np.linalg.norm(np.subtract(a["initial"][6:9], b["initial"][6:9])) * 1000.0)
        for a, b in rows
    ]
    return dict(
        n=len(rows),
        same_initial=sum(x["initial"] == y["initial"] for x, y in rows),
        position_drift_mm=describe(drift),
        completed=matrix(rows, "completed"),
        strict=matrix(rows, "strict"),
        home=matrix(rows, "returned"),
        first_motion_delta_s=describe(
            [(x["first_predict"] - y["first_predict"]) / HZ for x, y in common]
        ),
        cycle_delta_s=describe([x["elapsed_s"] - y["elapsed_s"] for x, y in rows]),
        successful_cycle_delta_s=describe(
            [x["elapsed_s"] - y["elapsed_s"] for x, y in rows if x["completed"] and y["completed"]]
        ),
    )


def handoffs(records):
    first = [r for r in records if int(r["attempt"]) == 1]
    initial = [r for r in first if int(r["stations"]) != 9]
    assert len(initial) % 6 == 0 and len(first) % 6 == 0

    def aggregate(data):
        return dict(
            attempts=len(data) // 6,
            **{
                key: describe(
                    [
                        max(abs(float(r[key])) for r in data[i : i + 6])
                        for i in range(0, len(data), 6)
                    ]
                )
                for key in QUANTITIES
            },
        )

    return dict(
        first=aggregate(first),
        early=aggregate(initial),
        retry=aggregate([r for r in records if int(r["attempt"]) == 2]),
        by_axis_early={
            axis: {
                key: describe([abs(float(r[key])) for r in initial if r["axis"] == axis])
                for key in METRICS
            }
            for axis in AXES
        },
    )


def summary(name, rows):
    proof = s.evidence(name)
    path = OUT / s.checked_name(name)
    with (path / "handoff.csv").open("r", encoding="utf8", newline="") as stream:
        motion = handoffs(list(csv.DictReader(stream)))
    n = len(rows)
    completed = sum(r["completed"] for r in rows)
    full = sum(r["strict"] for r in rows)
    assert n == proof["n"] and completed == proof["completed"] and full == proof["full_cycle"]
    return dict(
        **proof,
        variant=read(path / "run.json")["args"]["variant"],
        handoff=motion,
        ci95=interval(completed, n),
        full_ci95=interval(full, n),
        first=sum(r["completed"] and r["scans"] == 1 for r in rows),
        retried=sum(r["scans"] == 2 for r in rows),
        recovered=sum(r["completed"] and r["scans"] == 2 for r in rows),
        no_search=sum(r["outcome"] == "no_search" for r in rows),
        failed_drop=sum(r["scans"] == 0 for r in rows),
        returned=sum(r["returned"] for r in rows),
        corrected=sum(r["calibrated"] for r in rows),
        lift=sum(r["lift"] for r in rows),
        carry=sum(r["carry_cycle"] for r in rows),
        forecast_count=sum(r["forecast_count"] for r in rows),
        search_distribution={
            str(k): dict(
                n=sum(r["first_views"] == k for r in rows),
                completed=sum(r["first_views"] == k and r["completed"] for r in rows),
            )
            for k in (3, 6, 9)
        },
        first_motion_s=describe(
            [r["first_predict"] / HZ for r in rows if r["first_predict"] is not None]
        ),
        physical_s=describe([r["elapsed_s"] for r in rows]),
        physical_with_reset_s=describe(
            [r["elapsed_s"] + (r["drop_ticks"] or 30) / HZ for r in rows]
        ),
        physical_success_s=describe([r["elapsed_s"] for r in rows if r["completed"]]),
        wall_per_episode_s=describe([r["wall_s"] for r in rows]),
    )


def table_rows(pair, a, b):
    for x, y in zip(a, b, strict=True):
        assert x["id"] == y["id"] and x["seed"] == y["seed"]
        yield dict(
            pair=pair,
            id=x["id"],
            seed=x["seed"],
            same_initial=x["initial"] == y["initial"],
            candidate_completed=x["completed"],
            reference_completed=y["completed"],
            candidate_full=x["strict"],
            reference_full=y["strict"],
            candidate_s=x["elapsed_s"],
            reference_s=y["elapsed_s"],
            candidate_motion_tick=x["first_predict"],
            reference_motion_tick=y["first_predict"],
            candidate_outcome=x["outcome"],
            reference_outcome=y["outcome"],
        )


def write_once(path, body):
    encoded = (body.rstrip() + "\n").encode("utf8")
    if path.exists():
        assert path.read_bytes() == encoded
    else:
        with path.open("xb") as f:
            f.write(encoded)


def print_time(summary):
    return "—" if not summary else f"{summary['mean']:.2f}"


def markdown(data):
    lines = [
        "# SmolVLA slots-1 с ранним поиском",
        "",
        f"По трём сериям разработки выбран вариант **{data['variant']}**. "
        "Вариант nine нужен для сравнения и в отборе не участвует.",
        "",
        "Время измерено в секундах движения при 30 Гц. До первой команды учтены обзор "
        "и переход на последнюю позицию. Учитываются только начатые подходы. Время цикла "
        "учитывает все старты, включая перезапуск поиска и возврат. Время сброса до старта "
        "и вычислительные задержки исключены. Они сохранены отдельно в results.json.",
        "",
        "| Серия | Цикл | Целиком | С удержанием | Повторы | Из них успешны | Виды 3 / 6 / 9 | До подхода | Цикл, с |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, r in data["groups"].items():
        counts = " / ".join(str(r["search_distribution"][str(n)]["n"]) for n in (3, 6, 9))
        lines.append(
            f"| {key} | {r['completed']}/{r['n']} | {r['full_cycle']} | {r['carry']} | "
            f"{r['retried']} | {r['recovered']} | {counts} | {print_time(r['first_motion_s'])} | "
            f"{print_time(r['physical_s'])} |"
        )
    lines.extend(
        [
            "",
            "Засчитанный цикл включает минимум шесть тактов двустороннего контакта на высоте "
            "свыше 20 мм, отпускание, стабильное пересечение фигурки с квадратом в последнюю секунду "
            "и возврат руки. В столбце удержания дополнительно требуется донести предмет до раскрытия "
            "без промежутка в три такта при отсутствии обеих сил.",
            "",
            "После сброса из произвольной ориентации одни и те же 128 случаев оцениваются "
            "при обычной камере и в режиме combined/strong. Суммарно это 512 физических прогонов "
            "на 384 разных стартах. Общая доля по 512 как независимым наблюдениям не рассчитывается.",
            "",
            "## Переход к первой команде",
            "",
            "Числа показывают максимумы по шести осям на первой попытке при трёх или шести видах. "
            "Скорость измерена разностью соседних команд или замеров за 1/30 с. Значения по осям и "
            "повторным попыткам находятся в handoff.csv каждой серии.",
            "",
            "| Серия | Ранние передачи | Шаг команды, ° | Изменение скорости, °/с | Пик задания, °/с | Пик измерений, °/с |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for key, r in data["groups"].items():
        hand = r["handoff"]["early"]
        vals = [
            "—" if not hand[k] else f"{hand[k]['max']:.3f}"
            for k in (
                "command_delta_deg",
                "command_dv_dps",
                "command_peak_dps",
                "measured_peak_dps",
            )
        ]
        lines.append(f"| {key} | {hand['attempts']} | " + " | ".join(vals) + " |")
    lines.extend(
        [
            "",
            "## Парные изменения",
            "",
            "Положительная разница времени означает более долгий цикл первого варианта. "
            "Для времени до подхода сопоставлены эпизоды, в которых оба начали движение к предмету.",
            "",
            "| Пара | Наблюдений | Битово одинаковый старт | Улучшения | Регрессии | Δ подход, с | Δ цикл, с |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for pair, r in data["pairs"].items():
        lines.append(
            f"| {pair} | {r['n']} | {r['same_initial']} | {r['completed']['gained']} | "
            f"{r['completed']['lost']} | {print_time(r['first_motion_delta_s'])} | "
            f"{print_time(r['cycle_delta_s'])} |"
        )
    return "\n".join(lines)


def report():
    assert read(s.PLAN) == s.protocol()
    s.freeze()
    evidence = {name: s.evidence(name) for name in s.GROUPS}
    rows = {name: read(OUT / s.checked_name(name) / "per-case.json") for name in s.GROUPS}
    groups = {name: summary(name, records) for name, records in rows.items()}
    assert all(groups[k]["audit"] == evidence[k]["audit"] for k in s.GROUPS)
    pairs = {}
    details = []
    for a, b in (
        ("dev-direct", "dev-nine"),
        ("dev-bridge", "dev-nine"),
        ("dev-direct", "dev-bridge"),
        ("shifted", "drop"),
    ):
        name = a + " − " + b
        pairs[name] = compare_rows(rows[a], rows[b])
        details.extend(table_rows(name, rows[a], rows[b]))
    sha = csv_file(FOLDER / "matches.csv", list(details[0]), details)
    result = dict(
        schema="slots-live-results-1",
        choice=digest(s.CHOICE),
        variant=s.chosen_variant(),
        groups=groups,
        pairs=pairs,
        csv=sha,
    )
    seal(FOLDER / "results.json", result)
    write_once(FOLDER / "results.md", markdown(result))
    for key, r in groups.items():
        print(
            "SLOTS_LIVE_RESULT",
            key,
            r["completed"],
            r["full_cycle"],
            r["carry"],
            r["n"],
            flush=True,
        )


def reference(name, cases, effects):
    """Читаем только совпадающий префикс после сверки контрольных сумм полной серии."""
    from src.simv4_appearance import sample

    folder = OUT / name
    meta = read(folder / "run.json")
    n = len(cases)
    assert meta["cases"][:n] == cases and fingerprint(meta["cases"]) == meta["hash"]
    key4 = name.startswith("ad-final-")
    agent = meta["args"]
    assert agent["attempts"] == 2
    if key4:
        assert agent["checkpoint"] == "key4" and agent["engine"] == "cal" and not agent["full_scan"]
        assert (
            agent["pulse"] == "none"
            and agent["level"] == "strong"
            and set(effects) == {agent["effect"]}
        )
        path = folder / "adaptive-rgb.json"
        assert read(path)["logs"] == digest(folder / "episodes.jsonl")
        info = dict(rgb=digest(path))
    else:
        assert agent["checkpoint"] == "slots-1" and set(effects) == {"clean"}
        assert agent["windows"] == 1 and agent["vision"] == "six"
        assert read(folder / "execution.json")["model"] == s.WEIGHTS
        path = folder / "checked.json"
        exact = read(folder / "exact-replay.json")
        assert (
            exact["exact"]
            and exact["original"] == digest(path)
            and exact["total"] == len(meta["cases"])
        )
        assert read(path)["rows"] == digest(folder / "episodes.jsonl")
        info = dict(rgb=digest(path), exact=digest(folder / "exact-replay.json"))
    assert read(path)["spec"] == digest(folder / "run.json")
    records = []
    with (folder / "episodes.jsonl").open(encoding="utf8") as source:
        for case, effect, line in zip(cases, effects, islice(source, n), strict=True):
            row = json.loads(line)
            assert row["id"] == case["id"]
            trace = folder / (case["id"] + ".npz")
            assert digest(trace) == row["track_sha256" if key4 else "track_sha"]
            expected = {} if effect == "clean" else sample(case["seed"], "strong", effect).as_dict()
            assert row.get("conditions", {}) == expected
            first = next(
                (
                    e["begin"]
                    for e in row.get("events", [])
                    if e.get("phase", e.get("name")) == ("align" if key4 else "predict")
                ),
                None,
            )
            records.append(
                dict(
                    seed=case["seed"],
                    id=case["id"],
                    initial=row["initial"],
                    completed=bool(row["success"] and row.get("returned")),
                    outcome=row["outcome"],
                    strict=bool(row["full"] and row.get("returned")),
                    returned=bool(row.get("returned")),
                    first_predict=first,
                    elapsed_s=row.get("total_steps", 0) / HZ,
                )
            )
    return info, records


def compare():
    result = read(FOLDER / "results.json")
    assert result["choice"] == digest(s.CHOICE)
    info, rows, pairs = {}, [], {}
    for key in s.TEST:
        assert s.evidence(key)["audit"] == result["groups"][key]["audit"]
        folder = OUT / s.checked_name(key)
        local = read(folder / "per-case.json")
        cases, effects = s.cases(s.options(key))
        for name in s.BASELINES[key]:
            info[name], records = reference(name, cases, effects)
            label = key + " − " + name
            pairs[label] = compare_rows(local, records)
            rows.extend(table_rows(label, local, records))
    h = csv_file(FOLDER / "baselines.csv", list(rows[0]), rows)
    seal(
        FOLDER / "baselines.json",
        dict(
            schema="slots-live-baselines-1",
            sources=info,
            results=digest(FOLDER / "results.json"),
            csv=h,
            pairs=pairs,
        ),
    )
    lines = [
        "# Сравнение с контрольными сериями",
        "",
        "Сначала указана ветка slots-live. Время подхода заканчивается на первой команде "
        "политики или в начале align у key4. Оно включает промежуточное движение руки у bridge. "
        "У пар с key4 разные контроллеры и длительность исполнения. У пар с slots-space "
        "сохраняется одна и та же сеть, меняется весь поиск, включая самокалибровку.",
        "",
        "| Пара | Совпало начальных состояний | Циклы | У контроля | Исправлено | Потеряно | Δ подход, с | Δ цикл, с |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, r in pairs.items():
        m = r["completed"]
        lines.append(
            f"| {name} | {r['same_initial']}/{r['n']} | {m['candidate']} | {m['reference']} | "
            f"{m['gained']} | {m['lost']} | {print_time(r['first_motion_delta_s'])} | "
            f"{print_time(r['cycle_delta_s'])} |"
        )
    write_once(FOLDER / "baselines.md", "\n".join(lines))
