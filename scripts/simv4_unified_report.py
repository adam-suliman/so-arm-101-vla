"""Независимые знаменатели для укладки, падения, перезахвата и подтверждённого переноса."""

from __future__ import annotations

from collections import Counter

import simv4_unified_spec as s
from simv4_unified_audit import aggregate, csv_file, LOSS_KEYS
from simv4_audit import interval


LABELS = {
    "field": "Вся площадь",
    "goal-edge": "Квадрат у края",
    "rabbit-edge": "Фигурка у края",
    "shifted": "Сброс и сдвиг камеры",
    "transfer": "Срыв при переносе",
    "late": "Срыв на спуске",
}
KEYS = (
    "contact",
    "lift",
    "release",
    "settled",
    "returned",
    "completed",
    "strict",
    "held_to_release",
    "carry_cycle",
    "forecast_count",
    "first_handoff_ticks",
    "total_ticks",
    "drop_ticks",
    "extra_detections",
    "adjusted_goals",
)


def ratio(k, n):
    assert 0 <= k <= n
    return dict(k=k, n=n, percent=round(k * 100 / n, 3) if n else None, ci95=interval(k, n))


def fmt(values):
    if not values["n"]:
        return "—"
    return f"{values['k']}/{values['n']} ({values['percent']:.1f} %)"


def group_data(rows):
    assert rows and len(rows) == len({row["seed"] for row in rows})
    total = len(rows)
    counts = {key: sum(int(r[key]) for r in rows) for key in KEYS}
    metric = aggregate(rows)
    counts.update(
        n=total,
        outcomes=dict(Counter(r["outcome"] for r in rows)),
        first_success=sum(r["completed"] and r["scans"] == 1 for r in rows),
        retried=sum(r["scans"] == 2 for r in rows),
        retry_success=sum(r["completed"] and r["scans"] == 2 for r in rows),
        first_views={str(n): sum(r["first_views"] == n for r in rows) for n in (3, 6, 9)},
        unstarted=sum(r["scans"] == 0 for r in rows),
    )
    assert counts["first_success"] + counts["retry_success"] == counts["completed"]
    assert counts["strict"] <= counts["completed"] <= counts["returned"] <= total
    return dict(
        **counts,
        loss=metric,
        completion_rate=ratio(counts["completed"], total),
        full_rate=ratio(counts["strict"], total),
        carry_rate=ratio(counts["carry_cycle"], total),
        recovery_per_assigned=ratio(metric["recovered"], metric["assigned"]),
        recovery_per_fall=ratio(metric["recovered"], metric["fallen"]),
        second_lift_per_fall=ratio(metric["lifted_again"], metric["fallen"]),
    )


def markdown(content):
    clusters = content["groups"]
    lines = [
        "# SmolVLA на 640 новых расстановках",
        "",
        f"Модель slots-4, локализация {content['localization']}, передача {content['variant']}. "
        "Десять пробных стартов в расчёты не входят. Для каждой группы заново исполнены "
        "все применённые команды в PhysX с побитной проверкой 21 измеренного канала.",
        "",
        "## Цикл с возвратом",
        "",
        "| Условия | Пересечение | Целиком | С удержанием | Повторы | Возврат |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for group, title in LABELS.items():
        r = clusters[group]
        lines.append(
            f"| {title} | {fmt(r['completion_rate'])} | {fmt(r['full_rate'])} | "
            f"{fmt(r['carry_rate'])} | {r['retried']} | {r['returned']} |"
        )
    lines.extend(
        [
            "",
            "Оценивается последняя попытка. После повторного поиска требуется новый подъём "
            "двумя пальцами. В знаменателе остаются пропуски детектора и неустойчивые старты. "
            "В столбце с удержанием дополнительно проверяется непрерывность контакта до штатного "
            "открытия. В JSON сохранены интервалы Уилсона 95 % для каждой группы.",
            "",
            "## Принудительное раскрытие",
            "",
            "| Условия | Назначено | Применено | Отрыв до 340 | Падений >20 мм | Обзоров после падения | "
            "Новых подъёмов | Удержаний до открытия | Цепочка от назначений | Цепочка от падений |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for group in ("transfer", "late"):
        r = clusters[group]
        x = r["loss"]
        lines.append(
            f"| {LABELS[group]} | {x['assigned']} | {x['injected']} | {x['early_release']} | "
            f"{x['fallen']} | {x['rescanned']} | {x['lifted_again']} | {x['held_again']} | "
            f"{fmt(r['recovery_per_assigned'])} | {fmt(r['recovery_per_fall'])} |"
        )
    lines.extend(
        [
            "",
            "| Успешные цепочки | Повтор уже над квадратом | Повтор вне квадрата |",
            "|---|---:|---:|",
        ]
    )
    for group in ("transfer", "late"):
        x = clusters[group]["loss"]
        lines.append(
            f"| {LABELS[group]} | {x['recovered_on_square']} | {x['recovered_from_outside']} |"
        )
    lines.extend(
        [
            "",
            "Положение перед повтором определяется по пересечению проекции с квадратом "
            "на последнем такте обзора, до первого действия второго захвата. "
            "Отрыв до 340-го такта включительно проверен по обеим силам после первого "
            "подтверждённого подъёма. Для цепочки нужны физическое падение после вмешательства, "
            "новый обзор, повторный двусторонний подъём, удержание до отпускания, устойчивая "
            "укладка и возврат. Если подтверждённых падений нет, доля от падений не определена.",
            "",
            "## Поиск и передача",
            "",
            "| Условия | 3 вида | 6 видов | 9 видов | Без старта | Прогнозов 50 × 6 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for group, title in LABELS.items():
        r = clusters[group]
        views = r["first_views"]
        lines.append(
            f"| {title} | {views['3']} | {views['6']} | {views['9']} | {r['unstarted']} | "
            f"{r['forecast_count']} |"
        )
    return "\n".join(lines) + "\n"


def report():
    variant, localization = s.chosen()
    assert s.read(s.PLAN) == s.protocol()
    proofs, clusters, table = {}, {}, []
    for name in s.TEST:
        proofs[name] = s.evidence(name)
        folder = s.OUT / s.checked_name(name)
        checked = s.read(folder / "checked.json")
        episodes = s.read(folder / "per-case.json")
        assert [r["seed"] for r in episodes] == [
            r["seed"] for r in s.read(folder / "run.json")["cases"]
        ]
        for n, item in enumerate(episodes):
            table.append(
                dict(
                    group=name,
                    index=n,
                    id=item["id"],
                    seed=item["seed"],
                    outcome=item["outcome"],
                    phase=item["loss"]["phase"],
                    scans=item["scans"],
                    first_views=item["first_views"],
                    retry_at=item["loss"]["retry_at"],
                    **{key: item[key] for key in KEYS},
                    **{key: item["loss"][key] for key in LOSS_KEYS},
                )
            )
        r = group_data(episodes)
        assert checked["completed"] == r["completed"] and checked["full_cycle"] == r["strict"]
        assert checked["carry_cycle"] == r["carry_cycle"] and checked["loss"] == r["loss"]
        assert r["n"] == proofs[name]["n"] and r["first_views"] == checked["first_views"]
        clusters[name] = r
    assert len(table) == len({r["seed"] for r in table}) == 640
    csv = csv_file(s.FOLDER / "cases.csv", tuple(table[0]), table)
    result = dict(
        schema="unified-report-1",
        plan=s.digest(s.PLAN),
        lock=s.digest(s.CHOICE),
        model=s.WEIGHTS,
        variant=variant,
        localization=localization,
        cases=csv,
        proofs=proofs,
        groups=clusters,
    )
    s.seal(s.FOLDER / "results.json", result)
    path, data = s.FOLDER / "results.md", markdown(result).encode("utf8")
    if path.exists():
        assert path.read_bytes() == data
    else:
        with path.open("xb") as stream:
            stream.write(data)
    print("UNIFIED_REPORT", path, flush=True)
    return result
