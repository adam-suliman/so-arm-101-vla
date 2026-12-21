"""Парный протокол SmolVLA. Один журнал поиска и один шум для двух адаптеров, все старты в знаменателе."""

from __future__ import annotations
from datetime import datetime, timezone
from collections import Counter
import argparse
import json
import math
import numpy as np
from simv4_chunk_train import ROOT, OUT, sha, read, require
from simv4_chunk_extra import memory_check
from simv4_sought_branch import (
    DEV,
    TEST,
    PARTS,
    PROTOCOL,
    SELECTION,
    EXPERIMENT,
    NOISE,
    adapter,
    assets,
    folder,
    read_trial,
)
from simv4_audit import interval
from src.simv4_cases import cases, fingerprint, save

PRIORITY = ("complete", "complete_full", "lift")
KEYS = ("contact", "lift", "release", "success", "full", "returned", "complete", "complete_full")
REPORT = PROTOCOL.parent / "sought-pair-result.json"


def store_new(path, record):
    with path.open("x", encoding="utf8") as stream:
        data = dict(
            registered_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"), **record
        )
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)


def audited(name):
    data = read_trial(name)
    proof = read(OUT / name / "audit.json")
    require(
        proof["result_sha256"] == data["result_sha256"]
        and proof["scan_sha256"] == data["search"]["scan_sha256"]
        and proof["weights_sha256"] == data["adapter"]["sha256"]
        and proof["hash"] == data["search"]["hash"]
        and proof["totals"] == data["totals"]
        and proof["audit_sha256"] == sha(ROOT / "scripts/simv4_sought_audit.py"),
        name,
    )
    if name not in PARTS:
        require(proof["branch_sha256"] == sha(ROOT / "scripts/simv4_sought_branch.py"), name)
    require(len(proof["episodes"]) == len(data["items"]), name)
    for e, r in zip(proof["episodes"], data["items"], strict=True):
        require(
            e["track_sha256"] == r["sha256"]
            and e["scan_sha256"] == r["scan_sha256"]
            and e["id"] == r["id"],
            name,
        )
    return data


def protocol(base):
    begin, count = PARTS[TEST]
    planned = cases("sector", count, begin)
    prior = PROTOCOL.parent / "sought-register.json"
    primary = read(prior)
    ids = [c["id"] for c in planned]
    require(
        base["name"] == DEV and base["totals"]["n"] == 24 and base["totals"]["complete"] == 22, DEV
    )
    require(
        not (set(ids) & (set(primary["test"]["ids"]) | set(primary["development"]["ids"]))),
        "Пересечение",
    )
    require(base["adapter"] == adapter("direct-brisk"), DEV)
    return dict(
        schema="sought-pair-plan-v1",
        primary_sha256=sha(prior),
        sources=assets(),
        dev=base["search"],
        baseline=base["adapter"],
        control_dev_sha256=base["result_sha256"],
        test=dict(
            run=TEST,
            split="sector",
            begin=begin,
            count=count,
            hash=fingerprint(planned),
            ids=ids,
            noise_first=NOISE + begin,
            noise_last=NOISE + begin + count - 1,
        ),
        branch=EXPERIMENT,
        priority=list(PRIORITY),
        minimum_complete=base["totals"]["complete"],
        tie="При равенстве альтернатив приоритет у первой перечисленной. Переход к тесту требует обоснования.",
        denominator="Все 128 сцен, включая неудачный поиск. Итоговый показатель complete учитывает возврат.",
        inputs="Один неизменный поиск и одинаковые суставы, изображения и шум непосредственно до SmolVLA.",
        analysis="Точный двусторонний тест Мак-Немара для complete. Остальные сравнения описательные.",
    )


def verify():
    old = read(PROTOCOL)
    old.pop("registered_utc")
    require(protocol(audited(DEV)) == old, "Протокол или контроль изменились")
    return old


def register():
    require(
        not any(p.exists() for p in (SELECTION, OUT / TEST, OUT / EXPERIMENT, REPORT)),
        "Проверка уже началась",
    )
    if not PROTOCOL.exists():
        store_new(PROTOCOL, protocol(audited(DEV)))
    spec = verify()
    print("PAIRED_READY", sha(PROTOCOL), spec["test"]["hash"], flush=True)
    return spec


def mcnemar(gained, lost):
    n = int(gained + lost)
    low = int(min(gained, lost))
    return min(1.0, float(2 * sum(math.comb(n, k) for k in range(low + 1)) / 2**n))


def metric(a, b, key):
    before = {r["id"] for r in a if r.get(key)}
    after = {r["id"] for r in b if r.get(key)}
    gain, loss = sorted(after - before), sorted(before - after)
    return dict(
        control=len(before),
        candidate=len(after),
        same_success=len(before & after),
        same_failure=len(a) - len(before | after),
        gained=gain,
        lost=loss,
        delta_pp=round(100 * (len(gain) - len(loss)) / len(a), 5),
        control_95_pct=interval(len(before), len(a)),
        candidate_95_pct=interval(len(after), len(a)),
        p_exact=mcnemar(len(gain), len(loss)),
    )


def paired(control, other):
    require(
        control["source"] == other["source"] == control["name"]
        and control["search"] == other["search"],
        "Разные поиски",
    )
    before, after = control["items"], other["items"]
    inputs = 0
    for j, (a, b) in enumerate(zip(before, after, strict=True)):
        if not j % 16:
            memory_check(1700)
        uid = a["id"]
        require(
            all(
                a[k] == b[k]
                for k in (
                    "id",
                    "scan_sha256",
                    "selected",
                    "scan_steps",
                    "confirmed",
                    "started",
                    "noise_seed",
                    "queries",
                    "replay",
                )
            ),
            uid,
        )
        require(
            a["replay"]["ok"] and max(a["replay"]["mae"]) == max(a["replay"]["q_error_deg"]) == 0.0,
            uid,
        )
        left = OUT / control["name"] / (uid + ".npz")
        right = OUT / other["name"] / (uid + ".npz")
        require(sha(left) == a["sha256"] and sha(right) == b["sha256"], uid)
        with np.load(left, allow_pickle=False) as x, np.load(right, allow_pickle=False) as y:
            for key in ("initial", "scan_track", "scan_commands"):
                require(np.array_equal(x[key], y[key]), "Расхождение стартовой физики " + uid)
            if a["started"]:
                require(
                    np.array_equal(x["q"][0], y["q"][0])
                    and x["rgb_sha256"][0] == y["rgb_sha256"][0],
                    uid,
                )
                require(a["noise_seed"] == NOISE + control["search"]["begin"] + j, uid)
                inputs += 1
    matrix = Counter(f"{a['outcome']} -> {b['outcome']}" for a, b in zip(before, after))
    return dict(
        control=control["name"],
        candidate=other["name"],
        adapter=other["adapter"],
        shared_search=control["search"],
        control_result_sha256=control["result_sha256"],
        candidate_result_sha256=other["result_sha256"],
        pairs=len(before),
        identical_policy_inputs=inputs,
        outcomes=dict(matrix),
        metrics={k: metric(before, after, k) for k in KEYS},
    )


def order(result):
    return tuple(result["metrics"][k]["candidate"] for k in PRIORITY)


def inspect(runs):
    spec = verify()
    require(
        len(set(runs)) == len(runs) and len(runs) > 0, "Одна или несколько уникальных альтернатив"
    )
    control = audited(DEV)
    comparisons = []
    for name in runs:
        folder(name)
        other = audited(name)
        require(
            other["source"] == DEV and other["adapter"]["sha256"] != control["adapter"]["sha256"],
            name,
        )
        result = paired(control, other)
        comparisons.append(result)
        print("PAIRED", name, result["metrics"]["complete"], flush=True)
    require(
        len({c["adapter"]["sha256"] for c in comparisons}) == len(runs), "Две копии одного адаптера"
    )
    best = max(comparisons, key=order)
    eligible = best["metrics"]["complete"]["candidate"] >= spec["minimum_complete"]
    return dict(
        schema="sought-pair-choice-v1",
        protocol_sha256=sha(PROTOCOL),
        runs=runs,
        comparisons=comparisons,
        selected=best["adapter"],
        run=best["candidate"],
        source=DEV,
        test_source=TEST,
        eligible=eligible,
        criterion=list(PRIORITY),
    )


def select(names, reason):
    require(not (OUT / TEST).exists() and not (OUT / EXPERIMENT).exists(), "Тест уже начался")
    require(not SELECTION.exists(), "Выбор уже зафиксирован")
    record = inspect(names)
    require(
        record["eligible"],
        "По числу полных циклов лучший кандидат уступает контролю. Тест остаётся закрытым.",
    )
    require(
        isinstance(reason, str) and len(reason.strip()) >= 8,
        "Укажите обоснование для новой парной проверки",
    )
    store_new(SELECTION, dict(**record, reason=reason.strip(), paired_test=True))
    print("SELECTED", record["run"], record["selected"]["checkpoint"], sha(SELECTION), flush=True)


def locked():
    decision = read(SELECTION)
    replay = inspect(decision["runs"])
    require(
        all(decision[k] == v for k, v in replay.items())
        and decision["eligible"]
        and decision["paired_test"],
        "Изменились результаты разработки",
    )
    return decision


def final():
    choice = locked()
    control = audited(TEST)
    candidate = audited(EXPERIMENT)
    require(candidate["adapter"] == choice["selected"], EXPERIMENT)
    require(control["search"]["hash"] == read(PROTOCOL)["test"]["hash"], TEST)
    report = dict(
        schema="sought-pair-result-v1",
        protocol_sha256=sha(PROTOCOL),
        choice_sha256=sha(SELECTION),
        comparison=paired(control, candidate),
    )
    if REPORT.exists():
        require(read(REPORT) == report, "Изменилось парное сравнение")
    else:
        save(REPORT, report)
    print("PAIR_TEST", report["comparison"]["metrics"]["complete"], sha(REPORT), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    m = p.add_mutually_exclusive_group(required=True)
    m.add_argument("--register", action="store_true")
    m.add_argument("--verify", action="store_true")
    m.add_argument("--runs", nargs="+")
    m.add_argument("--final", action="store_true")
    p.add_argument("--seal", action="store_true")
    p.add_argument("--reason")
    a = p.parse_args()
    if a.seal and not a.runs:
        p.error("С --seal перечислите все альтернативы через --runs")
    memory_check(2400)
    if a.register:
        register()
    elif a.verify:
        spec = verify()
        print("SHARED", sha(PROTOCOL), spec["test"]["hash"], flush=True)
        if SELECTION.exists():
            print("LOCKED", locked()["selected"], flush=True)
    elif a.final:
        final()
    elif a.seal:
        select(a.runs, a.reason)
    else:
        result = inspect(a.runs)
        for c in result["comparisons"]:
            save(folder(c["candidate"]) / "paired-dev.json", c)
        print("DEV", result["run"], "eligible", result["eligible"], flush=True)


if __name__ == "__main__":
    main()
