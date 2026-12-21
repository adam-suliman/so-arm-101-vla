"""Регистрация замороженной серии до получения первого физического наблюдения 820000–820127."""

from datetime import datetime, timezone
import argparse
import json
from pathlib import Path
from simv4_chunk_extra import memory_check
from simv4_chunk_train import OUT, sha, read
from simv4_sought_retry import (
    DEV,
    PRIMARY,
    FINAL,
    FINAL_BEGIN,
    FINAL_COUNT,
    LOCK,
    need,
    choice,
    sources,
    load_review,
    validate_registration,
)
from simv4_sought_retry_core import RULE, NOISE
from simv4_sought_run import NOISE as BASE_NOISE
from src.simv4_cases import cases, fingerprint


def proof(name):
    d = OUT / name
    item = read(d / "audit.json")
    need(
        item["script_sha256"] == sha(Path(__file__).with_name("simv4_sought_retry_audit.py")), name
    )
    need(item["result_sha256"] == sha(d / "result.json"), name)
    data, out, h, review = load_review(name)
    need(
        name == out.name
        and item["source_sha256"] == data.identity["result_sha256"]
        and item["totals"]["n"] == len(review) == len(item["episodes"]),
        name,
    )
    need(h["sources"] == sources(), name)
    return item, h


def plan(dev):
    data, header = proof(dev)
    need(header["base"]["name"] == DEV and not header["pilot"] and data["totals"]["n"] == 24, dev)
    need(data["totals"]["after"] >= data["totals"]["before"], "Ухудшение на разработке")
    cohort = cases("sector", FINAL_COUNT, FINAL_BEGIN)
    ids = [c["id"] for c in cohort]
    need(not set(ids) & set(header["ids"]), "Нарушено разделение выборок")
    return dict(
        schema="sought-retry-protocol-v1",
        model=choice(),
        gate=RULE,
        sources=sources(),
        dev=dict(
            name=dev, result_sha256=data["result_sha256"], totals=data["totals"], ids=header["ids"]
        ),
        diagnostic="Серии 720000, 730000 и 740000 используются только для разработки или диагностики.",
        test=dict(
            initial=PRIMARY,
            retry=FINAL,
            split="sector",
            begin=FINAL_BEGIN,
            count=FINAL_COUNT,
            hash=fingerprint(cohort),
            ids=ids,
            initial_noise=BASE_NOISE,
            retry_noise=NOISE,
        ),
        uniform="Одна функция judge получает только измеренные шесть суставов и шесть уставок на всех стартах.",
        comparison="Парное сравнение до и после одного решения о повторе. Все 128 стартов включая отказы поиска.",
        primary="after",
        secondary=["before", "before_full", "after_full", "matrix", "home"],
        scoring="Оценка по методу complete, отпускание при уходе само по себе не приносит нового успеха.",
        visual="Первый восстановленный провал по номеру. Если восстановления нет, первый повтор или первая сцена.",
        selection="Поиск и прямая политика закреплены заранее. Проверка не используется для изменения решения.",
    )


def verify():
    record = validate_registration()
    old = dict(record)
    del old["registered_utc"]
    need(plan(record["dev"]["name"]) == old, "Изменилась регистрация")
    return record


def register(dev):
    need(
        not LOCK.exists() and not (OUT / PRIMARY).exists() and not (OUT / FINAL).exists(),
        "Регистрация закрыта после создания первого тестового опыта",
    )
    record = plan(dev)
    with LOCK.open("x", encoding="utf8") as f:
        json.dump(
            dict(registered_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"), **record),
            f,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
    return verify()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    m = p.add_mutually_exclusive_group(required=True)
    m.add_argument("--dev", help="Зафиксировать правила по завершённым 24 эпизодам разработки")
    m.add_argument("--verify", action="store_true")
    m.add_argument("--result", action="store_true")
    args = p.parse_args()
    memory_check(2700)
    record = register(args.dev) if args.dev else verify()
    print("RETRY_REGISTERED", sha(LOCK), record["test"]["hash"], flush=True)
    if args.result:
        result, head = proof(FINAL)
        need(
            head["base"]["hash"] == record["test"]["hash"] and head["ids"] == record["test"]["ids"],
            FINAL,
        )
        print(
            "RETRY_HOLDOUT", result["totals"], result["delta_pp"], result["mcnemar_p"], flush=True
        )


if __name__ == "__main__":
    main()
