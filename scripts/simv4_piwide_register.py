"""Два рубежа эксперимента. Сначала план сравнения, затем фиксация после разработки."""

from __future__ import annotations
from datetime import datetime, timezone
import argparse
import simv4_piwide_base as b
from simv4_piwide_base import need, sha, read
from simv4_piwide_audit import ARMS, result_proof
from simv4_piwide_data import clean_range
from simv4_piwide_sim import dependencies
from simv4_piwide_cache import verified
from simv4_piwide_fit import fit_proof

PLAN = b.EXP / "study.json"


def date():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def study():
    training = read(b.source("train") / "index.json")
    control = read(b.OUT / "geometry/fit.json")
    need(
        len(training["rows"]) == 256
        and training["cohort"] == "4122d79b3c8f731220727ecbd4fb1b3f5621ab1677823ab7d3664664d69f92f0"
    )
    need(training["teacher_sha256"] == sha(b.OUT / "train/teacher.npz"))
    need(
        control["sha256"] == sha(b.OUT / "geometry/model.npz")
        and control["train_sha256"] == sha(b.source("train") / "index.json")
    )
    return dict(
        schema="piwide-study-v1",
        arms=list(ARMS),
        task=b.ORIGINAL_TASK,
        primary="success",
        secondary="full",
        first=(
            "Расположение фигурки и квадрата определяет выбранный yolo-gpu-retry-aim один раз. "
            "На входе двух политик и key4 по паре выбранных кадров, суставы и вычисленные признаки. "
            "Все получают одинаковую скриптовую интерполяцию восьми поз в PhysX."
        ),
        models={k: dict(weights=v[2], cpu_fp32=verified(k)) for k, v in b.MODELS.items()},
        reference=dict(
            tag=b.KEY,
            search=b.VISION,
            protocol=sha(b.SELECTION),
            weights=b.selection()["policy_sha256"],
            train_count=9272,
        ),
        controls=dict(
            geometry=control["sha256"],
            blind="Подстановка K/V первой пары обучения по ролям. "
            "Заменяется весь VLM-контекст. У π0.5 он включает также текстовые токены состояния.",
        ),
        training=dict(
            n=len(training["rows"]),
            counts=training["counts"],
            sha256=sha(b.source("train") / "index.json"),
            listed_seeds=training["cohort"],
            teacher=training["teacher_sha256"],
        ),
        variables=(
            "Весь чёрный коврик, произвольный поворот на столе, цель перемещается по рабочему полю. "
            "Ограничения габаритов на старте и расстояния между центрами определены в wide_cases."
        ),
        pilot=b.split("pilot"),
        dev=b.split("dev"),
        test=dict(split="test_anywhere", begin=b.BEGIN, count=128),
        exclusion="Все сцены остаются в знаменателе, включая недетектированные и недостижимые.",
        assessment=(
            "Состояния до и после обзора должны полностью совпасть. "
            "Оба классификатора исхода пересчитываются по всем тактам физического движения."
        ),
        adaptation=(
            "Исходный action expert заморожен. Один момент t=1 и четыре действия на роль. "
            "Обучаются проекции и малый адаптер. Данные разработки не участвуют в градиенте."
        ),
        selection=(
            "Показывать все шесть вариантов, в том числе контроли. Из двух π для основного сравнения "
            "выбрать на разработке больше переносов с пересечением, затем больше полных переносов, "
            "затем больше фактических подъёмов. При полном совпадении π0 с меньшим числом параметров."
        ),
        statistics="Парное сравнение по одинаковым входам. Интервалы Уилсона 95% и точный тест Мак-Немара.",
    )


def make_plan():
    need(
        not PLAN.exists()
        and not b.LOCK.exists()
        and not (b.OUT / "dev").exists()
        and not (b.OUT / "test").exists(),
        "План требуется до первого наблюдения разработки",
    )
    record = study()
    collision = clean_range()
    b.save(PLAN, dict(**record, registered_utc=date(), coverage=collision))
    return validate_study()


def validate_study():
    record = read(PLAN)
    need(all(record[k] == v for k, v in study().items()), "Изменился план")
    return record


def sources():
    return {
        p.name: sha(p)
        for p in sorted((b.ROOT / "scripts").glob("simv4_piwide*.py"))
        if p.stem not in ("simv4_piwide_report", "simv4_piwide_tests", "simv4_piwide_batch")
    }


def freeze():
    from src.simv4_cases import cases, fingerprint

    planned = validate_study()
    need(
        not b.LOCK.exists() and not (b.OUT / "test").exists(), "Зафиксировать можно только до теста"
    )
    audits = {}
    for v in ARMS:
        proof, rows = result_proof("dev", v)
        need(proof["verified"] == 64)
        audits[v] = proof
    need(len({r["scene_sha256"] for r in audits.values()}) == 1)
    need(len({r["input_sha256"] for r in audits.values()}) == 1)
    fits = {v: fit_proof(v)[1]["adapter_sha256"] for v in b.MODELS}

    def rank(v):
        metrics = audits[v]["metrics"]
        return tuple(metrics[k] for k in ("success", "full", "lift")) + (v == "pi0",)

    selected = max(("pi0", "pi05"), key=rank)
    new = cases("test_anywhere", 128, b.BEGIN)
    prior = cases("dev_anywhere", 64, b.BEGIN)
    learning = read(b.source("train") / "index.json")["rows"]
    need(not set(q["seed"] for q in new) & set(q["seed"] for q in prior + learning))
    need(not set(q["seed"] for q in prior) & set(q["seed"] for q in learning))
    b.save(
        b.LOCK,
        dict(
            schema="piwide-holdout-v1",
            registered_utc=date(),
            study_sha256=sha(PLAN),
            selected=selected,
            sources=sources(),
            environment=dependencies(),
            models=fits,
            development=audits,
            holdout_sha256=fingerprint(new),
            ids=[q["id"] for q in new],
            paired_runs=planned["arms"],
        ),
    )
    return verify()


def verify():
    from src.simv4_cases import cases, fingerprint

    validate_study()
    record = read(b.LOCK)
    need(
        record["study_sha256"] == sha(PLAN)
        and record["sources"] == sources()
        and record["environment"] == dependencies(),
        "Сменилось окружение",
    )
    need(record["models"] == {v: fit_proof(v)[1]["adapter_sha256"] for v in b.MODELS})
    new = cases("test_anywhere", 128, b.BEGIN)
    need(record["holdout_sha256"] == fingerprint(new) and record["ids"] == [q["id"] for q in new])
    for variant in ARMS:
        result, _ = result_proof("dev", variant)
        need(record["development"][variant] == result, variant)
    return record


def conclusion():
    record = verify()
    result = read(b.OUT / "test/comparison.json")
    need(result["n"] == 128 and result["stage"] == "test")
    for variant in ARMS:
        proof, rows = result_proof("test", variant)
        need(result["arms"][variant] == proof)
        need(proof["scene_sha256"] == record["holdout_sha256"])
        need([q["id"] for q in rows] == record["ids"])
    return dict(
        selected=record["selected"],
        primary_effect=result["paired"]["key4_to_" + record["selected"]]["success"],
        metrics={v: result["arms"][v]["metrics"] for v in ARMS},
        comparison=sha(b.OUT / "test/comparison.json"),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("plan", "check", "lock", "verify", "result"))
    a = p.parse_args()
    b.light()
    result = dict(
        plan=make_plan, check=validate_study, lock=freeze, verify=verify, result=conclusion
    )[a.action]()
    print(
        "PIWIDE_PROTOCOL",
        a.action,
        "study",
        sha(PLAN),
        "lock",
        sha(b.LOCK) if b.LOCK.exists() else None,
        "selected",
        result.get("selected"),
        b.light(),
        flush=True,
    )
    if a.action == "result":
        print("PIWIDE_FINAL", result, flush=True)
