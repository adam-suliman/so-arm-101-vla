"""Закрепляет список сцен по заранее заданным номерам. Не запускает симулятор и не загружает модель."""

from __future__ import annotations

import json
from pathlib import Path
from simv4_chunk_train import OUT, ROOT, sha, require, read
from simv4_chunk_extra import memory_check
from src.simv4_cases import EXP, SETUP, CELL, cases, fingerprint

PROTOCOL = EXP / "direct-protocol.json"
LISTING = EXP / "direct-case-list.json"
CHOICE = EXP / "direct-choice.json"
SIZES = dict(test=(900000, 128), comparison=(0, 24), selection=(700000, 24))


def build():
    protocol = read(PROTOCOL)
    require(
        protocol["schema"] == "direct-holdout-v1" and protocol["no_selection_by_test"], "Протокол"
    )
    used = set()
    data = {}
    for name, (first, n) in SIZES.items():
        config = protocol[name]
        require(
            config["split"] == "sector" and config["begin"] == first and config["count"] == n, name
        )
        rows = cases("sector", n, first)
        seeds = [row["seed"] for row in rows]
        require(seeds == list(range(config["seed_first"], config["seed_last"] + 1)), name)
        require(not set(seeds) & used, name)
        require(
            all(value < 53300000 or value >= 53700000 for value in seeds), "Пересечение с обучением"
        )
        used.update(seeds)
        data[name] = dict(case_sha256=fingerprint(rows), ids=[r["id"] for r in rows])
        if name == "test":
            data[name]["cases"] = rows
    sources = [
        "src/simv4_cases.py",
        "src/simv4_score.py",
        "src/rabbit_placement.py",
        "src/rabbit_sim.py",
        "scripts/simv4_run.py",
        "scripts/simv4_native.py",
        "configs/sim_workcell.json",
        "configs/sim_rabbit_vla_smooth.json",
        "configs/rabbit_search.json",
        "experiments/rabbit-sim-v4/hull.json",
    ]
    return dict(
        schema="direct-list-v1",
        protocol_sha256=sha(PROTOCOL),
        script_sha256=sha(Path(__file__)),
        sources={p: sha(ROOT / p) for p in sources},
        cell_sha256=fingerprint(CELL),
        setup_sha256=fingerprint(SETUP),
        splits=data,
    )


def verify():
    plan = build()
    require(plan == read(LISTING), "Изменился список начальных положений или его зависимости")
    return plan


def main():
    memory_check(2600)
    if LISTING.exists():
        plan = verify()
    else:
        require(not CHOICE.exists(), "Решение уже выбрано")
        require(not (OUT / "direct-final128").exists(), "Наблюдения уже были созданы")
        plan = build()
        with LISTING.open("x", encoding="utf8") as stream:
            json.dump(plan, stream, ensure_ascii=False, indent=2, allow_nan=False)
    print(
        "REGISTERED",
        sha(LISTING),
        {k: v["case_sha256"] for k, v in plan["splits"].items()},
        flush=True,
    )


if __name__ == "__main__":
    main()
