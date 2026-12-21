"""Фиксация интегрированного теста после разработки. До регистрации не создаются наблюдения теста."""

from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from simv4_chunk_train import ROOT, sha, read, require
from simv4_chunk_extra import memory_check
from src.simv4_cases import EXP, cases, fingerprint, HZ, SETUP, CELL
from simv4_sought_env import directory, sources
from simv4_sought_core import ATTEMPTS, GATE, CYCLE, STEP, FRAMES
from simv4_sought_vision import digest
from simv4_sought_run import (
    choice,
    CHOICE,
    NOISE,
    MAX_HOME_ERROR_DEG,
    MAX_REPLAY_DEG,
    MAX_REPLAY_MAE,
)

FILE = EXP / "sought-register.json"
DEV = 730000, 24
TEST = 740000, 128
METHOD = "yolo"


def segment(name, span):
    start, count = span
    data = cases("sector", count, start)
    ids = [row["id"] for row in data]
    seeds = [row["seed"] for row in data]
    require(seeds == list(range(53000000 + start, 53000000 + start + count)), name)
    require(720000 <= start and start + count < 800000, name)
    return dict(
        run=name,
        split="sector",
        begin=start,
        count=count,
        hash=fingerprint(data),
        seed_first=seeds[0],
        seed_last=seeds[-1],
        noise_first=NOISE + start,
        noise_last=NOISE + start + count - 1,
        ids=ids,
    )


def measured(plan, assets):
    path = directory(plan["run"])
    spec = read(path / "run.json")
    audit = read(path / "audit.json")
    result = read(path / "result.json")
    require(all(plan[k] == spec[k] for k in ("split", "begin", "count", "hash", "run")), path.name)
    require(
        spec["sources"] == assets and spec["vision"] == METHOD and spec["choice_sha256"] == CHOICE,
        path.name,
    )
    require(audit["audit_sha256"] == sha(ROOT / "scripts/simv4_sought_audit.py"), path.name)
    require(
        audit["result_sha256"] == sha(path / "result.json")
        and audit["scan_sha256"] == sha(path / "scan/result.json")
        and audit["hash"] == plan["hash"]
        and audit["weights_sha256"] == spec["chosen"]["sha256"],
        path.name,
    )
    require(
        sha(path / "run.json") == result["header_sha256"]
        and sha(path / "episodes.jsonl") == result["journal_sha256"],
        path.name,
    )
    require(plan["ids"] == [r["id"] for r in audit["episodes"]], path.name)
    require(all(result[k] == v for k, v in audit["totals"].items()), path.name)
    return dict(
        scan_sha256=audit["scan_sha256"],
        result_sha256=audit["result_sha256"],
        weights_sha256=audit["weights_sha256"],
        totals=audit["totals"],
    )


def build(dev, test):
    calibration = segment(dev, DEV)
    frozen = segment(test, TEST)
    require(not set(calibration["ids"]) & set(frozen["ids"]), "Пересечение выборок")
    assets = sources(METHOD, play=True)
    checkpoints = choice()
    return dict(
        schema="sought-prelock-v1",
        development=calibration,
        test=frozen,
        development_results=measured(calibration, assets),
        checkpoint=checkpoints,
        choice_sha256=CHOICE,
        method=METHOD,
        vision_sha256=digest(METHOD),
        hz=HZ,
        cycle=CYCLE,
        stride=STEP,
        camera_bank_size=32,
        scan_frames=9,
        confirmation_frames=FRAMES,
        candidates=ATTEMPTS,
        gate=GATE,
        sources=assets,
        register_sha256=sha(Path(__file__)),
        audit_sha256=sha(ROOT / "scripts/simv4_sought_audit.py"),
        cell_sha256=fingerprint(CELL),
        setup_sha256=fingerprint(SETUP),
        process="9 physical views. YOLO26s confirmation with multiview RGB. Reposition, confirm ROI. Native SmolVLA 50x6. Return.",
        frozen_inputs=["wrist RGB", "q6", "fixed language instruction"],
        replay_limits=dict(max_rgb_mae_exclusive=MAX_REPLAY_MAE, max_deg_exclusive=MAX_REPLAY_DEG),
        primary="complete",
        secondary=[
            "confirmed",
            "contact",
            "lift",
            "release",
            "success",
            "full",
            "returned",
            "complete_full",
        ],
        criterion="Pre-return released and stable overlap, no new finger contact during exit, stable overlap at home with measured joints returned.",
        desired_fraction=0.9,
        return_error_deg=MAX_HOME_ERROR_DEG,
        denominator="All 128 scenes, including search failures and replay mismatches.",
        target="Fixed 80 mm white square, calibrated sector",
        extras="No reselection or exclusion based on outcomes.",
        video=dict(
            ids=frozen["ids"][:3],
            cameras=["side", "wrist"],
            sequence="first three, no selection by result",
        ),
    )


def register(dev, test):
    if FILE.exists():
        raise ValueError("Уже зарегистрировано. Проверка доступна через --verify")
    if directory(test).exists():
        raise ValueError("Тест уже начат")
    record = build(dev, test)
    with FILE.open("x", encoding="utf8") as stream:
        payload = dict(
            timestamp_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"), **record
        )
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
    return record


def verify():
    spec = read(FILE)
    del spec["timestamp_utc"]
    require(spec == build(spec["development"]["run"], spec["test"]["run"]), "Изменился протокол")
    return spec


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dev", default="sought-yolo-dev24")
    p.add_argument("--test", default="sought-yolo-final128")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--result", action="store_true")
    a = p.parse_args()
    memory_check(2400)
    spec = verify() if a.verify or a.result else register(a.dev, a.test)
    print(
        "REGISTERED", sha(FILE), "test", spec["test"]["hash"], "method", spec["method"], flush=True
    )
    if a.result:
        print("HOLDOUT", measured(spec["test"], spec["sources"]), flush=True)


if __name__ == "__main__":
    main()
