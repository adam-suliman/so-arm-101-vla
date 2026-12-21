"""Исключительно PhysX. Падение в первом переносе и штатное решение SmolVLA о второй попытке."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
import traceback
from types import SimpleNamespace

from simv4_budget import ROOT, OUT, check, kit

sys.path.insert(0, str(ROOT))
if "--kit" not in sys.argv:
    sys.path.append(str(ROOT / ".cache/simv4-extra"))


import simv4_horizon_run as base
import simv4_slots_run as slots
import simv4_slots_slip_protocol as study
from simv4_slots_slip_core import SlipEnvironment, bits, need, recorded
from simv4_slots_slip_physical import physical_review
from src.simv4_manifest import digest


def parent(stage):
    check(6600, 4460, 1520 + study.SPLITS["dev" if stage == "dev" else "test"][1] * 3, commit=6400)
    options = study.settings(stage)
    a = SimpleNamespace(**options)
    dest = OUT / a.run
    need(not dest.exists(), f"Серия уже существует {dest}")
    need(
        "SIMV4_PIPE" not in os.environ and "SIMV4_NONCE" not in os.environ,
        "Нужен независимый процесс политики",
    )
    manifest = slots.dependency_set()
    deps = base.dependencies(a)
    signature = study.signature(options)
    meta = base.read(OUT / a.checkpoint / "info.json")
    need(meta["schema"] == "simv4-slots-1", "Ожидается модель slots")
    for src, sha in meta["sources"].items():
        if src in manifest:
            need(manifest[src] == sha, src)
    # Этот импорт остаётся только в основном процессе с GPU.
    from simv4_slots_model import Wrist

    network = slots.Ensemble(Wrist(a.checkpoint), a)
    server = base.Stream(network, a.checkpoint)
    try:
        check(3410, 1220, 1050, commit=2110)
        os.environ.update(SIMV4_PIPE=server.path, SIMV4_NONCE=server.auth.hex())
        rc = kit(Path(__file__).resolve(), ["--test-six" if stage == "six" else "--" + stage])
        need(
            not rc and not server.errors and (dest / "result.json").exists(),
            (rc, server.errors, a.run, server.calls),
        )
        need(base.read(dest / "result.json")["query_count"] == server.calls, "Число запросов")
        need(
            base.read(dest / "run.json")["files"] == deps and slots.dependency_set() == manifest,
            "Изменились зависимости при исполнении",
        )
        study.seal(
            dest / "mixture.json",
            dict(
                args=options,
                files=slots.hashes(),
                calls=server.calls,
                result=digest(dest / "result.json"),
                command=sys.argv[1:],
            ),
        )
        study.seal(
            dest / "slots.json",
            dict(
                schema="slots-rollout-v1",
                files=manifest,
                mixture=digest(dest / "mixture.json"),
                clock=meta["args"]["clock"],
                hint=meta["args"]["hint"],
                denoise=meta["args"]["denoise"],
            ),
        )
        evidence = study.evidence(stage, options)
        need(evidence["signature"] == signature, "Смена сигнатуры во время серии")
        study.seal(dest / "slip.json", evidence)
        print(
            "SLIP_LOGGED", a.run, "episodes", a.count, "forecasts+scans", server.calls, flush=True
        )
    finally:
        os.environ.pop("SIMV4_PIPE", None)
        os.environ.pop("SIMV4_NONCE", None)
        server.close()


def series(sim, stage):
    cfg = study.settings(stage)
    a = study.kit_args(cfg)
    # Единственное изменение штатного исполнения — выход виртуального привода.
    scan, _ = base.scan_motion(base.stations())
    env = SlipEnvironment(sim, OUT / a.run, scan)
    base.run(env, a)
    env.flush()
    need(env.index == a.count, "Число журналов привода")


def in_kit(stage=None, replay_name=None):
    from simv4_physx import Sim, boot

    app = boot()
    try:
        sim = Sim()
        try:
            if replay_name is not None:
                physical_review(sim, OUT / replay_name)
            else:
                series(sim, stage)
        finally:
            sim.close()
    except BaseException:
        print("SLIP_KIT_ERROR", traceback.format_exc(), flush=True)
        raise
    finally:
        app.shutdown()


def verified_result(name):
    study.verify_run(name, with_audit=True)
    d = OUT / name
    audit = base.read(d / "slip-audit.json")
    proof = base.read(d / "slip-physical.json")
    need(
        proof["audit_sha"] == digest(d / "slip-audit.json")
        and proof["slip_sha"] == digest(d / "slip.json")
        and proof["run_sha"] == digest(d / "run.json")
        and proof["bitwise"]
        and proof["script_sha"] == digest(ROOT / "scripts/simv4_slots_slip_physical.py")
        and proof["n"] == audit["n"] == len(proof["episodes"]),
        "Сверка физики отсутствует",
    )
    with (d / "episodes.jsonl").open(encoding="utf8") as f:
        for record, line in zip(proof["episodes"], f, strict=True):
            row = json.loads(line)
            need(
                record["id"] == row["id"]
                and record["frames"] == row["total_steps"]
                and digest(d / (row["id"] + ".npz")) == row["track_sha"],
                row["id"],
            )
    print(
        "SLIP_VERIFIED",
        name,
        "primary",
        audit["complete_rate"],
        "full",
        audit["complete_full_rate"],
        "given_fall",
        audit["conditioned_on_fall"],
        "ordinary",
        audit["standard_rate"],
        "ticks",
        proof["frames"],
        flush=True,
    )
    return audit


def compare():
    """Две заранее заданные системы зрения на одних сценах. Проверяем и общий первый обзор."""
    left, right = OUT / study.NAMES["test"], OUT / study.NAMES["six"]
    lcfg, rcfg = (base.read(d / "slip.json") for d in (left, right))
    need(
        lcfg["signature"]["policy"] == rcfg["signature"]["policy"]
        and lcfg["settings"]["vision"] == "multi"
        and dict(lcfg["settings"], vision="six", run=right.name) == rcfg["settings"],
        "Условия пары не совпали",
    )
    paired = {
        k: {"both": [], "multi_only": [], "six_only": [], "neither": []}
        for k in ("completed", "recovered", "recovered_full")
    }
    with ExitStack() as stack:
        files = [
            stack.enter_context((d / path).open(encoding="utf8"))
            for d in (left, right)
            for path in ("episodes.jsonl", "slip-episodes.jsonl")
        ]
        for i, group in enumerate(zip(*files, strict=True)):
            a, x, b, y = map(json.loads, group)
            uid = a["id"]
            need(uid == b["id"] == x["id"] == y["id"], "Другой порядок")
            need(
                a["decisions"][0]["scan"]["rgb_sha256"] == b["decisions"][0]["scan"]["rgb_sha256"],
                uid,
            )
            first = a["events"][0]["end"]
            one = recorded(left, i, a)
            two = recorded(right, i, b)
            bits(one[0], two[0], uid + " reset")
            for p, q in zip(one[1:4], two[1:4], strict=True):
                bits(p[:first], q[:first], uid + " начальный обзор")
            for key, bins in paired.items():
                category = (
                    "both"
                    if x[key] and y[key]
                    else "multi_only"
                    if x[key]
                    else "six_only"
                    if y[key]
                    else "neither"
                )
                bins[category].append(uid)
    need(
        all(sum(map(len, bins.values())) == study.SPLITS["test"][1] for bins in paired.values()),
        "Размер пары",
    )
    study.seal(
        right / "slip-pair.json",
        dict(
            left=digest(left / "slip-physical.json"),
            right=digest(right / "slip-physical.json"),
            same_initial_scan=True,
            pairs=paired,
        ),
    )
    for k, bins in paired.items():
        print("SLIP_PAIR", k, {key: len(group) for key, group in bins.items()})


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    actions = p.add_mutually_exclusive_group(required=True)
    actions.add_argument(
        "--plan",
        action="store_true",
        help="Зарегистрировать план и проверить отсутствие пересечений",
    )
    actions.add_argument(
        "--dev", action="store_const", dest="stage", const="dev", help="Четыре пилотные сцены"
    )
    actions.add_argument(
        "--freeze", action="store_true", help="Зафиксировать победителя исходной ветки"
    )
    actions.add_argument(
        "--test", action="store_const", dest="stage", const="test", help="128 основных сцен"
    )
    actions.add_argument(
        "--test-six", action="store_const", dest="stage", const="six", help="Те же 128 с RGB6"
    )
    actions.add_argument(
        "--review", choices=study.NAMES.values(), help="Штатный аудит и проверка потерь"
    )
    actions.add_argument(
        "--physical", choices=study.NAMES.values(), help="Независимый повтор команд в CPU PhysX"
    )
    actions.add_argument(
        "--summary", action="store_true", help="Проверить отчёт после независимой физики"
    )
    p.add_argument("--kit", action="store_true", help=argparse.SUPPRESS)
    p.add_argument(
        "--pair-six",
        action="store_true",
        help="При --freeze зарегистрировать парную проверку с RGB6",
    )
    arg = p.parse_args(argv)
    if (
        not __debug__
        or (arg.pair_six and not arg.freeze)
        or (arg.kit and not (arg.stage or arg.physical))
    ):
        p.error("Проверьте режим и включите assert")
    return arg


def main():
    a = parse()
    os.environ.update(SIMV4_RTX_WHITE="0", NVIDIA_TF32_OVERRIDE="0")
    if a.kit:
        need(bool(os.environ.get("ISAACSIM_PATH")), "Дочерний процесс Kit")
        if a.physical:
            need("SIMV4_PIPE" not in os.environ, "Режим повтора не подключается к политике")
            study.verify_run(a.physical, with_audit=True)
        else:
            need("SIMV4_PIPE" in os.environ, "Для серии нужен Stream")
        in_kit(a.stage, a.physical)
    elif a.stage:
        parent(a.stage)
    elif a.physical:
        check(3800, 0, 1100, commit=3450)
        study.verify_run(a.physical, with_audit=True)
        need("SIMV4_PIPE" not in os.environ, "Нужен отдельный процесс")
        rc = kit(Path(__file__).resolve(), ["--physical", a.physical])
        need(rc == 0, f"Повтор PhysX прерван, код {rc}")
        verified_result(a.physical)
    else:
        check(3000, 0, 300, commit=2850)
        if a.plan:
            study.plan()
            print("SLIP_PLAN", digest(study.PROTOCOL))
        elif a.freeze:
            frozen = study.freeze(a.pair_six)
            print("SLIP_LOCK", digest(study.LOCK), frozen["variants"])
        elif a.review:
            study.verify_run(a.review)
            from simv4_slots_slip_review import review

            review(a.review)
        elif a.summary:
            verified_result(study.NAMES["test"])
            if "six" in study.read(study.LOCK)["variants"]:
                verified_result(study.NAMES["six"])
                compare()


if __name__ == "__main__":
    main()
