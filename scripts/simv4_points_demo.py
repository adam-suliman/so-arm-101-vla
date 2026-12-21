"""Произвольная сцена с прогнозами 50×6 и выученными ориентирами по RGB. Только PhysX."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys

import numpy as np

from simv4_budget import check, kit, OUT
from src.benchmark_sources import matches_files

from simv4_memmarks import (
    C,
    P,
    base,
    read,
    save,
    digest,
    inputs,
    Listener,
    Ensemble,
    hashes,
    dependency_set,
)


def verify():
    evidence = inputs()
    spec = read(P)
    assert matches_files(evidence, spec["files"]) and digest(C) == spec["choice"]
    assert read(C)["selected"] == spec["settings"]
    return evidence


def parent(a):
    check(6890, 4580, 1600 + a.count * 4, commit=6500)
    evidence = verify()
    runtime = base.dependencies(a)
    d = OUT / a.run
    from simv4_slots_model import Wrist
    from simv4_marks_net import MarksDetector

    model = Ensemble(Wrist(a.checkpoint), a)
    opt = read(C)["selected"]
    server = Listener(
        model, a.checkpoint, MarksDetector(OUT / opt["network"], threshold=opt["threshold"])
    )
    try:
        check(3400, 1200, 1050, commit=2100)
        os.environ.update(SIMV4_PIPE=server.path, SIMV4_NONCE=server.auth.hex())
        code = kit(Path(__file__).resolve(), sys.argv[1:])
        if code or server.errors or not (d / "result.json").is_file():
            raise RuntimeError((code, server.errors, a.run, server.calls))
        assert evidence == verify() and read(d / "run.json")["files"] == runtime
        assert read(d / "result.json")["query_count"] == server.calls
        save(
            d / "mixture.json",
            dict(
                args=vars(a),
                files=hashes(),
                calls=server.calls,
                result=digest(d / "result.json"),
                command=sys.argv[1:],
            ),
        )
        meta = read(OUT / a.checkpoint / "info.json")["args"]
        save(
            d / "slots.json",
            dict(
                schema="slots-rollout-v1",
                files=dependency_set(),
                mixture=digest(d / "mixture.json"),
                clock=meta["clock"],
                hint=meta["hint"],
                denoise=meta["denoise"],
            ),
        )
        save(
            d / "points.json",
            dict(
                schema="demo-points-v1",
                files=evidence,
                slots=digest(d / "slots.json"),
                protocol=digest(P),
                runner=digest(Path(__file__).resolve()),
            ),
        )
    finally:
        server.close()


def child(a):
    from simv4_physx import Sim, boot

    app = boot()
    try:
        sim = Sim()
        try:
            base.run(sim, a)
        finally:
            sim.close()
    finally:
        app.shutdown()


def audit(name):
    if not re.fullmatch("tempo-slots-demo-[a-z0-9-]+", name):
        raise ValueError("Нужна демонстрация с поиском по ориентирам")
    check(3100, 0, 290, commit=2550)
    d = OUT / name
    meta = read(d / "points.json")
    assert meta["runner"] == digest(Path(__file__).resolve()) and meta["protocol"] == digest(P)
    assert meta["files"] == verify() and meta["slots"] == digest(d / "slots.json")
    assert read(d / "run.json")["args"]["vision"] == "points"
    from simv4_slots_audit import audit as replay

    replay(name)
    pos = base.scan_motion(base.stations())[1] - 1
    total = 0
    for line in (d / "episodes.jsonl").read_bytes().splitlines():
        row = json.loads(line)
        with np.load(d / (row["id"] + ".npz"), allow_pickle=False) as f:
            q = f["track"][:, :6]
        events = iter(e for e in row["events"] if e["name"] in ("scan", "predict"))
        for attempt in row["decisions"]:
            s = attempt["scan"]
            assert (
                s.get("error") in ("rabbit_missing", "target_missing")
                or s["estimate"]["detector"] == "points"
            )
            for i, req in enumerate((s, *attempt["blocks"])):
                event = next(events)
                assert event["name"] == ("predict" if i else "scan")
                if i:
                    assert event["begin"] > 0
                rows = [event["begin"] - 1] if i else event["begin"] + pos
                sent = np.ascontiguousarray(q[rows], dtype="<f8").tobytes()
                assert hashlib.sha256(sent).hexdigest() == req["q_sha256"]
                total += 1
        assert next(events, None) is None
    assert total == read(d / "slots-checked.json")["query_count"]
    save(
        d / "points-checked.json",
        dict(
            signals=total, audit=digest(d / "slots-checked.json"), points=digest(d / "points.json")
        ),
    )
    print("VERIFIED", name, total, "q/RGB")


def main():
    if not __debug__:
        raise ValueError("Включите проверки Python")
    if len(sys.argv) == 3 and sys.argv[1] == "--audit":
        return audit(sys.argv[2])
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kit", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--run", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--attempts", type=int, choices=(1, 2), required=True)
    p.add_argument("--split", choices=("demo", "demo_anywhere"), required=True)
    p.add_argument("--begin", type=int, required=True)
    p.add_argument("--scene", type=float, nargs=5)
    p.add_argument("--vision", choices=("points",), required=True)
    p.add_argument("--count", type=int, required=True)
    p.add_argument("--windows", type=int, choices=range(1, 6), required=True)
    p.add_argument("--growth", type=float, required=True)
    a = p.parse_args()
    if (
        not re.fullmatch("tempo-slots-demo-[a-z0-9-]+", a.run)
        or not re.fullmatch("slots-[a-z0-9-]+", a.checkpoint)
        or not -8 <= a.growth <= 8
        or (OUT / a.run).exists()
        or not 0 <= a.begin <= 1000000 - a.count
        or not 1 <= a.count <= 4096
        or (a.scene and a.count != 1)
        or bool(a.scene) != (a.split == "demo")
    ):
        p.error("Проверьте имя, начальное положение и диапазоны")
    os.environ.update(SIMV4_RTX_WHITE="0", NVIDIA_TF32_OVERRIDE="0")
    if a.kit:
        child(a)
    else:
        # Only the child belongs to Kit. Record the controller arguments used by both processes.
        del a.kit
        parent(a)


if __name__ == "__main__":
    main()
