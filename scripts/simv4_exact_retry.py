"""Повтор трёх промахов у границ с идентичным типом данных при интерполяции.

При первой попытке сравниваются побитно RGB, выходы SmolVLA, двигательные
команды и трек до решения контроллера. Сам контроллер этих сравнений не видит.
Новое испытание не добавляется к основной тестовой выборке.
"""

from pathlib import Path
from types import SimpleNamespace
import json
import os
import sys
import time
from simv4_budget import ROOT, OUT, check, kit

sys.path.insert(0, str(ROOT))


def read(p):
    return json.loads(p.read_bytes())


def run(sim):
    import numpy as np
    from src.simv4_action import interpolate
    from src.simv4_wrist import stations
    from src.simv4_cases import EXP, CELL, SETUP, HZ, save, reset_pose, fingerprint, cases
    from src.simv4_manifest import files, digest
    from src.simv4_render import Renderer
    from so101_kinematics import SO101Kinematics
    from simv4_client import Client
    from simv4_feedback_run import Episode
    from src.simv4_score import summary

    source = OUT / "final-flush"
    baseline = read(source / "run.json")
    failures = read(source / "audit.json")
    assert digest(source / "episodes.jsonl") == failures["logs_sha256"]
    observed = [json.loads(s) for s in (source / "episodes.jsonl").read_bytes().splitlines()]
    misses = [i for i, e in enumerate(observed) if not e["success"]]
    assert len(misses) == 3 and len(observed) == 192
    assert baseline["hash"] == read(EXP / "protocol.json")["sets"]["flush"]["sha256"]
    model = read(EXP / "selection-primary.json")
    render = Renderer(SO101Kinematics(), SETUP, fast=True)
    base = OUT / "exact-retry"
    base.mkdir(exist_ok=False)
    client = Client(model["checkpoint"], base)
    assert client.sha == model["policy_sha256"]
    print("EXACT_START", misses, flush=True)

    class Exact(Episode):
        def drive(self, command, name):
            if name == "align" and len(self.obs) == 1:
                # Как в simv4_run.py начало первой команды берётся непосредственно
                # из массива float32 сканера. Последнее значение равно цели SmolVLA.
                assert self.events[-1]["phase"] == "scan" and self.commands[-1].dtype == np.float32
                u, _ = interpolate(
                    self.commands[-1][-1], [command[-1].astype(float)], [1.6], [0.33]
                )
                np.testing.assert_allclose(command, u, rtol=0, atol=1.0e-6)
                command = u
            return super().drive(command, name)

    comparisons = []
    try:
        for i in misses:
            t = time.perf_counter()
            name = "exact-retry-" + str(i)
            d = OUT / name
            d.mkdir(exist_ok=False)
            args = SimpleNamespace(
                run=name,
                count=1,
                begin=i,
                split="test_flush",
                checkpoint=model["checkpoint"],
                vision=model["vision"],
                mode="feedback",
                slip=False,
                save_tracks=True,
                snapshots=1,
            )
            sub = cases(args.split, 1, i)
            case = sub[0]
            assert case == baseline["cases"][i]
            recorded = files(args)
            assert all(model["files"][p] == sha for p, sha in recorded.items())
            recorded["scripts/simv4_exact_retry.py"] = digest(Path(__file__))
            save(
                d / "run.json",
                dict(
                    args=vars(args),
                    cases=sub,
                    hash=fingerprint(sub),
                    hz=HZ,
                    setup=SETUP,
                    cell=CELL,
                    files=recorded,
                    diagnostic="first_interpolation_starts_at_last_scan_command_float32",
                ),
            )
            save(
                d / "policy.json",
                dict(sha256=client.sha, checkpoint=args.checkpoint, views=stations().tolist()),
            )
            initial = sim.reset(reset_pose(case), stations()[0], case["goal"])
            assert np.linalg.norm(initial[13:16]) <= 0.025 and np.linalg.norm(initial[16:19]) <= 0.5
            trial = Exact(sim, render, case, d, True, False)
            original = observed[i]
            row = trial.evaluate(client, True)
            row.update(
                id=case["id"],
                initial=initial.tolist(),
                wall=time.perf_counter() - t,
                extra_settle_steps=0,
            )
            with (d / "episodes.jsonl").open("x", encoding="utf8") as log:
                log.write(json.dumps(row, allow_nan=False) + "\n")
            result = summary([row])
            result.update(
                retried=int(row["scans"] > 1),
                recovered=int(row["recovered"]),
                actual_losses=0,
                returned=int(row["returned"]),
                first_success=int(row["scans"] == 1 and row["success"]),
                recovered_after_forced=0,
                wall=row["wall"],
            )
            save(d / "result.json", result)
            first = row["decisions"][0]
            pred = first["prediction"]
            npz = case["id"] + ".npz"
            assert read(source / "tracks.json")[npz] == digest(source / npz)
            with np.load(source / npz) as old, np.load(d / npz) as new:
                cutoff = next(
                    e
                    for e in row["events"]
                    if e["phase"] == ("lift" if first["reason"] == "failed_lift" else "transfer")
                )["end"]
                cmd = np.vstack((old["scan_commands"], old["commands"]))[:cutoff]
                trace = np.vstack((old["scan_track"], old["track"]))[:cutoff]
                delta = np.flatnonzero(np.any(new["track"][:cutoff] != trace, axis=1))
                cmp = dict(
                    id=case["id"],
                    old=original["outcome"],
                    first=first["reason"],
                    outcome=row["outcome"],
                    cutoff=cutoff,
                    attempts=row["scans"],
                    full=row["full"],
                    returned=row["returned"],
                    identical_start=original["initial"] == row["initial"],
                    identical_rgb=original["prediction"]["rgb_sha256"] == pred["rgb_sha256"],
                    identical_vla=original["prediction"]["actions"] == pred["actions"],
                    identical_commands=np.array_equal(cmd, new["commands"][:cutoff]),
                    identical_track=not bool(len(delta)),
                    first_difference=int(delta[0]) if len(delta) else None,
                    repeated=d.name,
                    source_sha256=digest(source / npz),
                    retry_sha256=digest(d / npz),
                )
                comparisons.append(cmp)
                print("COMPARE", cmp, flush=True)
        save(base / "result.json", dict(cases=comparisons, query="post hoc", cmd=sys.argv[1:]))
    finally:
        client.close()


def main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kit", action="store_true")
    args = p.parse_args()
    os.environ["SIMV4_RTX_WHITE"] = "0"
    os.environ["SIMV4_VISION"] = "yolo-gpu-retry-aim"
    if not args.kit:
        check(5200, 3650, 1200, commit=5380)
        code = kit(Path(__file__).resolve(), [])
        if code or not (OUT / "exact-retry/result.json").exists():
            raise RuntimeError("Нет полного повтора")
        return
    from simv4_physx import boot, Sim

    app = boot()
    try:
        sim = Sim(False)
        sim.debug = False
        try:
            run(sim)
        finally:
            sim.close()
    finally:
        app.shutdown()


if __name__ == "__main__":
    main()
