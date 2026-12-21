"""Проверка зависимости контакта от истории сбросов. Используются только физические прогоны.

После воспроизведения команд всех предшествовавших эпизодов используется
обычный поиск по RGB и q. Проверяемая сцена каждый раз начинается со сброса.
В ней ни одна команда из архива не используется для управления.
"""

import argparse
from pathlib import Path
import sys
import os
import json
import time
from types import SimpleNamespace
from simv4_budget import ROOT, OUT, kit, check

sys.path.insert(0, str(ROOT))


def read(p):
    return json.loads(p.read_bytes())


def run(sim, args):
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

    source = OUT / args.reference
    meta = read(source / "run.json")
    spec = read(source / "audit.json")
    tracks = read(source / "tracks.json")
    assert spec["tracks_sha256"] == fingerprint(tracks)
    assert digest(source / "episodes.jsonl") == spec["logs_sha256"]
    observed = [json.loads(s) for s in (source / "episodes.jsonl").read_bytes().splitlines()]
    ref = meta["args"]
    assert ref["mode"] == "learned"
    assert len(observed) == len(meta["cases"]) and meta["hash"] == spec["cases"] == fingerprint(
        meta["cases"]
    )
    selected = read(EXP / "selection-primary.json")
    assert ref["checkpoint"] == selected["checkpoint"] and ref["vision"] == selected["vision"]
    render = Renderer(SO101Kinematics(), SETUP, fast=True)
    name = args.run
    d = OUT / name
    d.mkdir(exist_ok=False)
    i = args.index
    profile = SimpleNamespace(
        run=name,
        count=1,
        begin=ref["begin"] + i,
        split=ref["split"],
        checkpoint=ref["checkpoint"],
        vision=ref["vision"],
        mode="feedback",
        slip=False,
        save_tracks=True,
        snapshots=1,
    )
    sub = cases(profile.split, 1, profile.begin)
    assert sub == [meta["cases"][i]]
    recorded = files(profile)
    assert all(selected["files"][p] == sha for p, sha in recorded.items())
    recorded["scripts/simv4_history.py"] = digest(Path(__file__))
    save(
        d / "run.json",
        dict(
            args=vars(profile),
            cases=sub,
            hash=fingerprint(sub),
            hz=HZ,
            setup=SETUP,
            cell=CELL,
            files=recorded,
            history=vars(args),
            source_run=digest(source / "run.json"),
            cmd=sys.argv[1:],
        ),
    )
    start = time.perf_counter()
    prior = []

    def reset(j):
        case = meta["cases"][j]
        init = sim.reset(reset_pose(case), stations()[0], case["goal"])
        wait = 0
        while (
            np.linalg.norm(init[13:16]) > 0.025 or np.linalg.norm(init[16:19]) > 0.5
        ) and wait < 90:
            init = sim.step(np.tile(stations()[0], (15, 1)))[-1]
            wait += 15
        assert wait == observed[j]["extra_settle_steps"]
        return init

    for j in range(i):
        initial = reset(j)
        assert observed[j]["id"] == meta["cases"][j]["id"]
        path = source / (observed[j]["id"] + ".npz")
        assert digest(path) == tracks[path.name]
        row = dict(id=observed[j]["id"], initial=np.array_equal(initial, observed[j]["initial"]))
        with np.load(path) as f:
            for command, trace in (("scan_commands", "scan_track"), ("commands", "track")):
                if command not in f:
                    continue
                # Воспроизведение команд без подстановки записанных поз.
                actual = sim.step(f[command])
                row[trace] = np.array_equal(actual, f[trace])
                row[trace + "_xyz_diff_mm"] = float(
                    np.abs(actual[:, 6:9] - f[trace][:, 6:9]).max() * 1000
                )
        prior.append(row)
        if (j + 1) % 16 == 0:
            print("HISTORY", j + 1, row, flush=True)
    save(d / "prior.json", prior)
    client = Client(profile.checkpoint, d)
    assert client.sha == selected["policy_sha256"]
    save(
        d / "policy.json",
        dict(sha256=client.sha, checkpoint=profile.checkpoint, views=stations().tolist()),
    )
    now = time.perf_counter()
    first = observed[i]
    initial = reset(i)

    class SameStart(Episode):
        def drive(self, command, name):
            if name == "align" and len(self.obs) == 1:
                assert self.events[-1]["phase"] == "scan"
                # В точности воспроизводим начальную точность float32 команды обзора.
                u, _ = interpolate(
                    self.commands[-1][-1], [command[-1].astype(float)], [1.6], [0.33]
                )
                np.testing.assert_allclose(command, u, rtol=0, atol=1.0e-6)
                command = u
            return super().drive(command, name)

    try:
        trial = SameStart(sim, render, sub[0], d, True, False)
        row = trial.evaluate(client, True)
    finally:
        client.close()
    row.update(
        id=first["id"],
        initial=initial.tolist(),
        wall=time.perf_counter() - now,
        extra_settle_steps=first["extra_settle_steps"],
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
    decision = row["decisions"][0]
    prediction = decision["prediction"]
    item = row["id"] + ".npz"
    assert tracks[item] == digest(source / item)
    with np.load(d / item) as cur, np.load(source / item) as origin:
        stop = "lift" if decision["reason"] == "failed_lift" else "transfer"
        end = next(e["end"] for e in row["events"] if e["phase"] == stop)
        cmd = np.vstack((origin["scan_commands"], origin["commands"]))[:end]
        states = np.vstack((origin["scan_track"], origin["track"]))[:end]
        delta = np.flatnonzero(np.any(cur["track"][:end] != states, axis=1))
        diag = dict(
            end=end,
            id=row["id"],
            attempts=row["scans"],
            first=decision["reason"],
            before=first["outcome"],
            after=row["outcome"],
            returned=row["returned"],
            prior_count=len(prior),
            matching_prior=sum(x.get("track", False) for x in prior),
            initial=np.array_equal(initial, first["initial"]),
            rgb=first["prediction"]["rgb_sha256"] == prediction["rgb_sha256"],
            actions=first["prediction"]["actions"] == prediction["actions"],
            commands=np.array_equal(cmd, cur["commands"][:end]),
            track=not bool(len(delta)),
            first_diff=int(delta[0]) if len(delta) else None,
            runtime_s=round(time.perf_counter() - start, 2),
        )
        save(d / "equality.json", diag)
        print("EQUALITY", diag, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kit", action="store_true")
    ap.add_argument("--reference", default="final-flush")
    ap.add_argument("--index", type=int, default=61)
    ap.add_argument("--run", default="history-flush61")
    a = ap.parse_args()
    for name in (a.run, a.reference):
        if not name.replace("-", "").replace("_", "").isalnum():
            ap.error("Неверное имя серии")
    if not 0 <= a.index < len(read(OUT / a.reference / "run.json")["cases"]):
        ap.error("Неверный индекс")
    os.environ["SIMV4_RTX_WHITE"] = "0"
    os.environ["SIMV4_VISION"] = "yolo-gpu-retry-aim"
    if not a.kit:
        check(5200, 3650, 1200, commit=5380)
        code = kit(Path(__file__).resolve(), sys.argv[1:])
        if code or not (OUT / a.run / "equality.json").exists():
            raise RuntimeError("Неполная проверка")
        return
    from simv4_physx import boot, Sim

    app = boot()
    try:
        sim = Sim(False)
        sim.debug = False
        try:
            run(sim, a)
        finally:
            sim.close()
    finally:
        app.shutdown()


if __name__ == "__main__":
    main()
