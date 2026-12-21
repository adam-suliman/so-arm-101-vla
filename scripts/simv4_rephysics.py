"""Воспроизведение физики 50×6 с нуля по фактическим командам без нейросети, исходных треков на входе или камеры."""

from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import os
import re
import sys
import time

from simv4_budget import check, kit, ROOT, OUT

sys.path.insert(0, str(ROOT))
import numpy as np

from simv4_slots_slip_physical import verify_replay, exact_measurement
from src.simv4_cases import fingerprint, save, SETUP, CELL, HZ
from src.simv4_manifest import digest
from src.simv4_wrist import stations

HERE = Path(__file__).resolve()
PROOF = "exact-replay.json"


def read(file):
    return json.loads(file.read_bytes())


def verify_sim(sim, folder):
    # Called in a fresh Kit process per batch. The original controller observes 21 channels,
    # and only the six motor setpoints enter the PhysX step. Outputs are for comparison.
    run = read(folder / "run.json")
    assert run["setup"] == SETUP and run["cell"] == CELL and run["hz"] == HZ
    assert run["hash"] == fingerprint(run["cases"])
    checked = read(folder / "checked.json")
    assert digest(folder / "run.json") == checked["spec"]
    assert digest(folder / "episodes.jsonl") == checked["rows"]
    sensors = hashlib.sha256()
    ticks = drop_ticks = started = skipped = 0
    files = [
        HERE,
        HERE.with_name("simv4_slots_slip_physical.py"),
        HERE.with_name("simv4_slots_slip_core.py"),
        HERE.with_name("simv4_physx.py"),
        HERE.with_name("simv4_tumble.py"),
        ROOT / "src/simv4_cases.py",
        ROOT / "src/simv4_wrist.py",
    ]
    deps = {f.relative_to(ROOT).as_posix(): digest(f) for f in files}
    for p, sha in deps.items():
        if p in run["files"]:
            assert run["files"][p] == sha
    start = time.perf_counter()
    with (folder / "episodes.jsonl").open(encoding="utf8") as f:
        for i, (case, line) in enumerate(zip(run["cases"], f, strict=True)):
            row = json.loads(line)
            assert row["id"] == case["id"] and "intervention" not in row
            path = folder / (case["id"] + ".npz")
            assert digest(path) == row["track_sha"]
            dropped = "quaternion_wxyz" in case
            if dropped:
                import simv4_tumble as drop

                dest = folder / "drops" / path.name
                assert digest(dest) == row["drop_sha256"]
                # Regenerate the drop, keep the resulting scene alive.
                staging = drop.release_pose(case)
                released = sim.drop(staging, stations()[0], case["goal"])
                with np.load(dest, allow_pickle=False) as data:
                    exact_measurement(staging, data["pose"], case["id"] + " release")
                    exact_measurement(released, data["track"], case["id"] + " drop")
                sensors.update(released.tobytes())
                drop_ticks += len(released)
            with np.load(path, allow_pickle=False) as data:
                if dropped and row["scans"] == 0:
                    assert row["outcome"] in ("reset_outside", "reset_unstable")
                    exact_measurement(released[-1], data["initial"], case["id"] + " rejected")
                    skipped += 1
                    continue
                commands = data["commands"]
                ends = [event["end"] for event in row["events"]]
                assert len(commands) == ends[-1] == row["total_steps"]
                if dropped:
                    exact_measurement(released[-1], data["initial"], case["id"] + " end of drop")
                    q = np.vstack(
                        [
                            sim.step(commands[a:b])
                            for a, b in zip([0] + ends[:-1], ends, strict=True)
                        ]
                    )
                    exact_measurement(q, data["track"], case["id"] + " movement")
                    initial = released[-1]
                else:
                    initial, q = verify_replay(
                        sim, case, commands, ends, data["initial"], data["track"]
                    )
            started += 1
            ticks += len(q)
            sensors.update(initial.tobytes())
            sensors.update(q.tobytes())
            if not i % 32:
                print(
                    "REPLAY",
                    i + 1,
                    ticks,
                    drop_ticks,
                    round(time.perf_counter() - start, 2),
                    flush=True,
                )
    assert started + skipped == len(run["cases"]) == checked["n"]
    result = dict(
        schema="rephysics-1",
        series=folder.name,
        inputs=deps,
        original=digest(folder / "checked.json"),
        exact=True,
        total=started + skipped,
        motions=started,
        rejected_at_reset=skipped,
        movement_ticks=ticks,
        drop_ticks=drop_ticks,
        channels=21,
        substeps_per_tick=4,
        hz=HZ,
        matched_data=sensors.hexdigest(),
        wall_s=time.perf_counter() - start,
    )
    save(folder / PROOF, result)
    print("EXACT", folder.name, result["total"], ticks, drop_ticks, sensors.hexdigest(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kit", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("name")
    a = parser.parse_args()
    if not __debug__ or not re.fullmatch("(tempo|horizon)-[a-z0-9-]+", a.name) or "slip" in a.name:
        parser.error("Нужна запись 50×6 без вмешательств")
    folder = OUT / a.name
    if (folder / PROOF).exists() or not (folder / "checked.json").is_file():
        parser.error("Сначала завершите сверку кадров. Готовый результат не перезаписывается")
    os.environ.update(SIMV4_RTX_WHITE="0", NVIDIA_TF32_OVERRIDE="0")
    if not a.kit:
        check(3400, 0, 310, commit=2790)
        code = kit(HERE, [a.name])
        if code or not (folder / PROOF).exists():
            raise RuntimeError(f"Воспроизведение прервано, код {code}")
        assert read(folder / PROOF)["exact"]
        return
    from simv4_physx import Sim, boot
    from simv4_tumble import DropSim

    falling = any("quaternion_wxyz" in c for c in read(folder / "run.json")["cases"])
    app = boot()
    try:
        sim = DropSim() if falling else Sim()
        try:
            verify_sim(sim, folder)
        except BaseException:
            import traceback

            print("EXACT REPLAY ERROR", traceback.format_exc(), flush=True)
            raise
        finally:
            sim.close()
    finally:
        app.shutdown()


if __name__ == "__main__":
    main()
