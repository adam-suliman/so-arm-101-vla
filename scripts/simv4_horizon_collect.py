"""Показы полного обзора и переноса. Привилегированные координаты используются только для обучения."""

from __future__ import annotations

import argparse
from pathlib import Path
import os
import json
import sys
import time
from simv4_budget import check, ROOT, OUT, kit

sys.path.insert(0, str(ROOT))
import numpy as np
from src.simv4_cases import SETUP, CELL, HZ, EXP, reset_pose, cases, save, fingerprint, labels
from src.simv4_manifest import digest
from src.simv4_horizon import STEPS, STRIDE, HORIZON, DURATIONS, ENDS, XT, start, move
from src.simv4_action import LIMITS, scan_motion
from src.simv4_wrist import stations
from src.simv4_features import spatial
from src.simv4_score import score, summary
from src.simv4_intent import encode
from src.simv4_inner import load_profile
from simv4_inner_train import inner_anchors
from simv4_direct_profile import play_expert

PARTS = {
    "train": ("train_anywhere", 410000),
    "edges": ("train_flush", 410000),
    "pilot": ("dev_anywhere", 420000),
    "val": ("dev_anywhere", 460000),
}


def profile(q, keys):
    """Синхронизация восьми фаз с границами 10-командных блоков."""
    keys = np.asarray(keys, dtype=float)
    assert keys.shape == (8, 6) and np.isfinite(keys).all()
    if np.abs(np.clip(keys, *LIMITS.T) - keys).max() > 1.0e-6:
        raise ValueError("Уставка эксперта вне USD")
    ramp = 0.15
    parts = []
    for end, n in zip(keys, DURATIONS, strict=True):
        t = (np.arange(n, dtype=float) + 1)[:, None] / n
        t = np.where(
            t < ramp,
            0.5 * t * t / ramp,
            np.where(t > 1 - ramp, 1 - ramp - 0.5 * (1 - t) ** 2 / ramp, t - 0.5 * ramp),
        ) / (1 - ramp)
        parts.append(q + t * (end - q))
        q = end
    return np.vstack(parts).astype(np.float32)


def simulation(sim, case, scan, pilot):
    q = stations()
    reset = sim.reset(reset_pose(case), q[0], case["goal"])
    scanned = sim.step(scan)
    initial = scanned[-1]
    xy, yaw = labels(initial[6:13])
    f = spatial(xy[0], yaw[0], case["goal"])[None]
    keys, modes = inner_anchors(f)
    memory = encode(f, modes, load_profile())[0]
    goals = profile(q[-1], keys[0])
    raw, command = play_expert(start(), goals, STEPS)
    if pilot:
        np.testing.assert_allclose(raw[ENDS - 1], keys[0], atol=1.0e-6)
        padded = np.pad(raw, ((0, HORIZON), (0, 0)), mode="edge")
        planner = start()
        demo = np.vstack([move(planner, padded[j : j + HORIZON]) for j in XT])
        np.testing.assert_allclose(demo, command, rtol=0.0, atol=1.0e-6)
    trace = sim.step(command)
    outcome = score(trace, case["goal"])
    arrays = dict(
        reset=reset,
        scan=scanned,
        initial=initial,
        track=trace,
        commands=command,
        raw=raw,
        keys=keys[0],
        f=memory,
        mode=modes[0],
    )
    return arrays, dict(**outcome, mode=int(modes[0]))


def commit_mib():
    # У встроенного Python Kit свой путь импорта. Читаем остаток системного commit напрямую.
    import ctypes

    if os.name != "nt":
        return 100_000
    buf = (ctypes.c_uint64 * 8)()
    buf[0] = 64
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(buf)):
        raise OSError("GlobalMemoryStatusEx")
    return int(buf[4] // (1024**2))


def collect(sim, a):
    d = OUT / a.run
    d.mkdir(exist_ok=False)
    samples = {
        s: cases(PARTS[s][0], n, PARTS[s][1] + a.offset)
        for s, n in (("pilot", a.pilot), ("train", a.train), ("edges", a.edges), ("val", a.val))
        if n
    }
    files = [
        ROOT / "scripts" / ("simv4_" + x + ".py")
        for x in ("teacher", "inner_train", "direct_profile", "physx", "horizon_collect")
    ]
    files.extend(
        [
            ROOT / "src" / ("simv4_" + x + ".py")
            for x in ("cases", "action", "score", "inner", "intent", "horizon", "features", "wrist")
        ]
    )
    files.extend([EXP / "local7.json", EXP / "inner_train.json", ROOT / "src/rabbit_sim.py"])
    scan, ends = scan_motion(stations())
    meta = dict(
        schema="horizon-1",
        args=vars(a),
        parts={s: fingerprint(seq) for s, seq in samples.items()},
        cell=CELL,
        setup=SETUP,
        hz=HZ,
        steps=STEPS,
        stride=STRIDE,
        actions=HORIZON,
        times=DURATIONS.tolist(),
        scan_shape=ends.tolist(),
        files={p.relative_to(ROOT).as_posix(): digest(p) for p in files},
    )
    save(d / "run.json", meta)
    times = time.perf_counter()
    stats = {}
    for s, seq in samples.items():
        rows = []
        with (d / (s + ".jsonl")).open("x", encoding="utf8", buffering=1) as f:
            for i, case in enumerate(seq):
                while commit_mib() < 1800:
                    print("Waiting for available memory", flush=True)
                    time.sleep(10)
                arrays, meta = simulation(sim, case, scan, bool(a.pilot))
                path = d / (case["id"] + ".npz")
                np.savez(path, **arrays)
                row = dict(**meta, case=case, part=s, file=path.name, sha256=digest(path))
                f.write(json.dumps(row, allow_nan=False) + "\n")
                rows.append(row)
                if i == 0 or not (i + 1) % 32 or i == len(seq) - 1:
                    print(
                        "TEACHER",
                        s,
                        i + 1,
                        summary(rows)["outcomes"],
                        round(time.perf_counter() - times, 2),
                        commit_mib(),
                        flush=True,
                    )
        stats[s] = dict(
            **summary(rows), sha=digest(d / (s + ".jsonl")), wall=time.perf_counter() - times
        )
    save(d / "result.json", dict(schema="horizon-1", parts=stats, spec=digest(d / "run.json")))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kit", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--run", required=True)
    for name in ("pilot", "train", "edges", "val", "offset"):
        p.add_argument("--" + name, type=int, default=0)
    a = p.parse_args()
    if (
        not __debug__
        or not a.run.startswith("horizon-")
        or Path(a.run).name != a.run
        or (OUT / a.run).exists()
    ):
        p.error("Ожидается уникальное короткое имя horizon-* и assert")
    if not (
        0 <= a.pilot <= 64
        and 0 <= a.train <= 8192
        and 0 <= a.edges <= 4096
        and 0 <= a.val <= 1024
        and 0 <= a.offset <= 8000
    ) or bool(a.pilot) == bool(a.train + a.edges + a.val):
        p.error("Нужны либо размер пилота, либо размеры сборок")
    os.environ["SIMV4_RTX_WHITE"] = "0"
    if not a.kit:
        check(3650, 0, 1150 + int(0.25 * (a.train + a.edges + a.val)), commit=2990)
        code = kit(Path(__file__).resolve(), sys.argv[1:])
        if code != 0 or not (OUT / a.run / "result.json").is_file():
            raise RuntimeError("Остановлена запись")
        return
    from simv4_physx import Sim, boot

    app = boot()
    try:
        sim = Sim()
        try:
            collect(sim, a)
        finally:
            sim.close()
    finally:
        app.shutdown()


if __name__ == "__main__":
    main()
