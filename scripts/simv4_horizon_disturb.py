"""Дополнительные учебные наблюдения SmolVLA при плавном возмущении управления в PhysX.

Сценарии те же учебные. Модель учится возвращаться к чистым уставкам по фактически
исполненной последовательности. Новые изображения всегда строятся по полученному треку.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time

from simv4_budget import ROOT, OUT, check, kit

sys.path.insert(0, str(ROOT))
import numpy as np
from simv4_horizon_collect import commit_mib
from src.simv4_action import scan_motion, LIMITS
from src.simv4_cases import save, reset_pose, fingerprint
from src.simv4_horizon import HORIZON, XT, STEPS, start, move
from src.simv4_manifest import digest
from src.simv4_score import score, summary
from src.simv4_wrist import stations


def read(p):
    return json.loads(p.read_bytes())


def disruption(seed, scale):
    """Случайный сдвиг на подходе и при переносе. Плавный возврат до смыкания и раскрытия."""
    from scipy.interpolate import PchipInterpolator

    rng = np.random.default_rng([710130, int(seed)])
    phases = np.array([0, 40, 82, 103, 125, 155, 180, 203, 245, 282, 309, 333, 368, 397, 430, 450])
    mult = np.array(
        [0, 0.78, 1, 0.73, 0.12, 0.09, 0.43, 0.9, 1, 0.87, 0.7, 0.12, 0.08, 0.32, 0.27, 0.0]
    )
    # Точки переключения не совпадают с десятью тактами внутри ответа сети.
    dirs = rng.normal(size=(4, 6))
    segment = np.array([0, 0, 0, 0, 0, 0, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3])
    x = 0.8 * dirs[segment] + 0.60 * rng.normal(size=(len(phases), 6))
    x = np.clip(x, -1.8, 1.8) * np.deg2rad([4.8, 2.35, 3.4, 2.2, 5.6, 0.7])[None]
    x[:, 3] -= 0.34 * (x[:, 1] + x[:, 2])
    amp = rng.uniform(0.48, 1.28) * scale
    x *= amp * mult[:, None]
    return PchipInterpolator(phases, x)(np.arange(STEPS))


def commands(pure, noise):
    assert pure.shape == noise.shape == (STEPS, 6)
    disturbed = np.clip(pure + noise, *LIMITS.T)
    padded = np.pad(disturbed, ((0, HORIZON), (0, 0)), mode="edge")
    planner = start()
    return np.vstack([move(planner, padded[t : t + HORIZON]) for t in XT])


def load_base(d):
    spec = read(d / "run.json")
    data = read(d / "result.json")
    assert spec["schema"] == data["schema"] == "horizon-1"
    assert data["spec"] == digest(d / "run.json") and set(data["parts"]) == {
        "train",
        "edges",
        "val",
    }
    for file, sha in spec["files"].items():
        assert digest(ROOT / file) == sha
    groups = {}
    used = set()
    for group, meta in data["parts"].items():
        file = d / (group + ".jsonl")
        assert digest(file) == meta["sha"]
        rows = [json.loads(x) for x in file.read_bytes().splitlines()]
        assert fingerprint([r["case"] for r in rows]) == spec["parts"][group]
        assert len(rows) == meta["n"]
        for r in rows:
            assert r["case"]["seed"] not in used
            used.add(r["case"]["seed"])
            assert r["part"] == group and r["file"] == r["case"]["id"] + ".npz"
        groups[group] = rows
    return spec, groups


def simulate(sim, path, row, scan, a):
    case = row["case"]
    assert digest(path) == row["sha256"]
    with np.load(path, allow_pickle=False) as src:
        raw = src["raw"]
        y = src["commands"]
        clean_state = src["track"]
        keys, f, mode = (src[k] for k in ("keys", "f", "mode"))
    if a.pilot:
        np.testing.assert_allclose(commands(raw, np.zeros_like(raw)), y, rtol=0, atol=1.0e-6)
    delta = disruption(case["seed"], a.scale)
    act = commands(raw, delta)
    reset = sim.reset(reset_pose(case), stations()[0], case["goal"])
    history = sim.step(scan)
    state = history[-1]
    track = sim.step(act)
    outcome = score(track, case["goal"])
    drift = np.rad2deg(track[XT, :6] - clean_state[XT, :6])
    return dict(
        reset=reset,
        scan=history,
        initial=state,
        track=track,
        commands=act,
        raw=raw,
        keys=keys,
        f=f,
        mode=mode,
        clean_commands=y,
        bias=delta,
    ), dict(
        **outcome,
        mode=int(mode),
        mae_deg=np.abs(drift).mean(0).tolist(),
        max_deg=np.abs(drift).max(0).tolist(),
    )


def collect(sim, a):
    base = OUT / a.source
    header, groups = load_base(base)
    d = OUT / a.run
    d.mkdir(exist_ok=False)
    header.update(
        args=vars(a),
        base=a.source,
        meaning="Training images rendered from physically perturbed movements. "
        "Each target is the corresponding clean 50x6 command sequence. The validation split is copied unchanged.",
    )
    header["files"].update(
        {
            p.relative_to(ROOT).as_posix(): digest(p)
            for p in (Path(__file__).resolve(), base / "result.json", base / "run.json")
        }
    )
    if a.pilot:
        groups = {k: rows[:8] for k, rows in groups.items()}
        header["parts"] = {k: fingerprint([r["case"] for r in rows]) for k, rows in groups.items()}
    save(d / "run.json", header)
    scan, _ = scan_motion(stations())
    t = time.perf_counter()
    scores = {}
    for part, records in groups.items():
        stats = []
        log = d / (part + ".jsonl")
        with log.open("x", encoding="utf8") as f:
            for i, source in enumerate(records):
                while commit_mib() < 1860:
                    print("Hold until memory is available", flush=True)
                    time.sleep(12)
                path = base / source["file"]
                target = d / source["file"]
                if part == "val" or not source["success"]:
                    assert digest(path) == source["sha256"]
                    shutil.copyfile(path, target)
                    assert digest(target) == source["sha256"]
                    row = source
                else:
                    assert part in ("train", "edges")
                    arrays, meta = simulate(sim, path, source, scan, a)
                    np.savez(target, **arrays)
                    row = dict(
                        **meta,
                        part=part,
                        case=source["case"],
                        file=source["file"],
                        sha256=digest(target),
                        original=source["sha256"],
                    )
                stats.append(row)
                f.write(json.dumps(row, allow_nan=False) + "\n")
                if i == 0 or (i + 1) % 32 == 0 or i + 1 == len(records):
                    f.flush()
                    print(
                        "DISTURBED",
                        part,
                        i + 1,
                        summary(stats)["outcomes"],
                        round(time.perf_counter() - t, 3),
                        "available",
                        commit_mib(),
                        flush=True,
                    )
        scores[part] = dict(**summary(stats), sha=digest(log), wall=time.perf_counter() - t)
    save(d / "result.json", dict(schema="horizon-1", parts=scores, spec=digest(d / "run.json")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--source", default="horizon-1024")
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--kit", action="store_true", help=argparse.SUPPRESS)
    a = parser.parse_args()
    if (
        not __debug__
        or any(not re.fullmatch(r"horizon-[a-z0-9_-]+", x) for x in (a.run, a.source))
        or not 0 <= a.scale <= 2.5
        or (OUT / a.run).exists()
    ):
        parser.error("Проверьте имя и масштаб")
    os.environ["SIMV4_RTX_WHITE"] = "0"
    if not a.kit:
        check(3820, 0, 1680, commit=3090)
        code = kit(Path(__file__).resolve(), sys.argv[1:])
        if code or not (OUT / a.run / "result.json").is_file():
            raise RuntimeError((code, a.run))
        return
    from simv4_physx import Sim, boot

    app = boot()
    try:
        sim = Sim()
        try:
            collect(sim, a)
        finally:
            sim.close()
    except Exception:
        import traceback

        traceback.print_exc()
        raise
    finally:
        app.shutdown()


if __name__ == "__main__":
    main()
