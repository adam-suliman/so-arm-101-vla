"""Passive contact log during an exact replay of the original nine-view search. CPU PhysX only."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import sys

from simv4_budget import ROOT, OUT, check, kit

sys.path.insert(0, str(ROOT))
if "--kit" not in sys.argv:
    sys.path.append(str(ROOT / ".cache/simv4-extra"))

import numpy as np
from src.simv4_action import scan_motion
from src.simv4_cases import reset_pose, HZ
from src.simv4_manifest import digest
from src.simv4_wrist import stations

HERE = Path(__file__).resolve()
EXP = ROOT / "experiments/rabbit-sim-v4-clearance"
EDGE = OUT / "tempo-slots-final-edge"
TEACHER = OUT / "horizon-extreme"
DEFAULT = [
    "test_flush-535084",
    "test_flush-535024",
    "test_flush-535012",
    "extreme_val-000002",
    "test_flush-535000",
    "test_flush-535001",
]
OBJECT = "/World/Workcell/cube/cube"


def sources():
    result = {}
    for case in json.loads((EDGE / "run.json").read_bytes())["cases"]:
        result[case["id"]] = (case, EDGE / (case["id"] + ".npz"), None)
    for name in ("train", "val", "edges"):
        with (TEACHER / (name + ".jsonl")).open(encoding="utf8") as f:
            for line in f:
                row = json.loads(line)
                case = row["case"]
                assert case["id"] not in result and row["file"] == case["id"] + ".npz"
                result[case["id"]] = (case, TEACHER / row["file"], row["sha256"])
    return result


def archived(entry, scan):
    case, path, known = entry
    assert path.name == case["id"] + ".npz" and (not known or digest(path) == known)
    with np.load(path, allow_pickle=False) as data:
        if "scan" in data.files:
            reset, track = data["reset"], data["scan"]
        else:
            np.testing.assert_array_equal(data["commands"][: len(scan)], scan)
            reset, track = data["initial"], data["track"][: len(scan)]
    assert track.shape == (len(scan), 21) and reset.shape == (21,)
    return reset, track


def report(sim, entries, folder):
    from pxr import PhysicsSchemaTools

    q = stations()
    scan, ends = scan_motion(q)
    records, details, errors = [], [], []
    phase = "init"
    origin = sim.time

    def path(v):
        return str(PhysicsSchemaTools.intToSdfPath(v))

    def xyz(v):
        return [float(v[i]) for i in range(3)]

    def callback(headers, data):
        try:
            for h in headers:
                if not h.num_contact_data:
                    continue
                actors = [path(h.actor0), path(h.actor1)]
                if OBJECT not in actors:
                    continue
                step = int(round((sim.time - origin) * 120))
                for j in range(h.contact_data_offset, h.contact_data_offset + h.num_contact_data):
                    hit = data[j]
                    details.append(
                        dict(
                            phase=phase,
                            substep=step,
                            tick=step // 4,
                            actors=actors,
                            colliders=[path(h.collider0), path(h.collider1)],
                            position=xyz(hit.position),
                            normal=xyz(hit.normal),
                            impulse=xyz(hit.impulse),
                            separation=float(hit.separation),
                        )
                    )
        except Exception as err:
            if not errors:
                errors.append(repr(err))

    subscription = sim.sim.subscribe_contact_report_events(callback)
    try:
        for entry in entries:
            case, path_npz, _ = entry
            home, expected = archived(entry, scan)
            details.clear()
            sim.hits.clear()
            phase, origin = "reset", sim.time
            initial = sim.reset(reset_pose(case), q[0], case["goal"])
            reset_hits = sorted(sim.hits)
            phase, origin = "scan", sim.time
            observed, links, hits = [], [], []
            for k, cmd in enumerate(scan):
                sim.hits.clear()
                obs = sim.step(cmd[None])[0]
                observed.append(obs)
                links.append(sim.arm.get_link_transforms()[0].copy())
                if sim.hits:
                    hits.append(dict(tick=k, pairs=sorted(sim.hits)))
            observed = np.asarray(observed)
            delta = np.linalg.norm(observed[:, 6:8] - initial[6:8], axis=1) * 1000
            pairs = [(h["tick"], a, b) for h in hits for a, b in h["pairs"] if OBJECT in (a, b)]
            partners = sorted({a if b == OBJECT else b for _, a, b in pairs})
            contact_ticks = [k for k, _, _ in pairs]
            moving = np.flatnonzero(delta > 1.0)
            target = folder / (case["id"] + ".npz")
            with target.open("xb") as dest:
                np.savez(dest, reset=initial, scan=observed, commands=scan, links=np.asarray(links))
            log = folder / (case["id"] + ".json")
            with log.open("x", encoding="utf8") as f:
                json.dump(
                    dict(case=case, reset=reset_hits, hits=hits, contacts=details),
                    f,
                    allow_nan=False,
                )
            item = dict(
                id=case["id"],
                source=path_npz.relative_to(ROOT).as_posix(),
                input_sha=digest(path_npz),
                output_sha=digest(target),
                log_sha=digest(log),
                reset_exact=home.tobytes() == initial.tobytes(),
                scan_exact=expected.tobytes() == observed.tobytes(),
                max_archive_error=float(np.max(np.abs(expected - observed))),
                peak_shift_mm=float(delta.max()),
                end_shift_mm=float(delta[-1]),
                first_mm=int(moving[0]) if moving.size else None,
                jaw_N=float(np.max(observed[:, 19:21])),
                links=partners,
                first_hit=min(contact_ticks, default=None),
                last_hit=max(contact_ticks, default=None),
                substep_contacts=len(details),
            )
            print("HITS", item, flush=True)
            records.append(item)
    finally:
        # PhysX unsubscribes when the last reference is released.
        del subscription
    files = [
        HERE,
        ROOT / "scripts/simv4_physx.py",
        ROOT / "src/simv4_action.py",
        ROOT / "src/simv4_wrist.py",
        ROOT / "src/simv4_cases.py",
        ROOT / "sim/robot.usda",
        ROOT / "sim/workcell.usda",
        ROOT / "sim/so101_pick_place.usda",
    ]
    meta = dict(
        schema="clearance-1",
        hz=HZ,
        ends=ends.tolist(),
        rows=records,
        links=list(getattr(sim.arm.shared_metatype, "link_names", ())),
        callback_errors=errors,
        files={p.relative_to(ROOT).as_posix(): digest(p) for p in files},
    )
    with (folder / "summary.json").open("x", encoding="utf8") as f:
        json.dump(meta, f, indent=2, allow_nan=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kit", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--name", default="pilot")
    parser.add_argument("--ids", nargs="+", default=DEFAULT)
    args = parser.parse_args()
    if not __debug__ or not re.fullmatch("[a-z0-9][a-z0-9_-]{0,47}", args.name):
        parser.error("Нужно новое имя запуска, проверки обязательны")
    folder = EXP / args.name
    if folder.exists():
        raise FileExistsError(folder)
    if not args.kit:
        check(3350, 0, 250, commit=2780)
        rc = kit(HERE, sys.argv[1:])
        if rc or not (folder / "summary.json").is_file():
            raise RuntimeError(f"Диагностика прервана, код {rc}")
        print("OUTPUT", folder, flush=True)
        return
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "-1" and len(set(args.ids)) == len(args.ids)
    lookup = sources()
    selected = [lookup[key] for key in args.ids]
    folder.mkdir(parents=True)
    from simv4_physx import Sim, boot

    app = boot()
    try:
        sim = Sim(debug=True)
        try:
            report(sim, selected, folder)
        finally:
            sim.close()
    finally:
        app.shutdown()


if __name__ == "__main__":
    main()
