"""Парная проверка двух локализаторов YOLO на одинаково заданных физических падениях."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from types import SimpleNamespace
import simv4_tumble as drop
from simv4_budget import OUT, ROOT, check, kit

EXP = drop.EXP
PLAN = EXP / "six-protocol.json"
SELECTION = EXP / "six-selection.json"
GROUPS = {"six_dev": (78_000_000, 96), "six_test": (79_000_000, 384)}
SOURCE = Path(__file__).resolve()


def read(p):
    return json.loads(p.read_bytes())


def sequence(split):
    # У исходного модуля нет параметра seed. Регистрируем два новых ключа только в текущем процессе.
    if split not in GROUPS or split in drop.SPLITS:
        raise ValueError(split)
    drop.SPLITS[split] = GROUPS[split]
    try:
        return drop.sequence(split)
    finally:
        del drop.SPLITS[split]


def protocol():
    from src.simv4_cases import fingerprint
    from src.simv4_manifest import digest

    return dict(
        schema="six-paired-v1",
        primary=digest(drop.SELECTION),
        method=digest(drop.PLAN),
        cases={
            k: dict(first=beg, n=n, sha=fingerprint(sequence(k))) for k, (beg, n) in GROUPS.items()
        },
        model=drop.MODEL,
        candidates=["base", "six"],
        render="raster_fast",
        objective="Same success plus return as tumble, strict endpoint full plus return. All drops count.",
        comparison="Switch only the object pose regressor after YOLO confirmation. Same seed, full scan, "
        "same weights and settings within each comparison. Report the actual reset differences.",
        decision="Report both. Prefer six if it has no fewer completed and strictly more completed_full "
        "in test. Do not change the pre-existing key4 test. No re-training on test data.",
    )


def hashes():
    from src.simv4_manifest import digest
    from src.simv4_rgb6 import DEFAULT, validate

    validate()
    paths = [
        PLAN,
        SOURCE,
        ROOT / "src/simv4_rgb6.py",
        DEFAULT,
        DEFAULT.with_suffix(".json"),
        ROOT / "scripts/simv4_graph.py",
        ROOT / "scripts/simv4_graph_service.py",
        OUT / "graph4b/verification.json",
    ]
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in paths}


def selection():
    from src.simv4_manifest import digest

    assert read(PLAN) == protocol()
    a = SimpleNamespace(**drop.MODEL, split="six_test")
    return dict(files=drop.dependencies(a), extra=hashes(), plan=digest(PLAN))


class Service:
    """Вторая сторона соединения принимает только изображения RGB и измеренные состояния."""

    def __init__(self, variant):
        import numpy as np
        from simv4_predict import make_policy
        from simv4_graph_service import validate
        from simv4_graph import TwoViewGraph

        spec = SimpleNamespace(checkpoint="key4", vision=drop.MODEL["vision"], budget=2410)
        self.policy = model = make_policy(spec)
        self.sha = model.sha
        assert self.sha == validate("key4")
        if variant == "six":
            from src.simv4_rgb6 import localizer

            model.localizer = localizer
        elif variant != "base":
            raise ValueError(variant)
        self.graph = None
        reference = model.batch

        def fast(images, q, f):
            if self.graph is None:
                self.graph = TwoViewGraph(model, images, q, f)
                a, b = reference(images, q, f), self.graph(images, q, f)
                np.testing.assert_array_equal(a, b)
                return b
            return self.graph(images, q, f)

        model.batch = fast

    def predict(self, frames):
        h = hashlib.sha256()
        for q, rgb in frames:
            h.update(rgb)
        try:
            p = self.policy.predict(frames)
        except ValueError as e:
            p = dict(error=str(e))
        return dict(**p, rgb_sha256=h.hexdigest(), engine="graph4b")


def parent(args):
    from simv4_pool import Broker
    from src.simv4_cases import save
    from src.simv4_manifest import digest

    check(6400, 4350, 1550, commit=6040)
    frozen = selection()
    if args.split == "six_test":
        assert read(SELECTION) == frozen
    server = Broker(Service(args.variant), "key4")
    try:
        os.environ.update(SIMV4_PIPE=server.path, SIMV4_NONCE=server.auth.hex())
        check(3300, 1400, 1024, commit=1780)
        folder = OUT / args.run
        code = kit(SOURCE, sys.argv[1:])
        if code or server.errors or not (folder / "result.json").exists():
            raise RuntimeError((code, server.errors, args.run))
        result = read(folder / "result.json")
        assert server.calls == result["attempted"] + result["retried"]
        assert frozen == selection()
        receipt = dict(
            frozen=frozen,
            variant=args.variant,
            calls=server.calls,
            spec=digest(folder / "run.json"),
            logs=digest(folder / "episodes.jsonl"),
        )
        save(folder / "six.json", receipt)
        print("SIX", args.run, result, flush=True)
    finally:
        server.close()


def audit(name):
    from simv4_tumble_audit import audit_drop, audit_episode, report
    from so101_kinematics import SO101Kinematics
    from src.simv4_render import Renderer
    from src.simv4_cases import SETUP, CELL, HZ, save, fingerprint
    from src.simv4_manifest import digest
    from src.simv4_wrist import stations
    import numpy as np

    folder = OUT / name
    row = read(folder / "six.json")
    assert row["frozen"] == selection()
    assert digest(folder / "run.json") == row["spec"]
    spec = read(folder / "run.json")
    args = SimpleNamespace(**spec["args"])
    assert args.variant == row["variant"] and args.run == name
    assert all(getattr(args, k) == v for k, v in drop.MODEL.items())
    assert spec["files"] == row["frozen"]["files"]
    assert spec["hz"] == HZ and spec["cell"] == CELL and spec["setup"] == SETUP
    cases = sequence(args.split)
    assert cases == spec["cases"] and spec["hash"] == fingerprint(cases)
    model = read(folder / "policy.json")
    assert (
        model["sha256"] == read(drop.SELECTION)["policy_sha256"] and model["checkpoint"] == "key4"
    )
    np.testing.assert_allclose(model["views"], stations(), atol=1.0e-8)
    res = read(folder / "result.json")
    assert digest(folder / "episodes.jsonl") == res["logs_sha256"] == row["logs"]
    rows = [json.loads(line) for line in (folder / "episodes.jsonl").read_bytes().splitlines()]
    renderer = Renderer(SO101Kinematics(), SETUP, fast=True, cache_views=0)
    tracks = {}
    for case, episode in zip(cases, rows, strict=True):
        key = case["id"] + ".npz"
        for kind, path in (("track", key), ("drop", "drops/" + key)):
            tracks[path] = digest(folder / path)
            assert tracks[path] == episode[kind + "_sha256"]
        with (
            np.load(folder / "drops" / key, allow_pickle=False) as d,
            np.load(folder / key, allow_pickle=False) as log,
        ):
            if audit_drop(case, episode, d["pose"], d["track"]):
                audit_episode(case, episode, log, folder, renderer)
                for decision in episode["decisions"]:
                    p = decision["prediction"]
                    if "estimate" in p:
                        assert (p["estimate"].get("pose_model") == "rgb6-1") == (
                            args.variant == "six"
                        )
            else:
                np.testing.assert_array_equal(log["reset"], episode["initial"])
    assert all(res[k] == v for k, v in drop.totals(rows).items())
    assert row["calls"] == sum(t["scans"] for t in rows)
    save(folder / "tracks.json", tracks)
    a = dict(
        report(rows),
        receipt=digest(folder / "six.json"),
        files=fingerprint(tracks),
        run=name,
        variant=args.variant,
        split=args.split,
        cases=spec["hash"],
        rgb_replayed=True,
    )
    save(folder / "audit.json", a)
    print("AUDIT", name, a["completed"], a["completed_full"], a["outcomes"], flush=True)
    return a, rows


def compare(names):
    import numpy as np
    from src.simv4_cases import save
    from src.simv4_manifest import digest

    (base, first), (six, second) = map(audit, names)
    assert base["variant"] == "base" and six["variant"] == "six"
    split = base["split"]
    assert six["split"] == split and base["cases"] == six["cases"]
    stats = {}
    for key in ("success", "full"):
        pairs = np.array(
            [
                [int(x[key] and x["returned"]), int(y[key] and y["returned"])]
                for x, y in zip(first, second, strict=True)
            ]
        )
        stats[key] = dict(
            base_only=int((pairs[:, 0] > pairs[:, 1]).sum()),
            six_only=int((pairs[:, 0] < pairs[:, 1]).sum()),
            both=int(pairs.all(1).sum()),
            neither=int((~pairs.any(1)).sum()),
        )
    eq = sum(x["initial"] == y["initial"] for x, y in zip(first, second, strict=True))
    dist = [
        np.linalg.norm(np.array(x["reset_center_xy"]) - y["reset_center_xy"]) * 1000
        for x, y in zip(first, second)
    ]

    def view(r):
        return r["decisions"][0]["prediction"]["rgb_sha256"] if r["scans"] else None

    matches = sum(view(x) == view(y) and bool(view(x)) for x, y in zip(first, second))
    final = split == "six_test"
    if final:
        assert read(SELECTION) == selection()
    outcome = dict(
        base=base,
        six=six,
        pairs=stats,
        equal_reset=eq,
        equal_first_rgb=matches,
        max_reset_center_delta_mm=float(max(dist)),
        median_reset_center_delta_mm=float(np.median(dist)),
        prefer_six=bool(
            six["completed"] >= base["completed"] and six["completed_full"] > base["completed_full"]
        ),
        plan_sha=digest(PLAN),
    )
    path = EXP / "results-six.json" if final else OUT / names[1] / "paired.json"
    if path.exists() and read(path) != outcome:
        raise ValueError("Контрольный отчёт уже существует")
    save(path, outcome)
    print("PAIRED", stats, eq, matches, max(dist), flush=True)


def main():
    if not __debug__:
        raise RuntimeError("Требуется проверка утверждений")
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--freeze", choices=["protocol", "test"])
    group.add_argument("--run")
    group.add_argument("--audit", nargs=2, metavar=("BASE", "SIX"))
    p.add_argument("--variant", choices=["base", "six"], default="six")
    p.add_argument("--split", choices=GROUPS, default="six_dev")
    p.add_argument("--kit", action="store_true", help=argparse.SUPPRESS)
    p.set_defaults(**drop.MODEL, snapshots=3)
    args = p.parse_args()
    if args.freeze:
        from src.simv4_cases import save

        path, item = (PLAN, protocol()) if args.freeze == "protocol" else (SELECTION, selection())
        if path.exists() and read(path) != item:
            raise ValueError("Условия уже сохранены")
        save(path, item)
        print("LOCK", path)
        return
    for name in args.audit or [args.run]:
        if not re.fullmatch("[A-Za-z0-9_-]+", name):
            p.error("Нужно простое имя прогона")
    if args.audit:
        return compare(args.audit)
    if (OUT / args.run).exists():
        p.error("Нужно новое имя прогона")
    os.environ.update(SIMV4_RTX_WHITE="0", SIMV4_VISION=args.vision, NVIDIA_TF32_OVERRIDE="0")
    if not args.kit:
        return parent(args)
    if "SIMV4_PIPE" not in os.environ:
        raise ValueError("Нет сервиса визуальной политики")
    app = drop.boot()
    try:
        assert read(PLAN) == protocol()
        sim = drop.DropSim()
        try:
            drop.evaluate(sim, args, sequence(args.split))
        finally:
            sim.close()
    finally:
        app.shutdown()


if __name__ == "__main__":
    main()
