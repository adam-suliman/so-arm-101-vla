"""Абсолютные команды 50×6 при известном порядке тактов. Передача в исходный контроллер без эксперта."""

from __future__ import annotations
import argparse
import os
import re
from pathlib import Path
import sys
import simv4_horizon_run as runner
from src.benchmark_sources import matches_source

from simv4_budget import check, kit, OUT, ROOT
from simv4_temporal_run import Ensemble, hashes
from simv4_horizon_run import digest, read, save


def dependency_set():
    paths = [
        Path(__file__).resolve(),
        ROOT / "src/simv4_slot_clock.py",
        ROOT / "scripts/simv4_slots_model.py",
        ROOT / "scripts/simv4_slots_audit.py",
    ]
    return {**hashes(), **{f.relative_to(ROOT).as_posix(): digest(f) for f in paths}}


def parent(a):
    check(6600, 4460, 1520 + a.count * 3, commit=6400)
    manifest = dependency_set()
    deps = runner.dependencies(a)
    meta = read(OUT / a.checkpoint / "info.json")
    assert meta["schema"] == "simv4-slots-1"
    for name, sha in meta["sources"].items():
        if name in manifest:
            assert matches_source(name, manifest[name], sha), name
    from simv4_slots_model import Wrist

    network = Ensemble(Wrist(a.checkpoint), a)
    server = runner.Stream(network, a.checkpoint)
    try:
        check(3410, 1220, 1050, commit=2110)
        os.environ.update(SIMV4_PIPE=server.path, SIMV4_NONCE=server.auth.hex())
        args = [
            "--run",
            a.run,
            "--checkpoint",
            a.checkpoint,
            "--vision",
            a.vision,
            "--attempts",
            str(a.attempts),
            "--split",
            a.split,
            "--count",
            str(a.count),
            "--begin",
            str(a.begin),
        ]
        if a.scene:
            args.extend(["--scene", *map(str, a.scene)])
        code = kit(Path(runner.__file__).resolve(), args)
        d = OUT / a.run
        if code or server.errors or not (d / "result.json").exists():
            raise RuntimeError((code, server.errors, a.run, server.calls))
        assert read(d / "result.json")["query_count"] == server.calls
        assert read(d / "run.json")["files"] == deps and dependency_set() == manifest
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
        save(
            d / "slots.json",
            dict(
                schema="slots-rollout-v1",
                files=manifest,
                mixture=digest(d / "mixture.json"),
                clock=meta["args"]["clock"],
                hint=meta["args"]["hint"],
                denoise=meta["args"]["denoise"],
            ),
        )
    finally:
        server.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--attempts", type=int, default=1, choices=(1, 2))
    p.add_argument("--split", default="dev_anywhere")
    p.add_argument("--begin", type=int, default=450000)
    p.add_argument("--scene", type=float, nargs=5)
    p.add_argument("--vision", choices=("multi", "six"), default="multi")
    p.add_argument("--count", type=int, default=48)
    p.add_argument("--windows", type=int, default=1, choices=range(1, 6))
    p.add_argument("--growth", type=float, default=0.0)
    args = p.parse_args()
    if (
        not __debug__
        or not re.fullmatch("tempo-slots-[a-z0-9-]+", args.run)
        or not re.fullmatch("slots-[a-z0-9-]+", args.checkpoint)
        or not -8 <= args.growth <= 8
        or (OUT / args.run).exists()
        or not 0 <= args.begin <= 1000000 - args.count
        or not 1 <= args.count <= 4096
        or (args.scene and args.count != 1)
    ):
        p.error("Проверьте диапазоны и имена")
    os.environ.update(SIMV4_RTX_WHITE="0", NVIDIA_TF32_OVERRIDE="0")
    parent(args)


if __name__ == "__main__":
    main()
