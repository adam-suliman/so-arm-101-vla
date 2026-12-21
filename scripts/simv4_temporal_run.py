"""Исключительно симуляция. Подавать MotionPlan среднее доступных прогнозов одного и того же такта."""

from __future__ import annotations
import argparse
import os
from pathlib import Path
import re
import sys
from simv4_budget import ROOT, OUT, check, kit
import simv4_horizon_run as runner
from src.simv4_temporal import Mixture, COUNT
from src.simv4_cases import save
from src.simv4_manifest import digest


def hashes():
    return {
        f.relative_to(ROOT).as_posix(): digest(f)
        for f in [
            Path(__file__).resolve(),
            ROOT / "src/simv4_temporal.py",
            ROOT / "scripts/simv4_temporal_audit.py",
        ]
    }


class Ensemble:
    def __init__(self, base, options):
        self.base = base
        self.sha = base.sha
        self.use_six = options.vision == "six"
        self.mixer = Mixture(options.windows, options.growth)

    def act(self, q, rgb, features, tick):
        data = self.base.act(q, rgb, features, tick)
        data["forecast"] = data["actions"]
        data["actions"] = self.mixer.apply(tick, data["forecast"]).tolist()
        return data


def parent(a):
    check(6600, 4430, 1400 + a.count * 3, commit=6360)
    monitor = hashes()
    deps = runner.dependencies(a)
    from simv4_horizon_model import Wrist

    model = Ensemble(Wrist(a.checkpoint), a)
    server = runner.Stream(model, a.checkpoint)
    try:
        check(3400, 1200, 1050, commit=2110)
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
        assert runner.read(d / "result.json")["query_count"] == server.calls
        assert runner.read(d / "run.json")["files"] == deps and hashes() == monitor
        save(
            d / "mixture.json",
            dict(
                args=vars(a),
                files=monitor,
                calls=server.calls,
                result=digest(d / "result.json"),
                command=sys.argv[1:],
            ),
        )
    finally:
        server.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    p.add_argument("--checkpoint", default="horizon-1")
    p.add_argument("--attempts", type=int, default=1, choices=(1, 2))
    p.add_argument("--split", default="dev_anywhere")
    p.add_argument("--begin", type=int, default=450000)
    p.add_argument("--scene", type=float, nargs=5)
    p.add_argument("--vision", choices=("multi", "six"), default="multi")
    p.add_argument("--count", type=int, default=48)
    p.add_argument("--windows", type=int, choices=range(1, COUNT + 1), default=5)
    p.add_argument("--growth", type=float, default=-0.55)
    args = p.parse_args()
    if (
        not __debug__
        or not all(re.fullmatch(r"[a-z0-9_-]+", s) for s in (args.run, args.checkpoint))
        or not args.run.startswith("tempo-")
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
