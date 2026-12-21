"""Paired precision experiment on the original SO-101 mat. The --pair operation needs CUDA and Kit."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import secrets
import subprocess
import sys
import traceback

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ.update(SIMV4_RTX_WHITE="0", NVIDIA_TF32_OVERRIDE="0")

import simv4_precision_plan as config
from simv4_precision_plan import ARMS, ROOT, OUT, ext, read, digest, seal
from simv4_precision_service import PrecisionStream
from simv4_budget import check, kit

HERE = Path(__file__).resolve()
PAIRS = ("known", "pilot", "test")
ALL = PAIRS + ("demo",)
STAGES = {
    "run": "transport.json",
    "audit": "checked.json",
    "confirm": "confirmed.json",
    "rephysics": "physical.json",
}


def reserve(n):
    return dict(ram=7040, vram=4650, disk=1690 + 4 * n, commit=6740)


def parent(a, rows, files):
    d = OUT / a.run
    if d.exists():
        raise FileExistsError(d)
    check(**reserve(len(rows)))
    from simv4_slots_model import Wrist

    stream = ext.control.Stream if a.precision == "base" else PrecisionStream
    # Only the chosen checkpoint and ordinary mixer options are needed in the predictor.
    from types import SimpleNamespace

    knobs = SimpleNamespace(windows=1, growth=0.0, vision="six")
    server = stream(ext.Ensemble(Wrist(a.checkpoint), knobs), a.checkpoint)
    try:
        check(3400, 1200, 990, commit=2160)
        os.environ.update(SIMV4_PIPE=server.path, SIMV4_NONCE=server.auth.hex())
        rc = kit(HERE, sys.argv[1:])
        if rc or server.errors or not (d / "result.json").is_file():
            raise RuntimeError((a.run, rc, server.errors, server.calls))
        spec = read(d / "run.json")
        actual = read(d / "result.json")
        assert spec["files"] == files and spec["cases"] == rows and spec["args"] == vars(a)
        assert actual["query_count"] == server.calls and server.model.sha == digest(
            OUT / a.checkpoint / "best.safetensors"
        )
        assert actual["spec"] == digest(d / "run.json") and actual["rows"] == digest(
            d / "episodes.jsonl"
        )
        seal(
            d / "transport.json",
            dict(
                n=server.calls,
                model=server.model.sha,
                arm=a.precision,
                result=digest(d / "result.json"),
            ),
        )
        print(
            "PRECISION_SIM",
            a.run,
            actual["outcomes"],
            actual["completed"],
            actual["full_cycle"],
            flush=True,
        )
    finally:
        server.close()


def simulated(stage, prepared):
    from simv4_physx import Sim, boot

    app = boot()
    try:
        sim = Sim()
        try:
            if stage == "run":
                ext.simulation(sim, *prepared)
            else:
                assert stage == "rephysics"
                from simv4_precision_audit import physical

                physical(sim, *prepared)
        finally:
            sim.close()
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        app.shutdown()


def stage_call(stage, phase, arm, run):
    """Fresh processes ensure that a policy, confirmation and a PhysX replay never overlap."""
    assert stage in STAGES
    params = ["--" + stage, phase, "--arm", arm]
    if phase == "demo":
        params.extend(["--name", run])
    path = OUT / (run + "-" + stage + "-" + secrets.token_hex(4) + ".log")
    print("BEGIN", run, stage, path, flush=True)
    with path.open("xb") as file:
        with subprocess.Popen(
            [sys.executable, "-B", "-u", "-X", "utf8", str(HERE), *params],
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        ) as child:
            for line in child.stdout:
                file.write(line)
                if line.startswith(
                    (b"EXTENDED ", b"PRECISION_", b"VERIFIED", b"FAILED", b"BUDGET")
                ):
                    print(line.decode("utf8", errors="replace").rstrip(), flush=True)
                    file.flush()
    if child.returncode:
        with path.open("rb") as f:
            f.seek(max(0, path.stat().st_size - 4096))
            print(f.read().decode("utf8", errors="replace"), file=sys.stderr)
        raise RuntimeError(f"Прерван этап {stage}. Журнал {path}")
    assert (OUT / run / STAGES[stage]).is_file()


def cycle(phase, arm, *, demo_name=None, stages=tuple(STAGES)):
    a, _, _ = config.setup(phase, arm, demo_name=demo_name)
    d = OUT / a.run
    for stage in stages:
        complete = d / STAGES[stage]
        if complete.exists():
            print("ALREADY", a.run, stage, digest(complete), flush=True)
        else:
            stage_call(stage, phase, arm, a.run)
    return a.run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kit", action="store_true", help=argparse.SUPPRESS)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument(
        "--plan",
        action="store_true",
        help="Freeze the two independent scene lists and source hashes",
    )
    task.add_argument(
        "--pair", choices=PAIRS, help="CUDA/Kit runs and verification, one arm after the other"
    )
    task.add_argument(
        "--compare", choices=PAIRS, help="Read and compare verified runs without CUDA or Kit"
    )
    for stage in STAGES:
        task.add_argument("--" + stage, choices=ALL)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--name", help=argparse.SUPPRESS)
    cli = parser.parse_args()
    if not __debug__:
        parser.error("Enable Python assertions")
    if cli.plan or cli.pair or cli.compare:
        if cli.kit or cli.arm or cli.name:
            parser.error("No --kit/--arm/--name in group commands")
        if cli.plan:
            return config.register()
        from simv4_precision_audit import comparison

        if cli.pair:
            for arm in ARMS:
                cycle(cli.pair, arm)
        return comparison(cli.pair or cli.compare)
    stage = next(item for item in STAGES if getattr(cli, item))
    phase = getattr(cli, stage)
    if not cli.arm or bool(cli.name) != (phase == "demo"):
        parser.error("A single stage requires --arm. The demo also requires --name.")
    prepared = config.setup(phase, cli.arm, demo_name=cli.name)
    if cli.kit:
        if stage not in ("run", "rephysics"):
            parser.error("This stage must run outside Kit")
        return simulated(stage, prepared)
    if stage == "run":
        return parent(*prepared)
    if stage == "rephysics":
        from simv4_precision_audit import checked

        d, _ = checked(*prepared)
        check(3360, 0, 900, commit=2850)
        rc = kit(HERE, sys.argv[1:])
        if rc or not (d / "physical.json").is_file():
            raise RuntimeError((d.name, rc))
        assert read(d / "physical.json")["checked"] == digest(d / "checked.json")
        return
    if stage == "audit":
        check(3230, 0, 260, commit=2560)
        from simv4_precision_audit import audit

        return audit(*prepared)
    assert stage == "confirm"
    check(4190, 1900, 260, commit=4300)
    from simv4_precision_audit import confirm

    return confirm(*prepared)


if __name__ == "__main__":
    main()
