"""Однократный синхронный запуск блока с контролем памяти и сохранением stdout."""

from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
import os
import secrets
import subprocess
import sys
import time
import psutil
import simv4_piwide_base as b


def commands(args):
    tag = args.model
    phase = args.phase
    stage = args.stage
    if phase in ("smoke", "cache", "fit", "predict", "learn"):
        b.need(tag in b.MODELS, "Требуется --model pi0 или --model pi05")
    if phase == "smoke":
        stages = ["smoke"]
    elif phase == "learn":
        stages = ["train", "dev"]
    else:
        stages = [stage]
    if phase in ("smoke", "learn", "cache"):
        yield (
            "cache",
            [
                "--model",
                tag,
                "--stage",
                *stages,
                "--group",
                str(args.group),
                "--batch",
                str(args.cache_batch),
                "--budget",
                str(args.budget),
            ],
            "gpu",
        )
    if phase in ("smoke", "learn", "fit"):
        params = ["fit", "--model", tag, "--batch", str(args.batch), "--budget", str(args.budget)]
        if phase == "smoke":
            params.append("--pilot")
        if args.steps:
            params += ["--steps", str(args.steps)]
        if args.lr:
            params += ["--lr", str(args.lr)]
        yield "fit", params, "gpu"
    if phase in ("predict", "learn"):
        b.need(stage in b.COUNTS and (phase != "learn" or stage == "dev"))
        yield (
            "fit",
            [
                "predict",
                "--model",
                tag,
                "--stage",
                stage,
                "--batch",
                str(args.batch),
                "--budget",
                str(args.budget),
            ],
            "gpu",
        )
    if phase in ("scan", "physics"):
        b.need(stage in b.COUNTS)
        if phase == "scan":
            variants = ["key4"]
        else:
            variants = args.variant
            b.need(
                variants and len(variants) == len(set(variants)) and "key4" not in variants,
                "Требуются разные --variant, кроме key4",
            )
        for variant in variants:
            if variant == "geometry" and not (b.OUT / stage / "predictions/geometry.json").exists():
                yield "control", [stage], "cpu"
            yield (
                "sim",
                ["--stage", stage, "--variant", variant],
                "gpu" if phase == "scan" else "kit",
            )
            yield "audit", ["--stage", stage, "--variant", variant], "cpu"


def resource(tree):
    private = 0
    peak = 0
    live = 0
    for p in tree:
        try:
            record = p.memory_info()
            private += record.private
            peak += record.peak_pagefile
            live += 1
        except psutil.Error:
            pass
    return private // 2**20, peak // 2**20, live


def launch(name, params, kind, args):
    if args.stop_at and name in ("cache", "fit"):
        params = [*params, "--stop-at", args.stop_at]
    cmd = [sys.executable, "-B", "-X", "utf8", "-u", f"scripts/simv4_piwide_{name}.py", *params]
    if args.plan_only:
        print(kind, subprocess.list2cmdline(cmd), flush=True)
        return
    b.need(not (b.OUT / "pause").exists(), "Включён запрос паузы")
    if args.stop_at:
        b.need(
            datetime.fromisoformat(args.stop_at).timestamp() > time.time() + 8, "Окно закончилось"
        )
    if kind == "gpu":
        initial = b.preflight(commit=6950, vram=5800)
    elif kind == "kit":
        initial = b.preflight(commit=3450, ram=3500, vram=0, disk=1250)
    else:
        initial = b.light()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    label = "-".join(
        [stamp, args.phase, args.stage, args.model or "all", name, secrets.token_hex(2)]
    )
    directory = b.OUT / "logs"
    directory.mkdir(exist_ok=True, parents=True)
    log = directory / (label + ".log")
    halt = directory / (label + ".pause")
    started = time.perf_counter()
    env = dict(os.environ, PIWIDE_HOST_PAUSE=str(halt), PYTHONUTF8="1", PYTHONUNBUFFERED="1")
    peak = peak_sum = 0
    low = 2**32
    low_ram = 2**32
    samples = 0
    abort = False
    b.log("PIWIDE_START", label=label, cmd=cmd, initial=initial, path=str(log))
    with log.open("xb") as file:
        child = subprocess.Popen(
            cmd,
            cwd=b.ROOT,
            env=env,
            stdout=file,
            stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        p = psutil.Process(child.pid)
        while child.poll() is None:
            clock = b.memory()
            try:
                team = [p, *p.children(recursive=True)]
            except psutil.Error:
                team = [p]
            now, worst, count = resource(team)
            peak = max(peak, now)
            peak_sum = max(peak_sum, worst)
            samples += 1
            low = min(low, clock["commit_mib"])
            low_ram = min(low_ram, clock["free_mib"])
            if not abort and (min(low, low_ram) < 1650 or (kind == "gpu" and peak > 5350)):
                halt.write_text(json.dumps(dict(private=peak, commit=low, ram=low_ram)), "utf8")
                abort = True
                b.log("PIWIDE_PAUSE", label=label, private=peak, commit=low, ram=low_ram)
            if not samples % 80:
                b.log(
                    "PIWIDE_PROGRESS",
                    label=label,
                    seconds=round(time.perf_counter() - started, 1),
                    private_mib=now,
                    peak_mib=peak,
                    low_commit_mib=low,
                    live=count,
                )
            try:
                child.wait(0.25)
            except subprocess.TimeoutExpired:
                pass
    note = dict(
        label=label,
        cmd=cmd,
        exit_code=child.returncode,
        wall_s=round(time.perf_counter() - started, 3),
        initial=initial,
        samples=samples,
        max_private_mib=peak,
        sum_reported_peaks_mib=peak_sum,
        min_commit_mib=low,
        min_ram_mib=low_ram,
        requested_pause=abort,
        log_sha256=b.sha(log),
    )
    b.save(log.with_suffix(".json"), note)
    b.log("PIWIDE_STOP", **note)
    lines = log.read_text("utf8", errors="replace").splitlines()
    for text in lines[-(20 if child.returncode else 3) :]:
        print(text, flush=True)
    if child.returncode:
        raise SystemExit(child.returncode)
    if abort:
        raise SystemExit(71)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "phase", choices=("scan", "smoke", "learn", "cache", "fit", "predict", "physics")
    )
    p.add_argument("--model", choices=b.MODELS)
    p.add_argument("--stage", choices=("train", *b.COUNTS), default="dev")
    p.add_argument(
        "--variant", nargs="+", choices=("geometry", "pi0", "pi05", "pi0-blind", "pi05-blind")
    )
    p.add_argument("--stop-at")
    p.add_argument("--plan-only", action="store_true")
    p.add_argument("--group", type=int, choices=(1, 2, 3, 6, 9), default=6)
    p.add_argument("--budget", type=int, default=2750)
    p.add_argument("--batch", type=int, choices=(4, 8, 16, 32), default=16)
    p.add_argument("--cache-batch", type=int, choices=(1, 2, 4, 6), default=4)
    p.add_argument("--steps", type=int)
    p.add_argument("--lr", type=float)
    options = p.parse_args()
    b.need(not options.stop_at or options.stop_at.endswith("Z"))
    for job in commands(options):
        launch(*job, options)
