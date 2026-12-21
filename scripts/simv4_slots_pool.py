"""До двух независимых миров PhysX с одной копией предиктора и отдельной памятью каждого клиента."""

from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

from simv4_budget import SIM, OUT, ROOT, free, check
import simv4_slots_space as s
from simv4_slots_space import save, read, digest, seal

HERE = Path(__file__).resolve()
TEST = OUT / "slots-pool-pilot"
PROOF = TEST / "equivalence.json"
PILOTS = (("sides_demo", 812000), ("demo_drop", 813000))
ORDER = ("field", "near", "sides", "flush", "edge", "drop")


def pilot(split, first, branch):
    name = s.PREFIX + "demo-" + str(first) + "-" + branch
    return s.options(
        "demo",
        demo=SimpleNamespace(
            group="demo", run=name, split=split, begin=first, count=12, scene=None, paired=None
        ),
    )


def argv(a):
    if a.group != "demo":
        return ["--run", a.group]
    return ["--demo", a.split, "--begin", str(a.begin), "--count", str(a.count), "--name", a.run]


def proof():
    # Ignore timers only. Bit-exact traces, forecast arrays, decisions and input hashes must agree.
    check(3250, 0, 550, commit=2510)
    summary = read(TEST / "time.json")
    assert summary["script"] == digest(HERE)
    compared = predictions = steps = 0
    inputs = {}
    for key in PILOTS:
        first, other = (OUT / pilot(*key, b).run for b in ("a", "b"))
        spec = read(first / "run.json")
        assert spec["cases"] == read(other / "run.json")["cases"]
        for d in (first, other):
            checked = read(d / "checked.json")
            assert checked["spec"] == digest(d / "run.json") and checked["rows"] == digest(
                d / "episodes.jsonl"
            )
            inputs[d.name] = digest(d / "checked.json")
        with (
            (first / "episodes.jsonl").open(encoding="utf8") as aa,
            (other / "episodes.jsonl").open(encoding="utf8") as bb,
        ):
            for x, y in zip(aa, bb, strict=True):
                baseline, candidate = json.loads(x), json.loads(y)
                for row in (baseline, candidate):
                    row.pop("wall")
                    for decision in row["decisions"]:
                        for block in decision["blocks"]:
                            block.pop("ms")
                if baseline != candidate:
                    raise RuntimeError(("Различие с последовательным исполнением", baseline["id"]))
                assert (
                    digest(first / (baseline["id"] + ".npz"))
                    == digest(other / (baseline["id"] + ".npz"))
                    == baseline["track_sha"]
                )
                compared += 1
                predictions += baseline["n_actions"]
                steps += baseline["total_steps"]
    assert compared == 24 and predictions > 0
    result = dict(
        pairs=compared,
        forecasts=predictions,
        ticks=steps,
        script=digest(HERE),
        audit=inputs,
        pilot=digest(TEST / "time.json"),
        selection=digest(s.L),
    )
    seal(PROOF, result)
    print("EQUAL", compared, predictions, steps)


def launch(a, model, lock, bundle):
    seq, inputs = s.verify(a)
    d = OUT / a.run
    path = bundle / (a.run + "-kit.log")
    start = time.perf_counter()
    # Separate path, credentials, connection, feature history, and temporal ensemble per world.
    stream = s.control.Stream(s.Ensemble(model, a), a.checkpoint)
    stream.lock = lock
    try:
        tmp = ROOT / ".cache/simv4-tmp"
        tmp.mkdir(exist_ok=True)
        shared = [
            SIM / "exts/omni.isaac.ml_archive/pip_prebundle",
            *SIM.glob("extscache/omni.kit.pip_archive-*/pip_prebundle"),
        ]
        env = stream.env()
        env.pop("PYTHONEXE", None)
        env.update(
            PYTHONUTF8="1",
            PYTHONUNBUFFERED="1",
            PYTHONPATH=os.pathsep.join(map(str, shared)),
            ISAACSIM_PATH=str(SIM),
            OMNI_KIT_ACCEPT_EULA="YES",
            PRIVACY_CONSENT="0",
            TMP=str(tmp),
            TEMP=str(tmp),
            OPENBLAS_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            NUMEXPR_NUM_THREADS="1",
            TBB_NUM_THREADS="4",
            CUDA_VISIBLE_DEVICES="-1",
        )
        with path.open("xb") as log:
            code = subprocess.call(
                [str(SIM / "python.bat"), "-B", "-u", str(s.HERE), "--kit", *argv(a)],
                cwd=ROOT,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
        if code or stream.errors or not (d / "result.json").is_file():
            raise RuntimeError((d, code, stream.errors, stream.calls, path))
        results = read(d / "result.json")
        spec = read(d / "run.json")
        assert spec["files"] == inputs and spec["cases"] == seq and spec["args"] == vars(a)
        assert results["query_count"] == stream.calls and inputs == s.control.dependencies(a)
        record = dict(
            calls=stream.calls,
            files=s.source_files(),
            result=digest(d / "result.json"),
            model=model.sha,
            params=vars(a),
            command=sys.argv[1:],
            pool=bundle.name,
            pool_source=digest(HERE),
        )
        save(d / "execution.json", record)
        row = dict(
            name=a.run,
            calls=stream.calls,
            total=results["n"],
            success=results["completed"],
            full=results["full_cycle"],
            retry=results["retry"],
            seconds=time.perf_counter() - start,
        )
        print("CLOSED", row, flush=True)
        return row
    finally:
        stream.close()


def run(a):
    if a.pilot:
        tasks = [pilot(*item, "b") for item in PILOTS]
        folder = TEST
    else:
        if not re.fullmatch("slots-pool-[a-z0-9-]+", a.run):
            raise ValueError(a.run)
        registered = read(PROOF)
        assert registered["script"] == digest(HERE) and registered["selection"] == digest(s.L)
        assert registered["pairs"] == 24 and registered["pilot"] == digest(TEST / "time.json")
        assert len(set(a.groups)) == len(a.groups) > 0
        tasks = [s.options(x) for x in a.groups]
        folder = OUT / a.run
    for item in tasks:
        if (OUT / item.run).exists():
            raise FileExistsError(item.run)
    check(7530, 4800, 2300 + 3 * sum(t.count for t in tasks), commit=6970)
    os.environ.update(SIMV4_RTX_WHITE="0", NVIDIA_TF32_OVERRIDE="0")
    folder.mkdir(exist_ok=False)
    started = time.perf_counter()
    cfg = dict(
        series=[vars(task) for task in tasks],
        script=digest(HERE),
        sequence=argv(tasks[0]),
        models=digest(s.L),
        proof=None if a.pilot else digest(PROOF),
        policy="One CUDA graph. Separate handles and histories. "
        "Only one query per connection at a time. Measurement and actuation do not cross worlds.",
    )
    save(folder / "configuration.json", cfg)
    assert len({task.checkpoint for task in tasks}) == 1
    from simv4_slots_model import Wrist

    model = Wrist(tasks[0].checkpoint)
    lock = threading.Lock()
    running = []
    samples = []
    results = []
    last = -60.0
    with ThreadPoolExecutor(max_workers=2) as pool:
        while tasks or running:
            for job in list(running):
                if job.done():
                    results.append(job.result())
                    running.remove(job)
            now = time.perf_counter() - started
            status = free()
            samples.append(dict(t=now, n=len(running), **status))
            if not len(samples) % 12 or not running:
                print("CAPACITY", len(running), status, flush=True)
            if tasks and len(running) < 2 and (not running or now - last > 10.0):
                # Start second Kit only after the first 50x6 query, with room for both processes' histories.
                pending = tasks[0]
                need = (2810 + round(0.44 * pending.count)) if running else 2480
                enough = (
                    status["vram"] >= 1490
                    and status["ram"] >= 3890
                    and status["disk"] >= 1300
                    and status.get("commit", 99999) >= need
                )
                if enough:
                    tasks.pop(0)
                    print("DISPATCH", pending.run, status, flush=True)
                    running.append(pool.submit(launch, pending, model, lock, folder))
                    last = now
                elif not running:
                    raise MemoryError(status)
            if running:
                time.sleep(1.5)
    seconds = time.perf_counter() - started
    minimum = min(x.get("commit", 99999) for x in samples)
    save(
        folder / "time.json",
        dict(
            runs=results,
            seconds=seconds,
            minimum=minimum,
            script=digest(HERE),
            samples=samples,
            configuration=digest(folder / "configuration.json"),
        ),
    )
    print("DONE", len(results), round(seconds, 1), minimum, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    q = p.add_mutually_exclusive_group(required=True)
    q.add_argument("--pilot", action="store_true")
    q.add_argument("--verify", action="store_true")
    q.add_argument("--run")
    p.add_argument("--groups", nargs="+", choices=list(s.SETS), default=list(ORDER))
    o = p.parse_args()
    if not __debug__:
        raise RuntimeError("Нужны проверки")
    if o.verify:
        proof()
    else:
        run(o)
