"""Два CPU-процесса PhysX и один Wrist для зарегистрированной серии slots-extended."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

from simv4_budget import ROOT, SIM, OUT, check, free

if "--kit" not in sys.argv:
    sys.path.append(str(ROOT / ".cache/simv4-extra"))

import simv4_slots_extended as ex
from simv4_slots_extended import digest, fingerprint, read

HERE = Path(__file__).resolve()
# Original sequential pilot, already audited by slots_extended and rephysics.
ORIGINAL = "ba75c1fecb7d5101594b45df02099129e03ff34bdf7af08de4353581d1413da0"
JOURNAL = "episodes.jsonl"
FILES = ("run.json", JOURNAL, "progress.json", "result.json", "transport.json")
N = {"pilot": 24, "test": 768}
TIMERS = re.compile(rb'("(?:wall|ms)": )-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?')


def write(path, obj):
    """Use the original JSON representation, but never replace an existing file."""
    with path.open("x", encoding="utf8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def hashes(folder, names):
    return {name: digest(folder / name) for name in names}


@dataclass(frozen=True)
class Series:
    a: SimpleNamespace
    rows: list
    files: dict

    @property
    def folder(self):
        return OUT / self.a.run

    def spec(self):
        return dict(
            args=vars(self.a),
            files=self.files,
            cases=self.rows,
            hash=fingerprint(self.rows),
            cell=ex.CELL,
            setup=ex.SETUP,
            hz=ex.HZ,
            plan=digest(ex.P),
            lock=digest(ex.LOCK) if self.a.phase == "test" else None,
        )

    def part(self, bundle, index):
        n = len(self.rows) // 2
        low = index * n
        assert index in (0, 1) and 2 * n == self.a.count == N[self.a.phase]
        # Explicit registered rows, never regenerate a case from the reported offset.
        options = SimpleNamespace(
            **dict(vars(self.a), begin=low, count=n, run=f"{bundle.name}/part-{index}")
        )
        return Series(options, self.rows[low : low + n], self.files)


def setup(phase, checkpoint):
    task = Series(*ex.setup(phase, checkpoint))
    ids = {row["id"] for row in task.rows}
    assert len(ids) == len(task.rows) == task.a.count == N[phase]
    assert all(re.fullmatch(r"[a-zA-Z0-9_-]+", item) for item in ids)
    assert len({row["seed"] for row in task.rows}) == len(ids)
    return task


def directory(phase, checkpoint, tag):
    suffix = "-" + tag if tag else ""
    return OUT / f"extended-pool-{checkpoint}-{phase}{suffix}"


def reference(task):
    d = task.folder
    assert task.a.phase == "pilot" and task.a.checkpoint == ex.BASE
    assert digest(d / "checked.json") == ORIGINAL
    audit, exact = read(d / "checked.json"), read(d / "exact-replay.json")
    assert audit["script"] == digest(ex.HERE) and audit["run"] == task.a.run
    assert audit["rows"] == digest(d / JOURNAL) and audit["spec"] == digest(d / "run.json")
    assert exact["exact"] and exact["series"] == task.a.run and exact["original"] == ORIGINAL
    assert exact["total"] == exact["motions"] == audit["n"] == task.a.count
    return hashes(d, ("checked.json", "exact-replay.json"))


def configuration(task, bundle, proof):
    a = task.a
    return dict(
        schema="extended-pool-1",
        script=digest(HERE),
        original=digest(ex.HERE),
        options=vars(a),
        manifest=fingerprint(task.spec()),
        sources=fingerprint(task.files),
        plan=digest(ex.P),
        choice=digest(ex.LOCK) if a.phase == "test" else None,
        adapter=task.files[f"outputs/rabbit-sim-v4/{a.checkpoint}/best.safetensors"],
        reference=reference(task) if a.phase == "pilot" else None,
        proof=proof,
        parts=[vars(task.part(bundle, i).a) for i in (0, 1)],
    )


def transport(folder, calls, sha):
    return dict(n=calls, model=sha, result=digest(folder / "result.json"))


def inspect_series(task, folder, adapter, *, copy_to=None):
    """Stream one episode at a time. Keep only the small counters needed by control.stats."""
    spec = read(folder / "run.json")
    assert fingerprint(spec) == fingerprint(task.spec()), folder
    assert {f.stem for f in folder.glob("*.npz")} == {case["id"] for case in task.rows}
    stats = []
    with (folder / JOURNAL).open("rb") as src:
        for case, raw in zip(task.rows, src, strict=True):
            row = json.loads(raw)
            assert row["id"] == case["id"] and raw.endswith(b"\n"), (folder, case["id"])
            assert math.isfinite(row["wall"]) and row["wall"] >= 0
            assert row["scans"] == len(row["decisions"])
            assert row["n_actions"] == sum(len(q["blocks"]) for q in row["decisions"])
            path = folder / (case["id"] + ".npz")
            assert row["track_sha"] == digest(path), path
            if copy_to is not None:
                dest, stream = copy_to
                with path.open("rb") as inp, (dest / path.name).open("xb") as out:
                    shutil.copyfileobj(inp, out, length=256 * 1024)
                stream.write(raw)
            stats.append({k: v for k, v in row.items() if k not in ("events", "decisions")})
    counts = ex.control.stats(stats)
    assert read(folder / "progress.json") == counts, folder
    result = read(folder / "result.json")
    assert result == dict(
        **counts, rows=digest(folder / JOURNAL), spec=digest(folder / "run.json")
    ), folder
    assert read(folder / "transport.json") == transport(folder, result["query_count"], adapter)
    return stats


def checked_part(partial, bundle, i, history, adapter, *, copy_to=None):
    d = partial.folder
    stats = inspect_series(partial, d, adapter, copy_to=copy_to)
    entry = history["runs"][i]
    assert entry["returncode"] == 0 and entry["end_s"] > entry["start_s"]
    assert (
        entry["run"] == partial.a.run and entry["calls"] == read(d / "result.json")["query_count"]
    )
    assert entry["files"] == hashes(d, FILES) and entry["log"] == digest(bundle / f"kit-{i}.log")
    return stats, dict(
        run=partial.a.run,
        begin=partial.a.begin,
        n=len(stats),
        files=entry["files"],
        log=entry["log"],
    )


def merge(task, bundle, history):
    """Assemble the *logical* original run, independently of worker completion order."""
    cfg = read(bundle / "configuration.json")
    assert cfg == configuration(task, bundle, cfg["proof"])
    assert history == read(bundle / "time.json")
    assert history["configuration"] == digest(bundle / "configuration.json")
    staging = bundle / "merged"
    staging.mkdir()
    write(staging / "run.json", task.spec())
    stats, parts = [], []
    with (staging / JOURNAL).open("xb") as output:
        for i in (0, 1):
            partial = task.part(bundle, i)
            group, part = checked_part(
                partial, bundle, i, history, cfg["adapter"], copy_to=(staging, output)
            )
            stats.extend(group)
            parts.append(part)
    assert [row["id"] for row in stats] == [case["id"] for case in task.rows]
    calls = sum(entry["calls"] for entry in history["runs"])
    counts = ex.control.stats(stats)
    assert counts["query_count"] == calls
    write(staging / "progress.json", counts)
    write(
        staging / "result.json",
        dict(**counts, rows=digest(staging / JOURNAL), spec=digest(staging / "run.json")),
    )
    write(staging / "transport.json", transport(staging, calls, cfg["adapter"]))
    assert inspect_series(task, staging, cfg["adapter"]) == stats
    record = dict(
        schema="extended-pool-1",
        logical_run=task.a.run,
        directory=bundle.name,
        configuration=digest(bundle / "configuration.json"),
        script=digest(HERE),
        timing=digest(bundle / "time.json"),
        proof=cfg["proof"],
        parts=parts,
        files=hashes(staging, FILES),
        completed=counts["completed"],
        full=counts["full_cycle"],
        predictions=sum(r["n_actions"] for r in stats),
        ticks=sum(r["total_steps"] for r in stats),
    )
    write(staging / "pool.json", record)
    if task.a.phase == "test":
        # All files are closed, verified and on the same Windows volume. Never replace a run.
        if task.folder.exists():
            raise FileExistsError(task.folder)
        staging.rename(task.folder)
        return task.folder
    return staging


def masked(raw):
    """Mask only wall-clock measurements. All other JSON bytes, including signed zeros, count."""
    item = json.loads(raw)
    values = [item["wall"]] + [b["ms"] for d in item["decisions"] for b in d["blocks"]]
    assert len(values) == 1 + item["n_actions"] and all(math.isfinite(v) and v >= 0 for v in values)
    data, n = TIMERS.subn(rb"\1<time>", raw)
    assert n == len(values)
    return data


def identical(left, right):
    with left.open("rb") as a, right.open("rb") as b:
        while True:
            chunk = a.read(256 * 1024)
            if chunk != b.read(256 * 1024):
                return False
            if not chunk:
                return True


def track_difference(left, right):
    """A diagnostic for a rejected pilot only. The acceptance criterion is ZIP byte equality."""
    import numpy as np

    details = []
    with np.load(left, allow_pickle=False) as a, np.load(right, allow_pickle=False) as b:
        for key in ("initial", "track", "outputs", "commands"):
            x, y = a[key], b[key]
            if x.dtype != y.dtype or x.shape != y.shape:
                details.append(f"{key} {x.shape}/{x.dtype} != {y.shape}/{y.dtype}")
                continue
            diff = np.flatnonzero(x.ravel().view(np.uint8) != y.ravel().view(np.uint8))
            if diff.size:
                idx = tuple(map(int, np.unravel_index(int(diff[0]) // x.itemsize, x.shape)))
                details.append(f"{key}{idx} {x[idx]!r} != {y[idx]!r}")
    return ", ".join(details) or "Массивы совпали, различается контейнер NPZ"


def compare(task, pooled, adapter):
    original = task.folder
    baseline = inspect_series(task, original, adapter)
    results = inspect_series(task, pooled, adapter)
    for name in ("run.json", "progress.json"):
        assert identical(original / name, pooled / name), name
    tape = hashlib.sha256()
    with (original / JOURNAL).open("rb") as left, (pooled / JOURNAL).open("rb") as right:
        for case, a, b in zip(task.rows, left, right, strict=True):
            path = case["id"] + ".npz"
            if not identical(original / path, pooled / path):
                reason = track_difference(original / path, pooled / path)
                raise RuntimeError(f"Несовпадение NPZ, сцена {case['id']}. {reason}")
            row, other = masked(a), masked(b)
            if row != other:
                pos = next(
                    (i for i, pair in enumerate(zip(row, other)) if pair[0] != pair[1]),
                    min(len(row), len(other)),
                )
                region = slice(max(0, pos - 35), pos + 28)
                raise RuntimeError(
                    f"Сцена {case['id']}, байт {pos}. {row[region]!r} != {other[region]!r}"
                )
            tape.update(row)
    forecasts = sum(r["n_actions"] for r in results)
    ticks = sum(r["total_steps"] for r in results)
    images = forecasts + 9 * sum(r["scans"] for r in results)
    audited = read(original / "checked.json")
    assert forecasts == audited["forecasts"] and images == audited["images"]
    assert ticks == read(original / "exact-replay.json")["movement_ticks"]
    return dict(
        pairs=len(results),
        forecasts=forecasts,
        ticks=ticks,
        images=images,
        journal_without_timers=tape.hexdigest(),
        tracks=fingerprint([r["track_sha"] for r in results]),
        sequential_sum_wall_s=sum(r["wall"] for r in baseline),
        pool_sum_wall_s=sum(r["wall"] for r in results),
    )


def overlap(history):
    assert len(history["runs"]) == 2
    counts = [r["calls"] for r in history["runs"]]
    return any(
        s["active"] == 2 and all(0 < c < n for c, n in zip(s["calls"], counts, strict=True))
        for s in history["samples"]
    )


def proof_data(tag):
    task = setup("pilot", ex.BASE)
    bundle = directory("pilot", ex.BASE, tag)
    d = bundle / "merged"
    config = configuration(task, bundle, None)
    assert config == read(bundle / "configuration.json")
    history = read(bundle / "time.json")
    assert history["configuration"] == digest(bundle / "configuration.json")
    if not overlap(history):
        raise RuntimeError("В пилоте не зафиксировано одновременное обслуживание двух миров")
    provenance = read(d / "pool.json")
    assert provenance["configuration"] == history["configuration"]
    assert provenance["timing"] == digest(bundle / "time.json")
    assert provenance["files"] == hashes(d, FILES)
    assert provenance["directory"] == bundle.name and provenance["script"] == digest(HERE)
    assert provenance["logical_run"] == task.a.run and provenance["proof"] is None
    joined = hashlib.sha256()
    for i in (0, 1):
        half = task.part(bundle, i)
        _, record = checked_part(half, bundle, i, history, config["adapter"])
        assert provenance["parts"][i] == record
        with (half.folder / JOURNAL).open("rb") as stream:
            for line in stream:
                joined.update(line)
    assert joined.hexdigest() == digest(d / JOURNAL)
    metrics = compare(task, d, config["adapter"])
    assert metrics["pairs"] == 24 and provenance["predictions"] == metrics["forecasts"]
    assert provenance["ticks"] == metrics["ticks"]
    counts = read(d / "result.json")
    assert (
        provenance["completed"] == counts["completed"]
        and provenance["full"] == counts["full_cycle"]
    )
    return dict(
        schema="extended-pool-proof-1",
        script=digest(HERE),
        sequential=task.a.run,
        sequential_files=hashes(task.folder, FILES),
        reference=config["reference"],
        plan=config["plan"],
        pilot=bundle.name,
        provenance=digest(d / "pool.json"),
        ignored=["wall", "decisions[].blocks[].ms"],
        overlap_observed=True,
        **metrics,
    )


def proof(tag, *, create=False):
    path = directory("pilot", ex.BASE, tag) / "equivalence.json"
    if not create and not path.exists():
        raise RuntimeError("Сначала запустите --pilot и --prove для slots-1")
    data = proof_data(tag)
    if create and not path.exists():
        write(path, data)
    if read(path) != data:
        raise RuntimeError("Доказательство не соответствует пилоту или версии программы")
    sha = digest(path)
    print("EQUAL", data["pairs"], data["forecasts"], data["ticks"], sha, flush=True)
    return sha


def kit_worker(task, bundle, config, index):
    # The process that owns the single policy instance hands each child its own authenticated pipe.
    path = bundle / "configuration.json"
    assert os.environ["SIMV4_POOL_CONFIG"] == digest(path) and config == read(path)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "-1" and os.environ["SIMV4_PIPE"]
    partial = task.part(bundle, index)
    from simv4_physx import Sim, boot

    app = boot()
    try:
        sim = Sim()
        try:
            # Original simulation calls control.rollout for every row, including all retries.
            ex.simulation(sim, partial.a, partial.rows, partial.files)
        finally:
            sim.close()
    finally:
        app.shutdown()


def launch(task, bundle, index, stream, args, started):
    partial = task.part(bundle, index)
    d = partial.folder
    log = bundle / f"kit-{index}.log"
    tmp = bundle / f"tmp-{index}"
    tmp.mkdir()
    paths = [
        SIM / "exts/omni.isaac.ml_archive/pip_prebundle",
        *SIM.glob("extscache/omni.kit.pip_archive-*/pip_prebundle"),
    ]
    env = stream.env()
    env.pop("PYTHONEXE", None)
    env.update(
        SIMV4_POOL_CONFIG=digest(bundle / "configuration.json"),
        PYTHONUTF8="1",
        PYTHONUNBUFFERED="1",
        PYTHONPATH=os.pathsep.join(map(str, paths)),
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
    cmd = [str(SIM / "python.bat"), "-B", "-u", str(HERE), "--kit", str(index), *args]
    begin = time.perf_counter() - started
    with log.open("xb") as output:
        rc = subprocess.call(
            cmd,
            cwd=ROOT,
            env=env,
            stdout=output,
            stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
    end = time.perf_counter() - started
    if rc or stream.errors or not (d / "result.json").is_file():
        raise RuntimeError((d, rc, stream.errors, stream.calls, log))
    result = read(d / "result.json")
    assert stream.calls == result["query_count"] and result["n"] == partial.a.count
    assert fingerprint(read(d / "run.json")) == fingerprint(partial.spec())
    write(d / "transport.json", transport(d, stream.calls, stream.model.sha))
    print(
        "CLOSED", partial.a.run, stream.calls, round(end - begin, 2), result["outcomes"], flush=True
    )
    return dict(
        run=partial.a.run,
        calls=stream.calls,
        files=hashes(d, FILES),
        log=digest(log),
        start_s=begin,
        end_s=end,
        seconds=end - begin,
        returncode=rc,
    )


def dispatch(task, bundle, model, streams, args, started):
    pending, active, samples = [0, 1], {}, []
    runs = [None, None]
    with ThreadPoolExecutor(max_workers=2) as workers:
        while pending or active:
            for i, job in list(active.items()):
                if job.done():
                    runs[i] = job.result()
                    del active[i]
            status = free()
            calls = [s.calls for s in streams]
            elapsed = time.perf_counter() - started
            samples.append(dict(t=elapsed, active=len(active), calls=calls, **status))
            if len(samples) % 15 == 0:
                print("CAPACITY", calls, status, flush=True)
            # Do not budget Kit 2 before Kit 1 has caused CUDA graph capture and a completed action.
            if pending and (not active or (model.graph is not None and calls[0] >= 2)):
                need = 2810 + round(0.44 * task.a.count / 2) if active else 2480
                enough = (
                    status["vram"] >= 1490
                    and status["ram"] >= 3890
                    and status["disk"] >= 1300
                    and status["commit"] >= need
                )
                if enough:
                    i = pending.pop(0)
                    print("DISPATCH", i, status, flush=True)
                    active[i] = workers.submit(launch, task, bundle, i, streams[i], args, started)
                elif not active:
                    raise MemoryError(status)
            if active:
                time.sleep(1.0)
    return runs, samples


def run(task, bundle, config, tag):
    if os.name != "nt":
        raise RuntimeError("Для локальных каналов и Kit требуется Windows")
    if bundle.exists() or (task.a.phase == "test" and task.folder.exists()):
        raise FileExistsError((bundle, task.folder))
    preflight = check(7530, 4800, 2300 + 3 * task.a.count, commit=6970)
    started = time.perf_counter()
    bundle.mkdir()
    write(bundle / "configuration.json", config)
    from simv4_slots_model import Wrist

    model = Wrist(task.a.checkpoint)
    assert model.sha == config["adapter"]
    lock = threading.Lock()
    streams = []
    try:
        for i in (0, 1):
            # Keep feature state, mixture and clock local to each client. Serialize GPU queries.
            stream = ex.control.Stream(
                ex.Ensemble(model, task.part(bundle, i).a), task.a.checkpoint
            )
            streams.append(stream)
            stream.lock = lock
        runs, samples = dispatch(task, bundle, model, streams, sys.argv[1:], started)
    finally:
        for stream in streams:
            stream.close()
    assert not any(s.errors for s in streams)
    history = dict(
        configuration=digest(bundle / "configuration.json"),
        command=sys.argv[1:],
        preflight=preflight,
        runs=runs,
        samples=samples,
        minimum={
            k: min(s[k] for s in [preflight, *samples]) for k in ("commit", "vram", "ram", "disk")
        },
        seconds_to_results=time.perf_counter() - started,
    )
    history["overlap_observed"] = overlap(history)
    write(bundle / "time.json", history)
    # Changed inputs or an invalidated pilot must never produce a canonical result.
    renewed = setup(task.a.phase, task.a.checkpoint)
    assert renewed == task
    if config["proof"] is not None:
        assert proof(tag) == config["proof"]
    result = merge(renewed, bundle, history)
    elapsed = time.perf_counter() - started
    write(
        bundle / "finished.json",
        dict(
            elapsed=elapsed,
            folder=result.relative_to(OUT).as_posix(),
            provenance=digest(result / "pool.json"),
            episodes_per_s=task.a.count / elapsed,
        ),
    )
    print(
        "DONE",
        result,
        round(elapsed, 2),
        history["minimum"],
        read(result / "result.json"),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for phase in ("pilot", "prove", "test"):
        mode.add_argument("--" + phase, dest="phase", action="store_const", const=phase)
    parser.add_argument("--checkpoint")
    parser.add_argument(
        "--tag", default="", help="Суффикс новой серии при необходимости повторить пилот"
    )
    parser.add_argument("--kit", type=int, choices=(0, 1), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Нельзя отключать проверки")
    if args.tag and not re.fullmatch("[a-z0-9][a-z0-9-]{0,15}", args.tag):
        parser.error("Недопустимый суффикс")
    if args.phase == "test" and not args.checkpoint:
        parser.error("Для test требуется явный --checkpoint slots-X")
    model = args.checkpoint or ex.BASE
    if args.phase != "test" and model != ex.BASE:
        parser.error("Пилот сравнивается только с исходной slots-1")
    if args.phase == "prove":
        if args.kit is not None:
            parser.error("Проверка не запускает Kit")
        return proof(args.tag, create=True)
    os.environ.update(SIMV4_RTX_WHITE="0", NVIDIA_TF32_OVERRIDE="0")
    accepted = proof(args.tag) if args.phase == "test" else None
    task = setup(args.phase, model)
    bundle = directory(args.phase, model, args.tag)
    config = configuration(task, bundle, accepted)
    if args.kit is not None:
        return kit_worker(task, bundle, config, args.kit)
    run(task, bundle, config, args.tag)


if __name__ == "__main__":
    main()
