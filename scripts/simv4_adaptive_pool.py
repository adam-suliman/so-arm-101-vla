"""Две сцены Isaac CPU подают синхронные RGB и измерения на единственный сервис key4."""

from __future__ import annotations
import sys
import json
import time
import argparse
import threading
import os
from pathlib import Path
import subprocess
from concurrent.futures import ThreadPoolExecutor
import re

from simv4_budget import ROOT, OUT, SIM, free, check
from simv4_adaptive import Stream
from src.simv4_manifest import digest
from src.simv4_cases import save


def run(index, request, model, lock):
    name = request["name"]
    worker = Stream(model, "key4")
    worker.lock = lock
    target = ROOT / "scripts/simv4_adaptive.py"
    opts = request["options"]
    env = worker.env()
    env.pop("PYTHONEXE", None)
    # Окружение совпадает с simv4_budget.kit. Два независимых канала, один граф с мьютексом.
    mod = [
        SIM / "exts/omni.isaac.ml_archive/pip_prebundle",
        *SIM.glob("extscache/omni.kit.pip_archive-*/pip_prebundle"),
    ]
    temp = ROOT / ".cache/simv4-tmp"
    temp.mkdir(exist_ok=True)
    env.update(
        PYTHONUTF8="1",
        PYTHONUNBUFFERED="1",
        PYTHONPATH=os.pathsep.join(map(str, mod)),
        ISAACSIM_PATH=str(SIM),
        OMNI_KIT_ACCEPT_EULA="YES",
        PRIVACY_CONSENT="0",
        TMP=str(temp),
        TEMP=str(temp),
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        TBB_NUM_THREADS="4",
        CUDA_VISIBLE_DEVICES="-1",
    )
    try:
        d = OUT / name
        with (OUT / (name + "-kit.log")).open("xb") as f:
            code = subprocess.call(
                [str(SIM / "python.bat"), "-B", "-u", str(target), "--kit", "--run", name, *opts],
                cwd=ROOT,
                env=env,
                stdout=f,
                stderr=subprocess.STDOUT,
            )
        if code != 0 or worker.errors or not (d / "result.json").is_file():
            raise RuntimeError((name, code, worker.errors))
        spec = json.loads((d / "run.json").read_bytes())
        assert spec["args"]["engine"] == "cal" and spec["args"]["checkpoint"] == "key4"
        assert spec["files"]["outputs/rabbit-sim-v4/key4/best.safetensors"] == model.sha
        for k, v in spec["files"].items():
            assert digest(ROOT / k) == v, k
        records = [json.loads(x) for x in (d / "episodes.jsonl").read_bytes().splitlines()]
        assert sum(r.get("queries", 0) for r in records) == worker.calls
        save(
            d / "transport.json",
            dict(n=worker.calls, logs=digest(d / "episodes.jsonl"), files=digest(d / "run.json")),
        )
        info = dict(
            name=name,
            total=len(records),
            success=sum(bool(r.get("completed")) for r in records),
            full=sum(bool(r.get("completed_full")) for r in records),
            calls=worker.calls,
            worker=index,
        )
        print("CLOSED", info, flush=True)
        return info
    finally:
        worker.close()


def main(a):
    candidates = []
    for name, split, begin, n, effect, pulse in a.job:
        if (
            not re.fullmatch("[a-z0-9_-]+", name)
            or (OUT / name).exists()
            or (OUT / (name + "-kit.log")).exists()
        ):
            raise ValueError(name)
        if split not in (
            "dev_drop",
            "test_drop",
            "dev_anywhere",
            "test_anywhere",
            "dev_flush",
            "test_flush",
        ):
            raise ValueError(split)
        if effect not in ("clean", "combined") or pulse not in ("none", "transfer"):
            raise ValueError((effect, pulse))
        assert 0 <= int(begin) < 1_000_000 and 0 < int(n) <= 4096
        opts = [
            "--split",
            split,
            "--begin",
            begin,
            "--count",
            n,
            "--engine",
            "cal",
            "--effect",
            effect,
            "--level",
            "strong",
            "--pulse",
            pulse,
        ]
        candidates.append(dict(name=name, options=opts))
    assert len(set(c["name"] for c in candidates)) == len(candidates)
    if "SIMV4_PIPE" in os.environ:
        raise ValueError("Нужен локальный процесс")
    os.environ.update(
        NVIDIA_TF32_OVERRIDE="0", SIMV4_RTX_WHITE="0", SIMV4_VISION="yolo-gpu-retry-aim"
    )
    initial = check(7650, 4590, 2600, commit=6840)
    from simv4_bench_service import Service

    t = time.perf_counter()
    policy = Service("cal")
    lock = threading.Lock()
    done = []
    live = []
    samples = []
    last = -100.0
    d = OUT / a.run
    d.mkdir(exist_ok=False)
    save(
        d / "spec.json",
        dict(
            launch=vars(a),
            cmd=sys.argv[1:],
            script=digest(Path(__file__).resolve()),
            initial=initial,
        ),
    )
    with ThreadPoolExecutor(max_workers=2) as pool:
        while live or candidates:
            for future in list(live):
                if future.done():
                    done.append(future.result())
                    live.remove(future)
            now = time.perf_counter()
            sample = free()
            samples.append(dict(t=now - t, n=len(live), **sample))
            if len(samples) % 10 == 0 or not live:
                print("CAPACITY", len(live), sample, flush=True)
            if candidates and len(live) < 2 and (not live or now - last > 9.0):
                required = 2630 if live else 2220
                if (
                    sample["vram"] >= 1180
                    and sample["ram"] >= 3710
                    and sample["disk"] > 1450
                    and sample.get("commit", 1e9) >= required
                ):
                    item = candidates.pop(0)
                    print("DISPATCH", item["name"], sample, flush=True)
                    live.append(pool.submit(run, len(live) + len(done), item, policy, lock))
                    last = now
                elif not live:
                    raise MemoryError(sample)
            if live:
                time.sleep(1.3)
    save(d / "done.json", dict(runs=done, resources=samples, seconds=time.perf_counter() - t))
    print(
        "DONE",
        round(time.perf_counter() - t, 3),
        min(s.get("commit", 1e9) for s in samples),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    p.add_argument(
        "--job",
        action="append",
        required=True,
        nargs=6,
        metavar=("NAME", "SPLIT", "BEGIN", "N", "EFFECT", "PULSE"),
    )
    a = p.parse_args()
    if not __debug__ or not re.fullmatch(r"ad-pool-[a-z0-9_-]+", a.run) or (OUT / a.run).exists():
        p.error("Имя ad-pool-* занято")
    main(a)
