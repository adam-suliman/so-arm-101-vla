"""Собрать паспорта запусков и метрики политики без импорта PyTorch и доступа к приводу."""

from datetime import datetime, timezone
import importlib.metadata as md
import json
import os
from pathlib import Path
import platform
import sys
from collections import Counter
from statistics import median

from simv4_pi_fetch import CACHE, MODEL, PI0_REVISION, PI0_SHA, PI0_SIZE
from simv4_pi_fetch import ROOT, REVISION, SHA, SIZE, SO_REVISION, SO_SHA, SO_SIZE, digest

OUT = ROOT / "outputs/rabbit-sim-v4-pi"
DESC = ROOT / "experiments/rabbit-sim-v4-pi"
MODELS = {
    "pi05": ("lerobot/pi05_base", CACHE, REVISION, SHA, SIZE),
    "pi0": ("lerobot/pi0_base", CACHE / "pi0", PI0_REVISION, PI0_SHA, PI0_SIZE),
    "so101": ("dongyoonkim/so101-pi05-base", CACHE / "so101", SO_REVISION, SO_SHA, SO_SIZE),
}


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8"
    )
    tmp.replace(path)


def package_versions():
    result = {}
    for name in (
        "lerobot",
        "torch",
        "torchvision",
        "numpy",
        "transformers",
        "sentencepiece",
        "psutil",
        "requests",
        "safetensors",
        "av",
        "pyarrow",
    ):
        try:
            result[name] = md.version(name)
        except md.PackageNotFoundError:
            result[name] = None
    return result


def model_info(tag):
    repo, directory, rev, sha, size = MODELS[tag]
    return {
        "source": f"https://huggingface.co/{repo}/tree/{rev}",
        "revision": rev,
        "expected_sha256": sha,
        "expected_size": size,
        "config_sha256": digest(directory / "config.json"),
        "file": (directory / MODEL).relative_to(ROOT).as_posix(),
        "on_disk_bytes": (directory / MODEL).stat().st_size,
    }


def snapshot(run, tag):
    """Снимок кода записывается до обработки первого наблюдения."""
    now = datetime.now(timezone.utc)
    files = [*sorted((ROOT / "scripts").glob("simv4_pi*.py")), ROOT / "src/rabbit_sim.py"]
    source = {f.relative_to(ROOT).as_posix(): digest(f) for f in files}
    versions = package_versions()
    lib = Path(md.distribution("lerobot").locate_file("lerobot"))
    lerobot_files = [lib / "policies" / sub / f"modeling_{sub}.py" for sub in ("pi0", "pi05")]
    lerobot_files += [
        lib / "policies" / "common" / f"{name}.py" for name in ("flow_matching", "vla_utils")
    ]
    source.update({"lerobot/" + f.relative_to(lib).as_posix(): digest(f) for f in lerobot_files})
    data = dict(
        utc=now.isoformat(),
        pid=os.getpid(),
        platform=platform.platform(),
        python=sys.version,
        packages=versions,
        model=model_info(tag),
        tokenizer_sha256=digest(CACHE / "tokenizer.model"),
        argv=sys.argv,
        interpreter=sys.executable,
        code_sha256=source,
    )
    filename = f"{now.strftime('%Y%m%dT%H%M%SZ')}-{os.getpid()}.json"
    path = run / "launches" / filename
    write(path, data)
    return path.relative_to(ROOT).as_posix()


def log_records(path):
    b = path.read_bytes()
    enc = "utf16" if b.startswith(b"\xff\xfe") else "utf-8-sig"
    pid = None
    for line in b.decode(enc, errors="replace").splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict) and "event" in event:
            if event["event"] == "launch":
                pid = event.get("pid")
            if pid and "pid" not in event:
                event["pid"] = pid
            yield event


def summarize(run):
    profile = read(run / "contract.json")
    launches = sorted((run / "launches").glob("*.json"))
    pids = {read(p)["pid"] for p in launches}
    events, passed = [], []
    for p in sorted(OUT.glob("*.log")):
        records = [r for r in log_records(p) if r.get("pid") in pids]
        if not records:
            continue
        events.extend(records)
        raw = p.read_bytes()
        text = raw.decode("utf16" if raw.startswith(b"\xff\xfe") else "utf-8-sig", errors="replace")
        passed.append(
            dict(
                file=p.relative_to(ROOT).as_posix(),
                sha256=digest(p),
                stopped_by_budget="MemoryError:" in text and "commit_mib" in text,
                ended_at_deadline=any(r["event"] == "paused" for r in records),
            )
        )
    trained = [r for r in events if r["event"] == "train_features"]
    stats = {"event_counts": dict(Counter(r["event"] for r in events)), "logs": passed}
    if trained:
        n = [len(r["ids"]) for r in trained]
        seconds = [r["seconds"] for r in trained]
        stats.update(
            train_batches=len(n),
            train_images=sum(n),
            train_seconds=sum(seconds),
            train_seconds_per_image=sum(seconds) / sum(n),
        )
    if events:
        stats.update(
            peak_rss_mib=max(r["peak_rss_mib"] for r in events),
            peak_commit_mib=max(r["peak_commit_mib"] for r in events),
            api_parity=[r["max_abs_diff"] for r in events if r["event"] == "api_parity"],
            model_shas=sorted({r["model_sha256"] for r in events if r["event"] == "ready"}),
        )
    exp = {
        "model": model_info(profile["tag"]),
        "contract": profile,
        "resources": stats,
        "launches": [p.relative_to(ROOT).as_posix() for p in launches],
    }
    for name in (
        "pilot",
        "pilot-inference",
        "flow-delta",
        "keys",
        "validation",
        "predictions.fk",
        "sector24",
    ):
        p = run / (name + ".json")
        if p.is_file():
            exp[name] = read(p)
    if "validation" in exp:
        times = exp["validation"]["timings"]
        exp["total_pair_seconds"] = sum(row["seconds"] for row in times)
        exp["median_pair_batch_seconds"] = median(row["seconds"] for row in times)
    artifacts = [p for p in run.iterdir() if p.is_file() and p.suffix in (".json", ".npz")]
    exp["artifacts_sha256"] = {p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(artifacts)}
    return exp


def main():
    runs = {
        p.parent.relative_to(OUT).as_posix(): summarize(p.parent)
        for p in sorted(OUT.glob("*/*/contract.json"))
        if (p.parent / "launches").exists()
    }
    common = [
        OUT / "fixed-val-input.npz",
        OUT / "fixed-val-teacher.npz",
        *(OUT / sub / "manifest.json" for sub in ("sim-key", "sim-chunk", "data")),
    ]
    sources = {p.relative_to(ROOT).as_posix(): digest(p) for p in common if p.is_file()}
    result = dict(schema=1, split_inputs_sha256=sources, runs=runs)
    write(DESC / "results.json", result)
    print(json.dumps({key: value["resources"] for key, value in runs.items()}))


if __name__ == "__main__":
    main()
