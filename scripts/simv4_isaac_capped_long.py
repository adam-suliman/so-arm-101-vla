"""Запас 900 с на первый прогрев профиля Kit с отключённой Aftermath.

Рендер, геометрия, имена групп шейдеров, прогрев, измерение и пороги памяти
совпадают с simv4_isaac_capped_noaf. Длинная компиляция имеет свой таймаут.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import statistics
import subprocess
import time

import simv4_isaac_capped_noaf as noaf
from simv4_isaac_compact import insist, save, read, file_sha

SELF = Path(__file__).resolve()
base = noaf.base
c = noaf.c
f = noaf.f
TIMEOUT = 900
FORCE_TIMEOUT = 930
EARLY = c.BASE / "pair-noaf1-rgb"
SHADER = re.compile(r"SHADER COMPILATION: took: (\d+)ms \| (.*)")


def shaders(log):
    names = {}
    seconds = 0
    count = 0
    if log.exists():
        for ms, key in SHADER.findall(log.read_text("utf8", errors="replace")):
            names.setdefault(key, int(ms))
            seconds += int(ms) / 1000.0
            count += 1
    return names, count, round(seconds, 3)


def compile_report(d):
    old, n, t = shaders(EARLY / "kit.log")
    new, n2, t2 = shaders(d / "kit.log")
    common = sorted(old.keys() & new.keys())
    return dict(
        baseline_count=n,
        baseline_shader_s=t,
        count=n2,
        unique_names=len(new),
        shader_s=t2,
        same_groups=len(common),
        previous_matched_ms=sum(old[k] for k in common),
        current_matched_ms=sum(new[k] for k in common),
        previous_median_ms=statistics.median(old[k] for k in common) if common else None,
        current_median_ms=statistics.median(new[k] for k in common) if common else None,
        earlier_kit_sha256=file_sha(EARLY / "kit.log"),
        kit_sha256=file_sha(d / "kit.log"),
    )


def stop_reason(elapsed, commit, ram):
    if commit < f.SOFT:
        return "commit"
    if ram < c.STOP["ram"]:
        return "ram"
    if elapsed > TIMEOUT:
        return "time"
    return None


def hard_stop(elapsed, commit):
    return commit < f.HARD or elapsed > FORCE_TIMEOUT


def guard(proc, d, done):
    """Частый опрос общих счётчиков. Ограничение Job принадлежит только Kit этого запуска."""
    start = prev = time.monotonic()
    gap = 0
    lowest = 10**9
    killed = None
    reason = None
    try:
        with (d / "commit.jsonl").open("x", encoding="utf8", buffering=1) as stream:
            while not done.is_set() and proc.poll() is None:
                now = time.monotonic()
                gap = max(gap, now - prev)
                prev = now
                commit, ram = f.memory()
                lowest = min(lowest, commit)
                stream.write(json.dumps([time.perf_counter_ns(), commit, ram]) + "\n")
                reason = reason or stop_reason(now - start, commit, ram)
                if reason:
                    (d / "STOP").touch()
                if hard_stop(now - start, commit) and not killed:
                    killed = c.emergency_stop(proc, d)
                done.wait(f.FREQUENCY)
    except BaseException as exc:
        reason = repr(exc)
        (d / "STOP").touch()
    finally:
        save(
            d / "guard.json",
            dict(
                minimum=lowest,
                peak_gap_ms=round(1000 * gap, 2),
                stop=reason,
                killed=killed,
                soft=f.SOFT,
                hard=f.HARD,
                timeout_s=TIMEOUT,
                force_s=FORCE_TIMEOUT,
            ),
        )


def monitor(proc, d, before, serial, reserve):
    """Дублирующий монитор VRAM/commit/RAM/диска с тем же дедлайном 900 с."""
    import psutil

    start = time.monotonic()
    limits = dict(c.STOP, commit=reserve)
    mins = {k: before[k] for k in limits}
    peaks = dict(tree_rss=0, tree_private=0)
    cause = None
    killed = None
    progress = 30.0
    try:
        insist(
            serial and reserve == f.SOFT and c.KILL_COMMIT == f.HARD, "Необычный профиль запуска"
        )
        with (d / "resources.jsonl").open("x", encoding="utf8", buffering=1) as log:
            while proc.poll() is None:
                try:
                    root = psutil.Process(proc.pid)
                    rss = private = 0
                    for child in [root, *root.children(recursive=True)]:
                        try:
                            info = child.memory_info()
                        except psutil.NoSuchProcess:
                            continue
                        rss += info.rss
                        private += getattr(info, "private", getattr(info, "pagefile", 0))
                    sample = c.free()
                    t = time.monotonic() - start
                    values = dict(tree_rss=rss // f.MIB, tree_private=private // f.MIB)
                    log.write(json.dumps(dict(t=round(t, 3), **values, **sample)) + "\n")
                    for k, v in values.items():
                        peaks[k] = max(peaks[k], v)
                    for key, bound in limits.items():
                        mins[key] = min(mins[key], sample[key])
                        if sample[key] < bound:
                            cause = cause or key
                    if t > TIMEOUT:
                        cause = cause or "time"
                    if cause:
                        (d / "STOP").touch()
                        if hard_stop(t, sample["commit"]) and killed is None:
                            killed = c.emergency_stop(proc, d)
                    if t >= progress:
                        _, count, shader_s = shaders(d / "kit.log")
                        print(
                            "KIT_WALL",
                            round(t, 1),
                            "SHADERS",
                            count,
                            "COMPILE_S",
                            shader_s,
                            "COMMIT",
                            sample["commit"],
                            flush=True,
                        )
                        progress += 30.0
                except psutil.NoSuchProcess:
                    pass
                except Exception as exc:
                    cause = repr(exc)
                    (d / "STOP").touch()
                try:
                    proc.wait(0.7)
                except subprocess.TimeoutExpired:
                    pass
    except KeyboardInterrupt:
        (d / "STOP").touch()
        proc.wait()
        raise
    finally:
        if (d / "budget.json").is_file():
            for k, v in read(d / "budget.json").items():
                mins[k] = min(mins[k], v)
                if v < limits[k]:
                    cause = cause or k
        stats = dict(
            before=before,
            minimum_free=mins,
            peak=peaks,
            wall=round(time.monotonic() - start, 2),
            reserve=limits,
            kill_commit=c.KILL_COMMIT,
            timeout_s=TIMEOUT,
            force_s=FORCE_TIMEOUT,
            stop=cause,
            exit_code=proc.poll(),
            system_delta={k: before[k] - v for k, v in mins.items()},
            terminated_worker=killed,
            engine=c.engine_stats(d),
        )
        save(d / "resources.json", stats)
        save(d / "shader-timing.json", compile_report(d))
        print("RTX_MEMORY", json.dumps(stats), flush=True)
    return stats


def audit(d):
    result = noaf.audit(d)
    for name in ("guard.json", "resources.json"):
        log = read(d / name)
        insist(
            log["timeout_s"] == TIMEOUT and log["force_s"] == FORCE_TIMEOUT,
            "Изменена длительность прогона",
        )
    report = read(d / "shader-timing.json")
    insist(report == compile_report(d), "Изменились измерения прогрева")
    return dict(result, timeout_s=TIMEOUT, force_s=FORCE_TIMEOUT, compiler=report)


def setup():
    noaf.SELF = SELF
    noaf.setup()
    base.SCRIPT_NAMES = (*base.SCRIPT_NAMES, "isaac_capped_long")
    base.safety_audit = audit
    f.guard = guard
    c.monitor = monitor


if __name__ == "__main__":
    setup()
    base.main()
