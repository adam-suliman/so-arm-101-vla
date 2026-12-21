"""Четыре независимых CPU PhysX, общий предел commit и полный повтор команд своей группы."""

from __future__ import annotations

import ctypes as ct
from contextlib import ExitStack
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import simv4_isaac_horizon as core
from simv4_isaac_compact import read, save, file_sha, insist, folder
from simv4_isaac_horizon_wide_spec import N, check_order, validate

f = core.f
WORKERS = 4
LIMIT = 5120
PER_KIT = 1184
BOOT_MIN = 7620
KILL_ON_CLOSE = 0x2000
STAGE_ENV = "SIMV4_WIDE_CPU_STAGE"
SHARD_ENV = "SIMV4_WIDE_CPU_PART"
SOURCE_ENV = "SIMV4_WIDE_CPU_JOB"
MERGED = "cpu-job.json"


def indices(part):
    insist(0 <= part < WORKERS and N % WORKERS == 0, "Группа CPU")
    size = N // WORKERS
    return range(part * size, (part + 1) * size)


class GroupLimit(f.OwnLimit):
    """Общий лимит дерева действует до запуска Kit. Внешние процессы в Job не добавляются."""

    current = None

    def __init__(self, mib):
        super().__init__(mib)
        cfg = f.Limits()
        cfg.basic.flags = f.LIMIT_JOB_MEMORY | KILL_ON_CLOSE
        cfg.job_max = self.size
        self.must(
            self.api.SetInformationJobObject(
                self.job, f.EXTENDED_LIMITS, ct.byref(cfg), ct.sizeof(cfg)
            ),
            "SetInformationJobObject",
        )
        got = f.Limits()
        n = ct.c_uint32()
        self.must(
            self.api.QueryInformationJobObject(
                self.job, f.EXTENDED_LIMITS, ct.byref(got), ct.sizeof(got), ct.byref(n)
            ),
            "QueryInformationJobObject",
        )
        insist(
            got.basic.flags & KILL_ON_CLOSE and self.read()["job_limit"] == mib * f.MIB,
            "Не обеспечено завершение дочерних процессов",
        )
        GroupLimit.current = self

    def check_child(self, process):
        # Дескриптор только что запущенного дочернего процесса, без обращения по чужим PID.
        belongs = ct.c_int(0)
        self.must(
            self.api.IsProcessInJob(int(process._handle), self.job, ct.byref(belongs)),
            "IsProcessInJob",
        )
        insist(belongs.value != 0, "Дочерний процесс вне группы")


def slot_path(part):
    return f"shard-{part}.json"


def earlier(d, job):
    if job["generation"] == 0:
        return None, None, {}
    prev = folder(d.parent, job["previous"])
    answers = folder(d.parent, job["response"])
    insist(
        file_sha(prev / "result.json") == job["previous_sha256"]
        and file_sha(answers / "result.json") == job["response_sha256"],
        "Подмена предыдущей стадии",
    )
    old = read(prev / "result.json")["rows"]
    replies = read(answers / "result.json")["replies"]
    insist(
        len(old) == N
        and set(replies) == {str(i) for i, row in enumerate(old) if not row["complete"]},
        "Состав ответов на текущем такте",
    )
    return prev, old, replies


def simulate(d, job, part, sim_factory, check):
    """Строки каждого процесса сохраняют исходный сквозной номер сцены."""
    import numpy as np
    import simv4_isaac_horizon_physics as ph

    generation = job["generation"]
    prev, old, replies = earlier(d, job)
    rows = []
    views = []
    for i in indices(part):
        check()
        case = job["cases"][i]
        name = case["id"] + ".npz"
        prior = None
        if generation:
            insist(
                old[i]["id"] == case["id"] and file_sha(prev / name) == old[i]["track_sha"],
                "Не тот предшествующий трек",
            )
            prior = old[i], ph.previous(prev, case)
        sim = sim_factory()
        try:
            arrays, row, capture = ph.episode(
                sim, case, generation, prior, replies.get(str(i)), check
            )
        finally:
            sim.close()
            del sim
        with (d / name).open("xb") as stream:
            np.savez(stream, **arrays)
        row["track_sha"] = file_sha(d / name)
        if capture is not None:
            views.append(
                dict(
                    slot=i,
                    goal=case["goal"],
                    states=capture.tolist(),
                    state_sha256=ph.digest(capture),
                )
            )
        rows.append(row)
    return dict(rows=rows, views=views, matched_prefixes=len(rows) if generation else 0)


def shard():
    """Вызывается только внутри ограниченного родительского задания."""
    limit = f.OwnLimit(PER_KIT)
    parent = core.location(os.environ.pop(core.RUN_ENV))
    d = folder(parent, os.environ.pop(STAGE_ENV))
    part = int(os.environ.pop(SHARD_ENV))
    slots = indices(part)
    digest = os.environ.pop(SOURCE_ENV)
    try:
        insist(
            file_sha(d / MERGED) == digest
            and os.environ.get("CUDA_VISIBLE_DEVICES") == "-1"
            and Path(sys.executable).name.lower() == "kit.exe",
            "Несовместимый процесс CPU",
        )
        job = read(d / MERGED)
        meta = read(parent / "spec.json")
        validate(meta["options"])
        insist(
            job["kind"] == "cpu"
            and job["stamp"] == file_sha(parent / "spec.json")
            and job["cases"] == meta["cases"]
            and job["stage"] == f"c{job['generation']:02d}_0"
            and d.name.startswith(job["stage"] + "-a"),
            "Другой запуск CPU",
        )
        check_order(job["cases"], meta["options"]["split"])

        def check():
            return f.ensure_budget(d)

        check()
        from simv4_physx import Sim, boot

        started = time.monotonic()
        app = boot()
        try:
            result = simulate(d, job, part, Sim, check)
            check()
            insist("torch" not in sys.modules, "Лишняя зависимость физики")
            save(
                d / slot_path(part),
                dict(
                    **result,
                    part=part,
                    begin=slots.start,
                    end=slots.stop,
                    stamp=digest,
                    wall_s=round(time.monotonic() - started, 4),
                    **limit.read(),
                ),
            )
        finally:
            app.shutdown()
    except BaseException:
        (d / f"shard-{part}.err").write_text(traceback.format_exc(), "utf8")
        raise


def spawn(d, part, digest, stack):
    tmp = d / "tmp" / f"part-{part}"
    tmp.mkdir(exist_ok=False)
    env = os.environ.copy()
    for key in (f.WORKER, core.ROLE_ENV, "SIMV4_CAUSAL_STAMP"):
        env.pop(key, None)
    env.update(
        {
            core.RUN_ENV: d.parent.name,
            STAGE_ENV: d.name,
            SHARD_ENV: str(part),
            SOURCE_ENV: digest,
            "TEMP": str(tmp),
            "TMP": str(tmp),
            "CUDA_VISIBLE_DEVICES": "-1",
        }
    )
    stream = stack.enter_context((d / f"shard-{part}.log").open("xb"))
    return subprocess.Popen(
        [sys.executable, "-B", "-u", str(core.SELF)],
        env=env,
        cwd=core.ROOT,
        stdin=subprocess.DEVNULL,
        stdout=stream,
        stderr=subprocess.STDOUT,
        close_fds=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )


def finish_children(d, children):
    if any(c.poll() is None for c in children):
        (d / "STOP").touch()
        until = time.monotonic() + 6
        for proc in children:
            try:
                proc.wait(max(0.05, until - time.monotonic()))
            except subprocess.TimeoutExpired:
                # Работаем с сохранённым дескриптором только собственного порождённого процесса.
                if proc.poll() is None:
                    proc.terminate()
                proc.wait(5)


def grouped(d, job):
    rows = []
    views = []
    prefixes = 0
    stats = []
    for part in range(WORKERS):
        ids = indices(part)
        path = d / slot_path(part)
        piece = read(path)
        insist(
            piece["part"] == part
            and piece["begin"] == ids.start
            and piece["end"] == ids.stop
            and piece["job_limit"] == PER_KIT * f.MIB
            and 0 < piece["peak_job"] <= piece["job_limit"]
            and piece["stamp"] == file_sha(d / MERGED)
            and [x["id"] for x in piece["rows"]] == [job["cases"][i]["id"] for i in ids]
            and piece["matched_prefixes"] == (len(ids) if job["generation"] else 0)
            and [x["slot"] for x in piece["views"]]
            == [i for i, r in zip(ids, piece["rows"], strict=True) if not r["complete"]],
            "Неверное объединение групп",
        )
        stats.append(
            dict(part=part, sha256=file_sha(path), wall_s=piece["wall_s"], peak=piece["peak_job"])
        )
        rows.extend(piece["rows"])
        views.extend(piece["views"])
        prefixes += piece["matched_prefixes"]
    return dict(rows=rows, views=views, matched_prefixes=prefixes, workers=stats)


def parallel(d, job, mark, check, publish):
    """В общем Job работают только процессы CPU, без одновременной загрузки CUDA или RTX."""
    import simv4_horizon_run as h

    own = GroupLimit.current
    insist(
        own is not None
        and own.size == LIMIT * f.MIB
        and len(job["cases"]) == N
        and os.getenv("CUDA_VISIBLE_DEVICES") == "-1",
        "Нет общего ограничения CPU",
    )
    save(d / MERGED, job)
    digest = file_sha(d / MERGED)
    children = []
    with ExitStack() as stack:
        try:
            for part in range(WORKERS):
                check()
                proc = spawn(d, part, digest, stack)
                children.append(proc)
                own.check_child(proc)
                mark(f"cpu_child_{part}")
            while any(p.poll() is None for p in children):
                check()
                insist(
                    all(p.poll() in (None, 0) for p in children),
                    "Ошибка группы, см. shard-*.err и shard-*.log",
                )
                time.sleep(0.05)
            insist(all(p.returncode == 0 for p in children), "Не все процессы CPU завершились")
        finally:
            finish_children(d, children)
    check()
    combined = grouped(d, job)
    metrics = h.stats(combined["rows"]) if not combined["views"] else None
    mark("cpu_group_joined")
    publish(dict(**combined, metrics=metrics))


def validate_proof(d, job, result):
    expected = job
    if job["generation"]:
        receipt = result["mixture"]
        expected = dict(job, response=receipt["folder"], response_sha256=receipt["sha256"])
    insist(read(d / MERGED) == expected, "Изменён вход группы CPU")
    compared = grouped(d, job)
    insist(all(result[k] == v for k, v in compared.items()), "Итоги групп расходятся")
    return {name: file_sha(d / name) for name in (MERGED, *(slot_path(i) for i in range(WORKERS)))}
