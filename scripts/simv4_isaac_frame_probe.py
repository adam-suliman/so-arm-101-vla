"""Один снимок запястной камеры с локальным лимитом памяти только для Kit.

probe --self-test не загружает GPU и проверяет собственный пустой процесс Python.
probe --render разрешён лишь после пяти проверок и подтверждения Windows Job Object.
"""

from __future__ import annotations

import argparse
import ctypes as ct
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import traceback
from types import SimpleNamespace

import simv4_isaac_compact as c
import simv4_isaac_paired_trim as trim
from simv4_isaac_compact import insist, save, read, file_sha

SELF = Path(__file__).resolve()
WORKER = "SIMV4_ONE_FRAME"
NEED = dict(c.NEED, ram=9300, commit=7400)
SOFT = 2250
HARD = 1900
CEILING = 5500
FREQUENCY = 0.012
MIB = 2**20
PROFILE = c.PROFILE + "+" + trim.MEMORY_PROFILE
LIMIT_JOB_MEMORY = 0x200
EXTENDED_LIMITS = 9


class BasicLimits(ct.Structure):
    _fields_ = [
        ("process_time", ct.c_int64),
        ("job_time", ct.c_int64),
        ("flags", ct.c_uint32),
        ("min_working", ct.c_size_t),
        ("max_working", ct.c_size_t),
        ("count", ct.c_uint32),
        ("affinity", ct.c_size_t),
        ("priority", ct.c_uint32),
        ("schedule", ct.c_uint32),
    ]


class Limits(ct.Structure):
    _fields_ = [
        ("basic", BasicLimits),
        ("io", ct.c_uint64 * 6),
        ("process_max", ct.c_size_t),
        ("job_max", ct.c_size_t),
        ("peak_process", ct.c_size_t),
        ("peak_job", ct.c_size_t),
    ]


class OwnLimit:
    """Безымянный Job Object создаётся внутри ограничиваемого процесса до boot."""

    def __init__(self, mib):
        insist(
            os.name == "nt" and ct.sizeof(Limits) == 144 and 32 <= mib <= CEILING,
            "Требуется Windows x64 и корректный предел",
        )
        self.size = mib * MIB
        api = self.api = ct.WinDLL("kernel32", use_last_error=True)
        handle = ct.c_void_p
        dword = ct.c_uint32
        boolean = ct.c_int

        def declare(name, args, out=boolean):
            fun = getattr(api, name)
            fun.argtypes = args
            fun.restype = out
            return fun

        declare("GetCurrentProcess", [], handle)
        declare("CreateJobObjectW", [handle, ct.c_wchar_p], handle)
        declare("SetInformationJobObject", [handle, ct.c_int, ct.POINTER(Limits), dword])
        declare("AssignProcessToJobObject", [handle, handle])
        declare("IsProcessInJob", [handle, handle, ct.POINTER(boolean)])
        declare(
            "QueryInformationJobObject",
            [handle, ct.c_int, ct.POINTER(Limits), dword, ct.POINTER(dword)],
        )
        self.job = api.CreateJobObjectW(None, None)
        self.must(self.job, "CreateJobObjectW")
        info = Limits()
        info.basic.flags = LIMIT_JOB_MEMORY
        info.job_max = self.size
        self.must(
            api.SetInformationJobObject(self.job, EXTENDED_LIMITS, ct.byref(info), ct.sizeof(info)),
            "SetInformationJobObject",
        )
        # Не принимаем PID или чужой дескриптор. До выхода живёт только текущий процесс.
        own = api.GetCurrentProcess()
        self.must(api.AssignProcessToJobObject(self.job, own), "AssignProcessToJobObject")
        attached = boolean(0)
        self.must(api.IsProcessInJob(own, self.job, ct.byref(attached)), "IsProcessInJob")
        insist(attached.value != 0, "Нет подтверждения принадлежности ограничиваемого процесса")
        self.read()

    @staticmethod
    def must(result, name):
        if not result:
            code = ct.get_last_error()
            raise OSError(code, name + " " + ct.FormatError(code))

    def read(self):
        info = Limits()
        ret = ct.c_uint32()
        self.must(
            self.api.QueryInformationJobObject(
                self.job, EXTENDED_LIMITS, ct.byref(info), ct.sizeof(info), ct.byref(ret)
            ),
            "QueryInformationJobObject",
        )
        insist(
            ret.value == ct.sizeof(info)
            and info.basic.flags & LIMIT_JOB_MEMORY
            and info.job_max == self.size,
            "Потолок commit не подтверждён системой",
        )
        return dict(job_limit=info.job_max, peak_job=info.peak_job, peak_process=info.peak_process)


class PerformanceInfo(ct.Structure):
    _fields_ = [("cb", ct.c_uint32), ("pages", ct.c_size_t * 10), ("counts", ct.c_uint32 * 3)]


def memory():
    # Внутри Job поле MEMORYSTATUSEX.ullAvailPageFile может сообщать остаток Job.
    # Здесь нужен именно общий остаток commit по PERFORMANCE_INFORMATION.
    info = PerformanceInfo()
    info.cb = ct.sizeof(info)
    if not ct.windll.kernel32.K32GetPerformanceInfo(ct.byref(info), info.cb):
        raise OSError("K32GetPerformanceInfo")
    p = info.pages
    insist(0 < p[0] <= p[1] and 0 < p[4] <= p[3] and 0 < p[9] <= 65536, "Ошибка счётчиков памяти")
    return (p[1] - p[0]) * p[9] // MIB, p[4] * p[9] // MIB


def ensure_budget(d):
    if (d / "STOP").exists():
        raise InterruptedError("Запрос STOP")
    commit, ram = memory()
    if commit < SOFT or ram < c.STOP["ram"]:
        save(d / "budget.json", dict(commit=commit, ram=ram))
        raise MemoryError(f"Системный запас commit {commit} RAM {ram} МиБ")


def stable(samples):
    values = [s["commit"] for s in samples]
    return (
        len(values) == 5
        and max(values) - min(values) <= 150
        and all(all(s[k] >= v for k, v in NEED.items()) for s in samples)
    )


def ceiling(samples):
    insist(stable(samples), "Нестабильный резерв памяти")
    return min(CEILING, min(s["commit"] for s in samples) - SOFT)


def preflight():
    samples = []
    for _ in range(22):
        sample = c.free()
        print("FRAME_RESERVE", sample["commit"], sample["ram"], sample["vram"], flush=True)
        samples.append(sample)
        if stable(samples[-5:]):
            return samples[-5:]
        time.sleep(0.7)
    raise RuntimeError("Не подтверждены пять стабильных замеров доступного commit ≥7400 МиБ")


def marker(log, limit, event):
    commit, ram = memory()
    row = dict(
        event=event,
        ns=time.perf_counter_ns(),
        commit=commit,
        ram=ram,
        private=trim.private_bytes(),
        **limit.read(),
    )
    log.write(json.dumps(row) + "\n")
    print("FRAME_PHASE", event, row["private"] // MIB, row["peak_job"] // MIB, commit, flush=True)


class SingleStage(trim.TrimStage):
    def __init__(self, app, d, mark):
        self.mark = mark
        self.started = False
        self.drawn = False
        super().__init__(app, d)

    def tick(self):
        if not self.started and getattr(self, "tex", None) is not None:
            self.mark("before_first_update")
            self.started = True
        super().tick()
        if self.started and not self.drawn and self.count:
            self.drawn = True
            self.mark("first_drawable")

    def receive(self, *args):
        super().receive(*args)
        if self.buffer is not None:
            self.mark("aov_readback")


def worker(d):
    app = stage = None
    try:
        records = read(d / "gate.json")
        mx = ceiling(records["samples"])
        insist(
            mx == records["max_job_mib"] and records["soft"] == SOFT and records["hard"] == HARD,
            "Несовпадение потолка памяти",
        )
        limit = OwnLimit(mx)
        save(d / "limit.json", dict(pid=os.getpid(), **limit.read()))
        # У процесса Kit с этого момента уже действует лимит, даже если app.update зависнет.
        c.STOP["commit"] = SOFT
        c.ensure_budget = ensure_budget
        with (d / "phases.jsonl").open("x", encoding="utf8", buffering=1) as log:

            def mark(name):
                marker(log, limit, name)

            mark("attached")
            job = read(d / "job.json")
            insist(
                job["count"] == 1
                and job["split"] == "rtx_dev"
                and job["render_profile"] == PROFILE
                and job["source"] == "rx_dev"
                and job["begin"] == 0,
                "Нужна первая сцена rx_dev",
            )
            insist(
                memory()[0] + trim.private_bytes() // MIB >= mx + SOFT - 64,
                "Изменился резерв при запуске",
            )
            c.ensure_budget(d)
            app = c.boot(d, True)
            mark("boot")
            import numpy as np

            stage = SingleStage(app, d, mark)
            mark("usd")
            item = job["cases"][0]
            q, poses = c.load_views(job, item)
            stage.pose(q[0], poses[0], item["goal"])
            mark("texture_created")
            image, fmt = stage.image(job["warmup"])
            mark("first_rgb")
            insist(
                image.shape == (480, 640, 3)
                and image.dtype == np.uint8
                and image.max() != image.min(),
                "Нет RGB",
            )
            c.ensure_budget(d)
            with (d / "wrist.npz").open("xb") as output:
                np.savez(output, rgb=image[None], q_rad=q[:1])
            mark("saved")
            heavy = sorted(c.BANNED & sys.modules.keys())
            insist(not heavy, "Лишние модули " + str(heavy))
            save(
                d / "result.json",
                dict(
                    render_profile=PROFILE,
                    views=1,
                    frame=item["id"],
                    format=fmt,
                    hardware_renderer="rtx",
                    loaded_heavy=heavy,
                    product=stage.tex.get_render_product_path(),
                    q_sha256=c.digest(q[:1]),
                    rgb_sha256=c.digest(image),
                    file_sha256=file_sha(d / "wrist.npz"),
                    job_sha256=file_sha(d / "job.json"),
                    events=stage.count,
                    **limit.read(),
                ),
            )
    except BaseException:
        (d / "error.txt").write_text(traceback.format_exc(), encoding="utf8")
        raise
    finally:
        if stage is not None:
            stage.close()
        if app is not None:
            app.shutdown()


def guard(proc, d, done):
    """Только GetPerformanceInfo. Не зависит от частоты nvidia-smi и потока рендера."""
    peak_gap = 0
    start = previous = time.monotonic()
    low = 10**9
    stopped = None
    reason = None
    try:
        with (d / "commit.jsonl").open("x", encoding="utf8", buffering=1) as log:
            while not done.is_set() and proc.poll() is None:
                now = time.monotonic()
                peak_gap = max(peak_gap, now - previous)
                previous = now
                commit, ram = memory()
                low = min(commit, low)
                log.write(json.dumps([time.perf_counter_ns(), commit, ram]) + "\n")
                if commit < SOFT or ram < c.STOP["ram"] or now - start > 150:
                    reason = reason or (
                        "commit" if commit < SOFT else "ram" if ram < c.STOP["ram"] else "time"
                    )
                    (d / "STOP").touch()
                if (commit < HARD or now - start > 180) and not stopped:
                    stopped = c.emergency_stop(proc, d)
                done.wait(FREQUENCY)
    except BaseException as exc:
        reason = repr(exc)
        (d / "STOP").touch()
    finally:
        save(
            d / "guard.json",
            dict(
                minimum=low,
                peak_gap_ms=round(1000 * peak_gap, 2),
                stop=reason,
                killed=stopped,
                soft=SOFT,
                hard=HARD,
            ),
        )


def launch(d, job, samples):
    from simv4_isaac import environment, WORKER as OLD

    d.mkdir(exist_ok=False, parents=True)
    save(d / "job.json", job)
    c.prepare_shader_cache(d, job)
    cmd, env = environment(SimpleNamespace(mode="scan", run=d.name, vision="multi-aim"), d)
    cmd[-1] = str(SELF)
    env.pop(OLD, None)
    env.update(
        OMP_NUM_THREADS="1",
        TBB_NUM_THREADS="1",
        PXR_WORK_THREAD_LIMIT="1",
        OPENCV_OPENCL_RUNTIME="disabled",
    )
    env[WORKER] = d.name
    cap = ceiling(samples)
    save(d / "gate.json", dict(samples=samples, max_job_mib=cap, soft=SOFT, hard=HARD))
    insist(memory()[0] >= NEED["commit"], "Недостаточно памяти непосредственно перед запуском")
    stop = threading.Event()
    with (d / "kit.log").open("xb") as log:
        proc = subprocess.Popen(
            cmd,
            cwd=c.ROOT,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        watch = threading.Thread(target=guard, args=(proc, d, stop), daemon=True)
        watch.start()
        try:
            stats = c.monitor(proc, d, samples[-1], True, SOFT)
        finally:
            stop.set()
            watch.join(5)
    insist(
        not watch.is_alive()
        and not proc.returncode
        and not stats["stop"]
        and not (d / "STOP").exists()
        and (d / "result.json").is_file()
        and not read(d / "guard.json")["stop"],
        "Снимок не завершён, см. guard.json и kit.log",
    )


def prepare(d):
    a = SimpleNamespace(
        run=d.name, source="rx_dev", begin=0, count=1, serial=True, warmup=24, hold=5
    )
    job = c.source_record(a)
    insist(
        job["split"] == "rtx_dev" and file_sha(trim.TBB) == trim.EXPECTED,
        "Несовместимая конфигурация",
    )
    job["files"].update(
        {
            p.relative_to(c.ROOT).as_posix(): file_sha(p)
            for p in [Path(trim.__file__).resolve(), Path(c.__file__).resolve()]
        }
    )
    return job


def verify(d):
    import numpy as np

    job = read(d / "job.json")
    res = read(d / "result.json")
    gate = read(d / "gate.json")
    guardinfo = read(d / "guard.json")
    settings = read(d / "settings.json")
    obs = settings["observed"]
    stats = read(d / "resources.json")
    scene = job["cases"][0]
    insist(
        job == prepare(d)
        and scene["id"] == res["frame"]
        and res["hardware_renderer"] == "rtx"
        and res["product"]
        and not res["loaded_heavy"]
        and res["events"] > job["warmup"]
        and settings["requested"] == job["requested_settings"]
        and settings["render_profile"] == PROFILE
        and obs["/renderer/active"] == "rtx"
        and obs["/rtx/rendermode"] == "RaytracedLighting"
        and obs["/app/vulkan"] is False
        and obs["/rtx/post/aa/op"] == 0
        and not stats["stop"]
        and not stats["exit_code"]
        and stats["engine"]["compiler_limit_confirmed"] is True
        and not stats["engine"]["registry_mismatch"],
        "Изменены параметры рендера",
    )
    insist(
        not (d / "STOP").exists()
        and not guardinfo["stop"]
        and guardinfo["minimum"] >= SOFT
        and ceiling(gate["samples"]) * MIB
        == read(d / "limit.json")["job_limit"]
        == res["job_limit"]
        and res["peak_job"] <= res["job_limit"]
        and res["views"] == 1
        and res["render_profile"] == PROFILE
        and res["job_sha256"] == file_sha(d / "job.json")
        and res["file_sha256"] == file_sha(d / "wrist.npz"),
        "Не пройдены проверки снимка",
    )
    q, _ = c.load_views(job, job["cases"][0])
    with np.load(d / "wrist.npz", allow_pickle=False) as data:
        insist(
            set(data.files) == {"q_rad", "rgb"}
            and data["rgb"].shape == (1, 480, 640, 3)
            and data["rgb"].dtype == np.uint8
            and c.digest(data["rgb"]) == res["rgb_sha256"]
            and c.digest(data["q_rad"]) == res["q_sha256"],
            "Изменён снимок",
        )
        np.testing.assert_array_equal(data["q_rad"], q[:1])
    phases = [json.loads(line) for line in (d / "phases.jsonl").read_bytes().splitlines()]
    commit = [json.loads(line) for line in (d / "commit.jsonl").read_bytes().splitlines()]
    areas = []
    last = 0
    for mark in phases:
        values = [v[1] for v in commit if last < v[0] <= mark["ns"]]
        areas.append(
            dict(
                event=mark["event"],
                min_commit=min(values + [mark["commit"]]),
                private_mib=round(mark["private"] / MIB, 2),
                peak_job_mib=round(mark["peak_job"] / MIB, 2),
            )
        )
        last = mark["ns"]
    insist(
        {"before_first_update", "first_drawable", "aov_readback", "first_rgb", "saved"}
        <= {p["event"] for p in areas},
        "Неполный журнал",
    )
    result = dict(
        areas=areas,
        minimum_free=guardinfo["minimum"],
        max_gap_ms=guardinfo["peak_gap_ms"],
        raw_bytes=480 * 640 * 3,
        renderer=PROFILE,
        job_capacity_mib=res["job_limit"] // MIB,
    )
    if (d / "verify.json").exists():
        insist(read(d / "verify.json") == result, "Изменены данные профилирования")
    else:
        save(d / "verify.json", result)
    print("FRAME_VERIFIED", json.dumps(result), flush=True)


def main():
    c.SELF = SELF
    c.PROFILE = PROFILE
    run = os.environ.pop(WORKER, None)
    if run:
        return worker(c.folder(c.BASE, run))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="frame-probe1")
    options = parser.add_mutually_exclusive_group(required=True)
    for op in ("self-test", "plan", "check", "render", "verify"):
        options.add_argument("--" + op, action="store_true")
    args = parser.parse_args()
    if args.self_test:
        cap = OwnLimit(96)
        insist(
            ceiling([{**NEED, "commit": 7400}] * 5) == 5150
            and not stable([{**NEED, "commit": 7399}] * 5),
            "Ошибка проверки бюджета",
        )
        print("JOB_LIMIT_SELF_TEST", cap.read(), trim.private_bytes(), memory(), flush=True)
        return
    d = c.folder(c.BASE, args.run)
    if args.verify:
        return verify(d)
    job = prepare(d)
    print("ONE_FRAME", PROFILE, job["cases"][0]["id"], d.name, NEED, flush=True)
    if args.plan:
        return
    samples = preflight()
    if args.check:
        return
    launch(d, job, samples)
    verify(d)


if __name__ == "__main__":
    main()
