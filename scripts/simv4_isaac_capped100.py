"""Парный эксперимент на 100 исходных сценах. Рендер блоками до 16 с возобновлением."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import simv4_isaac_capped as base
from simv4_isaac_compact import insist, save, read, file_sha

SELF = Path(__file__).resolve()
c, f, paired = base.c, base.f, base.paired
TOTAL = 100
BLOCK = 16
GROUPS = tuple(range(0, TOTAL, BLOCK))
MINIMUM = 7720
PROFILE = base.PROFILE


def settings():
    base.SELF = SELF
    base.REQUIRED = dict(base.REQUIRED, commit=MINIMUM, disk=1800)
    base.WINDOWS = {5: (MINIMUM, 150)}
    base.settings()


def partition(sub, start):
    insist(
        start in GROUPS and len(sub["observations"]) == len(sub["cases"]) == TOTAL, "Неполная серия"
    )
    observations = sub["observations"][start : start + BLOCK]
    ids = [v["id"] for v in observations if v["outcome"] == "scanned"]
    targets = [item for item in sub["job"]["cases"] if item["id"] in ids]
    insist(
        ids == [item["id"] for item in targets]
        and len(set(ids)) == len(ids)
        and [v["id"] for v in observations]
        == [v["id"] for v in sub["cases"][start : start + BLOCK]]
        and all(v["outcome"] in ("scanned", "reset_unstable") for v in observations),
        "Неверная разбивка",
    )
    return observations, targets


def part(sub, start, d):
    observations, items = partition(sub, start)
    job = dict(
        sub["job"], run=d.name, count=len(items), cases=items, requested_settings=c.profile(True, d)
    )
    return dict(sub, observations=observations, cases=sub["cases"][start : start + BLOCK], job=job)


def log_attempt(home, start, phase, **kwargs):
    with (home / "attempts.jsonl").open("a", encoding="utf8", buffering=1) as stream:
        stream.write(
            json.dumps(dict(time_ns=time.time_ns(), start=start, phase=phase, **kwargs)) + "\n"
        )


def part_key(home, start):
    return home / f"block-{start:03d}.json"


def next_path(sub, start):
    for attempt in range(100):
        path = c.folder(c.BASE, f"{sub['run']}-b{start:03d}-r{attempt:02d}")
        if not path.exists():
            return path
    raise RuntimeError("Исчерпано число попыток")


def proof(d, job):
    insist(
        job == read(d / "job.json") and 1 <= len(job["cases"]) == job["count"] <= BLOCK,
        "Неверное задание",
    )
    run = read(d / "result.json")
    stats = read(d / "resources.json")
    insist(
        not stats["exit_code"]
        and not stats["stop"]
        and run["job_sha256"] == file_sha(d / "job.json")
        and run["n"] == job["count"] == len(run["episodes"]),
        "Сбой Kit",
    )
    old = base.N
    try:
        base.N = job["count"]
        safety = base.safety_audit(d)
    finally:
        base.N = old
    for item, row in zip(job["cases"], run["episodes"], strict=True):
        uid = item["id"]
        insist(
            uid == row["id"]
            and len(set(row["frame_sha256"])) == base.VIEWS
            and file_sha(d / (uid + "-frames.npz")) == row["file_sha256"],
            "Утрачены кадры",
        )
    return dict(
        batch=d.name,
        memory=safety,
        result_sha256=file_sha(d / "result.json"),
        job_sha256=file_sha(d / "job.json"),
        resources_sha256=file_sha(d / "resources.json"),
    )


def validate(home, sub, start):
    record = read(part_key(home, start))
    d = c.folder(c.BASE, record["batch"])
    insist(d.name.startswith(f"{sub['run']}-b{start:03d}-r"), "Другой блок")
    portion = part(sub, start, d)
    insist(record == proof(d, portion["job"]), "Подмена завершённого блока")
    return d, portion, record


def collect(home, sub, start):
    _, items = partition(sub, start)
    if not items:
        return 0
    done = part_key(home, start)
    if done.is_file():
        validate(home, sub, start)
        print("RESUME_SKIP", start, flush=True)
        return 0
    d = next_path(sub, start)
    request = part(sub, start, d)["job"]
    log_attempt(home, start, "begin", batch=d.name, count=len(items))
    print("BATCH_BEGIN", start, d.name, len(items), flush=True)
    try:
        samples = base.preflight()
        log_attempt(home, start, "gate", batch=d.name, samples=samples)
        f.launch(d, request, samples)
        save(d / "reserve.json", base.reserve(samples))
        record = proof(d, request)
        save(done, record)
        log_attempt(home, start, "complete", batch=d.name, proof=file_sha(done))
        print("BATCH_SAVED", start, len(items), record["memory"]["minimum_commit"], flush=True)
    except BaseException as exc:
        stats = {
            k: read(d / k)
            for k in ("guard.json", "resources.json", "budget.json")
            if (d / k).is_file()
        }
        log_attempt(home, start, "interrupted", batch=d.name, reason=repr(exc), stats=stats)
        raise
    return 1


def materialize(src, dst, create):
    if create and not dst.exists():
        os.link(src, dst)
    insist(dst.is_file() and src.samefile(dst), "Лишняя копия или отсутствующий снимок")


def activate():
    pair = base.trim.activate_eval()
    if "isaac_capped100" in pair.SCRIPTS:
        return pair
    pair.SCRIPTS = (*pair.SCRIPTS, "isaac_frame_probe", "isaac_capped", "isaac_capped100")
    original = pair.render_record
    verify = pair.verify

    def record(home, rgb, raw, sub, create=False):
        scans, blocks, allocators = [], [], []
        for start in GROUPS:
            observations, items = partition(sub, start)
            if not items:
                scans.extend(dict(id=o["id"], outcome="reset_unstable") for o in observations)
                continue
            d, portion, evidence = validate(home, sub, start)
            if create:
                for item in items:
                    path = raw / (item["id"] + ".npz")
                    out = d / path.name
                    if not out.is_file():
                        import numpy as np

                        with np.load(path, allow_pickle=False) as fp, out.open("xb") as stream:
                            np.savez(
                                stream,
                                **{
                                    k: fp[k]
                                    for k in ("scan_commands", "observations", "scan_track")
                                },
                            )
            part_record = original(home, d, raw, portion, create=False)
            for item in items:
                for suffix in (".npz", "-frames.npz"):
                    name = item["id"] + suffix
                    materialize(d / name, rgb / name, create)
            scans.extend(part_record["scans"])
            allocators.append(part_record["allocator"])
            blocks.append(dict(start=start, record=evidence, renderer=part_record["renderer"]))
        insist(
            len(scans) == TOTAL and [s["id"] for s in scans] == [s["id"] for s in sub["cases"]],
            "Не сохранены все 100 исходов",
        )
        return dict(
            submission_sha256=file_sha(home / "submission.json"),
            scans=scans,
            render_profile=c.PROFILE,
            blocks=blocks,
            attempts_sha256=file_sha(home / "attempts.jsonl"),
            allocator=dict(profile=base.trim.MEMORY_PROFILE, batches=allocators),
        )

    def check(home, raw, sub):
        result = verify(home, raw, sub)
        insist(
            result["cpu"]["n"] == result["rtx"]["n"] == TOTAL, "Исключение исходов из знаменателя"
        )
        return dict(result, block_size=BLOCK, block_indices=list(GROUPS), minimum_start_mib=MINIMUM)

    pair.render_record = record
    pair.verify = check
    return pair


def render(a, num):
    home, rgb, raw = paired.locations(a)
    # Подготовить и проверить набор в отдельном процессе без сохранения NumPy и SciPy в мониторе.
    args = [
        sys.executable,
        "-B",
        "-X",
        "utf8",
        str(SELF),
        "plan",
        "--prepare",
        "--source",
        a.source,
        "--run",
        a.run,
        "--split",
        a.split,
        "--checkpoint",
        a.checkpoint,
        "--reserve-2250",
    ]
    subprocess.run(
        args,
        cwd=c.ROOT,
        check=True,
        stdin=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    sub = read(home / "submission.json")
    performed = 0
    for start in GROUPS:
        if performed >= num and not part_key(home, start).is_file() and partition(sub, start)[1]:
            print("RENDER_PAUSED", start, flush=True)
            return
        performed += collect(home, sub, start)
    pair = activate()
    result = pair.render_record(home, rgb, raw, sub, create=True)
    path = home / "render.json"
    if path.exists():
        insist(result == read(path), "Изменение уже завершённого рендера")
    else:
        save(path, result)
    print("RENDER_VERIFIED", len(result["scans"]), len(result["blocks"]), flush=True)


def worker(d):
    app = stage = None
    try:
        gate = read(d / "gate.json")
        mx = f.ceiling(gate["samples"])
        insist(
            gate["max_job_mib"] == mx and gate["soft"] == f.SOFT and gate["hard"] == f.HARD,
            "Неверная конфигурация наблюдения",
        )
        limit = f.OwnLimit(mx)
        save(d / "limit.json", dict(pid=os.getpid(), **limit.read()))
        c.STOP["commit"] = f.SOFT
        c.ensure_budget = f.ensure_budget
        with (d / "phases.jsonl").open("x", encoding="utf8", buffering=1) as log:

            def mark(name):
                f.marker(log, limit, name)

            mark("attached")
            job = read(d / "job.json")
            insist(
                1 <= job["count"] == len(job["cases"]) <= BLOCK
                and job["split"] == "rtx_test"
                and job["serial"]
                and job["render_profile"] == PROFILE
                and job["source"] == "rx100"
                and job["reserve_commit"] == f.SOFT
                and job["hold"] == 5
                and job["warmup"] == 24,
                "Неверная конфигурация рендера",
            )
            insist(
                f.memory()[0] + base.trim.private_bytes() // f.MIB >= mx + f.SOFT - 64,
                "Изменился резерв при запуске",
            )
            f.ensure_budget(d)
            app = c.boot(d, True)
            mark("boot")
            stage = f.SingleStage(app, d, mark)
            mark("usd")
            rows = []
            for item in job["cases"]:
                rows.append(base.stream_views(stage, d, job, item, len(rows) == 0))
                mark("scene_saved_" + item["id"])
                save(d / "progress.json", dict(n=len(rows), episodes=rows))
            mark("saved")
            f.ensure_budget(d)
            heavy = sorted(c.BANNED & sys.modules.keys())
            insist(not heavy, "Лишние модули " + str(heavy))
            save(
                d / "result.json",
                dict(
                    hardware_renderer="rtx",
                    render_profile=PROFILE,
                    render_product=stage.tex.get_render_product_path(),
                    loaded_heavy=heavy,
                    rendered=stage.count,
                    job_sha256=file_sha(d / "job.json"),
                    n=len(rows),
                    episodes=rows,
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


def main():
    settings()
    child = os.environ.pop(f.WORKER, None)
    if child:
        return worker(c.folder(c.BASE, child))
    argv = sys.argv[1:]
    num = len(GROUPS)
    if "--blocks" in argv:
        i = argv.index("--blocks")
        num = int(argv[i + 1])
        del argv[i : i + 2]
        insist(argv[0] == "render" and 1 <= num <= len(GROUPS), "Число новых блоков 1..7")
    a = paired.options(argv)
    insist(
        a.stage in ("plan", *paired.STAGES)
        and a.source == "rx100"
        and a.split == "rtx_test"
        and a.checkpoint == "key4"
        and a.reserve_2250,
        "Нужны rx100, rtx_test, key4 и --reserve-2250",
    )
    if a.kit:
        return paired.main(argv)
    sys.path.insert(0, str(c.ROOT / ".cache/simv4-extra"))
    if a.stage == "render":
        return render(a, num)
    pair = activate()
    if a.stage == "plan":
        home, rgb, raw = paired.locations(a)
        sub = pair.submission(a, raw, rgb)
        for start in GROUPS:
            partition(sub, start)
        if a.prepare:
            path = home / "submission.json"
            if path.exists():
                insist(read(path) == sub and rgb.is_dir(), "Изменены входы с момента запуска")
            else:
                insist(not home.exists() and not rgb.exists(), "Конфликт имён серии")
                home.mkdir(parents=True)
                rgb.mkdir()
                save(path, sub)
        print(
            "PLAN100", len(sub["cases"]), sub["job"]["count"], sub["policy"]["sha256"], flush=True
        )
        return
    return paired.main(argv)


if __name__ == "__main__":
    main()
