"""Парная проверка 16 сцен rx_dev на штатном профиле RTX с пределом памяти Kit.

Все этапы исполняются отдельно. План не создаёт сцен и не загружает GPU.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback
from zipfile import ZipFile, ZIP_STORED

import simv4_isaac_compact as c
import simv4_isaac_frame_probe as f
import simv4_isaac_paired as paired
import simv4_isaac_paired_trim as trim
from simv4_isaac_compact import file_sha, insist, read, save

SELF = Path(__file__).resolve()
REQUIRED = dict(f.NEED, commit=7520, disk=1200)
WINDOWS = {5: (7600, 150), 8: (7520, 64)}
N = 16
VIEWS = 9
PROFILE = f.PROFILE
SCRIPT_NAMES = ("isaac_frame_probe", "isaac_capped")
TRACE = ("gate.json", "limit.json", "reserve.json", "phases.jsonl", "commit.jsonl", "guard.json")


def stable(samples):
    """Расширенный протокол для отдельной серии с жёстким ограничением Job Object."""
    if len(samples) not in WINDOWS:
        return False
    low, spread = WINDOWS[len(samples)]
    values = [s["commit"] for s in samples]
    return (
        min(values) >= low
        and max(values) - min(values) <= spread
        and all(all(s[k] >= v for k, v in REQUIRED.items()) for s in samples)
    )


def reserve(samples):
    insist(stable(samples), "Недостаточно памяти для рендера")
    low, spread = WINDOWS[len(samples)]
    return dict(
        samples=samples,
        minimum=low,
        spread=spread,
        rule="windows-job-capped-v1",
        max_job_mib=f.ceiling(samples),
        soft=f.SOFT,
        hard=f.HARD,
    )


def preflight():
    observations = []
    for _ in range(32):
        sample = c.free()
        observations.append(sample)
        print("CAP_RESERVE", sample["commit"], sample["ram"], sample["vram"], flush=True)
        for n in WINDOWS:
            if len(observations) >= n and stable(observations[-n:]):
                result = observations[-n:]
                print(
                    "CAP_GATE", n, min(s["commit"] for s in result), f.ceiling(result), flush=True
                )
                return result
        time.sleep(0.7)
    raise RuntimeError("Недостаточно стабильного commit для лимита Windows Job")


def settings():
    # Все изменения ограничены процессами этого сценария. Рендер исходного пилота не меняется.
    f.NEED = REQUIRED.copy()
    # Передаём общий проверяющий предикат обоим читателям, сохраняя все замеры без округления.
    f.stable = c.stable_budget = stable
    c.SELF = f.SELF = paired.SELF = SELF
    c.PROFILE = PROFILE


def stream_views(stage, d, job, item, first):
    """Записать всего один RGB за раз, сохраняя порядок и байтовый контракт NPY."""
    import numpy as np

    q, poses = c.load_views(job, item)
    uid = item["id"]
    path = d / (uid + "-frames.npz")
    frames = []
    formats = []
    sha = hashlib.sha256()
    with ZipFile(path, "x", compression=ZIP_STORED) as archive:
        with archive.open("q_rad.npy", "w") as output:
            np.lib.format.write_array(output, q, allow_pickle=False)
        with archive.open("rgb.npy", "w") as output:
            np.lib.format.write_array_header_1_0(
                output, dict(descr="|u1", shape=(VIEWS, 480, 640, 3), fortran_order=False)
            )
            for i, (angle, pose) in enumerate(zip(q, poses, strict=True)):
                f.ensure_budget(d)
                stage.pose(angle, pose, item["goal"])
                if first and i == 0:
                    stage.mark("texture_created")
                im, fmt = stage.image(job["warmup"] if first and i == 0 else job["hold"])
                stage.buffer = None
                insist(
                    im.shape == (480, 640, 3)
                    and im.flags.c_contiguous
                    and im.dtype == np.uint8
                    and im.min() != im.max(),
                    "Неполное изображение",
                )
                if first and i == 0:
                    stage.mark("first_rgb")
                raw = memoryview(im).cast("B")
                sha.update(raw)
                frames.append(hashlib.sha256(raw).hexdigest())
                formats.append(fmt)
                insist(output.write(raw) == len(raw), "Не все байты записаны")
                del raw, im
                print("RTX_FRAME", uid, i, fmt, stage.count, frames[-1][:16], flush=True)
    insist(len(frames) == len(set(frames)) == VIEWS, "Нужны все девять различных кадров")
    return dict(
        id=uid,
        file_sha256=file_sha(path),
        q_sha256=c.digest(q),
        poses_sha256=c.digest(poses),
        rgb_sha256=sha.hexdigest(),
        frame_sha256=frames,
        formats=formats,
    )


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
                job["count"] == len(job["cases"]) == N
                and job["split"] == "rtx_dev"
                and job["serial"]
                and job["render_profile"] == PROFILE
                and job["source"] == "rx_dev"
                and job["reserve_commit"] == f.SOFT
                and job["hold"] == 5
                and job["warmup"] == 24,
                "Неверная конфигурация рендера",
            )
            insist(
                f.memory()[0] + trim.private_bytes() // f.MIB >= mx + f.SOFT - 64,
                "Изменился резерв при запуске",
            )
            f.ensure_budget(d)
            app = c.boot(d, True)
            mark("boot")
            stage = f.SingleStage(app, d, mark)
            mark("usd")
            rows = []
            for item in job["cases"]:
                rows.append(stream_views(stage, d, job, item, len(rows) == 0))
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


def safety_audit(d):
    gate, cap, record, guard, run, stats = [
        read(d / (s + ".json"))
        for s in ("gate", "limit", "reserve", "guard", "result", "resources")
    ]
    samples = gate["samples"]
    ceiling = f.ceiling(samples)
    insist(
        ceiling == gate["max_job_mib"]
        and gate["soft"] == guard["soft"] == f.SOFT
        and gate["hard"] == guard["hard"] == f.HARD
        and cap["job_limit"] == run["job_limit"] == ceiling * f.MIB
        and run["peak_job"] <= run["job_limit"]
        and record == reserve(samples)
        and guard["minimum"] >= f.SOFT
        and not guard["stop"]
        and not guard["killed"]
        and not (d / "STOP").exists()
        and stats["engine"]["compiler_limit_confirmed"] is True
        and not stats["engine"]["registry_mismatch"],
        "Не подтверждены ограничения запуска",
    )
    stages = [json.loads(line) for line in (d / "phases.jsonl").read_bytes().splitlines()]
    labels = [r["event"] for r in stages]
    insist(
        labels.count("aov_readback") == N * VIEWS
        and labels[-1] == "saved"
        and [event for event in labels if event.startswith("scene_saved_")]
        == ["scene_saved_" + row["id"] for row in run["episodes"]]
        and all(
            r["job_limit"] == cap["job_limit"]
            and r["peak_job"] <= r["job_limit"]
            and r["commit"] >= f.SOFT
            for r in stages
        ),
        "Неполный журнал ресурсов",
    )
    return dict(
        limit_mib=ceiling,
        initial_minimum_mib=min(s["commit"] for s in samples),
        preflight_samples=len(samples),
        peak_job_mib=round(run["peak_job"] / f.MIB, 2),
        peak_private_mib=round(run["peak_process"] / f.MIB, 2),
        minimum_commit=guard["minimum"],
        max_gap_ms=guard["peak_gap_ms"],
        readbacks=labels.count("aov_readback"),
        files={k: file_sha(d / k) for k in TRACE},
    )


def activate_eval():
    pair = trim.activate_eval()
    if SCRIPT_NAMES[-1] in pair.SCRIPTS:
        return pair
    pair.SCRIPTS = (*pair.SCRIPTS, *SCRIPT_NAMES)
    original = pair.render_record
    verification = pair.verify

    def record(home, rgb, raw, sub, create=False):
        resources = safety_audit(rgb)
        result = original(home, rgb, raw, sub, create)
        return dict(result, memory_job=resources)

    def verify(home, raw, sub):
        return dict(
            verification(home, raw, sub), memory_job=read(home / "render.json")["memory_job"]
        )

    pair.render_record = record
    pair.verify = verify
    return pair


def limited_launch(a, job, d, before):
    samples = preflight()
    f.launch(d, job, samples)
    save(d / "reserve.json", reserve(samples))
    activate_eval()


def main():
    settings()
    child = os.environ.pop(f.WORKER, None)
    if child:
        return worker(c.folder(c.BASE, child))
    a = paired.options(sys.argv[1:])
    insist(
        a.stage in ("plan", *paired.STAGES)
        and a.source == "rx_dev"
        and a.split == "rtx_dev"
        and a.checkpoint == "key4"
        and a.reserve_2250,
        "Требуется rx_dev, rtx_dev, key4 и --reserve-2250",
    )
    insist(read(paired.locations(a)[2] / "run.json")["args"]["count"] == N, "Ожидалось 16 сцен")
    if a.kit:
        # Для CPU PhysX использовать только его собственную сборку USD и штатный boot.
        return paired.main(sys.argv[1:])
    if a.stage == "render":
        # paired запускает отдельный plan --prepare до инициализации рендера.
        c.launch = limited_launch
    else:
        sys.path.insert(0, str(c.ROOT / ".cache/simv4-extra"))
        activate_eval()
    paired.main(sys.argv[1:])


if __name__ == "__main__":
    main()
