"""Замкнутая horizon-50×6 с отдельными фазами CPU PhysX, RTX и CUDA. Только симулятор."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
import traceback
from types import SimpleNamespace

import simv4_isaac_capped as base
from simv4_isaac_compact import insist, save, read, file_sha, folder

c, f = base.c, base.f
SELF = Path(__file__).resolve()
ROOT = c.ROOT
HOME = ROOT / "outputs/rabbit-sim-v4-isaac-horizon"
RUN_ENV = "SIMV4_CAUSAL_RUN"
ROLE_ENV = "SIMV4_CAUSAL_ROLE"
PY = ROOT / ".cache/policy-env/Scripts/python.exe"
MIN_RENDER = 7720
CPU_NEED = dict(commit=4200, ram=4950, disk=3500, vram=0)
CUDA_NEED = dict(commit=7520, ram=7800, disk=3500, vram=5200)
DATA_NEED = dict(commit=2900, ram=3400, disk=3500)
CAP = dict(cpu=1550, predict=5500)
ROUNDS = 45
PROTOCOL = "causal-rtx-v1"


def settings():
    base.SELF = SELF
    base.REQUIRED = dict(base.REQUIRED, commit=MIN_RENDER, disk=3500)
    base.WINDOWS = {5: (MIN_RENDER, 150)}
    base.settings()


def location(name):
    insist(re.fullmatch("[a-z][a-z0-9_-]{0,22}", name), "Короткое имя каталога латиницей")
    return folder(HOME, name)


def canonical(data):
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def append(run, event, **data):
    with (run / "attempts.jsonl").open("a", encoding="utf8", buffering=1) as stream:
        stream.write(
            json.dumps(dict(time_ns=time.time_ns(), event=event, **data), allow_nan=False) + "\n"
        )


def fixed():
    names = (
        "isaac",
        "isaac_contract",
        "isaac_compact",
        "isaac_paired",
        "isaac_paired_trim",
        "isaac_frame_probe",
        "isaac_capped",
        "isaac_horizon",
        "isaac_horizon_worker",
        "isaac_horizon_physics",
        "horizon_audit",
        "audit",
    )
    files = [ROOT / "scripts" / ("simv4_" + name + ".py") for name in names]
    files.extend(
        [
            c.JOINTS,
            c.USD,
            c.SETTING,
            c.PERFORMANCE,
            ROOT / "sim/vendor/leisaac/assets/robots/so101_follower.usd",
            ROOT / "sim/vendor/leisaac/assets/scenes/table_with_cube/scene.usd",
            ROOT / "sim/vendor/flora_rabbit/source/flora_rabbit_family.usd",
        ]
    )
    insist(file_sha(base.trim.TBB) == base.trim.EXPECTED, "Несовместимая версия TBB")
    return {path.relative_to(ROOT).as_posix(): file_sha(path) for path in files}


def frozen(run):
    meta = read(run / "spec.json")
    insist(
        meta["protocol"] == PROTOCOL
        and meta["options"]["run"] == run.name
        and meta["renderer_profile"] == base.PROFILE
        and meta["shader_sha"] == c.SHADER_HASH
        and meta["options"]["attempts"] == 1
        and meta["rounds"] == ROUNDS
        and meta["gates"] == gates()
        and fixed().items() <= meta["files"].items(),
        "Другой протокол",
    )
    for name, sha in meta["files"].items():
        path = (ROOT / name).resolve()
        insist(
            path.is_relative_to(ROOT) and file_sha(path) == sha, "Изменилась зависимость " + name
        )
    insist(
        meta["weights"]
        == meta["files"][
            "outputs/rabbit-sim-v4/" + meta["options"]["checkpoint"] + "/best.safetensors"
        ],
        "Подмена модели",
    )
    return meta


def gates():
    return dict(
        render=base.REQUIRED, cpu=CPU_NEED, predict=CUDA_NEED, cap=CAP, soft=f.SOFT, hard=f.HARD
    )


def prepare(args, run):
    import simv4_isaac_horizon_physics as ph

    opts = dict(
        run=args.run,
        checkpoint=args.checkpoint,
        split=args.split,
        count=args.count,
        begin=args.begin,
        vision=args.vision,
        attempts=1,
    )
    insist(re.fullmatch("horizon-[a-z0-9_-]{1,24}", args.checkpoint), "Имя модели horizon-*")
    meta = ph.initialize(opts, fixed())
    meta.update(renderer_profile=base.PROFILE, gates=gates(), shader_sha=c.SHADER_HASH)
    print(
        "HORIZON_PLAN",
        opts,
        meta["weights"],
        meta["scene_sha256"],
        "views",
        53 * args.count,
        "Kit_RTX_jobs",
        44 + (args.count + 15) // 16,
        flush=True,
    )
    if args.mode == "init":
        run.mkdir(parents=True, exist_ok=False)
        save(run / "spec.json", meta)
        print("HORIZON_LOCKED", run, file_sha(run / "spec.json"), flush=True)


def cap_for(kind, samples):
    if kind == "render":
        return f.ceiling(samples)
    target = CPU_NEED if kind == "cpu" else CUDA_NEED
    insist(
        kind in CAP
        and len(samples) == (1 if kind == "cpu" else 3)
        and all(all(r[k] >= v for k, v in target.items()) for r in samples),
        "Не прошла проверка памяти",
    )
    # Оставляем ещё 64 МиБ на обвязку CUDA, помимо базового резерва.
    return min(
        CAP[kind], min(r["commit"] for r in samples) - f.SOFT - (64 if kind == "predict" else 0)
    )


def gate(kind):
    if kind == "render":
        return base.preflight()
    count = 1 if kind == "cpu" else 3
    samples = []
    for i in range(18):
        sample = c.free()
        samples.append(sample)
        print("CAUSAL_GATE", kind, sample["commit"], sample["ram"], sample["vram"], flush=True)
        last = samples[-count:]
        try:
            cap_for(kind, last)
        except ValueError:
            time.sleep(0.65)
        else:
            return last
    raise RuntimeError("Нет места для отдельного процесса " + kind)


def worker(d, kind):
    """Собственный Job назначается до импорта torch или Kit."""
    gate_info = read(d / "gate.json")
    size = cap_for(kind, gate_info["samples"])
    insist(
        size == gate_info["max_job_mib"]
        and gate_info["soft"] == f.SOFT
        and gate_info["hard"] == f.HARD,
        "Подмена порогов",
    )
    limit = f.OwnLimit(size)
    save(d / "limit.json", dict(pid=os.getpid(), **limit.read()))

    def check():
        return f.ensure_budget(d)

    try:
        check()
        insist(
            f.memory()[0] + base.trim.private_bytes() // f.MIB >= size + f.SOFT - 64,
            "Упал доступный резерв во время загрузки",
        )
        job = read(d / "job.json")
        insist(
            job["kind"] == kind and job["stamp"] == os.environ.pop("SIMV4_CAUSAL_STAMP"),
            "Нет исходной спецификации",
        )
        with (d / "phases.jsonl").open("x", encoding="utf8", buffering=1) as stream:

            def mark(event):
                f.marker(stream, limit, event)
                check()

            mark("attached")
            import simv4_isaac_horizon_worker as hw

            def publish(payload):
                check()
                mark("saved")
                save(
                    d / "result.json",
                    dict(**payload, job_sha256=file_sha(d / "job.json"), **limit.read()),
                )

            if kind == "predict":
                publish(hw.predict(d, job, mark, check))
            else:
                getattr(hw, kind)(d, job, mark, check, publish)
    except BaseException:
        (d / "error.txt").write_text(traceback.format_exc(), "utf8")
        raise


def single(d, job, samples):
    """Только отдельная физика или отдельный инференс, без RTX в этих процессах."""
    from simv4_isaac import environment, WORKER as OLD

    kind = job["kind"]
    d.mkdir(exist_ok=False)
    save(d / "job.json", job)
    cmd, env = environment(
        SimpleNamespace(
            mode="scan" if kind == "cpu" else "predict", run=d.name, vision="multi-aim"
        ),
        d,
    )
    cmd[-1] = str(SELF)
    env.pop(OLD, None)
    env[ROLE_ENV] = kind
    env[f.WORKER] = d.name
    env[RUN_ENV] = d.parent.name
    env.update(NVIDIA_TF32_OVERRIDE="0", SIMV4_RTX_WHITE="1", OPENCV_OPENCL_RUNTIME="disabled")
    if kind == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = "-1"
    cap = cap_for(kind, samples)
    save(d / "gate.json", dict(samples=samples, max_job_mib=cap, soft=f.SOFT, hard=f.HARD))
    insist(f.memory()[0] >= cap + f.SOFT, "Резерв исчез до запуска")
    done = threading.Event()
    with (d / "worker.log").open("xb") as log:
        proc = subprocess.Popen(
            cmd,
            cwd=ROOT,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        watch = threading.Thread(target=f.guard, args=(proc, d, done), daemon=True)
        watch.start()
        try:
            c.monitor(proc, d, samples[-1], True, f.SOFT)
        finally:
            done.set()
            watch.join(5)
    insist(
        not watch.is_alive() and proc.returncode == 0 and (d / "result.json").is_file(),
        "Ошибка стадии " + str(d),
    )


def proof(d, job):
    """Не принимать частичную работу, прерывание по ресурсам или подмену звена истории."""
    insist(
        not (d / "STOP").exists() and read(d / "job.json") == job, "Остановленная или иная стадия"
    )
    gate_info, guard, limit, stats, res = [
        read(d / (name + ".json")) for name in ("gate", "guard", "limit", "resources", "result")
    ]
    kind = job["kind"]
    mx = cap_for(kind, gate_info["samples"])
    markers = [json.loads(line) for line in (d / "phases.jsonl").read_bytes().splitlines()]
    labels = [m["event"] for m in markers]
    insist(
        res["job_sha256"] == file_sha(d / "job.json")
        and gate_info["max_job_mib"] == mx
        and limit["job_limit"] == res["job_limit"] == mx * f.MIB
        and res["peak_job"] <= mx * f.MIB
        and not guard["stop"]
        and not guard["killed"]
        and guard["minimum"] >= f.SOFT
        and gate_info["hard"] == stats["kill_commit"] == guard["hard"] == f.HARD
        and gate_info["soft"] == stats["reserve"]["commit"] == guard["soft"] == f.SOFT
        and stats["exit_code"] == 0
        and not stats["stop"]
        and labels[0] == "attached"
        and labels[-1] == "saved"
        and all(v["commit"] >= f.SOFT and v["job_limit"] == mx * f.MIB for v in markers),
        "Не подтверждён бюджет или результат",
    )
    names = [
        "job.json",
        "result.json",
        "gate.json",
        "guard.json",
        "limit.json",
        "resources.json",
        "phases.jsonl",
        "commit.jsonl",
        "resources.jsonl",
    ]
    if kind == "render":
        applied = read(d / "settings.json")
        n = 9 if job["generation"] == 0 else 1
        insist(
            stats["engine"]["compiler_limit_confirmed"]
            and not stats["engine"]["registry_mismatch"]
            and applied["observed"]["/renderer/active"] == res["renderer"] == "rtx"
            and applied["observed"]["/rtx/post/aa/op"] == 0
            and applied["requested"] == job["requested_settings"]
            and applied["render_profile"] == res["render_profile"] == base.PROFILE
            and res["product"]
            and labels.count("aov_readback") == n * len(job["views"]),
            "Неверный профиль или число снимков",
        )
        names += ["settings.json", "kit_options.json", "engine.log", "allocator.json"]
        for view, row in zip(job["views"], res["views"], strict=True):
            name = f"in-{view['slot']:03d}.npz"
            insist(
                row["path"] == name
                and row["slot"] == view["slot"]
                and row["goal"] == view["goal"]
                and row["state_sha256"] == view["state_sha256"]
                and file_sha(d / name) == row["sha256"]
                and len(set(row["images"])) == n,
                "Снимки не совпадают",
            )
            names.append(name)
    elif kind == "cpu":
        insist(
            res["matched_prefixes"] == (len(job["cases"]) if job["generation"] else 0),
            "Не все префиксы проверены",
        )
        for case, row in zip(job["cases"], res["rows"], strict=True):
            name = case["id"] + ".npz"
            insist(
                row["id"] == case["id"] and file_sha(d / name) == row["track_sha"], "Подмена трека"
            )
            names.append(name)
        insist(
            [v["slot"] for v in res["views"]]
            == [i for i, r in enumerate(res["rows"]) if not r["complete"]],
            "Пропущен участник",
        )
    else:
        insist(
            res["weights"] == job["weights"]
            and res["checkpoint"] == job["checkpoint"]
            and res["vision"] == job["vision"]
            and res["white"] == "1"
            and set(res["replies"]) == {str(v["slot"]) for v in job["inputs"]},
            "Не все ответы модели",
        )
        for inp in job["inputs"]:
            item = res["replies"][str(inp["slot"])]
            insist(
                item["input_q"] == inp["q_sha256"]
                and item["input_rgb"] == inp["rgb_sha256"]
                and item["tick"] == job["generation"] * 10,
                "Другая история измерений",
            )
    return dict(
        stage=job["stage"],
        kind=kind,
        generation=job["generation"],
        folder=d.name,
        previous_hash=job["previous_hash"],
        stamp=job["stamp"],
        max_job_mib=mx,
        peak_mib=round(res["peak_job"] / f.MIB, 2),
        min_commit=guard["minimum"],
        elapsed_s=stats["wall"],
        files={name: file_sha(d / name) for name in names},
    )


def render_request(job, d):
    return dict(
        job,
        render_profile=base.PROFILE,
        serial=True,
        requested_settings=c.profile(True, d),
        shader_seed=c.shader_seed(),
    )


def proposals(rendered, memory):
    items = []
    for d, view in rendered:
        item = {k: view[k] for k in ("slot", "path", "sha256", "rgb_sha256", "q_sha256")}
        item["folder"] = d.name
        if memory is not None:
            item["features"] = memory[str(view["slot"])]["features"]
        items.append(item)
    insist(
        [i["slot"] for i in items] == sorted({i["slot"] for i in items}), "Порядок входов модели"
    )
    return items


def portions(views, generation):
    size = 16 if generation == 0 else 64
    yield from (views[k : k + size] for k in range(0, len(views), size))


class Pause(Exception):
    pass


class Queue:
    def __init__(self, run, meta, args):
        self.run = run
        self.meta = meta
        self.args = args
        self.records = []
        self.stamp = file_sha(run / "spec.json")
        self.chain = self.stamp
        self.new = 0

    def check(self):
        insist(
            file_sha(self.run / "spec.json") == self.stamp and frozen(self.run) == self.meta,
            "Изменена спецификация прогона",
        )

    def stage(self, kind, generation, number=0, **payload):
        key = f"{kind[0]}{generation:02d}_{number}"
        common = dict(
            stage=key,
            kind=kind,
            generation=generation,
            stamp=self.stamp,
            previous_hash=self.chain,
            **payload,
        )
        checkpoint = self.run / (key + ".json")
        if checkpoint.exists():
            saved = read(checkpoint)
            d = folder(self.run, saved["folder"])
            insist(d.name.startswith(key + "-a"), "Неверный каталог стадии")
            job = render_request(common, d) if kind == "render" else common
            insist(proof(d, job) == saved, "Изменилась стадия " + key)
        else:
            if self.args.mode == "verify":
                raise ValueError("Пропущена стадия " + key)
            if self.args.mode == "status" or self.new >= self.args.max_new:
                print("NEXT", key, kind, generation, "chain", self.chain, flush=True)
                raise Pause
            self.check()
            insist(not (self.run / "STOP").exists(), "Получен запрос остановки между стадиями")
            d = next(
                folder(self.run, key + f"-a{n:02d}")
                for n in range(100)
                if not (self.run / (key + f"-a{n:02d}")).exists()
            )
            job = render_request(common, d) if kind == "render" else common
            os.environ[RUN_ENV] = self.run.name
            os.environ[ROLE_ENV] = kind
            os.environ["SIMV4_CAUSAL_STAMP"] = self.stamp
            print("BEGIN", self.run.name, key, kind, d.name, flush=True)
            append(self.run, "begin", name=d.name, job_hash=canonical(job))
            try:
                for trial in range(self.args.rechecks + 1):
                    try:
                        samples = gate(kind)
                        break
                    except RuntimeError as exc:
                        append(self.run, "declined", name=d.name, trial=trial, error=str(exc))
                        if trial == self.args.rechecks:
                            raise
                append(self.run, "gate", name=d.name, samples=samples)
                if kind == "render":
                    f.launch(d, job, samples)
                else:
                    single(d, job, samples)
                self.check()
                saved = proof(d, job)
                save(checkpoint, saved)
                self.new += 1
                append(self.run, "accepted", name=d.name, sha=file_sha(checkpoint))
                print(
                    "CONFIRMED",
                    key,
                    saved["elapsed_s"],
                    saved["peak_mib"],
                    saved["min_commit"],
                    flush=True,
                )
            except BaseException as error:
                append(self.run, "interrupted", name=d.name, error=repr(error))
                raise
        self.chain = file_sha(checkpoint)
        self.records.append(saved)
        return d, read(d / "result.json")

    def work(self):
        previous = None
        response = None
        memory = None
        for generation in range(ROUNDS + 1):
            payload = dict(cases=self.meta["cases"])
            if generation:
                payload.update(
                    previous=previous.name,
                    previous_sha256=file_sha(previous / "result.json"),
                    response=response.name,
                    response_sha256=file_sha(response / "result.json"),
                )
            previous, result = self.stage("cpu", generation, **payload)
            if not result["views"]:
                insist(result["metrics"] is not None, "Нет итогов")
                break
            insist(generation < ROUNDS, "Превышен горизонт")
            if generation >= self.args.until and self.args.mode == "run":
                print("PAUSED", generation, "completed_blocks", generation, flush=True)
                return
            rendered = []
            for i, part in enumerate(portions(result["views"], generation)):
                d, views = self.stage("render", generation, i, views=part)
                rendered.extend((d, v) for v in views["views"])
            inputs = proposals(rendered, memory)
            cfg = self.meta["options"]
            response, pred = self.stage(
                "predict",
                generation,
                checkpoint=cfg["checkpoint"],
                vision=cfg["vision"],
                weights=self.meta["weights"],
                inputs=inputs,
            )
            if generation == 0:
                memory = pred["replies"]
        print("PHYSICS_DONE", self.run.name, result["metrics"], self.chain, flush=True)
        if self.args.mode == "status":
            return
        self.check()
        insist(f.memory()[0] >= DATA_NEED["commit"], "Для проверки требуется свободная память")
        from simv4_isaac_horizon_physics import verify_run

        report = verify_run(self.run, self.meta, self.records)
        report.update(
            stamp=self.stamp,
            chain=self.chain,
            stages=len(self.records),
            final_folder=previous.name,
            resources={
                kind: dict(
                    n=len(rows),
                    elapsed_s=round(sum(s["elapsed_s"] for s in rows), 2),
                    peak_job_mib=max(s["peak_mib"] for s in rows),
                    min_commit=min(s["min_commit"] for s in rows),
                )
                for kind in ("cpu", "render", "predict")
                for rows in [[s for s in self.records if s["kind"] == kind]]
            },
        )
        path = self.run / "verify.json"
        if path.exists():
            insist(read(path) == report, "Итог изменился")
        else:
            save(path, report)
        print("VERIFIED", json.dumps(report), flush=True)


def main():
    insist(__debug__, "Требуются встроенные проверки Python")
    settings()
    child = os.environ.pop(f.WORKER, None)
    if child:
        return worker(folder(location(os.environ.pop(RUN_ENV)), child), os.environ.pop(ROLE_ENV))
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("plan", "init", "run", "status", "verify"))
    p.add_argument("--run", required=True)
    p.add_argument("--split", choices=("rtx_dev", "rtx_test"))
    p.add_argument("--checkpoint")
    p.add_argument("--vision", choices=("six", "multi"))
    p.add_argument("--count", type=int)
    p.add_argument("--begin", type=int)
    p.add_argument("--until", type=int, default=ROUNDS)
    p.add_argument("--max-new", type=int, default=256)
    p.add_argument("--rechecks", type=int, choices=(0, 1, 2), default=0)
    args = p.parse_args()
    insist(0 <= args.until <= ROUNDS and 1 <= args.max_new <= 256, "Количество этапов")
    if args.mode != "run":
        insist(
            args.until == ROUNDS and args.max_new == 256 and not args.rechecks,
            "Ограничение для run",
        )
    os.environ.update(
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        OPENCV_OPENCL_RUNTIME="disabled",
    )
    sys.path.insert(0, str(ROOT / ".cache/simv4-extra"))
    run = location(args.run)
    if args.mode in ("init", "plan"):
        insist(
            all(
                x is not None
                for x in (args.checkpoint, args.split, args.count, args.begin, args.vision)
            ),
            "Укажите checkpoint, vision, count, split и begin",
        )
        insist(f.memory()[0] >= DATA_NEED["commit"], "Недостаточно места для проверки модели")
        prepare(args, run)
        return
    insist(
        all(x is None for x in (args.checkpoint, args.split, args.count, args.begin, args.vision)),
        "Прогон запечатан, используйте только --run и ограничения числа стадий",
    )
    queue = Queue(run, frozen(run), args)
    try:
        queue.work()
    except Pause:
        return


if __name__ == "__main__":
    main()
