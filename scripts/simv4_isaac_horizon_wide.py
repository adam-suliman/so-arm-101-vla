"""Замкнутые прогнозы slots на 96 произвольных и 32 краевых позах с настоящими кадрами RTX."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys

import simv4_isaac_horizon_slots as slots
import simv4_isaac_horizon_wide_cpu as cpu
import simv4_isaac_horizon_wide_spec as spec
from simv4_isaac_compact import read, save, file_sha, insist, folder

core = slots.core
f = core.f
SELF = Path(__file__).resolve()
BASE_MANIFEST = slots.manifest
BASE_PROOF = core.proof
BASE_GATE = core.gate
BASE_GATES = core.gates
FAST = False


def manifest():
    extra = [
        SELF,
        Path(cpu.__file__),
        Path(spec.__file__),
        spec.EXTENDED,
        core.ROOT / "scripts/simv4_physx.py",
        core.ROOT / "src/simv4_score.py",
        core.ROOT / "src/simv4_cases.py",
    ]
    return {
        **BASE_MANIFEST(),
        **{path.relative_to(core.ROOT).as_posix(): file_sha(path) for path in extra},
    }


def gates():
    return dict(
        BASE_GATES(),
        fast_min_commit=spec.RENDER_MIN["fast"],
        cpu_workers=cpu.WORKERS,
        cpu_worker_limit=cpu.PER_KIT,
    )


def gate(kind):
    samples = BASE_GATE(kind)
    if kind == "render" and FAST and min(s["commit"] for s in samples) < spec.RENDER_MIN["fast"]:
        raise RuntimeError("Недостаточно запаса для большого блока RTX")
    return samples


def proof(d, job):
    evidence = BASE_PROOF(d, job)
    if job["kind"] == "cpu":
        evidence["files"].update(cpu.validate_proof(d, job, read(d / "result.json")))
    if job["kind"] == "render":
        count = len(job["views"]) * (9 if not job["generation"] else 1)
        cap = "fast" if count > 64 else "compact"
        samples = read(d / "gate.json")["samples"]
        insist(
            min(s["commit"] for s in samples) >= spec.RENDER_MIN[cap],
            "Нет резерва для этого блока RTX",
        )
        evidence["number_images"] = count
    return evidence


def configure():
    # Изменения только в процессе этого протокола. Оригинальные модули на диске не меняются.
    slots.PROTOCOL = core.PROTOCOL = spec.SCHEMA
    core.SELF = SELF
    core.fixed = slots.manifest = manifest
    slots.validate = spec.validate
    slots.CPU = cpu.parallel
    slots.hardware.cpu = slots.prepared_cpu
    slots.hardware.predict = slots.slot_predict
    core.CPU_NEED = dict(core.CPU_NEED, commit=cpu.BOOT_MIN, ram=9000)
    core.CAP = dict(core.CAP, cpu=cpu.LIMIT)
    core.MIN_RENDER = spec.RENDER_MIN["compact"]
    core.gates = gates
    core.gate = gate
    core.proof = proof
    core.settings()


def render_count(total, index, gen, profile, available, small):
    insist(
        profile in spec.PROFILES and 0 <= index < total <= spec.N and 0 <= gen < 45,
        "Разбиение рендера",
    )
    if available < spec.RENDER_MIN["fast"] or small:
        profile = "compact"
    return min(total - index, spec.PROFILES[profile][int(gen != 0)])


def interrupted(run):
    # Переключение размеров возможно лишь до неподтверждённого участка. Никаких метрик сцен.
    path = run / "attempts.jsonl"
    if not path.is_file():
        return False
    with path.open(encoding="utf8") as stream:
        for line in stream:
            item = json.loads(line)
            if item["event"] == "interrupted" and item["name"].startswith("r"):
                return True
    return False


class Queue(slots.Queue):
    def __init__(self, run, meta, args):
        super().__init__(run, meta, args)
        self.small = interrupted(run)
        core.portions = self.portions

    def portions(self, views, generation):
        # При повторе сохраняем все подтверждённые разбиения и порядок изображений слотов.
        offset = index = 0
        profile = self.meta["options"]["profile"]
        while offset < len(views):
            key = f"r{generation:02d}_{index}"
            checkpoint = self.run / (key + ".json")
            if checkpoint.is_file():
                record = read(checkpoint)
                size, rest = divmod(record["number_images"], 9 if not generation else 1)
                insist(
                    not rest
                    and 0 < size <= spec.PROFILES[profile][int(generation != 0)]
                    and offset + size <= len(views),
                    "Несовместимый ранее принятый блок",
                )
            else:
                size = render_count(
                    len(views), offset, generation, profile, f.memory()[0], self.small
                )
            yield views[offset : offset + size]
            index += 1
            offset += size

    def stage(self, kind, generation, number=0, **payload):
        global FAST
        FAST = kind == "render" and len(payload["views"]) * (1 if generation else 9) > 64
        try:
            d, result = super().stage(kind, generation, number, **payload)
        finally:
            FAST = False
        # Диспетчер сохраняет только нужные следующей стадии ссылки. Полные данные остаются в файлах.
        if kind == "cpu" and result["views"]:
            result = dict(views=result["views"])
        if kind == "predict":
            result = dict(
                replies={
                    k: dict(features=v["features"])
                    for k, v in result["replies"].items()
                    if generation == 0 and "features" in v
                }
            )
        return d, result


def prepare(args, run):
    split = args.split
    profile = args.profile
    layout = spec.description(split, profile)
    insist(
        f.memory()[0] >= core.DATA_NEED["commit"]
        and shutil.disk_usage(core.ROOT).free >= layout["initial_free_disk_mib"] * f.MIB,
        "Перед созданием проверьте свободное место и commit",
    )
    insist(not run.exists(), "Эта серия уже существует, используйте run или verify")
    choice = spec.selection(split)
    opts = dict(
        run=run.name,
        checkpoint=choice["model"],
        split=split,
        profile=profile,
        count=spec.N,
        begin=spec.BEGIN,
        attempts=1,
        vision="six",
        growth=0.0,
        windows=1,
    )
    import simv4_horizon_run as h

    original = h.requested_cases
    h.requested_cases = spec.scenes
    try:
        meta = slots.initialize(opts)
    finally:
        h.requested_cases = original
    if split == "wide_hold":
        insist(meta["weights"] == choice["model_sha"], "Модель отличается от выбранной")
        meta["files"].update(
            {p.relative_to(core.ROOT).as_posix(): file_sha(p) for p in (spec.PLAN, spec.CHOICE)}
        )
        layout["prior_manifests_checked"] = spec.assert_fresh(meta["cases"])
    meta.update(selection=choice, layout=layout)
    run.mkdir(parents=True, exist_ok=False)
    save(run / "spec.json", meta)
    print(
        "WIDE_LOCKED",
        run.name,
        opts,
        meta["scene_sha256"],
        meta["weights"],
        file_sha(run / "spec.json"),
        flush=True,
    )


def validate_run(run):
    meta = core.frozen(run)
    opt = meta["options"]
    spec.validate(opt)
    choice = spec.selection(opt["split"])
    expected = spec.description(opt["split"], opt["profile"])
    insist(
        meta["selection"] == choice
        and choice["model"] == opt["checkpoint"]
        and all(meta["layout"][k] == v for k, v in expected.items())
        and core.canonical(meta["cases"]) == meta["scene_sha256"],
        "Отличаются настройки эксперимента",
    )
    if opt["split"] == "wide_hold":
        insist(
            choice["model_sha"] == meta["weights"]
            and meta["layout"]["prior_manifests_checked"] > 0,
            "Нет связки с выбором на разработке",
        )
    spec.check_order(meta["cases"], opt["split"])
    return meta


def summarize(queue):
    from simv4_audit import interval

    run = queue.run
    checked = read(run / "verify.json")
    insist(
        checked["chain"] == queue.chain
        and checked["stamp"] == queue.stamp
        and checked["stages"] == len(queue.records)
        and checked["n"] == spec.N,
        "Подмена исходов",
    )
    final = folder(run, checked["final_folder"])
    rows = read(final / "result.json")["rows"]
    from types import SimpleNamespace

    split = queue.meta["options"]["split"]
    expected = spec.scenes(SimpleNamespace(**queue.meta["options"]))
    insist(expected == queue.meta["cases"], "Начальные состояния не совпали с генератором")
    groups = spec.summarize(queue.meta["cases"], rows, split, interval)
    all_rows = groups["combined"]
    count = sum(stage["number_images"] for stage in queue.records if stage["kind"] == "render")
    insist(
        all(
            checked[k] == all_rows[k]
            for k in ("n", "outcomes", "completed", "full_cycle", "returned")
        )
        and checked["retry"] == 0
        and count == checked["rendered_images"] == spec.N * 9 + 44 * all_rows["search"],
        "Суммы по стратам не равны общим числам",
    )
    merged = read(run / "mixture.json")
    insist(
        merged["forecasts"] == merged["initial_conditions"] == 45 * all_rows["search"]
        and checked["matching_prefixes"] == checked["rounds"] * spec.N,
        "Расходятся прогнозы или префиксы",
    )
    import csv
    import io

    output = io.StringIO()
    fields = (
        "id",
        "stratum",
        "seed",
        "sx_m",
        "sy_m",
        "yaw_rad",
        "gx_m",
        "gy_m",
        "scans",
        "n_actions",
        "outcome",
        "contact",
        "lift",
        "release",
        "settled",
        "success",
        "full",
        "returned",
        "completed",
        "strict",
        "height_mm",
        "overlap_mm2",
        "distance_mm",
        "margin_mm",
        "seconds",
        "track_sha",
    )
    writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    for i, (case, row) in enumerate(zip(expected, rows, strict=True)):
        writer.writerow(
            dict(
                row,
                stratum=spec.KINDS[int(i % 4 == 3)],
                seed=case["seed"],
                sx_m=case["start"][0],
                sy_m=case["start"][1],
                yaw_rad=case["yaw"],
                gx_m=case["goal"][0],
                gy_m=case["goal"][1],
            )
        )
    table = run / "episodes.csv"
    data = output.getvalue().encode("utf8")
    if table.exists():
        insist(table.read_bytes() == data, "Нарушена таблица исходов")
    else:
        with table.open("xb") as stream:
            stream.write(data)
    record = dict(
        verify_sha256=file_sha(run / "verify.json"),
        choice=queue.meta["selection"],
        table_sha256=file_sha(table),
        model=checked["model"],
        weights=checked["weights"],
        split=split,
        groups=groups,
        attempts=1,
        forecasts=merged["forecasts"],
        rendered_images=count,
        checked_prefixes=checked["matching_prefixes"],
        query_count=checked["query_count"],
        resources=checked["resources"],
    )
    dest = run / "groups.json"
    if dest.exists():
        insist(read(dest) == record, "Изменена сводка")
    else:
        save(dest, record)
    print("WIDE_VERIFIED", json.dumps(record, ensure_ascii=False), flush=True)


def parse(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("plan", "init", "run", "status", "verify"))
    p.add_argument("--run", required=True)
    p.add_argument("--split", choices=spec.SPLITS)
    p.add_argument("--profile", choices=tuple(spec.PROFILES))
    p.add_argument("--until", type=int, default=45)
    p.add_argument("--max-new", type=int, default=256)
    p.add_argument("--rechecks", type=int, choices=range(3), default=2)
    a = p.parse_args(argv)
    if a.mode in ("plan", "init"):
        if not a.split:
            p.error("Нужен --split")
        a.profile = a.profile or "compact"
    elif a.split or a.profile:
        p.error("Параметры уже определены при init")
    if not 0 <= a.until <= 45 or not 1 <= a.max_new <= 256:
        p.error("Диапазон стадий")
    if a.mode != "run" and (a.until != 45 or a.max_new != 256 or a.rechecks != 2):
        p.error("Настройки запуска только для run")
    return a


def main():
    insist(__debug__, "Нужны встроенные проверки Python")
    if os.environ.get(cpu.SHARD_ENV):
        return cpu.shard()
    configure()
    child = os.environ.pop(f.WORKER, None)
    if child:
        role = os.environ.pop(core.ROLE_ENV)
        if role == "cpu":
            f.OwnLimit = cpu.GroupLimit
        return core.worker(folder(core.location(os.environ.pop(core.RUN_ENV)), child), role)
    args = parse(sys.argv[1:])
    run = core.location(args.run)
    if args.mode == "plan":
        # Без открытия отложенных сцен и загрузки весов или Kit.
        print("WIDE_PLAN", json.dumps(spec.description(args.split, args.profile)), gates())
        return
    os.environ.update(
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENCV_OPENCL_RUNTIME="disabled",
    )
    sys.path.insert(0, str(core.ROOT / ".cache/simv4-extra"))
    if args.mode == "init":
        return prepare(args, run)
    meta = validate_run(run)
    queue = Queue(run, meta, args)
    try:
        queue.work()
    except core.Pause:
        return
    if args.mode != "status" and (run / "verify.json").exists():
        summarize(queue)


if __name__ == "__main__":
    main()
