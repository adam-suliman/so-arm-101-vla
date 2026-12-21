"""Замкнутый RTX-опыт с кодом начального шума и согласованием перекрывающихся прогнозов.

Режимы horizon и slots разделяют процедуру контроля. Пилот hz1dev не изменяется.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import simv4_isaac_horizon as core
import simv4_isaac_horizon_worker as hardware
from simv4_isaac_compact import digest, file_sha, folder, insist, read, save
from src.benchmark_sources import matches_source

SELF = Path(__file__).resolve()
ROOT, BASE, f = core.ROOT, core.c.OUT, core.f
SCHEMAS = {"slots": "simv4-slots-1", "horizon": "horizon-50x6"}
PROTOCOL = "causal-rtx-mixture-v1"
CORE_FIXED = core.fixed
CPU = hardware.cpu
PREDICT = hardware.predict


def manifest():
    names = ("slots_model", "slots_run", "slots_audit", "temporal_run", "temporal_audit")
    extra = [
        SELF,
        ROOT / "src/simv4_temporal.py",
        ROOT / "src/simv4_slot_clock.py",
        *(ROOT / "scripts" / f"simv4_{name}.py" for name in names),
    ]
    return {**CORE_FIXED(), **{p.relative_to(ROOT).as_posix(): file_sha(p) for p in extra}}


def configure():
    # Точки входа изменяются только у изолированных процессов этого сценария.
    core.SELF = SELF
    core.PROTOCOL = PROTOCOL
    core.fixed = manifest
    core.settings()


def variant(name):
    kind = name.split("-", 1)[0]
    insist(
        kind in SCHEMAS and re.fullmatch(r"(slots|horizon)-[a-z0-9_-]{1,24}", name),
        "Нужна модель slots-* или horizon-*",
    )
    return kind


def validate(opts):
    kind = variant(opts["checkpoint"])
    insist(
        opts["vision"] in ("multi", "six")
        and 1 <= opts["windows"] <= 5
        and type(opts["windows"]) is int
        and -8 <= opts["growth"] <= 8
        and opts["attempts"] == 1,
        "Проверьте зрение и параметры смешивания",
    )
    insist(
        1 <= opts["count"] <= 32
        and (
            (
                opts["split"] == "rtx_dev"
                and opts["begin"] >= 0
                and opts["begin"] + opts["count"] <= 16
            )
            or (
                opts["split"] == "rtx_test"
                and opts["begin"] >= 100
                and opts["begin"] + opts["count"] <= 1000000
            )
        ),
        "До 16 сцен rx_dev либо до 32 новых rtx_test со 100-го индекса",
    )
    return kind


def initialize(opts):
    import simv4_horizon_run as h
    from simv4_slots_run import dependency_set
    from src.simv4_horizon import ENDS, XT
    from so101_kinematics import JOINTS

    kind = validate(opts)
    args = SimpleNamespace(**opts)
    checkpoint = BASE / args.checkpoint
    info = read(checkpoint / "info.json")
    sha = read(checkpoint / "result.json")["weights_sha256"]
    insist(
        info["schema"] == SCHEMAS[kind]
        and info["args"]["run"] == args.checkpoint
        and file_sha(checkpoint / "best.safetensors") == sha,
        "Контракт модели не подтвержден",
    )
    files = {**h.dependencies(args), **dependency_set(), **manifest()}
    for path, expected in info["sources"].items():
        if path in files:
            insist(matches_source(path, files[path], expected), "Изменился исходный файл " + path)
    model = info["args"]
    initial = dict(type=kind, denoise=model["denoise"])
    if kind == "slots":
        insist(model["clock"] in ("phase", "blend"), "Профиль времени")
        initial.update(clock=model["clock"], hint=model["hint"])
    seq = h.requested_cases(args)
    if args.split == "rtx_dev":
        old = read(BASE / "rx_dev/run.json")["cases"]
        insist(
            h.fingerprint(old) == "198f5ddfc73a4338ddd8b6a92724da09bae80c9ac2f5b3b76fc3296199498a0c"
            and seq == old[args.begin : args.begin + args.count],
            "Состав rx_dev изменился",
        )
    path, stations = h.scan_motion(h.stations())
    insist(
        len(path) == 201
        and stations.tolist() == [21, 42, 67, 90, 111, 133, 154, 178, 201]
        and h.HZ == 30
        and h.HORIZON == 50
        and h.STRIDE == 10
        and list(XT) == list(range(0, 450, 10)),
        "Другой горизонт или порядок сканирования",
    )
    return dict(
        protocol=PROTOCOL,
        options=opts,
        initial=initial,
        weights=sha,
        files=files,
        cases=seq,
        scene_sha256=h.fingerprint(seq),
        gates=core.gates(),
        renderer_profile=core.base.PROFILE,
        shader_sha=core.c.SHADER_HASH,
        white="1",
        renderer="rtx",
        physics="fresh CPU scene per case",
        attempts=1,
        camera="wrist",
        channels="RGB",
        shape=[480, 640, 3],
        scan=stations.tolist(),
        scan_rgb_reused_at_zero=True,
        hz=h.HZ,
        stride=h.STRIDE,
        horizon=h.HORIZON,
        steps=450,
        ends=ENDS.tolist(),
        rounds=45,
        joint_order=list(JOINTS),
        angles="rad",
        position="m",
        timing="measurement after command, control 30 Hz, 4 x PhysX 1/120 s",
        setup=h.SETUP,
        cell=h.CELL,
    )


def slot_predict(d, job, mark, check):
    """Никакой общей очереди действий в процессе GPU. Отдельный Wrist.act на один текущий кадр."""
    if variant(job["checkpoint"]) == "horizon":
        return PREDICT(d, job, mark, check)
    insist(
        set(job)
        == {
            "stage",
            "generation",
            "kind",
            "stamp",
            "previous_hash",
            "checkpoint",
            "weights",
            "vision",
            "inputs",
        }
        and os.getenv("SIMV4_RTX_WHITE") == "1"
        and os.getenv("NVIDIA_TF32_OVERRIDE") == "0",
        "Контракт входов GPU",
    )
    from simv4_slots_model import Wrist
    import cv2

    cv2.setNumThreads(1)
    mark("imports")
    model = Wrist(job["checkpoint"])
    mark("model")
    if job["generation"]:
        # После скана локализация уже сохранена. Здесь достаточно текущего кадра,
        # q и памяти, повторное открытие USD и загрузка регрессоров не нужны.
        def no_scan(_):
            raise AssertionError("Повторный поиск внутри цикла переноса")

        return hardware.infer(model, no_scan, d, job, check)
    from src.simv4_multiface import estimate
    from src.simv4_intent import prepare_observation
    from src.simv4_cases import SETUP
    from so101_kinematics import SO101Kinematics

    rig = SO101Kinematics()

    def localize(views):
        if job["vision"] == "six":
            from src.simv4_rgb6 import localizer

            return localizer(rig, views, SETUP["wrist"])
        return prepare_observation(estimate(rig, views, SETUP["wrist"]), True, True)

    return hardware.infer(model, localize, d, job, check)


def verified_result(run, marker, stamp):
    proof = read(run / (marker + ".json"))
    insist(proof["stage"] == marker and proof["stamp"] == stamp, "Неверный префикс " + marker)
    base = folder(run, proof["folder"])
    path = base / "result.json"
    insist(
        base.name.startswith(marker + "-a") and file_sha(path) == proof["files"]["result.json"],
        "Изменился результат " + marker,
    )
    return base, proof["files"]["result.json"], read(path)


def verify_code(config, angles, features, block, index):
    """CPU-эталон всех 50×32 значений, включая шесть нулевых каналов физических действий."""
    import numpy as np
    from src.simv4_horizon import state
    from src.simv4_slot_clock import reference

    insist(block["tick"] == index and index in range(0, 450, 10), "Индекс кода")
    if config["type"] == "horizon":
        insist("initial_sha" not in block, "Неожиданный код в horizon")
        return False
    insist(config["type"] == "slots", "Неверный тип начального условия")
    x = state(np.asarray(angles, np.float64), np.asarray(features, np.float64), index)
    noise = reference(x, index, config["clock"], config["hint"])
    insist(
        noise.shape == (50, 32)
        and noise.dtype == np.float32
        and np.isfinite(noise).all()
        and not np.any(noise[:, :6])
        and digest(noise) == block["initial_sha"],
        "Изменён вход noise",
    )
    return True


def mix_one(forecasts, windows, growth):
    """Окно ограничено последними N прогнозами одной сцены, от старых к новым."""
    import numpy as np
    from src.simv4_temporal import Mixture

    insist(1 <= len(forecasts) <= windows <= 5, "Размер истории")
    mixer = Mixture(windows, growth)
    total = np.zeros((10, 6), np.float64)
    norm = 0.0
    for j, forecast in enumerate(forecasts):
        raw = np.asarray(forecast, np.float64)
        insist(raw.shape == (50, 6) and np.isfinite(raw).all(), "Матрица прогноза")
        # Для ограниченного окна забытые кадры не участвуют, номер нужен лишь для порядка.
        result = mixer.apply(j * 10, raw)
        distance = len(forecasts) - 1 - j
        weight = np.exp(-growth * distance)
        total += weight * raw[distance * 10 : distance * 10 + 10]
        norm += weight
    np.testing.assert_allclose(result[:10], total / norm, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(result[10:], np.asarray(forecasts[-1])[10:])
    return result


def merge(config, views, history, first, tick):
    """Отдельные временные очереди. Идентификатор слота принадлежит одному миру всю серию."""
    import numpy as np

    opts = config["options"]
    current = history[-1]
    expected = min(1 + tick // 10, opts["windows"])
    insist(
        len(history) == expected and tick in range(0, 450, 10), "Не хватает исторических прогнозов"
    )
    slots = {str(v["slot"]) for v in views}
    insist(len(slots) == len(views) and slots == set(current), "Состав активных слотов")
    merged = {}
    checked = predicted = 0
    for view in views:
        key = str(view["slot"])
        item = current[key]
        start = first[key]
        state = np.asarray(view["states"], np.float32)
        insist(
            state.shape == ((9 if tick == 0 else 1), 13)
            and np.isfinite(state).all()
            and view["state_sha256"] == digest(state)
            and digest(state[:, :6]) == item["input_q"]
            and item["tick"] == tick,
            "Изменены суставы или такт",
        )
        if "actions" not in item:
            insist(not tick and "error" in item["scan"], "Пропущен прогноз")
            merged[key] = item
            continue
        features = start["scan"]["features"]
        frames = []
        for j, values in enumerate(history):
            value = values[key]
            insist(
                value["tick"] == tick - 10 * (len(history) - 1 - j)
                and value["features"] == features,
                "Смешаны разные наблюдения или индексы",
            )
            frames.append(np.asarray(value["actions"], np.float64))
        checked += int(verify_code(config["initial"], state[-1, :6], features, item["block"], tick))
        action = mix_one(frames, opts["windows"], opts["growth"])
        predicted += 1
        enriched = dict(
            item["block"],
            forecast_sha256=digest(frames[-1]),
            mixed_sha256=digest(action),
            applied_windows=len(frames),
        )
        merged[key] = dict(item, block=enriched, actions=action.tolist())
    return dict(replies=merged, initial_conditions=checked, forecasts=predicted)


def reconstruct(run, meta, stamp, number):
    cfg = meta["options"]
    validate(cfg)
    insist(meta["protocol"] == PROTOCOL, "Другой эксперимент")
    prev_name = "c%02d_0" % number
    source, source_hash, prev = verified_result(run, prev_name, stamp)
    lo = max(0, number + 1 - cfg["windows"])
    rows = []
    checks = {}
    initial = None
    for step in sorted({0, *range(lo, number + 1)}):
        key = "p%02d_0" % step
        raw, sha, forecast = verified_result(run, key, stamp)
        insist(
            forecast["weights"] == meta["weights"]
            and forecast["checkpoint"] == cfg["checkpoint"]
            and forecast["vision"] == cfg["vision"]
            and forecast["white"] == "1",
            "Смешаны разные модели",
        )
        if step == 0:
            initial = forecast["replies"]
        if step >= lo:
            rows.append(forecast["replies"])
        checks[key] = sha
    result = merge(meta, prev["views"], rows, initial, number * 10)
    return dict(
        result,
        stamp=stamp,
        generation=number,
        windows=cfg["windows"],
        growth=cfg["growth"],
        weights=meta["weights"],
        scan_features_from="p00_0",
        sources=checks,
        raw_folder=raw.name,
        raw_sha256=sha,
        source=source.name,
        source_sha256=source_hash,
    )


def prepared_cpu(d, job, mark, check, publish):
    """Журнал исходного pNN остаётся нетронутым, для CPU создаётся отдельный результат mNN."""
    if job["generation"] == 0:
        return CPU(d, job, mark, check, publish)
    check()
    run = d.parent
    result = reconstruct(run, read(run / "spec.json"), job["stamp"], job["generation"] - 1)
    insist(
        (result["raw_folder"], result["raw_sha256"]) == (job["response"], job["response_sha256"])
        and (result["source"], result["source_sha256"])
        == (job["previous"], job["previous_sha256"]),
        "Задание CPU относится к другим прогнозам",
    )
    mark("mix_verified")
    merged = folder(run, "m-" + d.name)
    merged.mkdir(exist_ok=False)
    save(merged / "result.json", result)
    receipt = dict(
        folder=merged.name,
        sha256=file_sha(merged / "result.json"),
        forecasts=result["forecasts"],
        initial_conditions=result["initial_conditions"],
    )
    physical = dict(job, response=merged.name, response_sha256=receipt["sha256"])

    def output(payload):
        publish(dict(payload, mixture=receipt))

    return CPU(d, physical, mark, check, output)


class Queue(core.Queue):
    """Дополняет оригинальный протокол, не меняя старые файлы или итог пилота."""

    def __init__(self, run, meta, args):
        super().__init__(run, meta, args)
        self.merges = []

    def stage(self, kind, generation, number=0, **payload):
        d, result = super().stage(kind, generation, number, **payload)
        if kind != "cpu" or not generation:
            return d, result
        receipt = result["mixture"]
        mixed = folder(self.run, receipt["folder"])
        raw = self.records[-2]
        insist(
            mixed.name == "m-" + d.name
            and file_sha(mixed / "result.json") == receipt["sha256"]
            and raw["kind"] == "predict"
            and raw["generation"] == generation - 1,
            "Ожидался смешанный прогноз",
        )
        # Сам checkpoint pNN неизменён. Для общего воспроизведения берётся результат CPU.
        self.records[-2] = dict(raw, forecast_folder=raw["folder"], folder=mixed.name)
        self.merges.append(receipt)
        if not result["views"] and self.args.mode != "status":
            self.verify_mixtures(result)
        return d, result

    def verify_mixtures(self, final):
        insist(f.memory()[0] >= core.DATA_NEED["commit"], "Нет места для аудита")
        cfg = self.meta["options"]
        n = checks = 0
        for i, receipt in enumerate(self.merges):
            path = folder(self.run, receipt["folder"]) / "result.json"
            observed = read(path)
            insist(
                file_sha(path) == receipt["sha256"]
                and reconstruct(self.run, self.meta, self.stamp, i) == observed,
                "Не подтверждено CPU-смешивание раунда " + str(i),
            )
            insist(
                observed["forecasts"] == receipt["forecasts"]
                and observed["initial_conditions"] == receipt["initial_conditions"],
                "Несовпадение счётчиков",
            )
            n += observed["forecasts"]
            checks += observed["initial_conditions"]
        slots = self.meta["initial"]["type"] == "slots"
        insist(
            n == sum(row["n_actions"] for row in final["rows"]) and checks == (n if slots else 0),
            "Расходится число запросов",
        )
        report = dict(
            protocol=PROTOCOL,
            options=cfg,
            stamp=self.stamp,
            physical_chain=self.chain,
            initial=self.meta["initial"],
            forecasts=n,
            initial_conditions=checks,
            per_scene=True,
            weights=self.meta["weights"],
            merges=self.merges,
        )
        path = self.run / "mixture.json"
        if path.exists():
            insist(report == read(path), "Изменился протокол смеси")
        else:
            save(path, report)
        self.chain = core.canonical(dict(physical=self.chain, mixture=file_sha(path)))
        print("VERIFIED_MIXTURE", n, "noise", checks, "chain", self.chain, flush=True)


def parse(argv):
    import math

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("plan", "init", "status", "run", "verify"))
    p.add_argument("--run", required=True)
    p.add_argument("--split", choices=("rtx_dev", "rtx_test"))
    p.add_argument("--checkpoint")
    p.add_argument("--vision", choices=("six", "multi"))
    p.add_argument("--count", type=int)
    p.add_argument("--begin", type=int)
    p.add_argument("--growth", type=float)
    p.add_argument("--windows", type=int, choices=range(1, 6))
    p.add_argument("--until", type=int, default=45)
    p.add_argument("--max-new", type=int, default=256)
    p.add_argument("--rechecks", type=int, choices=(0, 1, 2), default=0)
    a = p.parse_args(argv)
    fields = (a.split, a.checkpoint, a.vision, a.count, a.begin, a.growth, a.windows)
    if a.mode in ("plan", "init"):
        if None in fields or not math.isfinite(a.growth):
            p.error("Укажите все параметры модели и смешивания")
    elif any(v is not None for v in fields):
        p.error("Параметры модели уже зафиксированы в spec.json")
    if a.mode != "run" and (a.until != 45 or a.max_new != 256 or a.rechecks):
        p.error("Ограничение только для run")
    if not 0 <= a.until <= 45 or not 1 <= a.max_new <= 256:
        p.error("Неверное число стадий")
    return a


def main():
    insist(__debug__, "Включите проверки Python")
    configure()
    child = os.environ.pop(f.WORKER, None)
    if child:
        # Изолированная диспетчеризация внутри собственного дочернего процесса.
        hardware.predict = slot_predict
        hardware.cpu = prepared_cpu
        return core.worker(
            folder(core.location(os.environ.pop(core.RUN_ENV)), child),
            os.environ.pop(core.ROLE_ENV),
        )
    sys.path.insert(0, str(ROOT / ".cache/simv4-extra"))
    os.environ.update(
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        OPENCV_OPENCL_RUNTIME="disabled",
    )
    args = parse(sys.argv[1:])
    run = core.location(args.run)
    if args.mode in ("plan", "init"):
        insist(f.memory()[0] >= core.DATA_NEED["commit"], "Мало памяти для проверки модели")
        opts = dict(
            checkpoint=args.checkpoint,
            count=args.count,
            begin=args.begin,
            split=args.split,
            run=args.run,
            attempts=1,
            vision=args.vision,
            windows=args.windows,
            growth=args.growth,
        )
        meta = initialize(opts)
        print(
            "MIXTURE_PLAN",
            opts,
            meta["initial"],
            meta["weights"],
            meta["scene_sha256"],
            "views",
            53 * args.count,
            flush=True,
        )
        if args.mode == "init":
            run.mkdir(parents=True, exist_ok=False)
            save(run / "spec.json", meta)
            print("MIXTURE_LOCKED", run, file_sha(run / "spec.json"), flush=True)
        return
    meta = core.frozen(run)
    insist(validate(meta["options"]) == meta["initial"]["type"], "Разные варианты модели")
    try:
        Queue(run, meta, args).work()
    except core.Pause:
        return


if __name__ == "__main__":
    main()
