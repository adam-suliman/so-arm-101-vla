"""Парная проверка learned на одинаковых состояниях камеры CPU PhysX и RTX.

CPU-поиск уже выполнен с --save-tracks и --snapshots на всю серию. Вне
планирования, рендер, предсказание и исполнение запускаются поочерёдно.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import simv4_isaac_compact as compact
from simv4_budget import ROOT, OUT, kit, check
from simv4_isaac_contract import read

SELF = Path(__file__).resolve()
STAGES = ("render", "predict", "replay", "verify")


def locations(a):
    home = compact.folder(compact.BASE, a.run)
    scene = compact.folder(compact.BASE, a.run + "-rgb")
    raw = compact.folder(OUT, a.source)
    return home, scene, raw


def options(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("plan", "recover", "staged", *STAGES))
    p.add_argument("--split", required=True, choices=("rtx_dev", "rtx_test"))
    p.add_argument("--source", required=True, help="Имя исходной CPU-серии learned")
    p.add_argument("--run", required=True, help="Имя новой парной проверки")
    p.add_argument("--checkpoint", default="key4")
    p.add_argument(
        "--reserve-2250", action="store_true", help="Четыре стабильные проверки ≥7600 МиБ до старта"
    )
    p.add_argument("--kit", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--prepare", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    locations(a)
    if a.prepare and a.stage != "plan":
        p.error("Подготовка допускается только в дочернем процессе plan")
    if a.kit and a.stage not in ("replay", "recover"):
        p.error("CPU Kit нужен только для восстановления и исполнения")
    return a


def worker(a):
    from simv4_physx import Sim, boot

    app = boot()
    try:
        import simv4_isaac_paired_eval as pair

        home, rgb, source = locations(a)
        if a.stage == "recover":
            pair.recover(a, source)
            return
        sub = read(home / "submission.json")
        pair.identify(a, sub)
        sim = Sim()
        try:
            pair.rollouts(home, rgb, sub, "replay", sim)
        finally:
            sim.close()
    except BaseException:
        import traceback

        traceback.print_exc()
        raise
    finally:
        app.shutdown()


def step(a, stage):
    home, rgb, raw = locations(a)
    if stage == "render":
        compact.insist(not home.exists() and not rgb.exists(), "Выберите новое имя прогона")
        # Освободить NumPy и SciPy до компиляции шейдеров в Kit.
        prepare = [
            sys.executable,
            "-B",
            "-X",
            "utf8",
            str(SELF),
            "plan",
            "--prepare",
            "--run",
            a.run,
            "--source",
            a.source,
            "--split",
            a.split,
            "--checkpoint",
            a.checkpoint,
        ]
        if a.reserve_2250:
            prepare.append("--reserve-2250")
        subprocess.run(
            prepare,
            cwd=ROOT,
            stdin=subprocess.DEVNULL,
            check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        sub = read(home / "submission.json")
        need = dict(
            compact.NEED,
            commit=max(6700, compact.NEED["commit"]),
            disk=1024 + 11 * len(sub["cases"]),
        )
        before = check(**need)
        compact.launch(SimpleNamespace(run=rgb.name, serial=True), sub["job"], rgb, before)
        import simv4_isaac_paired_eval as pair

        compact.save(home / "render.json", pair.render_record(home, rgb, raw, sub, create=True))
        return
    import simv4_isaac_paired_eval as pair

    if stage == "recover":
        n = read(raw / "run.json")["args"]["count"]
        out = compact.folder(compact.BASE, a.run + "-cpu")
        compact.insist(
            not out.exists() and not home.exists(), "Папка восстановления или заявка уже существует"
        )
        check(3200, 0, 512 + 9 * n, commit=3300)
        params = [
            "recover",
            "--source",
            a.source,
            "--run",
            a.run,
            "--split",
            a.split,
            "--checkpoint",
            a.checkpoint,
        ]
        code = kit(SELF, params)
        compact.insist(
            code == 0 and (out / "result.json").is_file(), "Восстановление RGB не завершено"
        )
        return
    if stage == "plan":
        sub = pair.submission(a, raw, rgb)
        print(
            "PAIR_PLAN",
            a.split,
            len(sub["cases"]),
            "scenes",
            sub["job"]["count"] * 9,
            "frames",
            sub["policy"]["sha256"],
            compact.PROFILE,
            flush=True,
        )
        if a.prepare:
            compact.insist(not home.exists() and not rgb.exists(), "Выберите новое имя прогона")
            home.mkdir(parents=True)
            compact.save(home / "submission.json", sub)
        return
    sub = read(home / "submission.json")
    pair.identify(a, sub)
    if stage == "predict":
        compact.insist(
            pair.render_record(home, rgb, raw, sub) == read(home / "render.json"),
            "Повреждены снимки, позы или параметры RTX",
        )
        pair.check_policy(sub)
        check(5200, 3650, 512, commit=5320)
        os.environ.update(
            SIMV4_RTX_WHITE="1", SIMV4_VISION=sub["policy"]["vision"], NVIDIA_TF32_OVERRIDE="0"
        )
        from simv4_client import Client

        target = home / "predict"
        target.mkdir()
        client = Client(a.checkpoint, target)
        try:
            compact.insist(client.sha == sub["policy"]["sha256"], "Другая политика")
            pair.rollouts(home, rgb, sub, "predict", None, client)
        finally:
            client.close()
        return
    if stage == "replay":
        pair.predictions(home, sub)
        check(2900, 0, 512, commit=3300)
        argv = [
            "replay",
            "--source",
            a.source,
            "--run",
            a.run,
            "--split",
            a.split,
            "--checkpoint",
            a.checkpoint,
        ]
        if a.reserve_2250:
            argv.append("--reserve-2250")
        code = kit(SELF, argv)
        compact.insist(
            code == 0 and (home / "replay/result.json").is_file(),
            "Ошибка воспроизведения CPU PhysX",
        )
        return
    if stage == "verify":
        compact.insist(
            sub == pair.submission(a, raw, rgb),
            "Изменились настройки, исходники или исходная серия",
        )
        compact.insist(
            pair.render_record(home, rgb, raw, sub) == read(home / "render.json"),
            "Входные данные не прошли повторную проверку",
        )
        proof = pair.verify(home, raw, sub)
        if (home / "verify.json").exists():
            compact.insist(read(home / "verify.json") == proof, "Изменилась итоговая оценка")
        else:
            compact.save(home / "verify.json", proof)
        print("PAIRED_VERIFIED", proof["cpu"], proof["rtx"], proof["paired"], flush=True)
        return
    raise ValueError(stage)


def main(argv=None):
    a = options(argv)
    if a.kit:
        return worker(a)
    sys.path.insert(0, str(ROOT / ".cache/simv4-extra"))
    os.environ.update(
        OPENCV_OPENCL_RUNTIME="disabled",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    for stage in STAGES if a.stage == "staged" else (a.stage,):
        step(a, stage)


if __name__ == "__main__":
    main()
