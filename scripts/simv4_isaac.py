"""Перенос кролика в LeIsaac с настоящей RTX-камерой. Запуск из .cache/policy-env."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from types import SimpleNamespace

from simv4_budget import ROOT, SIM, check, free
from simv4_isaac_contract import RTX_WHITE, VISIONS, policy_contract

BASE = ROOT / "outputs/rabbit-sim-v4-isaac"
PY = ROOT / ".cache/policy-env/Scripts/python.exe"
WORKER = "SIMV4_ISAAC_WORKER"
SELF = Path(__file__).resolve()


def local(name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,90}", name) or name.endswith("."):
        raise ValueError(f"Недопустимое имя запуска {name!r}")
    path = BASE / name
    if path.resolve().parent != BASE.resolve():
        raise ValueError("Путь выходит из каталога эксперимента")
    return path


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--mode",
        choices=["scan", "predict", "replay", "learned", "smooth", "staged"],
        default="scan",
    )
    p.add_argument(
        "--vision", choices=VISIONS, default="wrist", help="Явно заменяет SIMV4_VISION из оболочки"
    )
    p.add_argument(
        "--resume", action="store_true", help="Продолжить staged с последней целой стадии"
    )
    p.add_argument(
        "--wait-seconds",
        type=int,
        default=0,
        help="Предел ожидания памяти или выхода Kit на стадию",
    )
    p.add_argument("--run", required=True, help="Имя новой папки в outputs/rabbit-sim-v4-isaac")
    p.add_argument("--split", default="rtx_dev")
    p.add_argument("--count", type=int, default=2)
    p.add_argument("--begin", type=int, default=0)
    p.add_argument("--checkpoint", help="Подкаталог outputs/rabbit-sim-v4 с best.safetensors")
    p.add_argument("--from-scan", help="Имя завершённого scan для predict и replay")
    p.add_argument("--predictions", help="Имя завершённого predict для replay")
    p.add_argument("--physics-profile", choices=["matched", "native"], default="matched")
    p.add_argument(
        "--render-tail",
        type=int,
        default=5,
        choices=range(0, 13),
        help="Последние N тактов покоя на каждую станцию. 0 рендерит весь поиск",
    )
    p.add_argument(
        "--device",
        choices=["cuda:0", "cpu"],
        default="cuda:0",
        help="Устройство физики. Для RTX всегда нужна видеокарта",
    )
    p.add_argument(
        "--lean",
        action="store_true",
        help="Одна камера, меньший бюджет текстур, replay без RTX. Физику задаёт --device",
    )
    p.add_argument(
        "--seed", type=int, default=42, help="Seed окружения LeIsaac. Сцены задаются split и begin"
    )
    opts = p.add_mutually_exclusive_group()
    opts.add_argument(
        "--plan", action="store_true", help="Проверить аргументы, без модели, Kit, GPU и записи"
    )
    opts.add_argument(
        "--check", action="store_true", help="Проверить доступность памяти без запуска"
    )
    opts.add_argument(
        "--verify", action="store_true", help="Пересчитать метрики и SHA готового запуска без Kit"
    )
    a = p.parse_args(argv)
    local(a.run)
    if a.verify:
        return a
    if a.count < 1 or a.begin < 0 or a.begin + a.count > 1_000_000:
        p.error("Некорректный диапазон сцен")
    if a.resume and a.mode != "staged" or a.wait_seconds < 0:
        p.error("--resume допустим только в staged, --wait-seconds должен быть неотрицательным")
    if (a.mode in ("predict", "learned", "staged")) != bool(a.checkpoint):
        p.error("--checkpoint требуется только для predict / learned / staged")
    if (a.mode in ("predict", "replay")) != bool(a.from_scan):
        p.error("--from-scan требуется только для predict / replay")
    if (a.mode == "replay") != bool(a.predictions):
        p.error("--predictions требуется только для replay")
    for key in (a.checkpoint, a.from_scan, a.predictions):
        if key:
            local(key)
    if a.checkpoint == "real-v3-native":
        p.error("Для real-v3-native используется отдельный цикл управления simv4_native.py")
    return a


def stages(a):
    if a.mode != "staged":
        return [a]
    result = []
    for mode in ("scan", "predict", "replay"):
        args = vars(a).copy()
        args.update(
            mode=mode,
            run=a.run + "-" + mode,
            resume=False,
            checkpoint=a.checkpoint if mode == "predict" else None,
            from_scan=a.run + "-scan" if mode != "scan" else None,
            predictions=a.run + "-predict" if mode == "replay" else None,
        )
        local(args["run"])
        result.append(SimpleNamespace(**args))
    return result


def budget(a):
    # Резервы для первого пилота, не измеренные пики. В суммах есть запас памяти.
    ram, vram, commit = {
        "predict": (4200, 3600, 5600),
        "learned": (11500, 9800, 15500),
    }.get(a.mode, (8200, 6400, 10500))
    disk = 1024 + (10 * a.count if a.mode in ("learned", "scan", "smooth") else a.count)
    return dict(ram=ram, vram=vram, commit=commit, disk=disk)


def preflight(a):
    import psutil

    if a.mode != "predict":
        for p in psutil.process_iter(["name"]):
            if (p.info.get("name") or "").lower() not in {"kit.exe", "kit"}:
                continue
            try:
                # Допускается только известный локальный симулятор без RTX.
                if str(ROOT / "scripts/simv4_physx.py").lower() in (s.lower() for s in p.cmdline()):
                    continue
            except psutil.NoSuchProcess:
                continue
            except psutil.AccessDenied:
                pass
            raise RuntimeError(f"Уже запущен Kit (PID {p.pid}). Второй RTX не стартовал.")
        for path in [
            SIM / "python.bat",
            SIM.parent / "isaac-sim.ready",
            ROOT / "sim/robot.usda",
            ROOT / "sim/workcell.usda",
            ROOT / "sim/vendor/leisaac/assets/robots/so101_follower.usd",
            ROOT / "sim/vendor/leisaac/assets/scenes/table_with_cube/scene.usd",
        ]:
            if not path.is_file():
                raise FileNotFoundError(path)
    if a.checkpoint:
        f = ROOT / "outputs/rabbit-sim-v4" / a.checkpoint / "best.safetensors"
        if not f.is_file():
            raise FileNotFoundError(f)
    return check(**budget(a))


def environment(a, directory):
    env = os.environ.copy()
    for key in ("PYTHONEXE", "PYTHONHOME", "PYTHONPATH", "SIMV4_PIPE", "SIMV4_NONCE"):
        env.pop(key, None)
    env.update(SIMV4_VISION=a.vision, SIMV4_RTX_WHITE=RTX_WHITE)
    if a.vision.startswith("yolo-gpu"):
        env["NVIDIA_TF32_OVERRIDE"] = "0"
    tmp = directory / "tmp"
    tmp.mkdir()
    env.update(
        PYTHONUNBUFFERED="1",
        PYTHONUTF8="1",
        PYTHONDONTWRITEBYTECODE="1",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        TBB_NUM_THREADS="3",
        PXR_WORK_THREAD_LIMIT="3",
        TEMP=str(tmp),
        TMP=str(tmp),
        PIP_DISABLE_PIP_VERSION_CHECK="1",
        PIP_NO_CACHE_DIR="1",
    )
    env[WORKER] = a.run
    if a.mode == "predict":
        env["PYTHONPATH"] = str(ROOT / ".cache/simv4-extra")
        return [str(PY), "-B", "-X", "utf8", "-u", str(SELF)], env
    paths = [SIM / "exts/omni.isaac.ml_archive/pip_prebundle"]
    paths.extend(SIM.glob("extscache/omni.kit.pip_archive-*/pip_prebundle"))
    env.update(
        PYTHONPATH=os.pathsep.join(str(p) for p in paths if p.is_dir()),
        ISAACSIM_PATH=str(SIM),
        OMNI_KIT_ACCEPT_EULA="YES",
        PRIVACY_CONSENT="0",
        LEISAAC_ASSETS_ROOT=(ROOT / "sim/vendor/leisaac/assets").as_posix(),
    )
    return [str(SIM / "python.bat"), "-B", "-u", str(SELF)], env


def monitor(proc, directory, sample):
    import psutil

    started = time.monotonic()
    info = dict(
        peak_rss=0,
        minimum_free={k: sample[k] for k in ("ram", "vram", "disk", "commit") if k in sample},
    )
    limits = dict(ram=1800, commit=2450, vram=600, disk=480)
    try:
        with (directory / "resources.jsonl").open("x", encoding="utf8", buffering=1) as log:
            while proc.poll() is None:
                try:
                    now = free()
                    root = psutil.Process(proc.pid)
                    rss = sum(p.memory_info().rss for p in [root, *root.children(recursive=True)])
                    elapsed = round(time.monotonic() - started, 2)
                    log.write(json.dumps(dict(t=elapsed, rss=rss // 2**20, **now)) + "\n")
                    info["peak_rss"] = max(info["peak_rss"], rss // 2**20)
                    for k in info["minimum_free"]:
                        info["minimum_free"][k] = min(info["minimum_free"][k], now[k])
                    if any(now.get(k, 1e9) < n for k, n in limits.items()):
                        (directory / "STOP").touch()
                        info["stop_requested"] = "memory"
                    if not (directory / "run.json").exists() and elapsed > 420:
                        (directory / "STOP").touch()
                        info["stop_requested"] = "startup_timeout"
                except psutil.NoSuchProcess:
                    pass
                except Exception as exc:
                    (directory / "STOP").touch()
                    info["stop_requested"] = repr(exc)
                try:
                    proc.wait(3)
                except subprocess.TimeoutExpired:
                    pass
    except KeyboardInterrupt:
        (directory / "STOP").touch()
        proc.wait()
        raise
    finally:
        info["system_delta"] = {k: sample[k] - v for k, v in info["minimum_free"].items()}
        info.update(exit_code=proc.poll(), wall=round(time.monotonic() - started, 3))
        (directory / "resources.json").write_text(json.dumps(info, indent=2), "utf8")
        print("ISAAC_RESOURCES", info, flush=True)


def wait_for_budget(a):
    until = time.monotonic() + a.wait_seconds
    while True:
        try:
            return preflight(a)
        except RuntimeError as exc:
            left = until - time.monotonic()
            if left <= 0 or not str(exc).startswith(("Недостаточно памяти", "Уже запущен Kit")):
                raise
            print("ISAAC_WAIT", a.mode, str(exc), flush=True)
            time.sleep(min(15, left))


def launch(a, directory, staged_check=False):
    from simv4_isaac_eval import validate_inputs

    if not staged_check:
        validate_inputs(a, BASE)
    if directory.exists():
        raise FileExistsError(f"{directory} уже есть, укажите новое --run")
    before = wait_for_budget(a)
    contract = policy_contract(a.checkpoint, a.vision) if a.checkpoint else None
    if a.check:
        return
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "submission.json").write_text(
        json.dumps(
            dict(args=vars(a), before=before, policy=contract, requirements=budget(a)), indent=2
        ),
        "utf8",
    )
    cmd, env = environment(a, directory)
    log = directory / ("predict.log" if a.mode == "predict" else "kit.log")
    print("ISAAC_LOG", log, flush=True)
    with log.open("xb") as dest:
        proc = subprocess.Popen(
            cmd,
            cwd=ROOT,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=dest,
            stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        monitor(proc, directory, before)
    result = directory / "result.json"
    if proc.returncode or not result.is_file():
        raise RuntimeError(f"Незавершённый запуск, см. {log} (код {proc.returncode})")
    print("ISAAC_RESULT", json.loads(result.read_bytes()), flush=True)


def worker(name):
    import traceback

    directory = local(name)
    a = SimpleNamespace(**json.loads((directory / "submission.json").read_bytes())["args"])
    if os.environ.get("SIMV4_VISION") != a.vision or os.environ.get("SIMV4_RTX_WHITE") != RTX_WHITE:
        raise ValueError("SIMV4_VISION или SIMV4_RTX_WHITE отличается от заявки")
    if a.run != name or (directory / "run.json").exists() or (directory / "STOP").exists():
        raise RuntimeError("Некорректное состояние запуска")
    try:
        if a.mode == "predict":
            from simv4_isaac_eval import evaluate

            evaluate(None, a, BASE)
        else:
            from simv4_isaac_env import run

            run(a, BASE)
    except BaseException:
        (directory / "error.txt").write_text(traceback.format_exc(), "utf8")
        raise


def run_jobs(a):
    from simv4_isaac_eval import plan, verify

    jobs = stages(a)
    for job in jobs:
        print(
            "ISAAC_PLAN",
            json.dumps(dict(**plan(job), required_mib=budget(job)), ensure_ascii=False),
            flush=True,
        )
    if a.plan:
        return
    pending = []
    for job in jobs:
        path = local(job.run)
        if path.exists():
            if not a.resume or pending or not (path / "result.json").exists():
                raise FileExistsError(
                    f"Нельзя продолжить {path}. Нужна новая серия или полный префикс"
                )
            opts = json.loads((path / "run.json").read_bytes())["args"]
            if any(
                opts.get(k) != v for k, v in vars(job).items() if k not in ("wait_seconds", "check")
            ):
                raise ValueError("Параметры возобновления отличаются от " + job.run)
            print("ISAAC_RESUMED", job.run, verify(path), flush=True)
        else:
            pending.append(job)
    if pending and a.mode == "staged":
        # Не тратим время RTX на несовместимую модель. Не создаём файлов до проверки памяти.
        wait_for_budget(pending[0])
        policy_contract(a.checkpoint, a.vision)
    for job in pending:
        path = local(job.run)
        launch(job, path, staged_check=a.mode == "staged" and a.check)
        if not a.check:
            print("ISAAC_VERIFIED", job.run, verify(path), flush=True)


def main():
    sys.path.insert(0, str(ROOT))
    name = os.environ.pop(WORKER, "")
    if name:
        worker(name)
        return
    a = parse()
    sys.path.insert(0, str(ROOT / ".cache/simv4-extra"))
    if a.verify:
        from simv4_isaac_eval import verify

        for job in stages(a):
            directory = local(job.run)
            if a.mode == "staged":
                args = json.loads((directory / "run.json").read_bytes())["args"]
                if any(
                    args.get(k) != getattr(job, k) for k in ("mode", "from_scan", "predictions")
                ):
                    raise ValueError("Результат относится к другой последовательности этапов")
            print("ISAAC_VERIFIED", job.run, verify(directory))
        return
    run_jobs(a)


if __name__ == "__main__":
    main()
