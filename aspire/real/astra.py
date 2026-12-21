"""Validate one non-actuating plan before opening a new physical episode."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
RUNS = BASE / "runs/real"
ARM = BASE.parent
sys.path.insert(0, str(BASE))
from bench_cap.contract import signatures
from bench_cap.plan_receipts import verify_closed
from real.workcell import config, calibration_file
from real.session import OBSERVER_PROFILE, PROFILE_LABEL, profile_for, profiles


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def read(path):
    return json.loads(path.read_bytes())


def software():
    _, digest = calibration_file()
    from vision import worker_python
    import tkinter
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    from pxr import Usd

    require(
        all((tkinter.Tk, SO101Follower, SO101FollowerConfig, Usd.Stage)),
        "Не загружены зависимости стенда",
    )
    RUNS.mkdir(exist_ok=True, parents=True)
    codex = shutil.which("codex.exe")
    require(codex, "Codex CLI не найден")
    result = subprocess.run(
        [codex, "login", "status"], capture_output=True, timeout=15, check=False
    )
    require(
        result.returncode == 0 and b"chatgpt" in (result.stdout + result.stderr).lower(),
        "Не подтверждён вход в Codex CLI через ChatGPT",
    )
    disk = shutil.disk_usage(RUNS).free
    require(disk > 5 * 1024**3, "Для записи нужно более 5 ГиБ свободного места")
    for path in (
        worker_python(),
        ARM / "scripts/sim_rabbit_worker.py",
        ARM / "configs/hardware.local.json",
        ARM / "sim/vendor/leisaac/assets/robots/so101_follower.usd",
    ):
        require(path.is_file(), f"Не найден файл {path}")
    detector = read(ARM / "models/rabbit-yolo26s-nms-v1/inference.json")
    weights = ARM / detector["weights"]
    require(
        weights.is_file()
        and hashlib.sha256(weights.read_bytes()).hexdigest() == detector["sha256"],
        f"Нужны проверенные веса детектора {weights}",
    )
    signs = signatures()
    print(
        f"OK · Codex CLI / ChatGPT · исходников CAP {len(signs)} · калибровка {digest[:12]} · {disk / 2**30:.1f} ГиБ"
    )


def devices():
    from cv2_enumerate_cameras import enumerate_cameras
    from serial.tools import list_ports
    import cv2

    follower, wrist = config()
    # The common driver separately verifies the physical serial number before connection.
    ports = [str(p.device) for p in list_ports.comports()]
    cameras = [
        int(p.index) for p in enumerate_cameras(cv2.CAP_DSHOW) if (p.vid, p.pid) == (0x1E45, 0x0209)
    ]
    ok = [follower["port"] in ports, cameras == [wrist["index_or_path"]]]
    for valid, name, value, seen in zip(
        ok,
        ("SO-101", "USB запястья"),
        (follower["port"], wrist["index_or_path"]),
        (ports, cameras),
        strict=True,
    ):
        print("OK" if valid else "CHECK", name, "· ожидается", value, "· найдено", seen)
    return all(ok)


def checked_plan(folder, *, source="real"):
    from native_cap.contract import read

    require(not (folder / "failure.json").exists(), "Проверка завершилась с ошибкой")
    m = read(folder / "manifest.json")
    result = read(folder / "outcome.json")["result"]
    require(
        m.get("source") == source
        and m.get("actuate") is False
        and m.get("nv_session") is True
        and m.get("pipeline") == "observer"
        and m.get("system2") is True
        and m.get("pickup_area") == "visible"
        and m.get("nv_sources") == signatures(),
        "Подменён режим или версия проверки",
    )
    require(
        result
        in {
            "dry_scan",
            "dry_reobserve",
            "dry_widen",
            "dry_reframe",
            "dry_pick",
            "dry_already",
            "dry_return_view",
            "dry_revisit",
        },
        "Нет подтверждённого решения перед движением",
    )
    terminal = read(folder / "system2/bench-end.json")
    meta = read(folder / "system2/meta.json")
    require(
        profiles.matches(m, OBSERVER_PROFILE) and profiles.matches(meta, OBSERVER_PROFILE),
        "Профиль измерений не совпадает с выбранными параметрами Codex",
    )
    decisions = [
        json.loads(line) for line in (folder / "system2/decisions.jsonl").read_bytes().splitlines()
    ]
    require(
        terminal.get("direct_hardware_interface") is False
        and type(terminal.get("proposals")) is int
        and terminal.get("proposals") == len(decisions) > 0
        and meta.get("transport") == "nvlabs-so101-advice"
        and type(meta.get("exit")) is int
        and meta.get("exit") == 0
        and meta.get("interrupted") is False
        and "dry_" + decisions[-1]["action"] == result,
        "Нет согласованного решения NVlabs и SO-101",
    )
    for key in ("overhead", "grana_port"):
        value = os.environ.get("ASPIRE_" + key.upper())
        require(
            m.get(key) == (int(value) if value is not None else None),
            "Изменилась конфигурация наблюдателя",
        )
    verify_closed(folder / "system2", decisions)
    print("OK · Решение без движения", result, "·", folder.name)
    return result


def interrupted():
    return (RUNS / "STOP").exists() or any(
        ctypes.windll.user32.GetAsyncKeyState(v) & 0x8000 for v in (0xA1, 0x1B)
    )


def foreground(mode):
    if mode not in {"plan", "trial"}:
        raise ValueError("Unknown foreground mode")
    args = [sys.executable, "-B", "-X", "utf8", "-u", str(HERE / "run.py")]
    for envkey, flag in (("ASPIRE_OVERHEAD", "--overhead"), ("ASPIRE_GRANA_PORT", "--grana-port")):
        if envkey in os.environ:
            args.extend([flag, str(int(os.environ[envkey]))])
    if mode == "trial":
        args += ["--run"]
        if os.environ.get("ASPIRE_NO_LEARN") == "1":
            args += ["--no-learn"]
    else:
        args += ["--plan"]
    return args


def explain_preflight(paths):
    """The read-only stage never writes a target, even to enable holding."""
    generic = "Предварительная проверка завершилась с ошибкой. Движение отменено"
    if len(paths) != 1 or not (paths[0] / "failure.json").is_file():
        return generic
    try:
        failure = read(paths[0] / "failure.json")
        reason = str(failure.get("error", "")).strip()
    except (OSError, ValueError, AttributeError):
        return generic
    if failure.get("operator_stop"):
        return "Стоп оператора. Движение отменено"
    if "состояние удержания приводов" in reason:
        return (
            "Не подтверждено удержание всех шести приводов. Движение отменено. "
            "Не меняйте позу силой. "
            "После штатной подготовки руки нужна высокая устойчивая "
            "поза с пустым открытым захватом. Агент не включает удержание самостоятельно."
        )
    if "Камера занята" in reason:
        return "Камера занята. Закройте другие программы с предпросмотром USB-камеры. Движение отменено."
    if "стабильный VIEW" in reason and (paths[0] / "start-check.json").is_file():
        hint = read(paths[0] / "start-check.json").get("refusal")
        reason = hint or reason
    return f"{generic} · {reason[:350]}" if reason else generic


def launch(motion, *, latch=None):
    if latch:
        latch.check()
    require(not interrupted(), "Активна остановка. Движение отменено")
    before = set(RUNS.glob("plan-*"))
    print(
        "1 · Измерения камеры, моторов и решение", PROFILE_LABEL, "без команд движения", flush=True
    )
    cancelled = False
    with subprocess.Popen(foreground("plan"), cwd=HERE) as check:
        while True:
            cancelled = cancelled or interrupted()
            try:
                code = check.wait(timeout=0.035)
                break
            except subprocess.TimeoutExpired:
                continue
    require(
        not cancelled and not interrupted(), "Остановлено во время измерений. Движение отменено"
    )
    paths = [p for p in set(RUNS.glob("plan-*")) - before if p.is_dir()]
    if code != 0:
        raise RuntimeError(explain_preflight(paths))
    require(len(paths) == 1, "Ожидалась одна новая запись измерений")
    result = checked_plan(paths[0])
    if latch:
        latch.check()
    if not motion or result == "dry_already":
        if result == "dry_already":
            print("По текущей оценке фигурка уже на цели. Проверьте полное попадание.")
        return 0
    require(not interrupted(), "Стоп перед эпизодом")
    if latch:
        latch.check()
    print(
        "2 · Один физический эпизод · повторная оценка с нуля · Правый Shift / Esc / STOP",
        flush=True,
    )
    return subprocess.call(foreground("trial"), cwd=HERE)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    m = p.add_mutually_exclusive_group(required=True)
    m.add_argument("--ready", action="store_true", help="Проверка установки без открытия устройств")
    m.add_argument("--review", metavar="EPISODE", help="Повторить разбор без движения")
    m.add_argument(
        "--plan",
        action="store_true",
        help="Открыть камеру и руку, запросить реальное решение без исполнения",
    )
    m.add_argument(
        "--run",
        action="store_true",
        help="Проверка и один физический эпизод под наблюдением оператора",
    )
    p.add_argument(
        "--continuous",
        action="store_true",
        help="Серия под наблюдением. Только с --run. Ошибка или STOP завершают серию.",
    )
    a = p.parse_args(argv)
    if a.continuous and not a.run:
        p.error("--continuous требует явного --run")

    print("ASPIRE ·", PROFILE_LABEL, flush=True)
    for stage, name in (("review", "Разбор"), ("evolve", "Эволюция")):
        cfg = profile_for(stage)
        if cfg != OBSERVER_PROFILE:
            print(name, "·", profiles.label(cfg), flush=True)
    if a.run:
        print(
            "SO-101 · ВНИМАНИЕ, будет движение · оператор у стенда · STOP: RIGHT SHIFT / ESC / STOP"
        )
        print(
            "До старта · рука удерживает высокую позу, пустой захват открыт, квадрат в штатной позиции"
        )
    else:
        print("SO-101 · БЕЗ ДВИЖЕНИЯ")
    if a.review is not None:
        from review import review

        review(a.review)
        return 0
    software()
    if a.ready:
        from readiness import check

        check()
        return 0
    present = devices()
    require(present, "Подключите штатную камеру и SO-101. Проверьте USB и номера устройств выше")
    if a.continuous:
        from series import run_series

        return run_series(launch, software, devices)
    return launch(a.run)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (Exception, KeyboardInterrupt) as exc:
        print("ASPIRE ·", str(exc) or type(exc).__name__, file=sys.stderr)
        raise SystemExit(1) from None
