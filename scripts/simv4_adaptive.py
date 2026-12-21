"""Полный цикл с проверкой камеры, ранней остановкой обзора и автономным повтором. Только симулятор."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time

from simv4_budget import ROOT, OUT, check, kit
import simv4_tumble as drop
from simv4_online_run import episode, totals, PULSES
from simv4_bench import hashes as bench_files, render_for, EFFECTS, LEVELS
from simv4_client import SharedClient
from simv4_pool import Broker
from src.benchmark_sources import matches_source
from src.simv4_cases import HZ, SETUP, CELL, EXP, requested_cases, save, fingerprint
from src.simv4_manifest import digest
from src.simv4_wrist import stations
import numpy as np

CONFIG = dict(
    checkpoint="key4",
    vision="yolo-gpu-retry-aim",
    graph=True,
    mode="feedback",
    save_tracks=True,
    slip=False,
    plugin="",
)
SETTLE_ID = {"dev_drop": 80_000_000, "test_drop": 81_000_000, "demo_drop": 82_000_000}


def default_scale():
    return float(json.loads((EXP / "online-selection.json").read_bytes())["scale"])


def deps(args):
    paths = bench_files(args)
    for p in (
        Path(__file__).resolve(),
        ROOT / "scripts/simv4_adaptive_audit.py",
        ROOT / "scripts/simv4_online_run.py",
        ROOT / "scripts/simv4_online_audit.py",
        ROOT / "src/simv4_online.py",
        ROOT / "scripts/simv4_tumble.py",
        ROOT / "scripts/simv4_tumble_audit.py",
        EXP / "online-selection.json",
        EXP / "selection-primary.json",
        ROOT / "scripts/simv4_fast.py",
    ):
        paths[p.relative_to(ROOT).as_posix()] = digest(p)
    selected = json.loads((EXP / "selection-primary.json").read_bytes())
    assert selected["policy_sha256"] == paths["outputs/rabbit-sim-v4/key4/best.safetensors"]
    for k, v in selected["files"].items():
        if k in paths:
            assert matches_source(k, paths[k], v), k
    return paths


def scenes(a):
    if a.split not in SETTLE_ID:
        return requested_cases(a)
    if a.scene is not None:
        raise ValueError("Явное размещение несовместимо со случайным падением")
    # Сохранить формулу исходных случайных сбросов, изменив набор seed и имена.
    key = a.split
    assert key not in drop.SPLITS
    drop.SPLITS[key] = (SETTLE_ID[key] + a.begin, a.count)
    try:
        seq = drop.sequence(key)
    finally:
        del drop.SPLITS[key]
    for i, case in enumerate(seq):
        case["id"] = f"{key}-{i + a.begin:06d}"
    return seq


class Client(SharedClient):
    def predict(self, frames):
        n = len(frames)
        state = np.asarray([q for q, _ in frames], dtype="<f8")
        images = np.stack([im for _, im in frames])
        assert state.shape == (n, 6) and n in (3, 6, 9) and np.isfinite(state).all()
        assert images.shape == (n, 480, 640, 3) and images.dtype == np.uint8
        self.pipe.send_bytes(state.tobytes())
        self.pipe.send_bytes(images.tobytes())
        reply = json.loads(self.pipe.recv_bytes(128 * 1024))
        assert reply["rgb_sha256"] == hashlib.sha256(images).hexdigest()
        return reply


class Stream(Broker):
    """Идентификаторы сцен, позы тел и параметры возмущений не передаются в сервис."""

    def _respond(self, pipe):
        try:
            pipe.send_bytes(json.dumps(dict(sha=self.model.sha, checkpoint=self.name)).encode())
            while True:
                try:
                    values = pipe.recv_bytes(9 * 6 * 8)
                except EOFError:
                    break
                state = np.frombuffer(values, dtype="<f8").reshape(-1, 6)
                n = len(state)
                assert n in (3, 6, 9) and np.isfinite(state).all()
                images = np.frombuffer(pipe.recv_bytes(9 * 640 * 480 * 3), np.uint8).reshape(
                    n, 480, 640, 3
                )
                with self.lock:
                    reply = self.model.predict(list(zip(state, images, strict=True)))
                    self.calls += 1
                pipe.send_bytes(json.dumps(reply, allow_nan=False).encode())
        except Exception as err:
            print("FAILED_POLICY", repr(err), flush=True)
            self.errors.append(str(err))
        finally:
            pipe.close()


class ContinueScene:
    """При физическом сбросе используем уже установившийся мир. Никакой второй телепортации."""

    def __init__(self, sim, end):
        self.step = sim.step
        self.state = end

    def reset(self, *unused):
        if self.state is None:
            raise RuntimeError("Попытка повторного сброса")
        s, self.state = self.state, None
        return s


def trial(sim, base, client, case, folder, a, keep):
    renderer, change = render_for(base, case, a)
    if a.split not in SETTLE_ID:
        row = episode(sim, renderer, client, case, folder, a, keep)
    else:
        dest = folder / "drops" / (case["id"] + ".npz")
        pose = drop.release_pose(case)
        trace = sim.drop(pose, stations()[0], case["goal"])
        np.savez(dest, pose=pose, track=trace)
        landing = drop.describe(case, trace)
        if "outcome" in landing:
            np.savez(folder / dest.name, reset=trace[-1])
            row = dict(landing)
        else:
            # reset_pose() обычного режима здесь нужен только для справочной величины сдвига.
            # Прокси возвращает измеренное состояние после полного падения. Физика продолжается.
            proxy = ContinueScene(sim, trace[-1])
            row = episode(proxy, renderer, client, dict(case, yaw=0.0), folder, a, keep)
            assert proxy.state is None and row["initial"] == landing["initial"]
            row.update(landing)
        row["drop_sha256"] = digest(dest)
    row["conditions"] = change
    if "track_sha256" not in row:
        row["track_sha256"] = digest(folder / (case["id"] + ".npz"))
    return row


def evaluate(sim, a):
    from src.simv4_render import Renderer
    from so101_kinematics import SO101Kinematics

    d = OUT / a.run
    d.mkdir(exist_ok=False)
    if a.split in SETTLE_ID:
        (d / "drops").mkdir()
    seq = scenes(a)
    files = deps(a)
    save(
        d / "run.json",
        dict(
            schema="adaptive-1",
            args=vars(a),
            cases=seq,
            hash=fingerprint(seq),
            files=files,
            hz=HZ,
            setup=SETUP,
            cell=CELL,
            command=sys.argv[1:],
        ),
    )
    base = Renderer(SO101Kinematics(), SETUP, fast=True)
    client = Client(a.checkpoint)
    rows = []
    t = time.perf_counter()
    try:
        assert client.sha == files["outputs/rabbit-sim-v4/key4/best.safetensors"]
        save(
            d / "policy.json",
            dict(
                sha256=client.sha,
                checkpoint=a.checkpoint,
                views=stations().tolist(),
                engine=a.engine,
            ),
        )
        with (d / "episodes.jsonl").open("x", encoding="utf-8", buffering=1) as f:
            for i, case in enumerate(seq):
                start = time.perf_counter()
                row = trial(sim, base, client, case, d, a, i < a.snapshots)
                row["wall"] = time.perf_counter() - start
                rows.append(row)
                f.write(json.dumps(row, allow_nan=False) + "\n")
                print(
                    "ADAPTIVE",
                    case["id"],
                    row.get("scan_views"),
                    row.get("scans"),
                    row["outcome"],
                    row.get("returned"),
                    round(row["wall"], 2),
                    flush=True,
                )
                if not i % 10:
                    save(d / "progress.json", totals(rows))
    finally:
        client.close()
    summary = dict(
        **totals(rows), wall=time.perf_counter() - t, rows_sha256=digest(d / "episodes.jsonl")
    )
    save(d / "result.json", summary)
    print("ADAPTIVE_END", summary, flush=True)


def parent(a):
    if "SIMV4_PIPE" in os.environ:
        raise RuntimeError("Уже есть внешний процесс")
    check(6950, 4420, 1600, commit=6210)
    manifest = deps(a)
    if a.engine in ("balance", "cal"):
        from simv4_bench_service import Service
    else:
        from simv4_six import Service
    model = Service(a.engine)
    server = Stream(model, a.checkpoint)
    try:
        os.environ.update(SIMV4_PIPE=server.path, SIMV4_NONCE=server.auth.hex())
        check(3000, 1350, 1060, commit=1760)
        d = OUT / a.run
        code = kit(Path(__file__).resolve(), sys.argv[1:])
        if code or server.errors or not (d / "result.json").is_file():
            raise RuntimeError((a.run, code, server.errors))
        run = json.loads((d / "run.json").read_bytes())
        assert run["files"] == manifest == deps(a)
        calls = sum(
            json.loads(line).get("queries", 0)
            for line in (d / "episodes.jsonl").read_bytes().splitlines()
        )
        assert server.calls == calls
        save(
            d / "transport.json",
            dict(n=calls, logs=digest(d / "episodes.jsonl"), files=digest(d / "run.json")),
        )
    finally:
        server.close()


def main():
    if not __debug__:
        raise RuntimeError("Включите проверки Python")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kit", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--run", required=True)
    p.add_argument("--count", type=int, default=4)
    p.add_argument("--split", default="dev_drop")
    p.add_argument("--scene", nargs=5, type=float)
    p.add_argument("--begin", type=int, default=0)
    p.add_argument("--snapshots", type=int, default=2)
    p.add_argument("--attempts", type=int, choices=(1, 2), default=2)
    p.add_argument("--scale", type=float, default=default_scale())
    p.add_argument("--full-scan", action="store_true")
    p.add_argument("--pulse", choices=["none", *PULSES], default="none")
    p.add_argument("--engine", choices=("base", "six", "balance", "cal"), default="cal")
    p.add_argument("--level", choices=LEVELS, default="mild")
    p.add_argument("--effect", choices=EFFECTS, default="clean")
    p.set_defaults(**CONFIG)
    a = p.parse_args()
    if not re.fullmatch("[A-Za-z0-9_-]+", a.run) or (OUT / a.run).exists():
        p.error("Задайте новый каталог")
    if (
        a.begin < 0
        or a.count < 1
        or a.count > 10000
        or a.begin + a.count > 1000000
        or a.snapshots < 0
    ):
        p.error("Диапазон")
    if not 0.55 <= a.scale <= 1.3:
        p.error("Ожидаемый множитель 0.55–1.30")
    os.environ.update(SIMV4_RTX_WHITE="0", SIMV4_VISION=a.vision, NVIDIA_TF32_OVERRIDE="0")
    if not a.kit:
        return parent(a)
    if "SIMV4_PIPE" not in os.environ:
        raise ValueError("Нет сервиса прогнозов")
    app = drop.boot()
    try:
        sim = drop.DropSim()
        try:
            evaluate(sim, a)
        finally:
            sim.close()
    finally:
        app.shutdown()


if __name__ == "__main__":
    main()
