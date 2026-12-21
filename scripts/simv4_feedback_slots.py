"""Парный контроль свежего запястного RGB в slots-4. Только симулятор, один подход на старт."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import sys
import time
from types import SimpleNamespace

from simv4_budget import ROOT, OUT, check, kit

if "--kit" not in sys.argv:
    sys.path.append(str(ROOT / ".cache/simv4-extra"))

import numpy as np
import simv4_horizon_run as h
from simv4_horizon_run import HZ, SETUP, CELL, digest, fingerprint, read, save
from simv4_slots_run import Ensemble, dependency_set
from simv4_protocol import seal
from src.simv4_cases import reset_pose, vertices

HERE = Path(__file__).resolve()
FOLDER = ROOT / "experiments/rabbit-sim-v4-feedback-slots"
PLAN = FOLDER / "protocol.json"
CHOICE = ROOT / "experiments/rabbit-sim-v4/slots-extended-choice.json"
ACTOR = "slots-4"
SHA = "9b7ca20ebf3ffd753e610902e834a9476ea79c822d52f183ff947d98fc6a00ce"
BRANCHES = ("fresh", "frozen")
SEED, COUNT = 195_800_000, 64
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")


def options(branch):
    if branch not in BRANCHES:
        raise ValueError(branch)
    return SimpleNamespace(
        run="tempo-feedback-slots-" + branch,
        split="feedback_slots",
        branch=branch,
        checkpoint=ACTOR,
        count=COUNT,
        vision="six",
        attempts=1,
        windows=1,
        growth=0.0,
        kit=True,
    )


def scenes():
    """16 ячеек по области допустимых центров, четыре сектора угла в каждой."""
    center = np.asarray(CELL["mat_center_xy_m"])
    half = np.asarray(CELL["mat_size_xy_m"]) / 2
    mark = np.asarray(CELL["goal_size_xy_m"]) / 2
    rows = []
    for index in range(COUNT):
        rng = np.random.default_rng(SEED + index)
        cell = index % 16
        sector = (index // 16 + cell) % 4
        yaw = round(float(-np.pi + (sector + rng.random()) * np.pi / 2), 12)
        pts = vertices(reset_pose(dict(start=[0.0, 0.0], yaw=yaw)))[0, :, :2]
        legal = half - np.ptp(pts, axis=0) / 2
        uv = (np.array([cell % 4, cell // 4]) + rng.random(2)) / 4
        start = (center + (uv * 2 - 1) * legal).round(12)
        for _ in range(10000):
            goal = (center + rng.uniform(-1, 1, 2) * (half - mark)).round(12)
            if np.linalg.norm(goal - start) >= 0.140:
                break
        else:
            raise ValueError("Не удалось выбрать цель")
        case = dict(
            id=f"feedback-{SEED + index}",
            seed=SEED + index,
            task=CELL["task_instruction"],
            source="sim",
            cell=cell,
            sector=sector,
            start=start.tolist(),
            goal=goal.tolist(),
            yaw=yaw,
        )
        assert (abs(vertices(reset_pose(case))[0, :, :2] - center) <= half).all()
        assert (abs(goal - center) + mark <= half).all()
        rows.append(case)
    assert len({tuple(r["goal"]) for r in rows}) == COUNT
    return rows


def sha(array):
    return hashlib.sha256(np.ascontiguousarray(array)).hexdigest()


def mask(weight):
    w = np.asarray(weight, dtype="<f4")
    assert w.shape == (960, 32) and np.isfinite(w).all()
    counts = np.count_nonzero(w, axis=0)
    assert (counts[:6] == 0).all() and (counts[6:] > 0).all()
    return dict(
        masked_axes=list(JOINTS),
        shape=list(w.shape),
        nonzero_by_column=counts.tolist(),
        sha256=sha(w),
    )


def projection():
    """Читаем только state_proj.weight, в том числе на машине аудита без Torch."""
    with (OUT / ACTOR / "best.safetensors").open("rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        assert 0 < size < 2**20
        w = json.loads(f.read(size))["model.state_proj.weight"]
        assert w["dtype"] == "F32" and w["shape"] == [960, 32]
        lo, hi = w["data_offsets"]
        assert hi - lo == 960 * 32 * 4
        f.seek(8 + size + lo)
        return mask(np.frombuffer(f.read(hi - lo), dtype="<f4").reshape(960, 32))


def files():
    paths = [
        HERE,
        HERE.with_name("simv4_feedback_slots_audit.py"),
        HERE.with_name("simv4_carry.py"),
        HERE.with_name("simv4_slots_space_audit.py"),
        HERE.with_name("simv4_horizon_audit.py"),
        HERE.with_name("simv4_rephysics.py"),
        HERE.with_name("simv4_slots_slip_physical.py"),
        HERE.with_name("simv4_slots_slip_core.py"),
        HERE.with_name("simv4_audit.py"),
        HERE.with_name("simv4_protocol.py"),
        ROOT / "tests/test_simv4_feedback_slots.py",
        CHOICE,
    ]
    files = {
        **h.dependencies(options("fresh")),
        **dependency_set(),
        **{p.relative_to(ROOT).as_posix(): digest(p) for p in paths},
    }
    assert files["outputs/rabbit-sim-v4/" + ACTOR + "/best.safetensors"] == SHA
    return files


def protocol():
    info = read(OUT / ACTOR / "info.json")
    assert read(CHOICE)["challenger"] == ACTOR and info["args"]["drop_q"] == 1.0
    return dict(
        schema="feedback-slots-1",
        weights=SHA,
        projection=projection(),
        files=files(),
        groups=[vars(options(b)) for b in BRANCHES],
        cases=scenes(),
        design="64 одинаковых старта в том же порядке, отдельный Kit на ветку, один загруженный slots-4. "
        "Лежащая фигурка, вся площадь, расстояние до случайной цели от 140 мм.",
        intervention="Один полный обзор из девяти кадров. В обеих ветках свежий кадр при t=0. "
        "При t=10..440 в frozen подаём снимок t=0 вместо новых RGB. "
        "q6 каждый раз измерены. Их шесть столбцов проекции обнулены в весах.",
        endpoint="После одного подхода сравниваем пересечение, полное попадание и возврат, "
        "удержание и фактические команды. Никаких исключений по результату.",
        integrity="Отдельно сверяем исходное состояние, весь обзор, первый прогноз 50×6, первые "
        "десять уставок, трек до следующего запроса, память и код времени. "
        "Несовпадение префикса лишает пару причинной интерпретации.",
    )


def register():
    if not PLAN.exists():
        assert all(not (OUT / options(b).run).exists() for b in BRANCHES)
        # Только метаданные назначений сцен, без чтения ответов политик.
        pattern = re.compile(rb'"seed"\s*:\s*(\d+)')
        for glob in ("*/run.json", "*/train-scenes.json", "*/val-scenes.json"):
            for path in OUT.glob(glob):
                with path.open("rb") as f:
                    for line in f:
                        if any(SEED <= int(n) < SEED + COUNT for n in pattern.findall(line)):
                            raise ValueError(f"Повтор seed в {path.parent.name}")
    seal(PLAN, protocol())


class Input:
    """Единственное вмешательство перед обычным каналом вывода. Снимок сбрасывается на каждом старте."""

    def __init__(self, client, branch):
        assert branch in BRANCHES
        self.client, self.branch = client, branch
        self.frames = []
        self.first = None
        self.forecast_sha = []

    def step(self, frames):
        is_scan = not self.frames
        assert len(frames) == (9 if is_scan else 1)
        send = []
        for q, image in frames:
            index = len(self.frames)
            if index == 9:
                self.first = image.copy()
            stale = self.branch == "frozen" and index > 9
            supplied = self.first if stale else image
            raw_sha = sha(image)
            self.frames.append(
                dict(
                    q=sha(np.asarray(q, dtype="<f8")),
                    raw=raw_sha,
                    sent=self.frames[9]["raw"] if stale else raw_sha,
                    source=9 if stale else index,
                )
            )
            send.append((q, supplied))
        answer = self.client.step(send)
        if not is_scan:
            assert answer["tick"] == len(self.forecast_sha) * 10
            assert answer["rgb_sha256"] == self.frames[-1]["sent"]
            pred = np.asarray(answer["forecast"], dtype="<f8")
            assert pred.shape == (50, 6) and np.array_equal(pred, answer["actions"])
            self.forecast_sha.append(sha(pred))
        return answer


def child(sim, branch):
    from src.simv4_render import Renderer
    from so101_kinematics import SO101Kinematics, JOINTS as physical_axes

    plan = read(PLAN)
    a = options(branch)
    assert tuple(physical_axes) == JOINTS and plan["files"] == files()
    d = OUT / a.run
    d.mkdir(exist_ok=False)
    rows = plan["cases"]
    assert [r["seed"] for r in rows] == list(range(SEED, SEED + COUNT))
    save(
        d / "run.json",
        dict(
            args=vars(a),
            files=plan["files"],
            setup=SETUP,
            cell=CELL,
            hz=HZ,
            cases=rows,
            hash=fingerprint(rows),
            plan=digest(PLAN),
            command=sys.argv[1:],
        ),
    )
    cam = Renderer(SO101Kinematics(), SETUP, cache_views=0, fast=True)
    client = h.Client(a.checkpoint)
    stats = []
    try:
        assert client.sha == SHA
        with (d / "episodes.jsonl").open("x", encoding="utf8", buffering=1) as f:
            for i, case in enumerate(rows):
                start = time.perf_counter()
                sensor = Input(client, branch)
                row = h.rollout(sim, case, a, cam, sensor, d)
                row.update(
                    observations=sensor.frames,
                    forecast_sha=sensor.forecast_sha,
                    wall=time.perf_counter() - start,
                )
                assert row["n_actions"] in (0, 45) and len(sensor.frames) == 9 + row["n_actions"]
                f.write(json.dumps(row, allow_nan=False) + "\n")
                stats.append(
                    {
                        k: v
                        for k, v in row.items()
                        if k not in ("events", "decisions", "observations")
                    }
                )
                if i % 8 == 0 or i + 1 == COUNT:
                    print("FEEDBACK", branch, i + 1, round(row["wall"], 2), flush=True)
    finally:
        client.close()
    save(
        d / "result.json",
        dict(**h.stats(stats), spec=digest(d / "run.json"), rows=digest(d / "episodes.jsonl")),
    )


def run():
    if any((OUT / options(b).run).exists() for b in BRANCHES):
        raise FileExistsError("Серия уже начата")
    check(7080, 4630, 2100, commit=6740)
    frozen = read(PLAN)
    assert frozen == protocol()
    from simv4_slots_model import Wrist

    model = Wrist(ACTOR)
    assert model.sha == SHA
    axes = mask(model.policy.model.state_proj.weight.detach().float().cpu().numpy())
    assert axes["nonzero_by_column"] == frozen["projection"]["nonzero_by_column"]
    for branch in BRANCHES:
        a = options(branch)
        server = h.Stream(Ensemble(model, a), ACTOR)
        try:
            check(3400, 1160, 990, commit=2170)
            os.environ.update(SIMV4_PIPE=server.path, SIMV4_NONCE=server.auth.hex())
            start = time.perf_counter()
            code = kit(HERE, ["--run", "--side", branch])
            d = OUT / a.run
            if code or server.errors or not (d / "result.json").is_file():
                raise RuntimeError((code, branch, server.errors, server.calls))
            result = read(d / "result.json")
            assert result["n"] == COUNT and result["query_count"] == server.calls
            assert read(d / "run.json")["files"] == frozen["files"] == files()
            seal(
                d / "execution.json",
                dict(
                    sha=model.sha,
                    projection=axes,
                    branch=branch,
                    calls=server.calls,
                    result=digest(d / "result.json"),
                    elapsed_s=time.perf_counter() - start,
                    plan=digest(PLAN),
                ),
            )
            print("FINISHED", a.run, result["completed"], result["full_cycle"], flush=True)
        finally:
            server.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    stages = p.add_mutually_exclusive_group(required=True)
    for task in ("plan", "run", "audit", "physical"):
        stages.add_argument("--" + task, action="store_true")
    p.add_argument("--kit", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--side", choices=BRANCHES, help=argparse.SUPPRESS)
    a = p.parse_args()
    if not __debug__ or a.kit != bool(a.side) or (a.kit and not a.run):
        p.error("Служебные аргументы доступны только в режиме симуляции с проверками")
    os.environ.update(SIMV4_RTX_WHITE="0", NVIDIA_TF32_OVERRIDE="0")
    if a.plan:
        return register()
    if a.audit:
        check(3130, 0, 300, commit=2460)
        from simv4_feedback_slots_audit import audit

        return audit()
    if a.physical:
        import simv4_rephysics as replay

        for branch in BRANCHES:
            check(3400, 0, 310, commit=2790)
            name = options(branch).run
            d = OUT / name
            if not (d / replay.PROOF).exists() and kit(replay.HERE, [name]):
                raise RuntimeError("Не выполнен повтор " + name)
            proof = read(d / replay.PROOF)
            assert (
                proof["original"] == digest(d / "checked.json")
                and proof["exact"]
                and proof["total"] == COUNT
            )
        return
    if not a.kit:
        return run()
    from simv4_physx import Sim, boot

    app = boot()
    try:
        sim = Sim()
        try:
            child(sim, a.side)
        except BaseException:
            import traceback

            print("FEEDBACK_ERROR", traceback.format_exc(), flush=True)
            raise
        finally:
            sim.close()
    finally:
        app.shutdown()


if __name__ == "__main__":
    main()
