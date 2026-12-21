"""Камера, изолированная память обзора и прямые прогнозы slots-1. Только симулятор."""

from __future__ import annotations

import hashlib
import json
import sys
import time

import numpy as np
from simv4_budget import ROOT

if "--kit" not in sys.argv:
    sys.path.append(str(ROOT / ".cache/simv4-extra"))

import simv4_horizon_run as h
from src.rabbit_sim import MotionPlan
from src.simv4_action import LIMITS, interpolate
from src.simv4_horizon import state
from src.simv4_online import can_finish

VARIANTS = ("direct", "bridge", "nine")
SEARCH = (3, 6, 9)
# Только штатные отказы локализатора являются пропуском. Ошибки модели, файлов и CUDA не маскируем.
MISSES = frozenset(
    (
        "rabbit_missing",
        "rabbit_contour_missing",
        "rabbit_contour_clipped",
        "rabbit_pose_uncertain",
        "target_missing",
        "yolo_missing",
        "yolo_unmatched",
    )
)
assert h.STRIDE == 10 and h.HORIZON == 50 and h.STEPS == 450 and len(h.XT) == 45


def sha(array):
    return hashlib.sha256(np.ascontiguousarray(array)).hexdigest()


def camera_arrays(frames):
    q = np.asarray([pair[0] for pair in frames], dtype="<f8")
    rgb = np.stack([pair[1] for pair in frames])
    check_arrays(q, rgb)
    return q, rgb


def check_arrays(q, rgb):
    if (
        len(q) not in (1, *SEARCH)
        or q.dtype != np.dtype("<f8")
        or q.shape != (len(q), 6)
        or not np.isfinite(q).all()
        or rgb.dtype != np.uint8
        or rgb.shape != (len(q), 480, 640, 3)
    ):
        raise ValueError("Разрешены только 1, 3, 6 или 9 пар q6 и RGB 640×480")


def calibrated(frames):
    """Собственная кисть служит ориентиром. Поза камеры при генерации сцены недоступна."""
    from src.simv4_balance import apply
    from src.simv4_selfcal import calibrate

    clean = apply(frames)
    fitted, log = calibrate(clean, h.SETUP["wrist"])
    pixels = hashlib.sha256()
    for (actual, image), (before, _) in zip(clean, frames, strict=True):
        np.testing.assert_array_equal(actual, before)
        pixels.update(np.ascontiguousarray(image))
    return clean, fitted, dict(processed_sha256=pixels.hexdigest(), wrist=fitted, selfcal=log)


class Observer:
    def __init__(self):
        import cv2
        from so101_kinematics import SO101Kinematics
        from src.simv4_rgb6 import localizer

        cv2.setNumThreads(1)
        self.robot = SO101Kinematics()
        self.detect = localizer

    def __call__(self, frames):
        clean, fitted, log = calibrated(frames)
        try:
            log["estimate"] = self.detect(self.robot, clean, fitted)
        except ValueError as err:
            if str(err) not in MISSES:
                raise
            log["error"] = str(err)
        return log


class Session:
    """Клиент передаёт исключительно два массива. Отдельная память на каждое соединение."""

    def __init__(self, predictor, observer):
        self.predictor = predictor
        self.observer = observer
        self.features = None
        self.tick = 0

    def answer(self, q, rgb):
        check_arrays(q, rgb)
        q_hash, image_hash = sha(q), sha(rgb)
        if len(q) != 1:
            self.features = None
            self.tick = 0
            start = time.perf_counter()
            reply = self.observer(list(zip(q, rgb, strict=True)))
            if "error" not in reply:
                self.features = h.observed_features(reply["estimate"])
                assert self.features.shape == (2, 3) and np.isfinite(self.features).all()
                reply["features"] = self.features.tolist()
            reply.update(count=len(q), vision_ms=(time.perf_counter() - start) * 1000)
        else:
            if self.features is None or self.tick >= h.STEPS:
                raise ValueError("Нет подтверждённой памяти обзора или горизонт уже исчерпан")
            encoded = state(q[0], self.features, self.tick)
            reply = self.predictor.act(q[0], rgb[0].copy(), self.features, self.tick)
            reply.update(tick=self.tick, state_sha256=sha(encoded))
            self.tick += h.STRIDE
        reply.update(q_sha256=q_hash, rgb_sha256=image_hash)
        return reply


class Client(h.SharedClient):
    def step(self, frames):
        q, rgb = camera_arrays(frames)
        self.pipe.send_bytes(q.tobytes())
        self.pipe.send_bytes(rgb.tobytes())
        reply = json.loads(self.pipe.recv_bytes(128 * 1024))
        assert reply["rgb_sha256"] == sha(rgb) and reply["q_sha256"] == sha(q)
        return reply


class Stream(h.Broker):
    def _respond(self, pipe):
        try:
            session = Session(self.model, Observer())
            pipe.send_bytes(json.dumps(dict(sha=self.model.sha, checkpoint=self.name)).encode())
            while True:
                try:
                    raw = pipe.recv_bytes(9 * 6 * 8)
                except EOFError:
                    break
                q = np.frombuffer(raw, dtype="<f8").reshape(-1, 6)
                rgb = np.frombuffer(pipe.recv_bytes(9 * 480 * 640 * 3), np.uint8).reshape(
                    len(q), 480, 640, 3
                )
                with self.lock:
                    reply = session.answer(q, rgb)
                    self.calls += 1
                pipe.send_bytes(json.dumps(reply, allow_nan=False).encode())
        except Exception as err:
            import traceback

            self.errors.append(repr(err))
            traceback.print_exc()
        finally:
            pipe.close()


def probes(decision):
    return [*decision["earlier"], decision["scan"]]


def search(drive, observe, ask, early):
    """Физически исполнить только нужный префикс, без повторной отрисовки старых кадров."""
    scan, at = h.scan_motion(h.stations())
    frames, answers = [], []
    first = 0
    for count in SEARCH if early else (9,):
        stop = int(at[count - 1])
        q = drive(scan[first:stop], "scan")
        selected = at[len(frames) : count] - first - 1
        new = observe(selected)
        np.testing.assert_array_equal([r[0] for r in new], q[selected])
        frames.extend(new)
        assert len(frames) == count
        reply = ask(frames)
        assert reply["count"] == count
        answers.append(reply)
        if count == 9 or can_finish(reply):
            return dict(
                scan=reply,
                earlier=answers[:-1],
                stations=count,
                scan_ticks=stop,
                bridge_ticks=0,
                blocks=[],
                monitor=[],
            )
        first = stop
    raise AssertionError("Не достигнута последняя станция")


def controller(drive, observe, ask, variant):
    """Проверки удержания и траектория возврата совпадают со штатными simv4_horizon_run."""
    if variant not in VARIANTS:
        raise ValueError("Неизвестный вариант передачи")
    history = []
    poses = h.stations()
    for attempt in range(2):
        d = search(drive, observe, ask, early=attempt == 0 and variant != "nine")
        history.append(d)
        n = d["stations"]
        if "error" in d["scan"]:
            assert n == 9
            d["outcome"] = "no_search"
            drive(h.scan_motion(poses[::-1])[0], "home")
            break
        if n < 9 and variant == "bridge":
            # Реальный переход к последней позе, без промежуточных остановок или фиктивных RGB.
            path, _ = interpolate(poses[n - 1], [poses[-1]], [0.35], [0.20])
            drive(path, "bridge")
            d["bridge_ticks"] = len(path)
        # q в нейросети — фактический замер после последнего действия. Сглаживатель начинает
        # с последней уставки, как в обучении. При прямой передаче это поза n, а не поза 9.
        planner = (
            MotionPlan(h.SETUP, LIMITS, poses[n - 1])
            if n < 9 and variant == "direct"
            else h.start()
        )
        d["outcome"] = "end"
        for tick in h.XT:
            pred = ask(observe([-1]))
            assert pred["tick"] == int(tick)
            cmd = h.move(planner, pred.pop("actions"))
            d["blocks"].append(pred)
            measured = drive(cmd, "predict")
            if tick + h.STRIDE in (h.ENDS[3], h.ENDS[4]):
                held, gap = h.occupied(measured, cmd)
                d["monitor"].append(dict(held=held, gap=gap, at=int(tick + h.STRIDE)))
                if not held and attempt == 0:
                    d["outcome"] = "retry"
                    drive(h.path_for_retry(cmd[-1])[0], "retry")
                    break
        if d["outcome"] == "retry":
            continue
        drive(h.home(cmd[-1]), "home")
        break
    return history


def scan_totals(history):
    return dict(
        scans=len(history),
        n_actions=sum(len(d["blocks"]) for d in history),
        n_probes=sum(len(probes(d)) for d in history),
        scan_captures=sum(d["stations"] for d in history),
        scan_images_sent=sum(r["count"] for d in history for r in probes(d)),
    )


def rollout(sim, case, variant, camera, client, folder):
    initial = sim.reset(h.reset_pose(case), h.stations()[0], case["goal"])
    events, commands, trace, predictions, captures = [], [], [], [], []
    ticks = 0

    def drive(cmd, name):
        nonlocal ticks
        actual = sim.step(cmd)
        assert actual.shape == (len(cmd), 21) and np.isfinite(actual).all()
        events.append(dict(name=name, begin=ticks, end=ticks + len(cmd)))
        commands.append(cmd)
        trace.append(actual)
        ticks += len(cmd)
        return actual[:, :6].copy()

    def observe(indices):
        frames = []
        for j in indices:
            current = trace[-1][j]
            point = events[-1]["begin"] + int(j) if j >= 0 else ticks + int(j)
            image = camera.wrist(current[:6], current[6:13], case["goal"])
            captures.append(dict(row=point, rgb=sha(image)))
            frames.append((current[:6].copy(), image))
        return frames

    def ask(frames):
        reply = client.step(frames)
        if "actions" in reply:
            predictions.append(reply["actions"])
        return reply

    history = controller(drive, observe, ask, variant)
    track = np.vstack(trace)
    err = np.abs(np.degrees(track[-1, :5] - h.stations()[0, :5]))
    returned = bool(err.max() <= 3.0)
    after = max(ev["end"] for ev in events if ev["name"] in ("bridge", "scan"))
    if history[-1]["outcome"] == "no_search":
        metrics = dict(outcome="no_search", success=False, full=False)
    else:
        metrics = h.score(track[after:], case["goal"])
    path = folder / (case["id"] + ".npz")
    np.savez(
        path,
        track=track,
        commands=np.vstack(commands),
        initial=initial,
        outputs=np.asarray(predictions, dtype="<f8").reshape(-1, h.HORIZON, 6),
    )
    summary = scan_totals(history)
    assert len(captures) == summary["scan_captures"] + len(predictions)
    return dict(
        metrics,
        **summary,
        id=case["id"],
        initial=initial.tolist(),
        track_sha=h.digest(path),
        captures=captures,
        eval_from=after,
        scored_seconds=metrics.get("seconds"),
        decisions=history,
        events=events,
        seconds=ticks / h.HZ,
        total_steps=ticks,
        returned=returned,
        home_error_deg=err.tolist(),
        completed=metrics["success"] and returned,
        strict=metrics["full"] and returned,
    )


def trial(sim, case, a, camera, client, folder, effect):
    import simv4_adaptive as kinds
    from types import SimpleNamespace

    cam, change = kinds.render_for(camera, case, SimpleNamespace(effect=effect, level=a.level))
    if "quaternion_wxyz" not in case:
        row = rollout(sim, case, a.variant, cam, client, folder)
    else:
        origin = kinds.drop.release_pose(case)
        track = sim.drop(origin, h.stations()[0], case["goal"])
        path = folder / "drops" / (case["id"] + ".npz")
        np.savez(path, pose=origin, track=track)
        landing = kinds.drop.describe(case, track)
        if "outcome" in landing:
            dst = folder / path.name
            np.savez(dst, initial=track[-1])
            row = dict(
                landing,
                **scan_totals([]),
                captures=[],
                track_sha=h.digest(dst),
                completed=False,
                strict=False,
                seconds=0.0,
                events=[],
                decisions=[],
                total_steps=0,
            )
        else:
            # Продолжение того же мира с последнего физического замера после свободного падения.
            live = kinds.ContinueScene(sim, track[-1])
            row = rollout(live, dict(case, yaw=0.0), a.variant, cam, client, folder)
            assert live.state is None and row["initial"] == landing["initial"]
            row.update(landing)
        row["drop_sha256"] = h.digest(path)
    row.update(conditions=change, effect=effect)
    if change:
        assert cam.next_frame == len(row["captures"])
    return row


def brief(row):
    return {k: v for k, v in row.items() if k not in ("events", "decisions", "captures")}


def stats(rows):
    out = h.stats(rows)
    out.update(
        query_count=sum(r["n_probes"] + r["n_actions"] for r in rows),
        scan_queries=sum(r["n_probes"] for r in rows),
        captures=sum(r["scan_captures"] + r["n_actions"] for r in rows),
        images_sent=sum(r["scan_images_sent"] + r["n_actions"] for r in rows),
        forecasts=sum(r["n_actions"] for r in rows),
        movement_ticks=sum(r["total_steps"] for r in rows),
        drop_ticks=sum(r.get("drop_steps", 0) for r in rows),
    )
    return out
