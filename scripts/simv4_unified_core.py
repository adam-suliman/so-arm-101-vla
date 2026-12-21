"""Совместный режим поиска, SmolVLA и перезахвата в симуляторе SO-101."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import simv4_slots_live_core as live
from simv4_slots_live_core import h
from simv4_slots_slip_core import FIRST, LAST, WIDTH, OPEN, RAMP, submit

# Индексация уставок с единицы. Порог зазора и часы сохранены от slots-live.
MONITOR = tuple(range(int(h.ENDS[3]), int(h.ENDS[5]) + 1, h.STRIDE))
PULSES = dict(none=None, transfer=FIRST, late=301)
assert (FIRST, LAST, RAMP, OPEN) == (221, 255, 12, 1.15)
assert PULSES["late"] + WIDTH - 1 <= MONITOR[-1] == 340
assert list(h.ENDS[3:6]) == [200, 300, 340]


def observer(localization):
    eye = live.Observer()
    if localization == "precision":
        import simv4_precision_local

        eye.detect = simv4_precision_local.estimate
    elif localization != "six":
        raise ValueError("Ожидается six или precision")
    return eye


class Stream(h.Broker):
    """Сервер получает только последовательности q6 и RGB. Параметров среды в памяти сеанса нет."""

    def __init__(self, model, checkpoint, localization):
        self.localization = localization
        super().__init__(model, checkpoint)

    def _respond(self, pipe):
        try:
            session = live.Session(self.model, observer(self.localization))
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


def sample_gap(q, issued, tick):
    """Только измеренные углы и уставки контроллера, без доступа к виртуальному приводу."""
    assert tick in MONITOR and q.shape == issued.shape == (h.STRIDE, 6)
    occupied, gap = h.occupied(q, issued)
    final = float(np.rad2deg(q[-1, 5] - issued[-1, 5]))
    # В конце опускания берём в расчёт также самое последнее измерение до открытия.
    held = occupied and (tick != MONITOR[-1] or 7.0 < final < 34.0)
    return dict(at=int(tick), held=bool(held), gap=gap, final_gap=round(final, 3))


def retreat(path, q):
    """Раскрыть в текущей позе, подняться по уже пройденному спуску, уйти на первый обзор."""
    assert len(path) in MONITOR
    begin = path[-1].copy()
    # При непредвиденном раскрытии возврат к уставке закрытия создавал бы рывок.
    begin[5] = np.clip(q[-1, 5], *live.LIMITS[5])
    target = begin.copy()
    target[5] = OPEN
    opening, _ = live.interpolate(begin, [target], [0.75], [0.22])
    reverse = path[int(h.ENDS[4]) - 1 : -1][::-1].copy()
    reverse[:, 5] = OPEN
    high = reverse[-1] if len(reverse) else opening[-1]
    station = h.stations()[0].copy()
    open_station = station.copy()
    open_station[5] = OPEN
    back, _ = live.interpolate(high, [open_station, station], [1.6, 0.67], [0.44, 0.15])
    return np.vstack((opening, reverse, back)), dict(
        open_ticks=len(opening), reverse_ticks=len(reverse), return_ticks=len(back)
    )


def controller(drive, observe, ask, variant):
    """Единственные входы этой функции — q6, текущая камера, ответы политики и способ передачи."""
    if variant not in live.VARIANTS:
        raise ValueError("Неизвестный вариант передачи")
    history, poses = [], h.stations()
    for attempt in range(2):
        d = live.search(drive, observe, ask, early=attempt == 0 and variant != "nine")
        history.append(d)
        n = d["stations"]
        if "error" in d["scan"]:
            assert n == 9
            d["outcome"] = "no_search"
            drive(h.scan_motion(poses[::-1])[0], "home")
            break
        if n < 9 and variant == "bridge":
            path, _ = live.interpolate(poses[n - 1], [poses[-1]], [0.35], [0.20])
            drive(path, "bridge")
            d["bridge_ticks"] = len(path)
        planner = (
            live.MotionPlan(h.SETUP, live.LIMITS, poses[n - 1])
            if n < 9 and variant == "direct"
            else h.start()
        )
        d["outcome"] = "end"
        sent = []
        for tick in h.XT:
            pred = ask(observe([-1]))
            assert pred["tick"] == int(tick)
            cmd = h.move(planner, pred.pop("actions"))
            sent.append(cmd)
            d["blocks"].append(pred)
            q = drive(cmd, "predict")
            at = int(tick + h.STRIDE)
            if at not in MONITOR:
                continue
            sample = sample_gap(q, cmd, at)
            d["monitor"].append(sample)
            if not sample["held"] and attempt == 0:
                d["outcome"] = "retry"
                back, d["retreat"] = retreat(np.vstack(sent), q)
                drive(back, "retry")
                break
        if d["outcome"] != "retry":
            drive(h.home(cmd[-1]), "home")
            break
    return history


class VirtualDrive:
    """Сбой только шестой оси в фиксированном интервале первой попытки.

    После досрочного окончания попытки импульс прекращается. Время, фактические уставки
    и признак сбоя не передаются контроллеру. Динамика объекта изменяется только PhysX.
    """

    def __init__(self, phase):
        self.phase = phase
        self.onset = PULSES[phase]
        self.first = True
        self.count = 0

    def apply(self, cmd, name):
        if name == "retry":
            self.first = False
        if not self.first or name != "predict":
            return cmd.copy()
        shifted = self.count
        self.count += len(cmd)
        if self.onset is None:
            return cmd.copy()
        return submit(cmd, shifted + FIRST - self.onset)


def challenge(events, issued, applied, phase):
    on = PULSES[phase]
    begin = next((e["begin"] for e in events if e["name"] == "predict"), None)
    changed = np.flatnonzero(issued[:, 5].view("u4") != applied[:, 5].view("u4")).tolist()
    return dict(
        phase=phase,
        first=begin,
        scheduled=([on, on + WIDTH - 1] if on else None),
        changed=changed,
        total=len(changed),
        issued_sha256=live.sha(issued),
        applied_sha256=live.sha(applied),
    )


def rollout(sim, case, variant, camera, client, folder, loss_phase):
    initial = sim.reset(h.reset_pose(case), h.stations()[0], case["goal"])
    events, issued, commands, trace, predictions, captures = [], [], [], [], [], []
    actuator = VirtualDrive(loss_phase)
    ticks = 0

    def drive(cmd, name):
        nonlocal ticks
        effective = actuator.apply(cmd, name)
        issued.append(cmd.copy())
        commands.append(effective.copy())
        actual = sim.step(effective)
        assert actual.shape == (len(cmd), 21) and np.isfinite(actual).all()
        events.append(dict(name=name, begin=ticks, end=ticks + len(cmd)))
        trace.append(actual)
        ticks += len(cmd)
        return actual[:, :6].copy()

    def observe(indices):
        frames = []
        for j in indices:
            current = trace[-1][j]
            point = events[-1]["begin"] + int(j) if j >= 0 else ticks + int(j)
            image = camera.wrist(current[:6], current[6:13], case["goal"])
            captures.append(dict(row=point, rgb=live.sha(image)))
            frames.append((current[:6].copy(), image))
        return frames

    def ask(frames):
        reply = client.step(frames)
        if "actions" in reply:
            predictions.append(reply["actions"])
        return reply

    history = controller(drive, observe, ask, variant)
    track, original, applied = np.vstack(trace), np.vstack(issued), np.vstack(commands)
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
        issued=original,
        commands=applied,
        initial=initial,
        outputs=np.asarray(predictions, dtype="<f8").reshape(-1, h.HORIZON, 6),
    )
    summary = live.scan_totals(history)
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
        challenge=challenge(events, original, applied, loss_phase),
        returned=returned,
        home_error_deg=err.tolist(),
        completed=metrics["success"] and returned,
        strict=metrics["full"] and returned,
    )


def trial(sim, case, a, camera, client, folder, effect, loss_phase):
    import simv4_adaptive as kinds

    cam, change = kinds.render_for(camera, case, SimpleNamespace(effect=effect, level=a.level))
    if "quaternion_wxyz" not in case:
        row = rollout(sim, case, a.variant, cam, client, folder, loss_phase)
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
                **live.scan_totals([]),
                captures=[],
                track_sha=h.digest(dst),
                completed=False,
                strict=False,
                seconds=0.0,
                events=[],
                decisions=[],
                total_steps=0,
                challenge=dict(phase=loss_phase, changed=[], total=0, skipped=True),
            )
        else:
            world = kinds.ContinueScene(sim, track[-1])
            row = rollout(world, dict(case, yaw=0.0), a.variant, cam, client, folder, loss_phase)
            assert world.state is None and row["initial"] == landing["initial"]
            row.update(landing)
        row["drop_sha256"] = h.digest(path)
    row.update(conditions=change, effect=effect)
    if change:
        assert cam.next_frame == len(row["captures"])
    return row
