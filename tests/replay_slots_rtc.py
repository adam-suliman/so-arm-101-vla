"""Измерение slots-4 на файлах двух реальных записей. Никаких COM, камеры и движения."""

import argparse
from contextlib import ExitStack, redirect_stdout
import hashlib
import json
import os
from pathlib import Path
import tempfile
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np
from test_real_slots import ROOT, Drive, tr, a, STEPS, STRIDE, stations
from real_slots_model import Model, SHA

SOURCES = ("slots-live-pfs06ayc", "slots-live-9mdnspm0")


def rows(path):
    return [json.loads(row) for row in path.read_bytes().splitlines()]


def load_observations(src):
    """Индекс камеры исходного запроса. Если нет сырого кадра, читаем тот же индекс в MJPEG."""
    steps = rows(src / "steps.jsonl")
    queries = rows(src / "queries.jsonl")
    assert [r["tick"] for r in queries] == list(range(0, STEPS, STRIDE))
    used = {r["index"] for r in queries}
    frames = {}
    size = 480 * 640 * 3
    with (src / "wrist.bgr").open("rb") as f:
        for n, row in enumerate(steps):
            if row["frame"] in used:
                f.seek(n * size)
                frames[row["frame"]] = np.frombuffer(f.read(size), np.uint8).reshape(480, 640, 3)
    raw_count = len(frames)
    cap = cv2.VideoCapture(str(src / "live.avi"))
    try:
        for line in (src / "live.csv").read_text("ascii").splitlines()[1:]:
            index = int(line.split(",")[0])
            assert cap.grab()
            if index in used and index not in frames:
                ok, frame = cap.retrieve()
                assert ok
                frames[index] = frame
            if len(frames) == len(used):
                break
    finally:
        cap.release()
    assert set(frames) == used, used - set(frames)
    observed = {r["tick"]: (frames[r["index"]], a.geom(r["state"])) for r in queries}
    matches = sum(
        hashlib.sha256(cv2.cvtColor(frames[r["index"]], cv2.COLOR_BGR2RGB).tobytes()).hexdigest()
        == r["rgb_sha256"]
        for r in queries
    )
    assert raw_count == matches
    return observed, steps, matches


class Replay:
    """Две версии получают идентичные RGB и q исходного эпизода, включая реальные ошибки слежения."""

    def __init__(self, worker, observed):
        self.rtc = worker.rtc
        self.worker = worker
        self.observed = observed

    def query(self, img, q, tick, loc=None, **kwargs):
        frame, actual = self.observed[tick]
        return self.worker.query(frame, actual, tick, loc, **kwargs)


class CameraClock:
    def __init__(self, img):
        self.idx = 0
        self.img = img

    @property
    def sample(self):
        self.idx += 1
        return self.idx, perf_counter(), self.img


def stats(values):
    v = np.asarray(values, dtype=float)
    return {
        k: round(float(np.percentile(v, p)), 3) for k, p in (("p50", 50), ("p95", 95), ("max", 100))
    }


def summarize(root, raw, wall):
    queries = rows(root / "queries.jsonl")
    steps = rows(root / "steps.jsonl")
    times = np.array([r["t"] for r in steps])
    ticks = np.array([r["tick"] for r in steps])
    np.testing.assert_array_equal(np.unique(ticks), np.arange(STEPS))
    assert np.all(np.diff(ticks) >= 0)
    assert [r["tick"] for r in queries] == list(range(0, STEPS, STRIDE))
    dt = np.diff(times) * 1000
    starts = np.flatnonzero(np.diff(ticks) > 0)
    joins = [r["tick"] + r["timing"].get("prefix", 0) for r in queries[1:]]
    boundaries = starts[np.isin(ticks[starts + 1], np.arange(STRIDE, STEPS, STRIDE))]
    switches = starts[np.isin(ticks[starts + 1], joins)]
    assert len(switches) == len(boundaries) == 44
    actions = np.rad2deg(np.stack([a.geom(r["action"]) for r in steps]))
    vel = np.diff(actions, axis=0)
    assert np.all(np.abs(vel) * 30 <= tr.SPEED + 1e-6)
    dv = np.max(np.abs(np.diff(vel, axis=0)), axis=1)
    timings = [r["timing"] for r in queries[1:]]
    waits = [r["wait_ms"] for r in timings]
    return dict(
        world="recorded_inputs_virtual_bus",
        mode="rtc" if queries[1]["rtc_delay"] else "sync",
        raw_rgb=raw,
        mjpeg_rgb=len(queries) - raw,
        wall_s=round(wall, 3),
        steps=len(steps),
        ticks=len(np.unique(ticks)),
        queries=len(queries),
        ready_at_prefix_end=sum(w == 0 for w in waits),
        refresh=sum(t.get("refresh", False) for t in timings),
        prefix_histogram={str(j): sum(t.get("prefix", 0) == j for t in timings) for j in range(5)},
        latency_ms=stats([r["latency_ms"] for r in timings]),
        wait_ms=stats(waits),
        wait_total_ms=round(sum(waits), 3),
        boundary_ms=stats(dt[boundaries]),
        switch_ms=stats(dt[switches]),
        all_ms=stats(dt),
        gaps_gt_60ms=int((dt > 60).sum()),
        max_step_deg=stats(np.max(np.abs(vel), axis=1)),
        second_difference_deg=stats(dv),
        switch_second_difference_deg=stats(dv[switches - 1]),
    )


def replay(worker, name, parent, m, cal):
    src = ROOT / "outputs/real-ik" / name
    source = a.read(src / "source.json")
    assert source["sha256"] == SHA
    observed, saved, raw = load_observations(src)
    dst = parent / name
    dst.mkdir()
    arm = Drive()
    arm.jaw = next(r["state"][5] for r in saved if r["tick"] == 160)
    image = cv2.imread(str(src / "handoff.png"))
    session = SimpleNamespace(
        root=dst,
        arm=arm,
        m=m,
        cal=cal,
        cam=CameraClock(image),
        handoff=image,
        log=Mock(),
        win=SimpleNamespace(show=lambda *_: True, held=lambda: True),
    )
    scan = dict(calibration=arm.digest, actual=arm.g.tolist())
    policy = Replay(worker, observed)
    original = Path.open

    def stream(path, *args, **kwargs):
        if path == dst / "wrist.bgr":
            return open(os.devnull, "wb")
        return original(path, *args, **kwargs)

    with (
        (dst / "console.txt").open("x", encoding="utf8") as output,
        redirect_stdout(output),
        patch.object(Path, "open", stream),
        patch.object(a, "play") as play,
    ):
        stamp = perf_counter()
        tr.run(session, policy, scan, source["loc"])
        wall = perf_counter() - stamp
        play.assert_called_once()
        assert play.call_args.args[1] == "overview"
    report = summarize(dst, raw, wall)
    a.dump(dst / "metrics.json", report)
    print(name, json.dumps(report), flush=True)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["rtc", "sync"])
    p.add_argument("--source", choices=SOURCES, action="append")
    args = p.parse_args()
    dest = ROOT / "outputs/slots-rtc"
    dest.mkdir(exist_ok=True, parents=True)
    path = Path(tempfile.mkdtemp(prefix=args.mode + "-", dir=dest))
    print("OUTPUT", path, flush=True)
    cfg = a.read("configs/hardware.local.json")["follower"]["id"]
    cal = {
        k: SimpleNamespace(**v)
        for k, v in a.read(f"outputs/calibration/follower/{cfg}.json").items()
    }
    m = a.bind_motor_limits(a.SO101Kinematics(), cal)
    with ExitStack() as stack:
        model = Model(stack, path, rtc=args.mode == "rtc")
        model.query(
            np.zeros((480, 640, 3), np.uint8),
            stations()[-1],
            0,
            dict(xy=[0.213, 0.101], angle=0.0, goal=[0.247, -0.09]),
        )
        results = {n: replay(model, n, path, m, cal) for n in args.source or SOURCES}
    a.dump(path / "results.json", results)


if __name__ == "__main__":
    main()
