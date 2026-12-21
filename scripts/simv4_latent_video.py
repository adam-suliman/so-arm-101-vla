"""Повтор одной траектории SmolVLA после девяти снимков. Только CPU и записанные данные PhysX."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import tempfile


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True, help="Имя проверенной серии tempo-latent-*")
    p.add_argument(
        "--name", help="Новый каталог в outputs/rabbit-sim-v4-video, по умолчанию имя серии"
    )
    p.add_argument("--indices", nargs="+", type=int, help="Индексы с нуля, по умолчанию первые три")
    p.add_argument("--fps", type=int, default=18)
    p.add_argument("--speed", type=float, default=2.0)
    p.add_argument("--hold", type=float, default=1.5, help="Длительность итогового кадра, с")
    p.add_argument(
        "--check", action="store_true", help="Проверить данные и собрать один кадр в памяти"
    )
    a = p.parse_args()
    a.name = a.name or a.run
    if (
        not __debug__
        or not re.fullmatch(r"tempo-latent-[a-z0-9_-]+", a.run)
        or not re.fullmatch(r"[a-z0-9_-]+", a.name)
    ):
        p.error("Некорректное имя или отключены проверки Python")
    if not (1 <= a.fps <= 30 and 0.1 <= a.speed <= 12 and 0 <= a.hold <= 10):
        p.error("Проверьте частоту, скорость и длительность итогового кадра")
    if a.indices and (min(a.indices) < 0 or len(a.indices) != len(set(a.indices))):
        p.error("Укажите различные неотрицательные индексы")
    return a


if __name__ == "__main__":
    options = parse()
    if options.check:
        from simv4_isaac_frame_probe import memory, OwnLimit

        commit, ram = memory()
        if commit <= 3000 or ram <= 4000:
            raise SystemExit(f"Недостаточно памяти для проверки: commit={commit}, RAM={ram} МиБ")
        limit = OwnLimit(250)

# simv4_video ограничивает число потоков, отключает CUDA и подставляет локальный путь библиотек.
import simv4_video as v
import simv4_latent as experiment
from simv4_online_video import schedule
from src.simv4_cases import CELL, HZ, TABLE, SETUP, vertices
from src.simv4_action import scan_motion
from src.simv4_wrist import stations
import numpy as np

SELF = Path(__file__).resolve()
CAL = v.RUNS.parent / "rabbit-sim-v4-rgb/joints.json"
SCAN, STOPS = scan_motion(stations())
SNAPS = STOPS - 1
N = len(SCAN)
TOTAL = N + experiment.SHAPE[0]
EVENTS = [dict(name="scan", begin=0, end=N), dict(name="trajectory", begin=N, end=TOTAL)]
assert (N, TOTAL, HZ) == (201, 747, 30) and experiment.SHAPE == (546, 6)
assert STOPS.tolist() == [21, 42, 67, 90, 111, 133, 154, 178, 201]


def sha(array):
    return hashlib.sha256(memoryview(np.ascontiguousarray(array)).cast("B")).hexdigest()


class CachedRig:
    """Та же прямая кинематика с извлечёнными матрицами сустава. Открытие USD не требуется."""

    forward = v.SO101Kinematics.forward

    def __init__(self):
        rig = v.read(CAL)
        assert rig["sha256"] == [
            v.digest(v.ROOT / "scripts/so101_kinematics.py"),
            v.digest(v.ROOT / "sim/so101_pick_place.usda"),
        ]
        self.base = np.asarray(rig["base"])
        self.links = [
            (p, c, np.asarray(b), np.asarray(a), np.asarray(axis))
            for p, c, b, a, axis in rig["links"]
        ]
        assert self.base.shape == (4, 4) and len(self.links) == 6


class ReplayCamera(v.Renderer):
    def __init__(self):
        super().__init__(CachedRig(), SETUP, fast=True, cache_views=0)
        self.inputs = {}

    def wrist(self, q_rad, pose_wxyz, goal_xy):
        pixels = super().wrist(q_rad, pose_wxyz, goal_xy)
        if self.inputs:
            key = np.asarray([*q_rad, *pose_wxyz, *goal_xy], dtype="<f8").tobytes()
            expected = self.inputs.get(key)
            if expected:
                assert sha(pixels) == expected, "Изменился использованный в прогнозе кадр"
        return pixels


class Story:
    attempts = (1,)
    recovered = stress = False
    timeline = (
        ("Обзор  ·  9 снимков", N, v.AQUA),
        ("Исполнение одной траектории  ·  546 команд", TOTAL, v.GOLD),
    )

    def __init__(self, row):
        self.returned = row["returned"]

    def label(self, stage, tick):
        if not stage:
            count = int(np.searchsorted(SNAPS, tick, side="right"))
            return "Входные кадры", f"{count} из 9", v.AQUA, "Съёмка для модели", v.AQUA
        note = "Исполнение прогноза"
        color = v.GOLD
        if tick == TOTAL - 1:
            note = "Рука в исходной позе" if self.returned else "Ошибка возврата"
            color = v.AQUA if self.returned else v.CORAL
        return "Команда модели", f"{tick - N + 1} из 546", v.GOLD, note, color


def header(draw, episode, speed, number, count):
    v.write(draw, (107, 46), "SO-101", 31, v.INK, "bold")
    v.write(draw, (231, 46), "/", 27, v.DIM, "regular")
    v.write(draw, (260, 46), "SmolVLA", 31, v.AQUA)
    for x, txt, ink in (
        (460, "9 кадров", v.INK),
        (597, "→", v.DIM),
        (654, "1 прогноз", v.AQUA),
        (806, "→", v.DIM),
        (863, "546 команд", v.GOLD),
    ):
        v.write(draw, (x, 46), txt, 26, ink)
    v.write(
        draw,
        (1449, 29),
        f"Повтор PhysX     ·     Эпизод {number} из {count}",
        19,
        v.SUB,
        "regular",
        "rm",
        width=404,
    )
    v.write(draw, (1449, 60), episode.uid, 20, v.INK, "mono", "rm", width=404)
    draw.rounded_rectangle((1470, 26, 1568, 68), radius=9, fill=v.BRAND)
    v.write(draw, (1519, 46), f"×{speed:g}".replace(".", ","), 23, v.AQUA, anchor="mm")


class Episode:
    mode = "latent"
    detections = {}
    hz = HZ
    length = TOTAL
    duration = TOTAL / HZ

    def __init__(self, folder, case, row, weight, index):
        self.uid = case["id"]
        self.case = case
        self.index = index
        self.result = row
        self.feedback = Story(row)
        self.goal = np.asarray(case["goal"])
        assert row["id"] == self.uid and row["seed"] == case["seed"] and row["scans"] == 1
        assert row["eval_from"] == N and row["events"] == EVENTS and row["total_steps"] == TOTAL
        assert row["seconds"] == row["sim_s"] == self.duration and row["steps"] == TOTAL - N
        path = folder / (self.uid + ".npz")
        assert path.resolve().parent == folder.resolve() and v.digest(path) == row["track_sha"]
        with np.load(path, allow_pickle=False) as data:
            self.track = data["track"]
            cmd = data["commands"]
            np.testing.assert_array_equal(data["initial"], row["initial"])
        v.validate_motion(self.track, cmd, np.asarray([N, TOTAL]))
        np.testing.assert_array_equal(cmd[:N], SCAN)
        self.pred = row["prediction"]
        self.q = np.asarray(self.track[SNAPS, :6], dtype="<f8")
        assert self.q.shape == (9, 6) and sha(self.q) == self.pred["q_sha256"]
        latent = np.asarray(self.pred["latent"], dtype=np.float32)
        v.checked(latent, (8, 6), "latent")
        rebuilt = np.einsum("pa,atp->ta", latent, weight[:, :, :8]) + weight[:, :, -1].T
        self.error = float(np.max(abs(rebuilt - cmd[N:])))
        assert self.error < 2e-6, "Декодирование не совпадает с записанными командами"
        scored = experiment.evaluate(self.track[N:], case)
        assert all(row[k] == val for k, val in scored.items() if k != "seconds"), self.uid
        independent, _ = experiment.independent(self.track[N:], case["goal"])
        assert all(row[k] == val for k, val in independent.items()), self.uid
        self.xyz = vertices(self.track[:, 6:13])
        self.height = (self.xyz[:, :, 2].min(1) - TABLE) * 1000
        self.center = (self.xyz.min(1) + self.xyz.max(1)) * 0.5
        self.distance = 1000 * np.linalg.norm(self.center[:, :2] - self.goal, axis=1)
        self.snap_hashes = []

    def verify_observations(self, renderer):
        renderer.inputs = {}
        group = hashlib.sha256()
        self.snap_hashes = []
        for t in SNAPS:
            state = self.track[t]
            rgb = renderer.wrist(state[:6], state[6:13], self.goal)
            assert rgb.shape == (480, 640, 3) and rgb.dtype == np.uint8 and rgb.flags.c_contiguous
            group.update(rgb)
            self.snap_hashes.append(sha(rgb))
            key = np.asarray([*state[:13], *self.goal], dtype="<f8").tobytes()
            renderer.inputs[key] = self.snap_hashes[-1]
        assert group.hexdigest() == self.pred["rgb_sha256"], "Снимки не совпали с входом SmolVLA"

    def stage(self, tick):
        return int(tick >= N)

    def poster(self):
        if self.result["lift"]:
            return N + int(self.height[N:].argmax())
        contact = self.track[N:, 19:21].min(1)
        return (
            N + int(contact.argmax())
            if contact.max() > 0.005
            else N + int(self.distance[N:].argmin())
        )

    def sequence(self, fps, speed):
        required = [*SNAPS, N, self.poster()]
        ticks = schedule(self.length, fps, speed, required)
        assert ticks[0] == 0 and ticks[-1] == TOTAL - 1 and (np.diff(ticks) >= 0).all()
        assert np.isin(required, ticks).all(), "При ускорении пропущен обязательный такт"
        return ticks

    def info(self):
        return dict(
            uid=self.uid,
            index=self.index,
            track_sha=self.result["track_sha"],
            events=EVENTS,
            outcome=self.result["outcome"],
            completed=self.result["completed"],
            returned=self.result["returned"],
            full_cycle=self.result["strict"],
            height_mm=self.result["height_mm"],
            margin_mm=self.result["margin_mm"],
            distance_mm=self.result["distance_mm"],
            decoder_error_rad=self.error,
            queries=[
                dict(
                    input_ticks=SNAPS.tolist(),
                    first_action=N,
                    count=TOTAL - N,
                    q_sha256=self.pred["q_sha256"],
                    rgb_sha256=self.pred["rgb_sha256"],
                    per_image_sha256=self.snap_hashes,
                )
            ],
        )


def selected(a):
    folder = v.RUNS / a.run
    assert folder.resolve().parent == v.RUNS.resolve()
    proof = folder / "checked.json"
    if not proof.is_file():
        raise FileNotFoundError(f"Сначала нужен аудит исходной серии: {proof}")
    spec = v.read(folder / "run.json")
    checked = v.read(proof)
    transport = v.read(folder / "transport.json")
    result = v.read(folder / "result.json")
    count = len(spec["cases"])
    checkpoint = spec["args"]["checkpoint"]
    assert (
        spec["args"]["run"] == a.run
        and spec["hz"] == HZ
        and spec["setup"] == SETUP
        and spec["cell"] == CELL
    )
    assert spec["hash"] == v.fingerprint(spec["cases"])
    assert checked["spec"] == v.digest(folder / "run.json") and checked["rows"] == v.digest(
        folder / "episodes.jsonl"
    )
    assert all(checked[k] == val for k, val in result.items())
    assert checked["transport"] == v.digest(folder / "transport.json") and transport[
        "result"
    ] == v.digest(folder / "result.json")
    assert transport["n"] == checked["n"] == count and checked["images"] == count * 9
    assert (
        transport["joint"] == [9, 6]
        and transport["image"] == [9, 480, 640, 3]
        and transport["actions"] == [546, 6]
    )
    assert (
        transport["text"] == CELL["task_instruction"] and checked["actuator_ticks"] == count * 546
    )
    assert (
        transport["model"] == spec["files"][f"outputs/rabbit-sim-v4/{checkpoint}/best.safetensors"]
    )
    basis = "outputs/rabbit-sim-v4/latent-basis/readout.npz"
    for rel in (
        basis,
        "scripts/simv4_latent.py",
        "src/simv4_render.py",
        "scripts/so101_kinematics.py",
        ".cache/simv4-render/raster_fast.dll",
        ".cache/simv4-render/scene.npz",
        "src/simv4_score.py",
    ):
        assert v.digest(v.ROOT / rel) == spec["files"][rel], rel
    indices = a.indices or list(range(min(3, count)))
    if not indices or max(indices) >= count:
        raise ValueError(f"Запрошены индексы {indices}, в серии {count} эпизодов")
    with np.load(v.ROOT / basis, allow_pickle=False) as f:
        w = f["weight"]
    v.checked(w, (6, 546, 9), "readout")
    extracted = {}
    with (folder / "episodes.jsonl").open(encoding="utf8") as stream:
        for i, (case, line) in enumerate(zip(spec["cases"], stream, strict=True)):
            if i in indices:
                extracted[i] = Episode(folder, case, json.loads(line), w, i)
    info = dict(
        run=a.run,
        audit_sha256=v.digest(proof),
        checkpoint=checkpoint,
        weights_sha256=transport["model"],
        model_calls_per_episode=1,
        commands_per_prediction=546,
        scan_length=201,
        source_sha256=v.digest(SELF),
        rig_sha256=v.digest(CAL),
    )
    return [extracted[i] for i in indices], info


def validate_video(directory, video, items, episodes, a):
    """Сверка расписания, всех входных моментов и каждого постера с декодированным видео."""
    serial = 0
    posters = {}
    for number, (episode, item) in enumerate(zip(episodes, items, strict=True), 1):
        assert item["frame_start"] == serial
        ticks = episode.sequence(a.fps, a.speed)
        np.testing.assert_array_equal(np.asarray(item["sample_ticks"]) - 1, ticks)
        assert ticks[0] == 0 and ticks[-1] == TOTAL - 1 and (np.diff(ticks) >= 0).all()
        frames = np.searchsorted(ticks, SNAPS)
        np.testing.assert_array_equal(ticks[frames], SNAPS)
        assert len(item["queries"]) == 1 and len(episode.snap_hashes) == 9
        query = item["queries"][0]
        query["frames"] = (serial + frames).tolist()
        start = int(np.searchsorted(ticks, N))
        assert ticks[start] == N and start > frames[-1]
        query["first_action_frame"] = serial + start
        assert item["summary_start"] == serial + len(ticks)
        serial = item["summary_start"] + round(a.fps * a.hold)
        assert serial == item["frame_end_exclusive"]
        posters[item["poster_frame"]] = (item, directory / f"{number:02d}-poster.png")
    assert serial == video["frames"] and len(posters) == len(episodes)
    with v.av.open(str(directory / video["video"])) as movie:
        stream = movie.streams.video[0]
        stream.codec_context.thread_count = 1
        for n, frame in enumerate(movie.decode(stream)):
            if n not in posters:
                continue
            item, path = posters.pop(n)
            with v.Image.open(path) as ref:
                assert ref.size == v.SIZE and ref.mode == "RGB"
                source = np.asarray(ref.resize((320, 180)), np.int16)
            actual = np.asarray(frame.to_image().resize((320, 180)), np.int16)
            mae = float(np.abs(source - actual).mean())
            assert mae < 8, "Ошибка декодирования постера"
            item["poster_mae"] = round(mae, 4)
            item["poster_sha256"] = v.digest(path)
    assert not posters


def main(a):
    if not a.check:
        print("VIDEO_BUDGET", v.guard(start=True), flush=True)
    episodes, source = selected(a)
    dest = v.VIDEOS / a.name
    assert dest.resolve().parent == v.VIDEOS.resolve()
    if not a.check and dest.exists():
        raise FileExistsError(dest)
    renderer = ReplayCamera()
    old = v.header
    v.header = header
    try:
        if a.check:
            # Одна пара ракурсов, без кодирования и без записи файлов.
            frames = sum(len(e.sequence(a.fps, a.speed)) + round(a.fps * a.hold) for e in episodes)
            shot = v.compose(renderer, episodes[0], int(SNAPS[0]), a.speed, 1, len(episodes))
            assert shot.size == v.SIZE and shot.mode == "RGB"
            assert not {"torch", "carb", "omni.kit.app"}.intersection(sys.modules)
            print(
                "CHECKED",
                a.run,
                [e.uid for e in episodes],
                v.SIZE,
                "planned_frames",
                frames,
                "draft_sha256",
                hashlib.sha256(shot.tobytes()).hexdigest(),
                "peak_mib",
                round(limit.read()["peak_job"] / 2**20, 1),
                flush=True,
            )
            return
        v.VIDEOS.mkdir(exist_ok=True, parents=True)
        work = Path(tempfile.mkdtemp(prefix=a.name + "-building-", dir=v.VIDEOS))
        assert work.resolve().parent == v.VIDEOS.resolve()
        a.highlight = 0.0
        video, items = v.record(renderer, episodes, work, a)
        validate_video(work, video, items, episodes, a)
        data = dict(
            schema="simv4-latent-replay-1",
            **source,
            video=video,
            speed=a.speed,
            hz=HZ,
            episodes=items,
            note="Input ticks and video frame indices are zero-based. sample_ticks are one-based. "
            "One prediction uses all nine wrist RGB frames and measured joint vectors. "
            "All 546 commands, including the return, come from that prediction.",
        )
        assert not {"torch", "carb", "omni.kit.app"}.intersection(sys.modules)
        with (work / "index.json").open("x", encoding="utf8") as stream:
            json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        assert v.read(work / "index.json") == data
        work.rename(dest)
        print("VIDEO", dest / "replay.mp4", video, flush=True)
    finally:
        v.header = old


if __name__ == "__main__":
    main(options)
