"""Две синхронные камеры на измеренных треках slots-live, включая свободное падение и повтор."""

from __future__ import annotations

from collections import defaultdict
from copy import copy
import argparse
import json
from pathlib import Path
import re

import numpy as np

import simv4_slots_live_core as c
import simv4_slots_live_spec as s
from simv4_slots_live_audit import check_run, trial
from src.simv4_cases import vertices, HZ, TABLE, CELL, SETUP


def locate(row):
    """Привязать каждый снимок к строке реального трека, в порядке получения камерой."""
    anchors = c.h.scan_motion(c.h.stations())[1] - 1
    scans, requests, detections = [], [], {}
    trial_index = -1
    seq = None
    block = 0
    for ev in row["events"]:
        phase, pos = ev["name"], ev["begin"]
        if phase == "scan" and seq != "scan":
            trial_index += 1
            decision = row["decisions"][trial_index]
            views = decision["stations"]
            indices = (pos + anchors[:views]).tolist()
            scans.append(indices)
            block = 0
            loc = decision["scan"].get("estimate")
            if loc and "yolo_bbox" in loc:
                frame = loc["yolo_frame"]
                detections[indices[frame]] = dict(
                    trial=trial_index + 1,
                    xyxy=loc["yolo_bbox"],
                    retry=loc.get("yolo_retry", False),
                    confidence=loc["yolo_conf"],
                    view=frame + 1,
                )
            for view, i in enumerate(indices):
                requests.append(dict(row=i, role="scan", trial=trial_index + 1, view=view + 1))
        if phase == "predict":
            prediction = row["decisions"][trial_index]["blocks"][block]
            assert prediction["tick"] == block * 10
            requests.append(
                dict(
                    row=pos - 1,
                    role="predict",
                    trial=trial_index + 1,
                    number=block + 1,
                    command_begin=pos,
                    command_end=ev["end"],
                )
            )
            block += 1
        seq = phase
    assert len(scans) == row["scans"]
    for serial, (expected, actual) in enumerate(zip(requests, row["captures"], strict=True)):
        assert expected["row"] == actual["row"]
        expected.update(frame_id=serial, rgb=actual["rgb"])
    return scans, requests, detections


def exposures(samples, requests, offset):
    """Одной строке трека могут соответствовать два независимых шумовых снимка."""
    by_tick = defaultdict(list)
    for r in requests:
        groups = by_tick[r["row"] + offset]
        if not groups or groups[-1][0]["rgb"] != r["rgb"]:
            groups.append([])
        groups[-1].append(r)
    schedule, ids = [], []
    for point in samples:
        i = int(point)
        groups = by_tick.get(i, [])
        if groups:
            for group in groups:
                schedule.append(i)
                ids.append([r["frame_id"] for r in group])
            del by_tick[i]
        else:
            schedule.append(i)
            # При замедлении видео удерживаем тот же снимок повторяющегося такта.
            ids.append(ids[-1].copy() if len(schedule) > 1 and schedule[-2] == i else [])
    assert not by_tick
    return np.asarray(schedule, dtype=int), ids


class Story:
    def __init__(self, row, offset, video):
        self.returned = row["returned"]
        self.recovered = row["scans"] > 1 and row["completed"]
        self.stress = offset > 0
        self.attempts = row["decisions"]
        self.events, self.timeline, self.labels = [], [], []
        scans, self.requests, det = locate(row)
        self.scans = [[pos + offset for pos in seq] for seq in scans]
        self.det = {pos + offset: box for pos, box in det.items()}
        self.offset = offset
        self.video = video
        self.condition = row["effect"]
        self.current = ()
        trial = -1
        previous = None
        count = 0

        def part(kind, title, color, note, end, group=None):
            self.events.append(end)
            self.labels.append((kind, title, color, note, trial, count))
            label = group or title
            if self.timeline and self.timeline[-1][0] == label:
                self.timeline[-1] = (label, end, color)
            else:
                self.timeline.append((label, end, color))

        if offset:
            issue = {"reset_unstable": "Не установился", "reset_outside": "За пределами поля"}
            note = issue.get(row["outcome"], "Свободное падение")
            part("drop", "Сброс фигурки", video.GOLD if row["scans"] else video.CORAL, note, offset)
        for ev in row["events"]:
            kind, end = ev["name"], ev["end"] + offset
            if kind == "scan":
                if previous != "scan":
                    trial += 1
                    count = 0
                part(
                    kind,
                    "Обзор",
                    video.GOLD if trial else video.AQUA,
                    "Оценка по пальцам" if not trial else "Повторный поиск",
                    end,
                )
            elif kind == "bridge":
                part(kind, "Переход", video.GOLD, "В позу передачи", end)
            elif kind == "predict":
                tick = count * 10
                phase = int(np.searchsorted(c.h.ENDS, tick, side="right"))
                name = video.PHASES[phase] if phase < 8 else "Стабилизация"
                count += 1
                part(
                    kind,
                    name,
                    video.GOLD if trial else video.AQUA,
                    f"Прогноз {count} из 45",
                    end,
                    "SmolVLA" if not trial else "SmolVLA · 2",
                )
            elif kind == "retry":
                part(kind, "Проверка захвата", video.CORAL, "Повторная попытка", end, "Повтор")
            elif kind == "home":
                part(kind, "Возврат", video.AQUA, "К началу обзора", end)
            else:
                raise ValueError(kind)
            previous = kind

    def label(self, stage, tick):
        kind, title, color, note, attempt, step = self.labels[stage]
        if kind == "drop":
            return "Начальное положение", title, color, note, color
        if kind == "scan":
            index = min(9, int(np.searchsorted(self.scans[attempt], tick)) + 1)
            title = f"Обзор   {index} / 9"
        if self.current:
            item = self.requests[self.current[-1]]
            if item["role"] == "predict":
                note = f"RGB и q · прогноз {item['number']}"
            else:
                note = f"Кадр {item['view']} для поиска"
        if kind == "home" and tick == self.events[-1] - 1:
            note = "Рука в обзоре" if self.returned else "Поза не достигнута"
            if not self.returned:
                color = self.video.CORAL
        return f"Попытка {attempt + 1}", title, color, note, color


class Display:
    """Виды сбоку и сверху неизменны. Запястный ракурс использует оптику исходной сцены."""

    def __init__(self, base):
        self.base = base
        self.preview = base.preview
        self._meshes = base._meshes
        self.queue = iter(())

    def __copy__(self):
        # simv4_video.inspection строит проекцию без руки из копии стандартного рендера.
        return copy(self.base)

    def attach(self, ep):
        assert next(self.queue, None) is None
        self.episode = ep
        self.sensor = self.base
        if ep.row["conditions"]:
            from src.simv4_appearance import PerturbedRenderer

            self.sensor = PerturbedRenderer(self.base, ep.row["conditions"])

    def wrist(self, q, pose, goal):
        tick, ids = next(self.queue)
        ep = self.episode
        assert np.array_equal(q, ep.track[tick, :6]) and np.array_equal(pose, ep.track[tick, 6:13])
        if self.sensor is self.base:
            rgb = self.base.wrist(q, pose, goal)
        else:
            # Дополнительные видеокадры не участвуют в эксперименте и не сдвигают его шум.
            index = ids[0] if ids else 1_000_000 + int(tick)
            rgb = self.sensor.wrist(q, pose, goal, frame_id=index)
        for ind in ids:
            assert c.sha(rgb) == ep.feedback.requests[ind]["rgb"]
        ep.feedback.current = ids
        ep.detections = (
            ep.feedback.det if any(ep.feedback.requests[i]["role"] == "scan" for i in ids) else {}
        )
        return rgb


class Episode:
    def __init__(self, folder, config, case, row, video, sample_id):
        self.folder, self.config, self.case, self.row = folder, config, case, row
        self.id = sample_id
        self.hz = HZ
        self.uid = case["id"]
        self.goal = np.asarray(case["goal"])
        self.controller = "SmolVLA · 50 × 6"
        if row["effect"] != "clean":
            self.controller += " · сдвиг"
        self.mode = "horizon" if row["scans"] else "scan"
        chunks = []
        path = folder / (self.uid + ".npz")
        assert s.digest(path) == row["track_sha"]
        drop = row.get("drop_steps", 0)
        if drop:
            descent = folder / "drops" / path.name
            assert s.digest(descent) == row["drop_sha256"]
            with np.load(descent, allow_pickle=False) as data:
                chunks.append(data["track"])
            assert len(chunks[-1]) == drop
        self.feedback = Story(row, drop, video)
        if row["scans"]:
            with np.load(path, allow_pickle=False) as f:
                chunks.append(f["track"])
                video.validate_motion(
                    chunks[-1], f["commands"], np.asarray([e["end"] for e in row["events"]])
                )
        self.track = np.vstack(chunks)
        self.length = len(self.track)
        assert self.length == self.feedback.events[-1]
        self.duration = self.length / HZ
        self.xyz = vertices(self.track[:, 6:13])
        self.height = (self.xyz[:, :, 2].min(axis=1) - TABLE) * 1000.0
        center = (self.xyz.min(1) + self.xyz.max(1)) * 0.5
        self.distance = np.linalg.norm(center[:, :2] - self.goal, axis=1) * 1000.0
        self.result = dict(row)
        self.detections = self.feedback.det
        if row["outcome"] == "no_search":
            free = np.asarray(CELL["goal_size_xy_m"]) * 0.5 - abs(self.xyz[-1, :, :2] - self.goal)
            self.result.update(
                margin_mm=float(free.min() * 1000.0),
                height_mm=float(max(self.height[drop:])),
                distance_mm=float(self.distance[-1]),
            )

    def verify_observations(self, display):
        trial(
            self.folder,
            self.case,
            self.row,
            self.config,
            self.row["effect"],
            display.base,
            s.verify_model(),
        )
        display.attach(self)
        self.display = display

    def info(self):
        return dict(
            uid=self.uid,
            index=self.id,
            track_sha=self.row["track_sha"],
            outcome=self.row["outcome"],
            completed=self.row["completed"],
            strict=self.row["strict"],
            variant=self.config.variant,
            drop_ticks=self.feedback.offset,
            scan_ticks=self.feedback.scans,
            exposure=self.row["effect"],
            phases=self.feedback.timeline,
            requests=self.feedback.requests,
        )

    def stage(self, tick):
        return int(np.searchsorted(self.feedback.events, tick, side="right"))

    def poster(self):
        start = self.feedback.offset if self.row["scans"] else 0
        if self.feedback.recovered:
            start += self.row["eval_from"]
        return start + int(self.height[start:].argmax())

    def sequence(self, fps, speed):
        from simv4_online_video import schedule

        keep = {r["row"] + self.feedback.offset for r in self.feedback.requests}
        keep.update(end - 1 for _, end, _ in self.feedback.timeline)
        keep.add(self.poster())
        raw = schedule(self.length, fps, speed, sorted(keep))
        self.samples, self.ids = exposures(raw, self.feedback.requests, self.feedback.offset)
        self.display.queue = iter(zip(self.samples, self.ids, strict=True))
        return self.samples


def link_frames(stage, ep):
    # Длительность подсветки считается отдельно. Пара экспозиций может иметь общий такт.
    first = stage["frame_start"]
    highlights = {e["frame"]: e["frames"] for e in stage["detections"]}
    mapping = {}
    for sample, ids in zip(ep.samples, ep.ids, strict=True):
        size = highlights.get(first, 1)
        offset = first - stage["frame_start"]
        assert stage["sample_ticks"][offset : offset + size] == [sample + 1] * size
        for i in ids:
            mapping.setdefault(i, first)
        first += size
    assert first == stage["summary_start"] and len(mapping) == len(stage["requests"])
    for i, query in enumerate(stage["requests"]):
        query["video_frame"] = mapping[i]
    assert [r["video_frame"] for r in stage["requests"]] == sorted(mapping.values())


def record(a):
    import simv4_video as v

    v.guard(start=True)
    folder, config, cases, effects, result = check_run(a.run)
    checked = s.read(folder / "checked.json")
    assert checked["spec"] == result["spec"] and checked["rows"] == result["rows"]
    assert all(0 <= i < len(cases) for i in a.indices)
    need = set(a.indices)
    if len(need) != len(a.indices):
        raise ValueError("Дублируются номера эпизодов")
    selected = {}
    with (folder / "episodes.jsonl").open(encoding="utf8") as log:
        for i, line in enumerate(log):
            if i in need:
                selected[i] = json.loads(line)
                assert selected[i]["effect"] == effects[i]
    assert set(selected) == need
    destination = v.VIDEOS / a.name
    if destination.exists():
        raise FileExistsError(destination)
    episodes = [Episode(folder, config, cases[i], selected[i], v, i) for i in a.indices]
    renderer = Display(v.Renderer(v.SO101Kinematics(), SETUP, fast=True, cache_views=0))
    destination.mkdir(exist_ok=False, parents=True)
    info, stages = v.record(renderer, episodes, destination, a)
    assert next(renderer.queue, None) is None
    for stage, episode in zip(stages, episodes, strict=True):
        link_frames(stage, episode)
    sources = (
        Path(__file__).resolve(),
        s.HERE.with_name("simv4_video.py"),
        s.HERE.with_name("simv4_online_video.py"),
    )
    meta = dict(
        schema="slots-live-video-1",
        run=folder.name,
        video=info,
        speed=a.speed,
        hz=HZ,
        scripts={p.name: s.digest(p) for p in sources},
        audited=s.digest(folder / "checked.json"),
        episodes=stages,
        hold=a.hold,
        highlight=a.highlight,
        note="Индексы row в журнале запросов отсчитываются от нуля после физического сброса. "
        "В scan_ticks включены такты сброса, sample_ticks начинаются с единицы. "
        "Поля video_frame и frame_id начинаются с нуля. Для двух разных экспозиций за один такт "
        "показаны оба кадра. Снимки запросов сверены до нанесения текста и кодирования H.264. "
        "Прочие кадры отрисованы для показа и в модель не поступали.",
    )
    s.seal(destination / "index.json", meta)
    print("SLOTS_LIVE_VIDEO", destination, info, flush=True)
    return meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--indices", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--speed", type=float, default=1.0)
    p.add_argument("--hold", type=float, default=1.0)
    p.add_argument("--highlight", type=float, default=0.3)
    args = p.parse_args()
    if not __debug__ or not re.fullmatch("[a-z0-9_-]{1,80}", args.name):
        p.error("Проверьте имя нового каталога и включите проверки Python")
    if not (
        1 <= args.fps <= 30
        and 0.1 <= args.speed <= 12
        and 0 <= args.hold <= 10
        and 0 <= args.highlight <= 10
        and len(args.indices) <= 12
    ):
        p.error("Проверьте темп, длину выдержек и число эпизодов")
    record(args)


if __name__ == "__main__":
    main()
