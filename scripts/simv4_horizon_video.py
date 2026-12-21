"""Повтор испытаний с новым прогнозом каждые 10 тактов. На диске сохраняется расписание кадров."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from types import SimpleNamespace

import simv4_video as v
from simv4_online_video import schedule
from simv4_horizon_audit import replay
from src.simv4_cases import CELL, TABLE, HZ, SETUP, vertices
from src.simv4_horizon import XT, STRIDE, ENDS
from src.simv4_wrist import stations
from src.simv4_action import scan_motion
import numpy as np


class Story:
    def __init__(self, row):
        self.returned = row["returned"]
        self.attempts = row["decisions"]
        self.recovered = row["scans"] > 1 and row["completed"]
        self.stress = False
        self.timeline = []
        self.detail = []
        self.queries = []
        self.scans = []
        self.det = {}
        self.at = -1
        count = 0
        for event in row["events"]:
            begin, end = event["begin"], event["end"]
            kind = event["name"]
            if kind == "scan":
                self.at += 1
                count = 0
                tag = "Поиск" if not self.at else "Поиск 2"
                _, obs = scan_motion(stations())
                assert begin + obs[-1] == end
                self.scans.append((begin + obs - 1).tolist())
                prediction = self.attempts[self.at]["scan"]
                if "yolo_bbox" in prediction.get("estimate", {}):
                    loc = prediction["estimate"]
                    index = loc["yolo_frame"]
                    self.det[self.scans[-1][index]] = dict(
                        trial=self.at + 1,
                        xyxy=loc["yolo_bbox"],
                        confidence=loc["yolo_conf"],
                        retry=loc.get("yolo_retry", False),
                        view=index + 1,
                    )
                accent = v.GOLD if self.at else v.AQUA
                note = "Кадры для повторного обзора" if self.at else "Запястный обзор"
            elif kind == "predict":
                item = self.attempts[self.at]["blocks"][count]
                assert item["tick"] == count * STRIDE and end == begin + STRIDE
                self.queries.append(
                    dict(
                        input_tick=begin - 1,
                        first_action=begin,
                        count=STRIDE,
                        attempt=self.at + 1,
                        rgb_sha256=item["rgb_sha256"],
                    )
                )
                phase = min(7, int(np.searchsorted(ENDS, count * STRIDE, side="right")))
                tag = (
                    "Подход",
                    "Подход",
                    "Захват",
                    "Захват",
                    "Перенос",
                    "Укладка",
                    "Укладка",
                    "Укладка",
                )[phase]
                note = f"Прогноз {count + 1} из {len(XT)}"
                accent = v.GOLD if self.at else v.AQUA
                count += 1
            elif kind == "retry":
                tag = "Повтор"
                accent = v.CORAL
                note = "Нет удержания"
            elif kind == "home":
                tag = "Возврат"
                note = "В исходную позу"
                accent = v.AQUA
            else:
                raise ValueError(kind)
            self.detail.append((kind, tag, note, accent, int(self.at), count))
            if self.timeline and self.timeline[-1][0] == tag:
                self.timeline[-1] = (tag, end, accent)
            else:
                self.timeline.append((tag, end, accent))
        assert len(self.queries) == row["n_actions"] and len(self.scans) == row["scans"]

    def label(self, stage, tick):
        kind, tag, note, accent, trial, count = self.detail[stage]
        if kind == "scan":
            frame = min(9, int(np.searchsorted(self.scans[trial], tick)) + 1)
            tag += f"   {frame} / 9"
        if kind == "predict":
            tag = v.PHASES[min(7, int(np.searchsorted(ENDS, (count - 1) * STRIDE, side="right")))]
            if (count - 1) * STRIDE >= ENDS[-1]:
                tag = "Стабилизация"
        if kind == "home" and tick >= self.timeline[-1][1] - 1:
            note = "Рука в обзоре" if self.returned else "Ошибка возврата"
            if not self.returned:
                accent = v.CORAL
        return f"Попытка {trial + 1}", tag, accent, note, accent


class Episode:
    def __init__(self, folder, config, case, row):
        self.folder = folder
        self.case = case
        self.uid = case["id"]
        self.hz = HZ
        self.mode = "horizon"
        self.config = config
        self.controller = "SmolVLA · 50 × 6"
        self.row = row
        self.goal = np.asarray(case["goal"])
        file = folder / (self.uid + ".npz")
        assert v.digest(file) == row["track_sha"]
        with np.load(file, allow_pickle=False) as f:
            self.track = f["track"]
            self.ends = np.asarray([x["end"] for x in row["events"]])
            v.validate_motion(self.track, f["commands"], self.ends)
        self.length = len(self.track)
        self.duration = self.length / HZ
        self.xyz = vertices(self.track[:, 6:13])
        self.height = 1000 * (self.xyz[:, :, 2].min(1) - TABLE)
        self.center = (self.xyz.min(1) + self.xyz.max(1)) * 0.5
        self.distance = 1000 * np.linalg.norm(self.center[:, :2] - self.goal, axis=1)
        self.feedback = Story(row)
        self.detections = self.feedback.det
        self.result = dict(row)
        if row["outcome"] == "no_search":
            margin = np.asarray(CELL["goal_size_xy_m"]) * 0.5 - abs(self.xyz[-1, :, :2] - self.goal)
            self.result.update(
                margin_mm=float(margin.min() * 1000),
                height_mm=float(self.height.max()),
                distance_mm=float(self.distance[-1]),
            )

    def verify_observations(self, renderer):
        n = replay(self.folder, self.case, self.row, renderer, self.config)
        assert n == 9 * len(self.feedback.scans) + len(self.feedback.queries)

    def info(self):
        return dict(
            uid=self.uid,
            track_sha=self.row["track_sha"],
            outcome=self.row["outcome"],
            completed=self.row["completed"],
            returned=self.row["returned"],
            full_cycle=self.row["strict"],
            scan_ticks=self.feedback.scans,
            queries=self.feedback.queries,
            phases=self.feedback.timeline,
        )

    def stage(self, tick):
        return int(np.searchsorted(self.ends, tick, side="right"))

    def poster(self):
        return int(self.height.argmax())

    def sequence(self, fps, speed):
        # Индексы интервала движения и записей модели должны попадать в повтор.
        points = {i for scans in self.feedback.scans for i in scans}
        points.update(q["input_tick"] for q in self.feedback.queries)
        points.update(e - 1 for _, e, _ in self.feedback.timeline)
        points.add(self.poster())
        return schedule(self.length, fps, speed, sorted(points))


def record(a):
    v.guard(start=True)
    files = v.RUNS / a.run
    spec = v.read(files / "run.json")
    checked = v.read(files / "checked.json")
    assert checked["spec"] == v.digest(files / "run.json") and checked["rows"] == v.digest(
        files / "episodes.jsonl"
    )
    items = [json.loads(r) for r in (files / "episodes.jsonl").read_bytes().splitlines()]
    assert checked["n"] == len(items) == len(spec["cases"])
    assert all(0 <= i < len(items) for i in a.indices)
    dest = v.VIDEOS / a.name
    dest.mkdir(exist_ok=False, parents=True)
    renderer = v.Renderer(v.SO101Kinematics(), SETUP, fast=True, cache_views=0)
    config = SimpleNamespace(**spec["args"])
    episodes = [Episode(files, config, spec["cases"][i], items[i]) for i in a.indices]
    info, stages = v.record(renderer, episodes, dest, a)
    data = dict(
        schema="simv4-horizon-replay",
        run=a.run,
        source=v.digest(Path(__file__)),
        audited=v.digest(files / "checked.json"),
        video=info,
        speed=a.speed,
        hz=HZ,
        episodes=stages,
        note="Queries and scan_ticks use zero-based input state indices. sample_ticks use one-based state indices. "
        "The detector overlay is placed on the selected wrist frame after the whole scan. "
        "Every block of 10 commands consumes the first portion of the new 50-action prediction.",
    )
    with (dest / "index.json").open("x", encoding="utf8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
    print("VIDEO", dest, info, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--indices", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--speed", type=float, default=2.0)
    parser.add_argument("--hold", type=float, default=1.5)
    parser.add_argument("--highlight", type=float, default=0.5)
    a = parser.parse_args()
    if not __debug__ or not all(re.fullmatch("[a-z0-9_-]+", n) for n in (a.run, a.name)):
        parser.error("Проверьте имена каталогов и режим assert")
    if not (
        1 <= a.fps <= 30 and 0.1 <= a.speed <= 12 and 0 <= a.hold <= 10 and 0 <= a.highlight <= 10
    ):
        parser.error("Проверьте временные параметры")
    record(a)
