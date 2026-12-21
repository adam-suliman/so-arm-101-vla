"""Воспроизведение unified по полным журналам двух камер, включая повторный поиск."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re


import simv4_slots_live_video as live
from simv4_slots_live_video import Display, link_frames
import simv4_unified_spec as s
from simv4_unified_audit import check_run, trial
from src.simv4_cases import HZ, SETUP


class Story(live.Story):
    def __init__(self, row, offset, video, evidence):
        super().__init__(row, offset, video)
        self.loss = evidence
        self.stress = bool(offset or evidence["injected"])
        if evidence["phase"] != "none":
            self.recovered = evidence["recovered"]
        self.changed = set(row["challenge"]["changed"])
        self.opening = row["decisions"][0].get("retreat") if row["scans"] else None

    def label(self, stage, tick):
        label, title, accent, note, color = super().label(stage, tick)
        index = tick - self.offset
        if index in self.changed:
            note = "Сбой привода пальцев"
            if self.loss["fallen"] and index >= self.loss["contact_loss"]:
                note = "Потеря контакта"
                if index >= self.loss["surface"]:
                    note = "Фигурка на коврике"
            return label, title, self.video.CORAL, note, self.video.CORAL
        if self.labels[stage][0] == "retry" and self.opening is not None:
            position = index - self.loss["retry_tick"]
            if position < self.opening["open_ticks"]:
                note = "Зазор вне допуска"
            elif position < self.opening["open_ticks"] + self.opening["reverse_ticks"]:
                note = "Обратный ход спуска"
            else:
                note = "К началу нового обзора"
        return label, title, accent, note, color


class Episode(live.Episode):
    def __init__(self, folder, config, case, row, video, sample_id, evidence):
        super().__init__(folder, config, case, row, video, sample_id)
        self.feedback = Story(row, self.feedback.offset, video, evidence)
        self.detections = self.feedback.det
        self.controller = "SmolVLA · 50 × 6"
        self.marks = {
            key: self.feedback.offset + evidence[key]
            for key in ("first_change", "contact_loss", "surface", "retry_tick")
            if evidence[key] is not None
        }

    def verify_observations(self, display):
        _, _, _, measured = trial(
            self.folder,
            self.case,
            self.row,
            self.config,
            self.row["effect"],
            self.feedback.loss["phase"],
            display.base,
            s.verify_model(),
            display.base.model,
        )
        assert measured == self.feedback.loss
        display.attach(self)
        self.display = display

    def info(self):
        return dict(
            super().info(),
            localization=self.config.localization,
            challenge=self.row["challenge"],
            loss=self.feedback.loss,
        )

    def sequence(self, fps, speed):
        from simv4_online_video import schedule

        # На ускоренной записи оставляем все исходные входы и физические моменты потери.
        keep = {r["row"] + self.feedback.offset for r in self.feedback.requests}
        keep.update(end - 1 for _, end, _ in self.feedback.timeline)
        keep.update(self.marks.values())
        keep.add(self.poster())
        raw = schedule(self.length, fps, speed, sorted(keep))
        self.samples, self.ids = live.exposures(raw, self.feedback.requests, self.feedback.offset)
        self.display.queue = iter(zip(self.samples, self.ids, strict=True))
        return self.samples


def record(a):
    import simv4_video as v

    v.guard(start=True)
    folder, config, cases, effects, phases, result = check_run(a.run)
    checked = s.read(folder / "checked.json")
    assert checked["spec"] == result["spec"] and checked["rows"] == result["rows"]
    assert checked["per_case"] == s.digest(folder / "per-case.json")
    account = s.read(folder / "per-case.json")
    assert len(account) == len(cases)
    proof = s.read(folder / "exact-replay.json")
    assert proof["exact"] and proof["original"] == s.digest(folder / "checked.json")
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
                assert selected[i]["challenge"]["phase"] == account[i]["loss"]["phase"] == phases[i]
                assert account[i]["id"] == selected[i]["id"] == cases[i]["id"]
    assert set(selected) == need
    destination = v.VIDEOS / a.name
    if destination.exists():
        raise FileExistsError(destination)
    episodes = [
        Episode(folder, config, cases[i], selected[i], v, i, account[i]["loss"]) for i in a.indices
    ]
    renderer = Display(v.Renderer(v.SO101Kinematics(), SETUP, fast=True, cache_views=0))
    destination.mkdir(exist_ok=False, parents=True)
    info, stages = v.record(renderer, episodes, destination, a)
    assert next(renderer.queue, None) is None
    for stage, episode in zip(stages, episodes, strict=True):
        link_frames(stage, episode)
        stage["landmarks"] = {
            key: dict(
                tick=tick + 1,
                video_frame=stage["frame_start"] + stage["sample_ticks"].index(tick + 1),
            )
            for key, tick in episode.marks.items()
        }
    sources = (
        Path(__file__).resolve(),
        s.HERE.with_name("simv4_video.py"),
        s.HERE.with_name("simv4_online_video.py"),
        s.HERE.with_name("simv4_slots_live_video.py"),
    )
    meta = dict(
        schema="unified-video-1",
        run=folder.name,
        video=info,
        speed=a.speed,
        hz=HZ,
        scripts={p.name: s.digest(p) for p in sources},
        audited=s.digest(folder / "checked.json"),
        episodes=stages,
        exact=s.digest(folder / "exact-replay.json"),
        hold=a.hold,
        highlight=a.highlight,
        note="Индексы row в журнале запросов отсчитываются от нуля после физического сброса. "
        "В scan_ticks включены такты сброса, sample_ticks начинаются с единицы. "
        "Поля video_frame и frame_id начинаются с нуля. Для двух разных экспозиций за один такт "
        "показаны оба кадра. Снимки запросов сверены до нанесения текста и кодирования H.264. "
        "Прочие кадры отрисованы для показа и в модель не поступали.",
    )
    s.seal(destination / "index.json", meta)
    print("UNIFIED_VIDEO", destination, info, flush=True)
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
