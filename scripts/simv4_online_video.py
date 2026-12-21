"""Повтор online-1. Отдельные часы съёмки, запросов модели и повторной проверки после потери."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import simv4_video as v
from simv4_online_audit import replay as audit_replay
from src.simv4_cases import SETUP, CELL, HZ, TABLE, vertices
import numpy as np


def schedule(length, fps, speed, include):
    """Номера исходных тактов с сохранением всех остановок и подтверждённых событий."""
    ticks = np.unique(np.r_[0, np.asarray(include, dtype=int), length - 1])
    if length < 2 or ticks[0] != 0 or ticks[-1] != length - 1:
        raise ValueError("Недопустимые границы временной шкалы")
    size = max(len(ticks), round(length / HZ * fps / speed))
    # Развести близкие по времени события по разным кадрам, сохранив порядок.
    ideal = np.rint(ticks * (size - 1) / (length - 1)).astype(int)
    rank = np.arange(len(ticks))
    slots = rank + np.minimum(np.maximum.accumulate(ideal - rank), size - len(ticks))
    return np.rint(np.interp(np.arange(size), slots, ticks)).astype(int)


def attach_times(stage):
    """Связать каждый ответ с кадром видео, включая задержки показа рамок."""
    ticks = np.asarray(stage["sample_ticks"])
    for scan in stage["online"]["scans"]:
        for query in [*scan["queries"], *scan.get("confirmations", [])]:
            first, last = np.searchsorted(ticks, [query["tick"], query["tick"] + 1])
            if first == last:
                raise ValueError("Пропущен ответ модели")
            query["frame"] = stage["frame_start"] + int(first)
            query["frames"] = int(last - first)


def scans(row, observations):
    """Один блок scan дополняет текущую последовательность. Повтор поиска — новая последовательность."""
    observed = observations.tolist()
    offset = 0
    series = []
    for i, record in enumerate(row["decisions"]):
        n = record["stations"]
        ticks = observed[offset : offset + n]
        offset += n
        queries = []
        for item in record["observations"]:
            pred = item["response"]
            count = item["count"]
            chosen = {
                key: int(pred["estimate"][key])
                for key in ("frame", "goal_frame", "yolo_frame")
                if key in pred.get("estimate", {})
            }
            queries.append(
                dict(
                    count=count,
                    tick=ticks[count - 1],
                    chosen_views=chosen,
                    rgb_sha256=pred["rgb_sha256"],
                    error=pred.get("error"),
                )
            )
        final = queries[-1]
        series.append(
            dict(
                number=i + 1,
                stations=n,
                observation_ticks=ticks,
                reason=record["reason"],
                queries=queries,
                chosen_views=final["chosen_views"],
                rgb_sha256=final["rgb_sha256"],
                end=final["tick"],
                acted=False,
            )
        )
    if offset != len(observed):
        raise ValueError("Лишние станции в журнале")
    return series


class OnlineFeedback:
    def __init__(self, row, observations, track, issued, commands, height):
        self.events = row["events"]
        self.scans = scans(row, observations)
        self.interventions = []
        self.stress = row["stress"]["injected"]
        self.recovered = row["regrasp"]
        self.returned = row["returned"]
        self.eval_from = row["eval_from"]
        self.timeline, self.trials, self.names = [], [], []
        self.interesting = {}
        self.query_ticks = {}
        self.confirm_ticks = {}
        self.review = self.scans[-1]["reason"] == "reobserved_on_target"
        held = (height > 20.0) & (track[:, 19:21].min(1) > 0.005) & (track[:, 5] < 0.65)
        trial = -1
        for i, event in enumerate(self.events):
            phase, begin, end = event["phase"], event["begin"], event["end"]
            base = phase.removeprefix("confirm_")
            confirming = base != phase
            next_phase = self.events[i + 1]["phase"] if i + 1 < len(self.events) else None
            if phase == "scan" and (i == 0 or self.events[i - 1]["phase"] != "scan"):
                trial += 1
                self.scans[trial]["begin"] = begin
            item = self.scans[trial]
            name = "Возврат в обзор" if phase == "back_from_scan" else v.FEEDBACK_NAMES[base]
            self.names.append("Контроль удержания" if confirming else name)
            self.trials.append(trial)
            if phase == "scan":
                query = next(q for q in item["queries"] if q["tick"] == end)
                self.query_ticks[end - 1] = query
                self.interesting[f"scan{trial + 1}-{query['count']}"] = end - 1
                title = "Проверка" if trial and self.review else ("Поиск 2" if trial else "Поиск")
            elif phase in ("align", "descend"):
                item["acted"] = True
                title = "Подход"
            elif base in ("close", "lift"):
                title = "Перезахват" if trial else "Захват"
            elif base == "transfer":
                title = "Перенос"
            elif base in ("lower", "release", "retreat"):
                title = "Укладка"
            else:
                title = "Возврат"
            start = item[base][0] if confirming else begin
            if base == "lift" and end - start >= 6:
                valid = np.flatnonzero(
                    np.convolve(held[start:end].astype(int), np.ones(6, int), "valid") == 6
                )
                if valid.size:
                    item["held_tick"] = start + int(valid[0]) + 6
                    if trial:
                        self.interesting["regrasp"] = item["held_tick"] - 1
            if base in ("lift", "transfer", "lower"):
                item[phase] = [begin, end]
                check = row["decisions"][trial][base]
                if confirming:
                    self.confirm_ticks[end - 1] = check
                    self.interesting[f"{phase}-{trial + 1}"] = end - 1
                    item.setdefault("confirmations", []).append(
                        dict(
                            phase=phase,
                            begin=begin,
                            end=end,
                            tick=end,
                            held=check["held"],
                            residual_deg=check["residual_deg"],
                        )
                    )
                if next_phase != "confirm_" + base and not check["held"]:
                    item["empty_tick"] = end
                    self.interesting[f"empty{trial + 1}"] = end - 1
            forced = i in row["intervention"]
            if forced:
                self._loss(item, row["stress"], track, issued, commands, height, begin, end)
            if self.timeline and self.timeline[-1][0] == title:
                forced |= self.timeline.pop()[2] == v.GOLD
            self.timeline.append((title, end, v.GOLD if forced else v.AQUA))
        # Штатный итоговый титр нумерует попытки захвата. Проверка без align не является захватом.
        self.attempts = [s for s in self.scans if s["acted"]] or self.scans[:1]

    def _loss(self, item, stress, track, issued, commands, height, begin, end):
        self.interventions.append([begin, end])
        gap = commands[begin:end, 5] - issued[begin:end, 5]
        pulse = np.flatnonzero(gap > 1.0e-5)
        item["forced"] = [begin + int(pulse[0]), begin + int(pulse[-1]) + 1]
        self.interesting["open"] = begin + int(np.argmax(gap))
        if not stress["separated"]:
            return
        part = track[begin:end]
        first = begin + int(
            np.flatnonzero((part[:, 19:21] < 0.005).all(1) & (part[:, 5] > 0.65))[0]
        )
        item["free_tick"] = first + 1
        self.interesting["free"] = first
        if not stress["physical_loss"]:
            return
        landed = first + int(np.flatnonzero(height[first : end + int(HZ * 0.5)] < 12.0)[0])
        item["loss_tick"] = landed + 1
        self.interesting["loss"] = landed
        if first + 1 < landed:
            self.interesting["fall"] = (first + landed) // 2

    def label(self, stage, tick):
        scan = self.scans[self.trials[stage]]
        phase = self.events[stage]["phase"]
        name = self.names[stage]
        note, color, accent = "", v.SUB, v.AQUA
        number = scan["number"]
        label = f"Обзор {number} из {len(self.scans)}"
        if phase == "scan":
            station = 1 + int(np.searchsorted(scan["observation_ticks"], tick, side="right"))
            name = f"Станция   {station} / {scan['stations']}"
            note = "Повторный обзор" if number > 1 else "Поиск зайца и цели"
            if tick in self.query_ticks:
                if tick + 1 != scan["end"]:
                    note, color = "Нужны ещё ракурсы", v.GOLD
                elif scan["reason"] == "reobserved_on_target":
                    note, color = "Заяц уже у цели", v.AQUA
                elif scan["reason"] == "no_search":
                    note, color = "Поиск без результата", v.CORAL
                elif scan["reason"] == "unreachable":
                    note, color = "Нет доступной траектории", v.CORAL
                else:
                    note, color = "Обзор завершён", v.AQUA
            elif (
                station - 1 == scan["chosen_views"].get("yolo_frame")
                and tick + 1 == scan["observation_ticks"][station - 1]
            ):
                note = f"Кадр для решения после {scan['stations']}-й станции"
            return label, name, accent, note, color
        if phase == "home" and tick + 1 == self.events[-1]["end"]:
            note, color = (
                ("Обзорная поза подтверждена", v.AQUA)
                if self.returned
                else ("Возврат не завершён", v.CORAL)
            )
            if self.review:
                return "Заяц у цели", "Без перезахвата", accent, note, color
            return label, name, color, note, color
        if phase == "back_from_scan" or (phase == "home" and not scan["acted"]):
            if self.review:
                return "Заяц у цели", "Без перезахвата", accent, "Возврат в обзор", v.AQUA
            return label, name, accent, "Захват не начат", v.GOLD
        label = f"Попытка {number} из {len(self.attempts)}"
        if phase.startswith("confirm_"):
            stage_name = {
                "confirm_lift": "После подъёма",
                "confirm_transfer": "После переноса",
                "confirm_lower": "Перед раскрытием",
            }[phase]
            event = self.events[stage]
            frame, total = tick - event["begin"] + 1, event["end"] - event["begin"]
            name = f"Проверка   {frame} / {total}"
            if tick in self.confirm_ticks:
                status = self.confirm_ticks[tick]
                caption = "Захват подтверждён" if status["held"] else "Удержание не подтверждено"
                color = v.AQUA if status["held"] else v.CORAL
                return (
                    stage_name,
                    name,
                    color,
                    caption + " · " + v.decimal(status["residual_deg"]) + "°",
                    color,
                )
            return stage_name, name, v.GOLD, "Проверка угла захвата", v.GOLD
        if phase == "close" and number > 1:
            name = "Повторный захват"
        if "forced" in scan and scan["forced"][0] <= tick < scan["forced"][1]:
            label, name, accent = (
                f"Тест падения · {name.lower()}",
                "Принудительное раскрытие",
                v.GOLD,
            )
        if tick + 1 >= scan.get("empty_tick", np.inf):
            note = (
                "Потеря при опускании" if scan["reason"] == "lost_before_release" else "Захват пуст"
            )
            color = v.CORAL
        elif tick + 1 >= scan.get("loss_tick", np.inf):
            note, color = "Падение подтверждено", v.CORAL
        elif tick + 1 >= scan.get("free_tick", np.inf):
            note, color = "Нет контакта с фигуркой", v.GOLD
        elif phase in ("lift", "transfer", "lower") and tick + 1 >= scan.get("held_tick", np.inf):
            note, color = ("Перезахват подтверждён" if number > 1 else "Захват подтверждён"), v.AQUA
        return label, name, accent, note, color


class OnlineReplay(v.Replay):
    def __init__(self, folder, run, index, row):
        self.folder, self.row = folder, row
        self.options = SimpleNamespace(**run["args"])
        self.mode, self.index = "feedback", index
        self.controller = v.controller_name(self.mode, self.options.checkpoint)
        self.case = run["cases"][index]
        self.uid = self.case["id"]
        self.path = folder / (self.uid + ".npz")
        self.goal = np.asarray(self.case["goal"])
        self.hz = HZ
        if (
            row["id"] != self.uid
            or self.path.parent != folder
            or row["outcome"] == "reset_unstable"
        ):
            raise ValueError("Нет корректного трека после сброса")
        audit_replay(folder, row, self.case, self.options, None)
        with np.load(self.path, allow_pickle=False) as disk:
            self.track, self.search, self.ends = disk["track"], disk["observations"], disk["ends"]
            issued, commands = disk["issued"], disk["commands"]
        v.validate_motion(self.track, commands, self.ends)
        self.xyz = vertices(self.track[:, 6:13])
        self.center = (self.xyz.min(1) + self.xyz.max(1)) / 2
        self.height = 1000 * (self.xyz[:, :, 2].min(1) - TABLE)
        self.distance = 1000 * np.linalg.norm(self.center[:, :2] - self.goal, axis=1)
        self.length, self.duration = len(self.track), len(self.track) / HZ
        self.feedback = fb = OnlineFeedback(
            row, self.search, self.track, issued, commands, self.height
        )
        self.names = fb.names
        if fb.eval_from is None:
            margin = (
                np.asarray(CELL["goal_size_xy_m"]) / 2 - abs(self.xyz[-1, :, :2] - self.goal)
            ).min()
            self.result = dict(
                outcome=row["outcome"],
                success=False,
                full=False,
                height_mm=float(self.height.max()),
                margin_mm=float(1000 * margin),
                distance_mm=float(self.distance[-1]),
            )
        else:
            self.result = v.score(self.track[fb.eval_from :], self.goal)
            if self.result["outcome"] != row["outcome"]:
                raise ValueError("Итог повторной оценки не совпал с журналом")
        self.rgb_sha256 = [[q["rgb_sha256"] for q in s["queries"]] for s in fb.scans]
        self.key_frames = [s["chosen_views"] for s in fb.scans]
        self.detections = {}
        for scan, decision in zip(fb.scans, row["decisions"], strict=True):
            est = decision["prediction"].get("estimate", {})
            if "yolo_bbox" not in est:
                continue
            at = est["yolo_frame"]
            x, y, r, b = est["yolo_bbox"]
            if not 0 <= x < r <= 640 or not 0 <= y < b <= 480:
                raise ValueError("Некорректная рамка детектора")
            tick = scan["observation_ticks"][at] - 1
            self.detections[tick] = dict(
                xyxy=est["yolo_bbox"],
                confidence=est["yolo_conf"],
                view=at + 1,
                trial=scan["number"],
                retry=est.get("yolo_retry", False),
                answer_tick=scan["end"],
            )

    def verify_observations(self, renderer):
        # Проверка SHA-256 накопительных 3, 6, 9 кадров и отдельного полного повторного обзора.
        audit_replay(self.folder, self.row, self.case, self.options, renderer)

    def sequence(self, fps, speed):
        include = [*(self.search - 1), *(self.ends - 1), *self.feedback.interesting.values()]
        samples = schedule(self.length, fps, speed, include)
        # Сделать ответ на промежуточный запрос читаемым. Время физики на стоп-кадре неизменно.
        paused = (set(self.feedback.query_ticks) | set(self.feedback.confirm_ticks)) - set(
            self.detections
        )
        hold = np.isin(samples, list(paused)) & np.r_[True, np.diff(samples) != 0]
        return np.repeat(samples, 1 + hold.astype(int) * round(0.4 * fps))

    def info(self):
        report = super().info()
        report["search_ticks"] = sum(s["end"] - s["begin"] for s in self.feedback.scans)
        report["online"] = dict(
            scans=self.feedback.scans,
            stress=self.row["stress"],
            reobserved_on_target=self.feedback.review,
            completed=self.row["completed"],
        )
        return report


class Selected:
    """Читаем по одному физическому треку даже при длинной серии --video."""

    def __init__(self, folder, run, indices):
        self.folder, self.run, self.indices = folder, run, indices
        self.path = folder / "episodes.jsonl"
        self.positions = {}
        wanted = set(indices)
        with self.path.open("rb") as stream:
            for i in range(max(indices) + 1):
                if i in wanted:
                    self.positions[i] = stream.tell()
                if not stream.readline():
                    raise ValueError("Неполная серия физики")

    def __len__(self):
        return len(self.indices)

    def __iter__(self):
        with self.path.open("rb") as stream:
            for i in self.indices:
                stream.seek(self.positions[i])
                yield OnlineReplay(self.folder, self.run, i, json.loads(stream.readline()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", default="live4bpilot")
    select = p.add_mutually_exclusive_group()
    select.add_argument("--index", type=int)
    select.add_argument("--indices", type=int, nargs="+")
    p.add_argument("--name")
    p.add_argument("--fps", type=int, default=12)
    p.add_argument("--speed", type=float, default=2.0)
    p.add_argument("--hold", type=float, default=2.0)
    p.add_argument("--highlight", type=float, default=0.85)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--check-only", action="store_true")
    mode.add_argument("--stills-only", action="store_true")
    p.add_argument("--rgb", action="store_true", help="При --check-only также сверить все RGB")
    args = p.parse_args()
    if not __debug__ or not (
        1 <= args.fps <= HZ
        and 0.1 <= args.speed <= 12
        and 0 <= args.hold <= 30
        and 0 <= args.highlight <= 10
    ):
        p.error("Некорректные параметры или отключены проверки")
    folder = (v.RUNS / args.run).resolve()
    if folder.parent != v.RUNS.resolve():
        p.error("Используйте имя прогона")
    run = v.read(folder / "run.json")
    policy = v.read(folder / "policy.json")
    if (
        run.get("schema") != "online-1"
        or run["hz"] != HZ
        or run["setup"] != SETUP
        or run["cell"] != CELL
        or v.fingerprint(run["cases"]) != run["hash"]
        or run["args"]["checkpoint"] != policy["checkpoint"]
        or v.read(folder / "result.json")["rows_sha256"] != v.digest(folder / "episodes.jsonl")
    ):
        raise ValueError("Нарушена целостность исходного прогона")
    indices = args.indices or [args.index or 0]
    if any(i < 0 or i >= len(run["cases"]) for i in indices):
        p.error("Неверный индекс сцены")
    episodes = Selected(folder, run, indices)
    renderer = None
    if not args.check_only or args.rgb:
        print("VIDEO_BUDGET", v.guard(start=True), flush=True)
        renderer = v.Renderer(v.SO101Kinematics(), SETUP, fast=True, cache_views=0)
    if args.check_only:
        for ep in episodes:
            ep.sequence(args.fps, args.speed)
            if renderer:
                ep.verify_observations(renderer)
            print(
                "CHECKED",
                ep.uid,
                [s["stations"] for s in ep.feedback.scans],
                ep.result["outcome"],
                "review",
                ep.feedback.review,
                "returned",
                ep.feedback.returned,
                "rgb",
                bool(renderer),
            )
        return
    name = args.name or args.run + "-online-" + "-".join(map(str, indices))
    target = (v.VIDEOS / name).resolve()
    if target.parent != v.VIDEOS.resolve():
        p.error("Неверное имя видео")
    target.mkdir(parents=True, exist_ok=False)
    if args.stills_only:
        for number, ep in enumerate(episodes, 1):
            v.guard()
            ep.verify_observations(renderer)
            frames = dict(ep.feedback.interesting, poster=ep.poster(), final=ep.length - 1)
            frames.update({f"yolo-{det['trial']}": t for t, det in ep.detections.items()})
            for key, tick in frames.items():
                v.compose(
                    renderer, ep, tick, args.speed, number, len(episodes), final=key == "final"
                ).save(target / f"{number:02d}-{key}.png")
        print("STILLS", target)
        return
    started = perf_counter()
    playback, stages = v.record(renderer, episodes, target, args)
    for part in stages:
        attach_times(part)
    report = dict(
        source=args.run,
        args=vars(args),
        policy=policy,
        episodes=stages,
        playback=playback,
        render_seconds=perf_counter() - started,
        script_sha256=v.digest(Path(__file__)),
        video_sha256=v.digest(Path(v.__file__)),
        run_sha256=v.digest(folder / "run.json"),
        logs_sha256=v.digest(folder / "episodes.jsonl"),
        rgb_verified=True,
        indexing="Frames and views in chosen_views are zero-based. Physical ticks are one-based. "
        "Events use zero-based half-open ranges. Query frames are cumulative within each scan.",
    )
    (target / "manifest.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", "utf8"
    )
    print("VERIFIED", target, playback, flush=True)


if __name__ == "__main__":
    main()
