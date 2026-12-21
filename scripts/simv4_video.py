"""Повтор сохранённых физических траекторий SO-101. Один CPU-процесс, без доступа к роботу."""

from __future__ import annotations

import argparse
from copy import copy
from fractions import Fraction
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "outputs/rabbit-sim-v4"
VIDEOS = ROOT / "outputs/rabbit-sim-v4-video"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.append(str(ROOT / ".cache/simv4-extra"))
for name in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "PXR_WORK_THREAD_LIMIT",
    "NUMEXPR_NUM_THREADS",
    "TBB_NUM_THREADS",
):
    os.environ[name] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"


def guard(start=False):
    """Минимальный резерв проверяется до загрузки библиотек и в ходе кодирования."""
    import psutil

    vm = psutil.virtual_memory()
    free = dict(ram_mib=vm.available // 2**20, disk_mib=shutil.disk_usage(ROOT).free // 2**20)
    if os.name == "nt":
        import ctypes as ct

        class Mem(ct.Structure):
            _fields_ = [("length", ct.c_uint32), ("load", ct.c_uint32)] + [
                (name, ct.c_uint64)
                for name in ("total", "free", "limit", "commit", "vm", "vm_free", "other")
            ]

        info = Mem()
        info.length = ct.sizeof(Mem)
        if not ct.windll.kernel32.GlobalMemoryStatusEx(ct.byref(info)):
            raise OSError("GlobalMemoryStatusEx")
        free["commit_mib"] = info.commit // 2**20
    ram, commit = (2250, 1600) if start else (1800, 1100)
    if free["ram_mib"] <= ram or free.get("commit_mib", 2000) <= commit or free["disk_mib"] < 512:
        raise RuntimeError(f"Мало свободной памяти для повтора {free}")
    return free


if __name__ == "__main__" and not any(x in sys.argv for x in ("-h", "--help")):
    print("VIDEO_BUDGET", guard(start=True), flush=True)

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import ConvexHull
from src.simv4_cases import CELL, HZ, TABLE, vertices, fingerprint
from src.simv4_render import Renderer
from src.simv4_score import score
from so101_kinematics import SO101Kinematics


SIZE = (1600, 900)
PANEL = (760, 570)
BG = "#0d161e"
INK = "#f0f5f8"
SUB = "#a7b9c6"
DIM = "#748a9c"
LINE = "#2c3e4d"
AQUA = "#57e3bf"
GOLD = "#ffca73"
CORAL = "#ff8e7d"
BRAND = "#263b48"
PHASES = ["Наведение", "Спуск", "Захват", "Подъём", "Перенос", "Укладка", "Раскрытие", "Отвод"]
STATUS = dict(
    full="Целиком в квадрате",
    partial="Частично в квадрате",
    miss="Мимо квадрата",
    no_contact="Без захвата",
    no_lift="Без подъёма",
    not_released="Не отпустил",
    unstable="Нет устойчивой укладки",
    scanned="Обзор завершён",
    no_search="Цель не определена",
    unreachable="Движение отменено",
)
CONTROLLERS = dict(
    learned="SmolVLA · KeyPolicy",
    feedback="SmolVLA · KeyPolicy",
    scan="Обзор",
    smooth="Эксперт",
    teacher="Эксперт",
    external="Внешняя политика",
    native="SmolVLA 12 500",
)
CONTROL_PHASES = ("align", "descend", "close", "lift", "transfer", "lower", "release", "retreat")
FEEDBACK_NAMES = dict(
    zip(CONTROL_PHASES, PHASES),
    scan="Поиск",
    home="Возврат в обзор",
    reopen="Раскрытие",
    to_scan="Возврат к поиску",
    scan_ready="Готовность к обзору",
)


def read(path):
    return json.loads(path.read_bytes())


def controller_name(mode, checkpoint):
    if mode in ("learned", "feedback") and checkpoint:
        folder = (RUNS / checkpoint).resolve()
        if folder.parent == RUNS.resolve():
            info = folder / "info.json"
            if info.is_file() and read(info).get("schema") == "simv4-flow-1":
                return "SmolVLA · Flow"
    return CONTROLLERS.get(mode, mode)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def checked(a, shape, name):
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"Повреждён массив {name}, ожидалось {shape}, получено {a.shape}")


def validate_motion(track, commands, ends):
    checked(track, (len(track), 21), "track")
    checked(commands, (len(track), 6), "commands")
    if (
        not len(ends)
        or ends.ndim != 1
        or not np.issubdtype(ends.dtype, np.integer)
        or ends[-1] != len(track)
        or np.min(np.diff(np.r_[0, ends])) < 1
    ):
        raise ValueError("Не совпали границы фаз и длина трека")
    if np.max(np.abs(np.linalg.norm(track[:, 9:13], axis=1) - 1)) > 0.001:
        raise ValueError("Неверный кватернион тела")


class Feedback:
    """События замкнутого управления. Интервалы журнала имеют вид [begin, end)."""

    def __init__(self, track, data, row, goal, stress):
        self.events = row["events"]
        self.phases = [e["phase"] for e in self.events]
        self.ends = data["ends"]
        self.interventions = row["intervention"]
        self.stress = bool(stress or self.interventions)
        self.eval_from = int(row["eval_from"])
        self.returned = bool(row["returned"])
        self.recovered = bool(row["recovered"])
        self.observations = data["observations"]
        self.names = []
        self.trials = []
        self.timeline = []
        self.interesting = {}
        self.attempts = []
        if (
            row["total_steps"] != len(track)
            or len(self.events) != len(self.ends)
            or self.phases[0] != "scan"
            or any(p not in FEEDBACK_NAMES for p in self.phases)
        ):
            raise ValueError("Некорректный список фаз feedback")
        if self.observations.ndim != 1 or not np.issubdtype(self.observations.dtype, np.integer):
            raise ValueError("Некорректные отсчёты обзора")
        n = self.phases.count("scan")
        if n != row["scans"] or n != len(row["decisions"]) or len(self.observations) != 9 * n:
            raise ValueError("Число снимков не соответствует попыткам")
        issued, actual = data["issued"], data["commands"]
        checked(issued, (len(track), 6), "issued")
        inside = np.zeros(len(track), dtype=bool)
        begin = 0
        for phase, event, end in zip(self.phases, self.events, self.ends.tolist()):
            if event["begin"] != begin or event["end"] != end:
                raise ValueError("Интервалы фаз расходятся с измерениями")
            if phase == "scan":
                trial = len(self.attempts)
                decision = row["decisions"][trial]
                pred = decision["prediction"]
                ticks = self.observations[trial * 9 : trial * 9 + 9]
                if (
                    ticks[0] <= begin
                    or ticks[-1] != end
                    or np.min(np.diff(ticks)) <= 0
                    or decision["trial"] != trial
                ):
                    raise ValueError("Неверное время или номер повторного поиска")
                chosen = {
                    k: pred["estimate"][k]
                    for k in ("frame", "goal_frame")
                    if k in pred.get("estimate", {})
                }
                attempt = dict(
                    number=trial + 1,
                    begin=begin,
                    end=end,
                    reason=decision["reason"],
                    chosen_views=chosen,
                    observation_ticks=ticks.tolist(),
                    rgb_sha256=pred["rgb_sha256"],
                )
                self.attempts.append(attempt)
                if trial:
                    self.interesting["search2"] = int(ticks[chosen.get("frame", 0)]) - 1
            elif phase in CONTROL_PHASES:
                key = pred["actions"][CONTROL_PHASES.index(phase)]
                np.testing.assert_allclose(issued[end - 1], key, rtol=0.0, atol=0.00001)
                if phase in ("lift", "transfer"):
                    attempt[phase] = [begin, end]
                    check = decision[phase]
                    residual = np.rad2deg(
                        np.median(track[end - 5 : end, 5] - issued[end - 5 : end, 5])
                    )
                    if abs(residual - check["residual_deg"]) > 0.001:
                        raise ValueError("Проверка угла захвата не совпала с журналом")
                    attempt[phase + "_held"] = check["held"]
            if [begin, end] in self.interventions:
                if phase != "transfer":
                    raise ValueError("Вмешательство вне переноса")
                delta = actual[begin:end, 5] - issued[begin:end, 5]
                modified = np.flatnonzero(delta > 1.0e-5)
                if not len(modified) or delta.min() < -0.00001:
                    raise ValueError("Принудительное раскрытие не подтверждено командами")
                inside[begin:end] = True
                attempt["forced"] = [begin + int(modified[0]), begin + int(modified[-1]) + 1]
                self.interesting["open"] = begin + int(np.argmax(delta))
            self.trials.append(trial)
            self.names.append(FEEDBACK_NAMES[phase])
            self._timeline(phase, trial, end, n, "forced" in attempt)
            begin = end
        if self.interventions != [a["transfer"] for a in self.attempts if "forced" in a]:
            raise ValueError("Интервал раскрытия не совпал с событиями")
        np.testing.assert_allclose(actual[:, :5], issued[:, :5], atol=0.00001, rtol=0.0)
        np.testing.assert_allclose(actual[~inside, 5], issued[~inside, 5], atol=0.00001, rtol=0.0)
        if self.eval_from != self.attempts[-1]["end"]:
            raise ValueError("Оценка должна начинаться после последнего обзора")
        if row["outcome"] in ("no_search", "unreachable"):
            self.result = dict(outcome=row["outcome"], success=False, full=False)
        else:
            self.result = score(track[self.eval_from :], goal)
        if self.recovered != (n > 1 and self.result["success"]):
            raise ValueError("Факт повторной укладки не совпал с журналом")

    def _timeline(self, phase, trial, end, count, forced):
        if phase == "scan":
            label = "Поиск" + (f" {trial + 1}" if count > 1 else "")
        elif phase in ("align", "descend"):
            label = "Подход"
        elif phase in ("close", "lift"):
            label = "Перезахват" if trial else "Захват"
        elif phase == "transfer":
            label = "Раскрытие" if forced else "Перенос"
        elif phase in ("lower", "release", "retreat"):
            label = "Укладка"
        elif phase == "home":
            label = "Возврат"
        else:
            label = "К обзору"
        color = GOLD if phase == "transfer" and forced else AQUA
        if self.timeline and self.timeline[-1][0] == label:
            self.timeline[-1] = (label, end, color)
        else:
            self.timeline.append((label, end, color))

    def confirm(self, track, height_mm, row):
        # Оценка по физике доступна только при воспроизведении. Контроллер использует углы.
        forces = track[:, 19:21]
        both = (forces.min(axis=1) > 0.005) & (height_mm > 20.0) & (track[:, 5] < 0.65)
        free = forces.max(axis=1) < 0.005
        ground = abs(height_mm) < 15.0
        for i, attempt in enumerate(self.attempts):
            if "lift" in attempt:
                begin, end = attempt["lift"]
                if end - begin >= 6:
                    held = np.flatnonzero(
                        np.convolve(both[begin:end].astype(int), np.ones(6), "valid") >= 6
                    )
                    if len(held):
                        attempt["held_tick"] = begin + int(held[0]) + 6
                        if i:
                            self.interesting["regrasp"] = attempt["held_tick"] - 1
            if "transfer" not in attempt:
                continue
            begin, end = attempt["transfer"]
            released = np.flatnonzero(free[begin:end])
            contact_lost = bool(begin >= 6 and both[begin - 6 : begin].all() and len(released))
            loss = bool(contact_lost and ground[end - 1])
            if "forced" in attempt and loss != row["provoked_loss"]:
                raise ValueError("Подтверждение падения расходится с физическим треком")
            if contact_lost:
                first = begin + int(released[0])
                attempt["free_tick"] = first + 1
                if "forced" in attempt:
                    # Пик команды может наступить после падения. Показываем раскрытие,
                    # пока фигурка ещё между пальцами.
                    start, stop = attempt["forced"]
                    if start < first:
                        self.interesting["open"] = min(stop - 1, start + (first - start) * 2 // 3)
                if loss:
                    near = np.flatnonzero(abs(height_mm[first:end]) < 2.0)
                    landed = first + int(
                        near[0] if len(near) else np.flatnonzero(ground[first:end])[0]
                    )
                    attempt["loss_tick"] = landed + 1
                    self.interesting["loss"] = landed
                    if first < landed:
                        attempt["fall_tick"] = (first + landed) // 2 + 1

    def pin_drop(self, samples):
        """Сохраняем три разных физических отсчёта при очень коротком падении."""
        for a in self.attempts:
            if "fall_tick" not in a or "forced" not in a:
                continue
            ticks = np.array([self.interesting["open"], a["fall_tick"] - 1, a["loss_tick"] - 1])
            if np.min(np.diff(ticks)) <= 0 or np.isin(ticks, samples).all():
                continue
            j = int(np.argmin(abs(samples - ticks[1])))
            # Подменяем три соседних номера только внутри фазы переноса.
            choices = []
            for i in range(max(1, j - 3), min(j + 2, len(samples) - 3)):
                if (
                    samples[i - 1] < ticks[0]
                    and samples[i + 3] > ticks[2]
                    and a["transfer"][0] <= samples[i]
                    and samples[i + 2] < a["transfer"][1] - 1
                ):
                    choices.append((np.sum((samples[i : i + 3] - ticks) ** 2), i))
            if choices:
                i = min(choices)[1]
                samples[i : i + 3] = ticks

    def label(self, stage, tick):
        """Этап движения и отдельный статус, подтверждённый на данном такте."""
        a = self.attempts[self.trials[stage]]
        phase = self.phases[stage]
        title = self.names[stage]
        note, color, accent = "", SUB, AQUA
        if phase == "scan":
            view = np.searchsorted(a["observation_ticks"], tick, side="right") + 1
            title = f"Поиск   {view} / {len(a['observation_ticks'])}"
            if a["number"] > 1:
                note = "Повторный поиск"
        elif phase == "close" and a["number"] > 1:
            title = "Повторный захват"
        if "forced" in a and a["forced"][0] <= tick < a["forced"][1]:
            title, accent = "Принудительное раскрытие", GOLD
        if tick + 1 >= a.get("loss_tick", np.inf):
            note, color = "Падение подтверждено", CORAL
        elif tick + 1 >= a.get("free_tick", np.inf):
            note, color = "Контакт потерян", GOLD
        elif phase in ("lift", "transfer", "lower") and tick + 1 >= a.get("held_tick", np.inf):
            note = "Повторный захват подтверждён" if a["number"] > 1 else "Захват подтверждён"
            color = AQUA
        elif phase in ("reopen", "to_scan", "scan_ready") and a["reason"] == "failed_lift":
            note, color = "Подъём не подтверждён", CORAL
        elif phase in ("reopen", "to_scan", "scan_ready") and a["reason"] == "lost_in_transfer":
            note, color = "Удержание не подтверждено", GOLD
        return f"Попытка {a['number']} из {len(self.attempts)}", title, accent, note, color


class Replay:
    """Каждый отсчёт берётся из измеренного состояния после шага PhysX."""

    def __init__(self, folder, run, index, rows):
        self.mode = run["args"]["mode"]
        self.controller = controller_name(self.mode, run["args"].get("checkpoint"))
        self.feedback = None
        self.hz = run["hz"]
        if self.hz != HZ or run.get("cell", CELL)["table_surface_z_m"] != TABLE:
            raise ValueError("Исходная частота или стол не совпадают с геометрией проекта")
        if index < 0 or index >= len(run["cases"]):
            raise ValueError(f"Индекс {index} вне серии")
        self.case = run["cases"][index]
        self.index = index
        self.uid = self.case["id"]
        self.goal = np.asarray(self.case["goal"])
        self.horizon = int(run.get("horizon", 0))
        self.rgb_sha256 = None
        self.key_frames = {}
        self.path = folder / (self.uid + ".npz")
        if self.path.parent != folder or not self.path.is_file():
            raise FileNotFoundError(f"Нужен сохранённый физический трек {self.path}")
        row = rows.get(self.uid, {})
        with np.load(self.path, allow_pickle=False) as data:
            self.search = np.array([], dtype=int)
            if "track" in data:
                self.track = data["track"]
                ends = np.array([len(self.track)]) if self.mode == "native" else data["ends"]
                validate_motion(self.track, data["commands"], ends)
                if self.mode == "feedback":
                    fb = Feedback(self.track, data, row, self.goal, run["args"].get("slip", False))
                    self.feedback = fb
                    self.search = fb.observations
                    self.ends, self.names, self.result = fb.ends, fb.names, fb.result
                    self.rgb_sha256 = [a["rgb_sha256"] for a in fb.attempts]
                    self.key_frames = [a["chosen_views"] for a in fb.attempts]
                elif self.mode == "scan":
                    self.search = ends
                    self.ends = ends[-1:]
                    self.names = ["Поиск"]
                    self.result = dict(outcome="scanned")
                elif self.mode == "native":
                    if self.horizon <= 0 or row["queries"] * self.horizon != len(self.track):
                        raise ValueError("Число прогнозов и длина трека различаются")
                    self.ends = ends
                    self.names = ["Базовая политика"]
                    self.result = score(self.track, self.goal)
                elif len(ends) != len(PHASES):
                    raise ValueError("Неизвестное разбиение на фазы захвата")
                else:
                    self.ends = ends
                    self.names = PHASES
                    self.result = score(self.track, self.goal)
                    if list(ends) != row["ends"]:
                        raise ValueError(f"Границы фаз не совпали с записью {self.uid}")
                    np.testing.assert_allclose(self.track[-1], row["after"], atol=1.0e-5)
                if self.mode != "scan":
                    if self.result["outcome"] != row["outcome"]:
                        raise ValueError(f"Итог и запись расходятся для {self.uid}")
                    for key in ("steps", "height_mm", "margin_mm", "distance_mm"):
                        if key in row and abs(self.result[key] - row[key]) > 0.001:
                            raise ValueError(f"Метрика {key} расходится для {self.uid}")
            elif row.get("outcome") == "reset_unstable":
                raise ValueError("Неустойчивое начальное положение. Траектория отсутствует")
            elif self.mode != "learned" or row.get("outcome") not in ("no_search", "unreachable"):
                raise ValueError("Нет данных измеренной траектории")
            if self.mode == "learned":
                scan = data["scan_track"]
                self.search = data["observations"]
                validate_motion(scan, data["scan_commands"], self.search)
                if row["search_steps"] != len(scan):
                    raise ValueError("Длина поиска не совпадает")
                pred = row["prediction"]
                self.rgb_sha256 = pred["rgb_sha256"]
                self.key_frames = {
                    k: pred["estimate"][k]
                    for k in ("frame", "goal_frame")
                    if k in pred.get("estimate", {})
                }
                if "track" not in data:
                    self.track = scan
                    self.ends = np.array([len(scan)])
                    self.names = ["Поиск"]
                    self.result = dict(outcome=row["outcome"], success=False, full=False)
                else:
                    np.testing.assert_allclose(row["keys"], pred["actions"], atol=1.0e-5)
                    manipulation = self.track
                    self.track = np.vstack([scan, manipulation])
                    self.ends = np.r_[len(scan), len(scan) + ends]
                    self.names = ["Поиск", *PHASES]
        self.xyz = vertices(self.track[:, 6:13])
        self.center = (self.xyz.min(1) + self.xyz.max(1)) / 2
        self.height = 1000.0 * (self.xyz[:, :, 2].min(1) - TABLE)
        self.distance = 1000.0 * np.linalg.norm(self.center[:, :2] - self.goal, axis=1)
        self.length = len(self.track)
        self.duration = self.length / self.hz
        self.detections = {}
        predictions = [d["prediction"] for d in row.get("decisions", [])]
        if self.mode == "learned":
            predictions = [row["prediction"]]
        for trial, pred in enumerate(predictions):
            obj = pred.get("estimate", {})
            if "yolo_bbox" not in obj:
                continue
            b = np.asarray(obj["yolo_bbox"], dtype=float)
            frame = obj["yolo_frame"]
            checked(b, (4,), "yolo_bbox")
            if not (
                0 <= frame < 9
                and 0.0 <= obj["yolo_conf"] <= 1.0
                and 0.0 <= b[0] < b[2] <= 640.0
                and 0.0 <= b[1] < b[3] <= 480.0
            ):
                raise ValueError("Некорректная детекция YOLO")
            tick = int(self.search[9 * trial + frame]) - 1
            self.detections[tick] = dict(
                xyxy=b.tolist(),
                confidence=obj["yolo_conf"],
                view=frame + 1,
                trial=trial + 1,
                retry=obj.get("yolo_retry", False),
            )
        if self.feedback:
            self.feedback.confirm(self.track, self.height, row)
        if self.result["outcome"] in ("no_search", "unreachable"):
            margin = np.min(
                np.asarray(CELL["goal_size_xy_m"]) / 2 - abs(self.xyz[-1, :, :2] - self.goal)
            )
            self.result.update(
                margin_mm=float(1000 * margin),
                height_mm=float(self.height.max()),
                distance_mm=float(self.distance[-1]),
            )

    def verify_observations(self, renderer):
        if self.rgb_sha256 is None:
            return
        scans = (
            self.feedback.attempts
            if self.feedback
            else [dict(number=1, observation_ticks=self.search, rgb_sha256=self.rgb_sha256)]
        )
        for scan in scans:
            actual = hashlib.sha256()
            for state in self.track[np.asarray(scan["observation_ticks"]) - 1]:
                actual.update(renderer.wrist(state[:6], state[6:13], self.goal))
            if actual.hexdigest() != scan["rgb_sha256"]:
                raise ValueError(f"Поиск {scan['number']} в {self.uid} не совпал с входом SmolVLA")

    def poster(self):
        if self.mode == "scan":
            return self.length // 2
        start = self.feedback.eval_from if self.feedback and self.feedback.recovered else 0
        return start + int(np.argmax(self.height[start:]))

    def stage(self, tick):
        return int(np.searchsorted(self.ends, tick, side="right"))

    def sequence(self, fps, speed):
        n = max(2, round(self.duration * fps / speed))
        samples = np.rint(np.linspace(0, self.length - 1, n)).astype(int)
        # При прореживании сохраняем точные моменты съёмки и окончания этапов,
        # если хватает кадров. Интерполяции между состояниями физики нет.
        if self.length > 1:
            keep = np.r_[self.search, self.ends] - 1
            if self.feedback:
                keep = np.r_[keep, np.array(list(self.feedback.interesting.values()), dtype=int)]
            for tick in np.unique(keep):
                i = round(tick * (n - 1) / (self.length - 1))
                if 0 < i < n - 1 and samples[i - 1] <= tick <= samples[i + 1]:
                    samples[i] = tick
            if self.feedback:
                self.feedback.pin_drop(samples)
        return samples

    def info(self):
        search_ticks = int(self.search[-1]) if self.search.size else 0
        extra = {}
        if self.feedback:
            fb = self.feedback
            search_ticks = sum(a["end"] - a["begin"] for a in fb.attempts)
            extra["feedback"] = dict(
                attempts=fb.attempts,
                intervention=fb.interventions,
                events=fb.events,
                eval_from=fb.eval_from,
                recovered=fb.recovered,
                returned=fb.returned,
                stress=fb.stress,
                indexing="begin/end/forced/intervention are zero-based half-open ranges",
            )
        return dict(
            id=self.uid,
            index=self.index,
            mode=self.mode,
            track_file=self.path.name,
            controller=self.controller,
            track_sha256=digest(self.path),
            search_ticks=search_ticks,
            phases=self.names,
            ends=self.ends.tolist(),
            hz=self.hz,
            ticks=self.length,
            simulated_sec=self.duration,
            score=self.result,
            observation_sha256=self.rgb_sha256,
            observation_ticks=self.search.tolist(),
            chosen_views=self.key_frames,
            **extra,
        )


@lru_cache(maxsize=96)
def font(size, style="semibold"):
    directory = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    names = {
        "regular": ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"),
        "semibold": ("seguisb.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"),
        "bold": ("segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"),
        "mono": ("consola.ttf", "DejaVuSansMono.ttf"),
    }
    for filename in names[style]:
        try:
            return ImageFont.truetype(
                str(directory / filename) if directory.exists() else filename, size
            )
        except OSError:
            pass
    raise RuntimeError("Требуется шрифт с кириллицей")


def write(draw, xy, text, size, color=INK, style="semibold", anchor="lm", width=None):
    while width and size > 12 and draw.textlength(text, font=font(size, style)) > width:
        size -= 1
    draw.text(xy, text, font=font(size, style), fill=color, anchor=anchor)


def decimal(value):
    return f"{value:.1f}".replace(".", ",").replace("-0,0", "0,0")


def camera_label(draw, x, title, subtitle="", color=SUB):
    n = draw.textlength(title, font=font(21))
    w = draw.textlength(subtitle, font=font(19, "regular")) + 23 if subtitle else 0
    draw.rounded_rectangle((x, 110, x + 28 + n + w, 151), radius=8, fill=BG)
    write(draw, (x + 14, 129), title, 21)
    if subtitle:
        draw.line((x + n + 25, 120, x + n + 25, 141), fill=DIM, width=1)
        write(draw, (x + n + 37, 129), subtitle, 19, color, "regular")


def plot_phase(draw, episode, tick, ended=False):
    if episode.feedback:
        timeline = episode.feedback.timeline
        phase = next(i for i, (_, end, _) in enumerate(timeline) if tick < end)
    else:
        timeline = zip(episode.names, episode.ends, [AQUA] * len(episode.names))
        phase = episode.stage(tick)
    x0 = 32.0
    for i, (name, end, accent) in enumerate(timeline):
        x1 = 32.0 + (SIZE[0] - 64.0) * end / episode.length
        x, stop = round(x0 + 2), round(x1 - 2)
        fill = accent if i <= phase else LINE
        draw.rounded_rectangle((x, 812, stop, 819), radius=3, fill=LINE)
        if i <= phase:
            width = stop - x
            if i == phase:
                width = min(
                    width, max(6, round((SIZE[0] - 64.0) * (tick + 1) / episode.length + 32 - x))
                )
            draw.rounded_rectangle((x, 812, x + width, 819), radius=3, fill=fill)
        color = accent if i == phase and not ended else (INK if i < phase else SUB)
        write(draw, ((x + stop) / 2, 854), name, 22, color, anchor="mm", width=stop - x - 4)
        x0 = x1


def card(draw, x, label, value, unit="", *, color=INK, limit=250):
    write(draw, (x, 710), label, 21, SUB, "regular")
    write(draw, (x, 759), value, 35, color, "semibold", width=limit)
    if unit:
        offset = draw.textlength(value, font=font(35))
        write(draw, (x + offset + 9, 764), unit, 22, SUB, "regular")


@lru_cache(maxsize=1)
def arm_icon():
    image = Image.new("RGB", (260, 220), BG)
    draw = ImageDraw.Draw(image)
    draw.line([(44, 156), (84, 48), (168, 24), (204, 76)], fill=AQUA, width=18)
    for x, y in ((44, 156), (84, 48), (168, 24)):
        draw.ellipse((x - 20, y - 20, x + 20, y + 20), fill=BG, outline=AQUA, width=11)
    draw.line((8, 184, 92, 184), fill=AQUA, width=16)
    draw.line([(176, 108), (180, 84), (220, 64), (240, 80)], fill=AQUA, width=12)
    return image.resize((65, 55), Image.Resampling.LANCZOS)


def header(draw, episode, speed, number, count):
    write(draw, (108, 46), "SO-101", 31, INK, "bold")
    write(draw, (233, 46), "/", 27, DIM, "regular")
    write(draw, (264, 46), episode.controller, 31, AQUA)
    title = "Обзор коврика" if episode.mode == "scan" else "Перенос на белый квадрат"
    stress = bool(episode.feedback and episode.feedback.stress)
    if episode.feedback:
        title = "Тест падения" if stress else "Контроль захвата"
    left = max(470.0, 300.0 + draw.textlength(episode.controller, font=font(31)))
    write(draw, (left, 46), title, 28, GOLD if stress else INK, width=953 - left)
    write(draw, (1108, 47), "Повтор траектории PhysX", 21, SUB, "regular", "mm")
    text = episode.uid
    if count > 1:
        text = f"{number}/{count}   {text}"
    write(draw, (1451, 48), text, 21, INK, "mono", "rm", width=208)
    draw.rounded_rectangle((1470, 26, 1568, 68), radius=9, fill=BRAND)
    write(draw, (1519, 46), f"×{speed:g}".replace(".", ","), 23, AQUA, anchor="mm")


def inspection(renderer, state, goal, xyz):
    """Диагностическая проекция. Скрываем только звенья, чтобы показать область контакта."""
    overhead = copy(renderer)
    overhead._meshes = [m for m in renderer._meshes if m[0] in ("world", "goal", "object")]
    half = np.asarray(CELL["goal_size_xy_m"]) / 2
    xy = xyz[:, :2]
    lo, hi = np.minimum(goal - half, xy.min(0)), np.maximum(goal + half, xy.max(0))
    center = (lo + hi) / 2
    # Дальняя камера над полем с узким углом зрения, геометрия в исходном масштабе.
    scale = min((PANEL[0] - 136) / (hi[0] - lo[0]), (PANEL[1] - 200) / (hi[1] - lo[1]))
    distance = 3.0
    overhead._top_pose = np.diag([1.0, -1.0, -1.0, 1.0])
    overhead._top_pose[:3, 3] = [*center, TABLE + distance]
    overhead._top = (*PANEL, distance * scale)
    view = Image.fromarray(overhead.preview(state[:6], state[6:13], goal, view="top"))
    # Метрика проекта использует вертикальную, а не перспективную проекцию оболочки.
    vertices2 = (
        (xy[ConvexHull(xy).vertices] - center) * [scale, -scale] + np.asarray(PANEL) / 2 - 0.5
    )
    line = [tuple(point * 3) for point in vertices2]
    line.append(line[0])
    ink_layer = Image.new("RGBA", tuple(3 * p for p in PANEL))
    ink = ImageDraw.Draw(ink_layer)
    ink.line(line, fill=BG, width=18, joint="curve")
    ink.line(line, fill=AQUA, width=10, joint="curve")
    ink_layer = ink_layer.resize(PANEL, Image.Resampling.LANCZOS)
    view.paste(ink_layer, mask=ink_layer)
    ink = ImageDraw.Draw(view)
    ink.rounded_rectangle((15, 511, 370, 553), radius=8, fill=BG)
    ink.line((30, 532, 65, 532), fill=AQUA, width=3)
    write(ink, (79, 531), "Проекция оболочки фигурки", 20, INK, "regular")
    ink.rounded_rectangle((534, 511, 744, 553), radius=8, fill=BG)
    write(ink, (639, 531), "Цель 80 × 80 мм", 20, INK, "regular", "mm")
    return view


def annotate_detector(draw, detect):
    """Рамка с соответствующего снимка обзора в исходных координатах запястья."""
    rect = tuple(
        np.round(np.asarray(detect["xyxy"]) * PANEL[0] / 640.0 + [808.0, 92.0, 808.0, 92.0]).astype(
            int
        )
    )
    x, y, r, b = rect
    draw.rectangle((x, y, r, b), outline=BG, width=6)
    draw.rectangle((x + 1, y + 1, r - 1, b - 1), outline=AQUA, width=3)
    caption = f"YOLO26s   {detect['confidence'] * 100:.1f} %".replace(".", ",")
    other = "повторная детекция" if detect["retry"] else "детекция"
    label = f"Кадр {detect['view']}  ·  {other}"
    y0 = 166 if b > 585 and y > 222 else 595
    draw.rounded_rectangle((824, y0, 1326, y0 + 49), radius=9, fill=BG)
    write(draw, (839, y0 + 23), caption, 21, AQUA, width=174)
    draw.line((1024, y0 + 11, 1024, y0 + 38), fill=DIM, width=1)
    write(draw, (1039, y0 + 23), label, 19, INK, "regular", width=272)


def compose(renderer, episode, tick, speed, number, count, *, final=False):
    state = episode.track[tick]
    q, pose = state[:6], state[6:13]
    side = Image.fromarray(renderer.preview(q, pose, episode.goal))
    right = (
        inspection(renderer, state, episode.goal, episode.xyz[tick])
        if final
        else Image.fromarray(renderer.wrist(q, pose, episode.goal))
    )
    canvas = Image.new("RGB", SIZE, BG)
    canvas.paste(arm_icon(), (28, 23))
    for x, view in ((32, side), (808, right)):
        if view.width * 3 != view.height * 4:
            raise ValueError("Ожидаются камеры с соотношением сторон 4:3")
        canvas.paste(view.resize(PANEL, Image.Resampling.BILINEAR), (x, 92))
    draw = ImageDraw.Draw(canvas)
    header(draw, episode, speed, number, count)
    stage = episode.stage(tick)
    if episode.feedback:
        label, title, accent, note, color = episode.feedback.label(stage, tick)
        if final and episode.feedback.recovered:
            note, color = "Укладка со второй попытки", AQUA
        camera_label(draw, 48, "Вид сбоку", note, color)
    else:
        camera_label(draw, 48, "Вид сбоку")
    if final:
        camera_label(draw, 824, "Поле сверху", "рука скрыта")
    elif tick in episode.detections:
        box = episode.detections[tick]
        x, y, r, b = box["xyxy"]
        if y > 53 or x > 254:
            camera_label(draw, 824, "Камера на запястье")
        else:
            camera_label(draw, 1304, "Камера на запястье")
        annotate_detector(draw, box)
    else:
        camera_label(draw, 824, "Камера на запястье")
    for x in (438, 700, 977, 1243):
        draw.line((x, 701, x, 779), fill=LINE, width=2)
    if final:
        metrics = episode.result
        accent = AQUA if metrics["full"] else (GOLD if metrics["success"] else CORAL)
        label = f"Итог · попытка {len(episode.feedback.attempts)}" if episode.feedback else "Итог"
        card(draw, 32, label, STATUS[metrics["outcome"]], color=accent, limit=390)
        card(draw, 468, "Высота подъёма", decimal(metrics["height_mm"]), "мм")
        card(draw, 734, "Смещение центров", decimal(metrics["distance_mm"]), "мм")
        margin = metrics["margin_mm"]
        card(
            draw,
            1010,
            "Запас до края" if margin >= 0 else "Выход за край",
            decimal(abs(margin)),
            "мм",
            color=accent,
        )
        card(draw, 1278, "Время в симуляции", decimal(episode.duration), "с")
    else:
        if not episode.feedback:
            title = episode.names[stage]
            accent, label = AQUA, f"Этап {stage + 1} из {len(episode.names)}"
            if stage == 0 and episode.search.size:
                station = int(np.searchsorted(episode.search, tick, side="right") + 1)
                title += f"   {station} / {len(episode.search)}"
            elif episode.mode == "native":
                title = (
                    f"Прогноз {tick // episode.horizon + 1} / {episode.length // episode.horizon}"
                )
        card(draw, 32, label, title, color=accent, limit=389)
        card(draw, 468, "Высота над столом", decimal(episode.height[tick]), "мм")
        card(draw, 734, "До центра цели", decimal(episode.distance[tick]), "мм")
        contact = int((state[19:21] > 0.005).sum())
        color = (SUB, GOLD, AQUA)[contact]
        card(draw, 1010, "Контакт пальцев", f"{contact} / 2", color=color)
        for j, force in enumerate(state[19:21]):
            x = 1121 + j * 22
            draw.ellipse((x, 753, x + 13, 766), fill=(color if force > 0.005 else LINE))
        card(
            draw,
            1278,
            "Время в симуляции",
            decimal((tick + 1) / episode.hz) + " / " + decimal(episode.duration),
            "с",
        )
    plot_phase(draw, episode, tick, final)
    return canvas


def verify_video(path, frames, fps):
    with av.open(str(path)) as video:
        stream = video.streams.video[0]
        stream.codec_context.thread_count = 1
        if (
            stream.codec_context.name != "h264"
            or stream.pix_fmt != "yuv420p"
            or (stream.width, stream.height) != SIZE
            or stream.average_rate != fps
        ):
            raise ValueError("Формат видео отличается от запрошенного")
        i = 0
        for frame in video.decode(stream):
            if frame.pts is None or abs(float(frame.pts * frame.time_base) - i / fps) > 1.0e-4:
                raise ValueError(f"Нарушены временные метки кадра {i}")
            i += 1
        if i != frames:
            raise ValueError(f"Ожидалось {frames} кадров, прочитано {i}")
        return dict(
            video=path.name,
            width=stream.width,
            height=stream.height,
            frames=i,
            fps=fps,
            seconds=i / fps,
            codec="h264",
            pixel_format=stream.pix_fmt,
            sha256=digest(path),
        )


def record(renderer, episodes, directory, args):
    partial = directory / "replay.writing.mp4"
    result = directory / "replay.mp4"
    options = {"movflags": "+faststart"}
    with av.open(str(partial), mode="w", options=options) as mux:
        stream = mux.add_stream("libx264", rate=args.fps)
        stream.width, stream.height = SIZE
        stream.pix_fmt = "yuv420p"
        stream.codec_context.thread_count = 1
        stream.options = {
            "crf": "17",
            "preset": "veryfast",
            "tune": "zerolatency",
            "x264-params": "threads=1:lookahead-threads=1",
        }
        serial = 0

        def push(image):
            nonlocal serial
            frame = av.VideoFrame.from_image(image)
            frame.pts = serial
            frame.time_base = Fraction(1, args.fps)
            for packet in stream.encode(frame):
                mux.mux(packet)
            serial += 1

        scenes = []
        for number, episode in enumerate(episodes, start=1):
            budget = guard()
            print("RENDER", episode.uid, number, len(episodes), budget, flush=True)
            episode.verify_observations(renderer)
            stage = dict(episode.info(), frame_start=serial)
            samples = episode.sequence(args.fps, args.speed)
            sample_for_poster = int(np.argmin(abs(samples - episode.poster())))
            if episode.mode == "scan":
                sample_for_poster = len(samples) // 2
            stage["sample_ticks"] = []
            stage["detections"] = []
            shown = set()
            for i, tick in enumerate(samples):
                if i and i % 40 == 0:
                    print("FRAMES", i, len(samples), guard(), flush=True)
                image = compose(renderer, episode, int(tick), args.speed, number, len(episodes))
                repeated = 1
                if int(tick) in episode.detections and int(tick) not in shown:
                    shown.add(int(tick))
                    det = episode.detections[int(tick)]
                    repeated += int(round(args.highlight * args.fps))
                    stage["detections"].append(
                        dict(tick=int(tick) + 1, frame=serial, frames=repeated, **det)
                    )
                    image.save(directory / f"{number:02d}-yolo-{det['trial']}.png")
                if i == sample_for_poster:
                    image.save(directory / f"{number:02d}-poster.png")
                    stage["poster_frame"] = serial
                for _ in range(repeated):
                    stage["sample_ticks"].append(int(tick) + 1)
                    push(image)
            stage["summary_start"] = serial
            if episode.mode != "scan" and args.hold:
                image = compose(
                    renderer,
                    episode,
                    episode.length - 1,
                    args.speed,
                    number,
                    len(episodes),
                    final=True,
                )
                image.save(directory / f"{number:02d}-final.png")
                for _ in range(round(args.hold * args.fps)):
                    push(image)
            stage["frame_end_exclusive"] = serial
            scenes.append(stage)
        for packet in stream.encode():
            mux.mux(packet)
    partial.replace(result)
    return verify_video(result, serial, args.fps), scenes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run", required=True, help="Имя или путь к серии внутри outputs/rabbit-sim-v4"
    )
    which = parser.add_mutually_exclusive_group()
    which.add_argument("--index", type=int, help="Индекс в массиве cases, начиная с нуля")
    which.add_argument(
        "--indices", type=int, nargs="+", help="Последовательность индексов для одного ролика"
    )
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument(
        "--speed", type=float, default=1.0, help="Ускорение относительно времени симуляции"
    )
    parser.add_argument("--hold", type=float, default=2.5, help="Длительность итогового кадра, с")
    parser.add_argument(
        "--highlight", type=float, default=0.85, help="Дополнительный показ кадра YOLO в секундах"
    )
    parser.add_argument("--name", help="Имя новой папки внутри outputs/rabbit-sim-v4-video")
    parser.add_argument("--check-only", action="store_true", help="Сверить треки без рендера")
    parser.add_argument(
        "--stills-only", action="store_true", help="Только два проверочных кадра за эпизод"
    )
    args = parser.parse_args()
    indices = args.indices if args.indices is not None else [args.index or 0]
    if (
        not 1 <= args.fps <= HZ
        or not 0.1 <= args.speed <= 12
        or not 0 <= args.hold <= 30
        or not 0 <= args.highlight <= 10
    ):
        parser.error("Ожидается fps 1..30, speed 0.1..12 и hold до 30 секунд")
    if args.stills_only and args.check_only:
        parser.error("Выберите одну проверку")
    folder = Path(args.run)
    folder = (folder if folder.is_dir() else RUNS / folder).resolve()
    if folder.parent != RUNS.resolve():
        parser.error("Укажите каталог физического прогона в outputs/rabbit-sim-v4")
    run = read(folder / "run.json")
    if run["hash"] != fingerprint(run["cases"]):
        raise ValueError("Контрольная сумма условий не совпадает")
    if any(i < 0 or i >= len(run["cases"]) for i in indices):
        parser.error(f"Для этой серии доступны индексы 0..{len(run['cases']) - 1}")
    policy = None
    if run["args"]["mode"] in ("learned", "feedback"):
        policy = read(folder / "policy.json")
        if policy["checkpoint"] != run["args"]["checkpoint"]:
            raise ValueError("Контрольная точка политики не совпадает с записью прогона")
    rows = {}
    if run["args"]["mode"] != "scan":
        wanted = {run["cases"][i]["id"] for i in indices}
        with (folder / "episodes.jsonl").open(encoding="utf8") as f:
            for line in f:
                row = json.loads(line)
                if row["id"] in wanted:
                    rows[row["id"]] = row
                    wanted.remove(row["id"])
                    if not wanted:
                        break
        if wanted:
            raise ValueError(f"В журнале нет готовых эпизодов {sorted(wanted)}")
    episodes = [Replay(folder, run, i, rows) for i in indices]
    if args.check_only:
        for episode in episodes:
            print("CHECKED", episode.uid, episode.mode, episode.length, episode.result)
        return
    name = args.name or (folder.name + "-" + "-".join(map(str, indices)))
    directory = (VIDEOS / name).resolve()
    if not name or directory.parent != VIDEOS.resolve():
        parser.error("Имя каталога результатов должно быть простым именем в папке видео")
    directory.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    renderer = Renderer(SO101Kinematics(), run["setup"], fast=True, cache_views=0)
    if args.stills_only:
        for number, ep in enumerate(episodes, start=1):
            guard()
            ep.verify_observations(renderer)
            f = ep.poster()
            for tick, det in ep.detections.items():
                compose(renderer, ep, tick, args.speed, number, len(episodes)).save(
                    directory / f"{number:02d}-yolo-{det['trial']}.png"
                )
            compose(renderer, ep, f, args.speed, number, len(episodes)).save(
                directory / f"{number:02d}-poster.png"
            )
            if ep.feedback:
                for key, tick in ep.feedback.interesting.items():
                    compose(renderer, ep, tick, args.speed, number, len(episodes)).save(
                        directory / f"{number:02d}-{key}.png"
                    )
            if ep.mode != "scan":
                compose(
                    renderer, ep, ep.length - 1, args.speed, number, len(episodes), final=True
                ).save(directory / f"{number:02d}-final.png")
        print("STILLS", directory)
        return
    info, scenes = record(renderer, episodes, directory, args)
    report = dict(
        source=folder.name,
        speed=args.speed,
        highlight_seconds=args.highlight,
        playback=info,
        episodes=scenes,
        checkpoint=policy["checkpoint"] if policy else None,
        checkpoint_sha256=policy["sha256"] if policy else None,
        indexing="ticks and ends start at 1; video frames, cases and chosen views start at 0",
        script_sha256=digest(Path(__file__)),
        renderer_sha256=digest(ROOT / "src/simv4_render.py"),
        original_run_sha256=digest(folder / "run.json"),
        render_seconds=perf_counter() - started,
        summary_view="top-down diagnostic; robot hidden; orthographic collision hull",
        observation="Measured PhysX poses. CPU re-render. No camera input to the controller during replay.",
    )
    (directory / "manifest.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    print("VERIFIED", directory, json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
