"""Двухракурсный повтор адаптивной серии по фактическому треку PhysX. Без запуска политики."""

from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import simv4_online_video as online
import simv4_video as v
from src.simv4_appearance import Appearance, PerturbedRenderer, sample
from src.simv4_cases import CELL, SETUP, HZ, TABLE, vertices
from src.simv4_wrist import stations
import numpy as np
from scipy.spatial.transform import Rotation

# Зарезервированы два разных пространства имён для визуальных кадров,
# никогда не запрашивавшихся политикой. Станции используют 0..N-1.
MOVEMENT = 1 << 40
DROP = 2 << 40


@dataclass(frozen=True)
class Clock:
    """Треки и кадры видео имеют индексы с нуля. Номера измеренных тактов начинаются с 1."""

    stations: dict
    length: int

    @classmethod
    def make(cls, observations, length):
        times = np.asarray(observations)
        if (
            times.ndim != 1
            or len(times) > length
            or length >= MOVEMENT
            or length < 0
            or (
                len(times)
                and (
                    not np.issubdtype(times.dtype, np.integer)
                    or times[0] < 1
                    or times[-1] > length
                    or np.any(times[1:] <= times[:-1])
                )
            )
        ):
            raise ValueError("Неверные отметки съёмки")
        return cls({int(t) - 1: i for i, t in enumerate(times)}, length)

    def motion(self, tick):
        if not isinstance(tick, (int, np.integer)) or not 0 <= tick < self.length:
            raise ValueError("Такт движения вне записи")
        return self.stations.get(int(tick), MOVEMENT + int(tick))

    @staticmethod
    def drop(tick):
        if not isinstance(tick, (int, np.integer)) or not 0 <= tick < MOVEMENT:
            raise ValueError("Такт сброса вне записи")
        return DROP + int(tick)


def hash_images(frames):
    h = hashlib.sha256()
    for _, image in frames:
        h.update(image)
    return h.hexdigest()


def condition_text(conditions):
    if not conditions or conditions.get("mode") == "clean":
        return "Штатная камера"
    label = {
        "light": "Освещение",
        "noise": "Шум",
        "translate": "Сдвиг камеры",
        "rotate": "Наклон камеры",
        "camera": "Положение камеры",
        "combined": "Свет, шум и камера",
    }[conditions["mode"]]
    strength = "слабые изменения" if conditions["level"] == "mild" else "заметные изменения"
    return f"{label} · {strength}"


def describe_scans(ep):
    """Данные обработки относятся к моменту ответа, не к более раннему кадру детекции."""
    for scan, decision in zip(ep.feedback.scans, ep.row["decisions"], strict=True):
        for query, logged in zip(scan["queries"], decision["observations"], strict=True):
            reply = logged["response"]
            query["selfcal"] = reply.get("selfcal")
            query["processed_sha256"] = reply.get("processed_sha256")
            query["balance_ms"] = reply.get("balance_ms")
        if decision["prediction"] != decision["observations"][-1]["response"]:
            raise ValueError("Прогноз принятого ракурса отличается от журнала запросов")


def calibration_at(feedback, tick):
    """Последняя завершённая оценка только внутри текущей попытки."""
    for scan in reversed(feedback.scans):
        if scan["begin"] <= tick:
            for q in reversed(scan["queries"]):
                if q["tick"] <= tick + 1:
                    diag = q["selfcal"]
                    return diag if diag and diag.get("applied") else None
            return None
    return None


class Drop:
    def __init__(self, pose, track, home):
        v.checked(pose, (7,), "pose")
        v.checked(track, (len(track), 21), "drop")
        v.checked(home, (6,), "home")
        if not 1 <= len(track) <= 75 * HZ:
            raise ValueError("Нет корректной записи начального падения")
        initial = np.r_[home, pose, np.zeros(8)]
        self.track = np.vstack((initial, track))
        if np.max(abs(np.linalg.norm(self.track[:, 9:13], axis=1) - 1)) > 0.001:
            raise ValueError("Некорректное вращение при сбросе")
        xyz = vertices(self.track[:, 6:13])
        self.height = (xyz[:, :, 2].min(1) - TABLE) * 1000.0
        xy = (xyz.min(1) + xyz.max(1))[:, :2] / 2
        self.drift = np.linalg.norm(xy - xy[0], axis=1) * 1000.0
        r = Rotation.from_quat(np.roll(self.track[:, 9:13], -1, axis=1))
        self.angle = np.degrees((r * r[0].inv()).magnitude())
        active = (abs(self.height) >= 8.0) | (np.linalg.norm(self.track[:, 13:16], axis=1) >= 0.025)
        active |= np.linalg.norm(self.track[:, 16:19], axis=1) >= 0.5
        self.last = len(track)
        self.still = int(np.max(np.flatnonzero(active), initial=0)) + 1

    def sequence(self, fps):
        start = np.zeros(max(1, round(0.4 * fps)), dtype=int)
        # Каждый такт падения показываем, чтобы сохранить первый контакт.
        stop = min(self.still, self.last)
        moving = np.arange(1, stop + 1)
        rest = np.rint(np.linspace(stop, self.last, max(2, round(0.4 * fps)) + 1)[1:]).astype(int)
        return np.r_[start, moving, rest]

    def info(self):
        return dict(
            recorded=self.last,
            still_tick=self.still if self.still <= self.last else None,
            clearance_mm=float(self.height[0]),
            max_turn_deg=float(self.angle.max()),
            shift_mm=float(self.drift[-1]),
            measured_end=self.track[-1].tolist(),
        )


def load_drop(folder, policy, row, uid):
    path = folder / "drops" / (uid + ".npz")
    if not path.exists() and not row.get("drop_sha256"):
        return None
    if path.parent != folder / "drops" or not path.is_file():
        raise ValueError("Пропущена запись падения")
    sha = v.digest(path)
    if row.get("drop_sha256", sha) != sha:
        raise ValueError("Нарушен хеш падения")
    with np.load(path, allow_pickle=False) as pack:
        drop = Drop(pack["pose"], pack["track"], np.asarray(policy["views"][0]))
    if "drop_steps" in row and row["drop_steps"] != drop.last:
        raise ValueError("Нарушена длина сброса")
    drop.sha256 = sha
    return drop


class Adaptive:
    def __init__(self, folder, run, policy, index, row):
        self.row, self.index = row, index
        self.case = case = run["cases"][index]
        self.uid = case["id"]
        self.goal = np.asarray(case["goal"])
        if self.uid != row["id"] or Path(self.uid).name != self.uid:
            raise ValueError("Несогласованное имя эпизода")
        self.conditions = row["conditions"]
        if self.conditions:
            Appearance.from_dict(self.conditions)
        opts = run["args"]
        if "effect" in opts:
            params = (
                {}
                if opts["effect"] == "clean"
                else sample(case["seed"], opts["level"], opts["effect"]).as_dict()
            )
            if self.conditions != params:
                raise ValueError("Параметры камеры расходятся с записью серии")
        self.drop = load_drop(folder, policy, row, self.uid)
        if "quaternion_wxyz" in case and self.drop is None:
            raise ValueError("Отсутствует трек начального падения")
        if self.drop:
            np.testing.assert_array_equal(self.drop.track[-1], row["initial"])
            if "quaternion_wxyz" in case:
                from simv4_tumble_audit import audit_drop

                audit_drop(case, row, self.drop.track[0, 6:13], self.drop.track[1:])
        self.controller = v.controller_name("feedback", policy["checkpoint"])
        self.ep = None
        self.clock = Clock.make([], 0)
        if row["outcome"] in ("reset_unstable", "reset_outside"):
            if not self.drop or row.get("scans", 0):
                raise ValueError("Нет траектории исходного сброса")
            file = folder / (self.uid + ".npz")
            if row.get("track_sha256") and v.digest(file) != row["track_sha256"]:
                raise ValueError("Нарушен хеш сброса")
            with np.load(file, allow_pickle=False) as pack:
                np.testing.assert_array_equal(pack["reset"], self.drop.track[-1])
            return
        self.ep = ep = online.OnlineReplay(folder, run, index, row)
        self.clock = Clock.make(ep.search, ep.length)
        describe_scans(ep)

    def info(self):
        info = (
            self.ep.info()
            if self.ep
            else dict(id=self.uid, index=self.index, score={"outcome": self.row["outcome"]})
        )
        info.update(
            conditions=self.conditions,
            observation_frame_ids=list(self.clock.stations.values()),
            drop=dict(self.drop.info(), sha256=self.drop.sha256) if self.drop else None,
        )
        return info


class Selected(online.Selected):
    def __init__(self, folder, run, policy, indices):
        super().__init__(folder, run, indices)
        self.policy = policy

    def __iter__(self):
        with self.path.open("rb") as stream:
            for i in self.indices:
                stream.seek(self.positions[i])
                yield Adaptive(self.folder, self.run, self.policy, i, json.loads(stream.readline()))


class Cameras:
    """Боковой вид всегда номинальный. Кадр с запястья привязан к номеру измерения."""

    def __init__(self, base, scene):
        self.base = base
        self.scene = scene
        self.sensor = PerturbedRenderer(base, scene.conditions) if scene.conditions else None
        self.verified = {}

    def _image(self, q, pose, goal, index):
        if self.sensor is None:
            return self.base.wrist(q, pose, goal)
        return self.sensor.wrist(q, pose, goal, frame_id=index)

    def frame(self, tick, *, drop=False):
        clock = self.scene.clock
        fid = clock.drop(tick) if drop else clock.motion(tick)

        def wrist(q, pose, goal):
            rgb = self._image(q, pose, goal, fid)
            if not drop and tick in clock.stations:
                if self.verified.get(fid) != hashlib.sha256(rgb).hexdigest():
                    raise ValueError("Кадр станции изменился между сверкой и монтажом")
            return rgb

        return SimpleNamespace(preview=self.base.preview, wrist=wrist)

    def verify(self):
        ep = self.scene.ep
        if ep is None:
            return
        self.verified.clear()
        checked = {}
        for scan in ep.feedback.scans:
            queries = {item["count"]: item for item in scan["queries"]}
            local = []
            for i, instant in enumerate(scan["observation_ticks"], 1):
                tick = instant - 1
                fid = self.scene.clock.motion(tick)
                if fid != len(checked):
                    raise ValueError("Нарушена сквозная нумерация снимков")
                state = ep.track[tick]
                rgb = self._image(state[:6], state[6:13], ep.goal, fid)
                checked[fid] = hashlib.sha256(rgb).hexdigest()
                local.append((state[:6], rgb))
                if i in queries:
                    logged = queries[i]
                    if hash_images(local) != logged["rgb_sha256"]:
                        raise ValueError(
                            f"Не совпали исходные RGB {ep.uid}, поиск {scan['number']}, станция {i}"
                        )
                    if logged["processed_sha256"]:
                        from src.simv4_balance import apply

                        if hash_images(apply(local)) != logged["processed_sha256"]:
                            raise ValueError(
                                f"Не совпали скорректированные RGB {ep.uid}, станция {i}"
                            )
            if len(local) not in queries:
                raise ValueError("Нет хеша полного обзора")
        if len(checked) != len(ep.search):
            raise ValueError("Пропущена часть снимков")
        self.verified = checked


def badge(draw, scene, tick=None):
    """Подпись над нижним полем бокового вида. Не перекрывает изображение на запястье."""
    left = condition_text(scene.conditions)
    note = None
    if tick is not None:
        d = calibration_at(scene.ep.feedback, tick)
        if d:
            note = "Автокалибровка"
            if "shift_mm" in d and "rotation_deg" in d:
                mm, deg = v.decimal(d["shift_mm"]), v.decimal(d["rotation_deg"])
                note += f"   {mm} мм · {deg}°"
    width = 28 + draw.textlength(left, font=v.font(19, "regular"))
    if note:
        width += 26 + draw.textlength(note, font=v.font(19))
    if width > 727:
        left = {"mild": "Малые изменения", "strong": "Сильные изменения"}.get(
            scene.conditions.get("level"), left
        )
        width = (
            54
            + draw.textlength(left, font=v.font(19, "regular"))
            + draw.textlength(note, font=v.font(19))
        )
    draw.rounded_rectangle((48, 604, 48 + width, 646), radius=8, fill=v.BG)
    v.write(draw, (62, 624), left, 19, v.INK, "regular")
    if note:
        x = 75 + draw.textlength(left, font=v.font(19, "regular"))
        draw.line((x, 615, x, 635), fill=v.DIM, width=1)
        v.write(draw, (x + 13, 624), note, 19, v.AQUA)


def compose_motion(camera, scene, tick, args, number, total, final=False):
    ep = scene.ep
    view = camera.base if final else camera.frame(tick)
    image = v.compose(view, ep, tick, args.speed, number, total, final=final)
    draw = v.ImageDraw.Draw(image)
    badge(draw, scene, tick)
    if not final and tick in scene.clock.stations and tick not in ep.detections:
        index = scene.clock.stations[tick]
        v.camera_label(draw, 824, "Камера на запястье", f"Снимок {index + 1}", v.AQUA)
    return image


def compose_drop(camera, scene, tick, args, number, total):
    drop = scene.drop
    state = drop.track[tick]
    view = camera.frame(tick, drop=True)
    canvas = v.Image.new("RGB", v.SIZE, v.BG)
    canvas.paste(v.arm_icon(), (28, 23))
    for x, render in ((32, view.preview), (808, view.wrist)):
        pixels = render(state[:6], state[6:13], scene.goal)
        img = v.Image.fromarray(pixels).resize(v.PANEL, v.Image.Resampling.BILINEAR)
        canvas.paste(img, (x, 92))
    draw = v.ImageDraw.Draw(canvas)
    v.write(draw, (108, 46), "SO-101", 31, v.INK, "bold")
    v.write(draw, (233, 46), "/", 27, v.DIM, "regular")
    v.write(draw, (264, 46), scene.controller, 31, v.AQUA, width=345)
    v.write(draw, (627, 46), "Сброс перед поиском", 27, v.GOLD, width=320)
    v.write(draw, (1108, 47), "Повтор траектории PhysX", 21, v.SUB, "regular", "mm")
    v.write(draw, (1451, 48), f"{number}/{total}   {scene.uid}", 21, v.INK, "mono", "rm", width=208)
    active = tick > 0 and tick < drop.still
    speed = (
        f"×{args.fps / HZ:.2g}".replace(".", ",") if active else ("Старт" if not tick else "Покой")
    )
    draw.rounded_rectangle((1470, 26, 1568, 68), radius=9, fill=v.BRAND)
    v.write(draw, (1519, 46), speed, 22, v.GOLD, anchor="mm", width=88)
    v.camera_label(draw, 48, "Вид сбоку", "Заданная поза" if not tick else "Шаги физики")
    v.camera_label(draw, 824, "Камера на запястье", "До начала поиска")
    badge(draw, scene)
    for x in (438, 700, 977, 1243):
        draw.line((x, 701, x, 779), fill=v.LINE, width=2)
    title = "Исходная поза" if not tick else ("Сброс и отскок" if active else "На коврике")
    color = v.GOLD
    if tick == drop.last and scene.ep is None:
        title = (
            "За пределами коврика"
            if scene.row["outcome"] == "reset_outside"
            else "Нет устойчивой позы"
        )
        color = v.CORAL
    v.card(draw, 32, "До включения политики", title, color=color, limit=387)
    v.card(draw, 468, "Высота над столом", v.decimal(max(drop.height[tick], 0)), "мм")
    v.card(draw, 734, "Сдвиг центра", v.decimal(drop.drift[tick]), "мм")
    v.card(draw, 1010, "Поворот", v.decimal(drop.angle[tick]) + "°")
    v.card(draw, 1278, "Время после сброса", str(round(tick / HZ * 1000.0)), "мс")
    v.write(draw, (32, 844), "Высота, мм", 21, v.SUB, "regular")
    x = np.linspace(218, 1550, drop.last + 1)
    z = 872.0 - np.maximum(drop.height, 0.0) / max(float(drop.height.max()), 1.0) * 60.0
    points = list(zip(x.tolist(), z.tolist()))
    draw.line((218, 872, 1550, 872), fill=v.LINE, width=1)
    draw.line(points, fill=v.LINE, width=3)
    if tick:
        draw.line(points[: tick + 1], fill=v.GOLD, width=3, joint="curve")
    a, b = points[tick]
    draw.ellipse((a - 6, b - 6, a + 6, b + 6), fill=v.GOLD)
    return canvas


def schedule(scene, args, serial=0):
    """Все привязки к выходному файлу строятся до запуска кодировщика."""
    stage = dict(
        deepcopy(scene.info()), episode_start=serial, drop_ticks=[], sample_ticks=[], detections=[]
    )
    if scene.drop:
        intro = scene.drop.sequence(args.fps)
        stage["drop_ticks"] = intro.tolist()
        serial += len(intro)
    stage["frame_start"] = serial
    ep = scene.ep
    if ep:
        samples = ep.sequence(args.fps, args.speed)
        if not set(scene.clock.stations).issubset(samples):
            raise ValueError("Пропущены снимки обзора")
        poster = int(np.argmin(abs(samples - ep.poster())))
        shown = set()
        for i, instant in enumerate(samples):
            t = int(instant)
            count = 1
            if t in ep.detections and t not in shown:
                shown.add(t)
                count += round(args.highlight * args.fps)
                stage["detections"].append(
                    dict(tick=t + 1, frame=serial, frames=count, **ep.detections[t])
                )
            if i == poster:
                stage["poster_frame"] = serial
            stage["sample_ticks"].extend([t + 1] * count)
            serial += count
        if shown != set(ep.detections):
            raise ValueError("Пропущен результат детектора")
        online.attach_times(stage)
    stage["summary_start"] = serial
    stage["frame_end_exclusive"] = serial + round(args.hold * args.fps)
    return stage


def stills(camera, scene, args, folder, number, total):
    def save(image, label):
        image.save(folder / f"{number:02d}-{label}.png")

    if scene.drop:
        drop = scene.drop
        for tag, tick in (
            ("start", 0),
            ("turn", int(np.argmax(drop.angle))),
            ("landed", drop.last),
        ):
            save(compose_drop(camera, scene, tick, args, number, total), tag)
    if scene.ep:
        ep = scene.ep
        frames = dict(ep.feedback.interesting, poster=ep.poster(), final=ep.length - 1)
        frames.update({f"yolo-{d['trial']}": t for t, d in ep.detections.items()})
        for key, tick in frames.items():
            save(
                compose_motion(camera, scene, tick, args, number, total, final=key == "final"), key
            )


def render(base, scenes, args, folder):
    temp, out = folder / "replay.writing.mp4", folder / "replay.mp4"
    serial = 0
    stages = []
    with v.av.open(str(temp), "w", options={"movflags": "+faststart"}) as mux:
        encoder = mux.add_stream("libx264", rate=args.fps)
        encoder.width, encoder.height = v.SIZE
        encoder.pix_fmt = "yuv420p"
        encoder.codec_context.thread_count = 1
        encoder.options = {
            "crf": "17",
            "preset": "veryfast",
            "tune": "zerolatency",
            "x264-params": "threads=1:lookahead-threads=1",
        }

        def emit(image):
            nonlocal serial
            frame = v.av.VideoFrame.from_image(image)
            frame.pts = serial
            frame.time_base = Fraction(1, args.fps)
            for packet in encoder.encode(frame):
                mux.mux(packet)
            serial += 1

        for number, scene in enumerate(scenes, 1):
            print("RENDER", number, scene.uid, v.guard(), flush=True)
            cam = Cameras(base, scene)
            cam.verify()
            stage = schedule(scene, args, serial)
            stage["station_rgb_sha256"] = [cam.verified[i] for i in range(len(cam.verified))]
            stages.append(stage)
            last = None
            for tick in stage["drop_ticks"]:
                if last != tick:
                    image = compose_drop(cam, scene, tick, args, number, len(scenes))
                    if tick == 0 or tick == scene.drop.last:
                        tag = "start" if not tick else "landed"
                        image.save(folder / f"{number:02d}-{tag}.png")
                last = tick
                emit(image)
            if serial != stage["frame_start"]:
                raise ValueError("Ошибочная длительность сброса")
            detections = {d["frame"]: d["trial"] for d in stage["detections"]}
            last = None
            for i, instant in enumerate(stage["sample_ticks"]):
                if not i % 40:
                    print("FRAME", number, i, len(stage["sample_ticks"]), v.guard(), flush=True)
                if instant != last:
                    image = compose_motion(cam, scene, instant - 1, args, number, len(scenes))
                if serial in detections:
                    image.save(folder / f"{number:02d}-yolo-{detections[serial]}.png")
                if serial == stage["poster_frame"]:
                    image.save(folder / f"{number:02d}-poster.png")
                last = instant
                emit(image)
            if serial != stage["summary_start"]:
                raise ValueError("Ошибочная длительность повтора")
            if scene.ep:
                image = compose_motion(
                    cam, scene, scene.ep.length - 1, args, number, len(scenes), final=True
                )
            image.save(folder / f"{number:02d}-final.png")
            for _ in range(stage["frame_end_exclusive"] - serial):
                emit(image)
            del cam, image
        for packet in encoder.encode():
            mux.mux(packet)
    temp.replace(out)
    return v.verify_video(out, serial, args.fps), stages


def source(name, indices):
    folder = (v.RUNS / name).resolve()
    if folder.parent != v.RUNS.resolve():
        raise ValueError("Нужно имя прогона внутри каталога симуляций")
    run, policy, result = [v.read(folder / f) for f in ("run.json", "policy.json", "result.json")]
    if (
        run.get("schema") != "adaptive-1"
        or run["hz"] != HZ
        or run["cell"] != CELL
        or run["setup"] != SETUP
        or v.fingerprint(run["cases"]) != run["hash"]
        or run["args"]["checkpoint"] != policy["checkpoint"]
        or run["args"]["engine"] != policy["engine"]
        or result["rows_sha256"] != v.digest(folder / "episodes.jsonl")
    ):
        raise ValueError("Повреждён или несовместим исходный прогон")
    expected = run["files"]["outputs/rabbit-sim-v4/" + policy["checkpoint"] + "/best.safetensors"]
    if expected != policy["sha256"]:
        raise ValueError("Хеш политики расходится с журналом")
    np.testing.assert_array_equal(policy["views"], stations())
    if (folder / "transport.json").exists():
        transport = v.read(folder / "transport.json")
        if (
            transport["files"] != v.digest(folder / "run.json")
            or transport["logs"] != result["rows_sha256"]
        ):
            raise ValueError("Журнал управляющего сервиса не соответствует прогону")
    for rel in ("src/simv4_appearance.py", "src/simv4_balance.py", "src/simv4_render.py"):
        if rel in run["files"] and v.digest(v.ROOT / rel) != run["files"][rel]:
            raise ValueError("Изменена зависимость повтора " + rel)
    if any(i < 0 or i >= len(run["cases"]) for i in indices):
        raise ValueError("Укажите индекс внутри списка cases")
    return Selected(folder, run, policy, indices)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    p.add_argument("--name", help="Новый каталог в outputs/rabbit-sim-v4-video")
    select = p.add_mutually_exclusive_group()
    select.add_argument("--index", type=int)
    select.add_argument("--indices", nargs="+", type=int)
    p.add_argument("--fps", type=int, default=16)
    p.add_argument("--speed", type=float, default=2.0)
    p.add_argument("--hold", type=float, default=2.0)
    p.add_argument("--highlight", type=float, default=0.85)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--check-only", action="store_true")
    mode.add_argument("--stills-only", action="store_true")
    p.add_argument(
        "--rgb", action="store_true", help="При проверке без монтажа также пересчитать RGB"
    )
    args = p.parse_args()
    if not __debug__ or not (
        1 <= args.fps <= HZ
        and 0.1 <= args.speed <= 12
        and 0 <= args.hold <= 30
        and 0 <= args.highlight <= 10
    ):
        p.error("Некорректные параметры или отключены проверки")
    indices = args.indices or [args.index if args.index is not None else 0]
    scenes = source(args.run, indices)
    base = None
    if not args.check_only or args.rgb:
        print("VIDEO_BUDGET", v.guard(start=True), flush=True)
        import cv2

        cv2.setNumThreads(1)
        base = v.Renderer(v.SO101Kinematics(), SETUP, cache_views=0, fast=True)
    if args.check_only:
        for scene in scenes:
            timing = schedule(scene, args)
            if base:
                Cameras(base, scene).verify()
            print(
                "CHECKED",
                scene.uid,
                "frames",
                timing["frame_end_exclusive"],
                "observations",
                len(scene.clock.stations),
                "drop",
                len(timing["drop_ticks"]),
                scene.row["outcome"],
                "rgb",
                bool(base),
                flush=True,
            )
        return
    name = args.name or args.run + "-adaptive-" + "-".join(map(str, indices))
    folder = (v.VIDEOS / name).resolve()
    if folder.parent != v.VIDEOS.resolve():
        raise ValueError("Используйте имя нового каталога")
    folder.mkdir(parents=True, exist_ok=False)
    begun = perf_counter()
    if args.stills_only:
        for number, scene in enumerate(scenes, 1):
            print("STILL", number, scene.uid, v.guard(), flush=True)
            cam = Cameras(base, scene)
            cam.verify()
            stills(cam, scene, args, folder, number, len(scenes))
            del cam
        return
    info, stages = render(base, scenes, args, folder)
    write_manifest(folder, scenes, args, stages, info, perf_counter() - begun)


def write_manifest(folder, scenes, args, stages, info, elapsed, *, recovery=None):
    files = [
        Path(__file__),
        Path(online.__file__),
        Path(v.__file__),
        v.ROOT / "src/simv4_appearance.py",
        v.ROOT / "src/simv4_balance.py",
        v.ROOT / "src/simv4_render.py",
        scenes.folder / "run.json",
        scenes.folder / "episodes.jsonl",
        scenes.folder / "policy.json",
        scenes.folder / "result.json",
    ]
    report = dict(
        schema="adaptive-video-1",
        source=args.run,
        args=vars(args),
        episodes=stages,
        playback=info,
        policy=scenes.policy,
        rgb_verified=True,
        render_seconds=elapsed,
        files={p.absolute().relative_to(v.ROOT).as_posix(): v.digest(p) for p in files},
        noise=dict(observation_start=0, other_motion=MOVEMENT, drop=DROP),
        indexing="All video frames start at 0. episode_start includes drop, frame_start starts search. "
        "Motion sample_ticks and observation_ticks start at 1. Drop 0 is the commanded reset. "
        "Raw station indices continue through re-search. For motion off station, add tick-1 "
        "to other_motion, and for drop add drop_tick to drop. Holds repeat identical RGB. "
        "Query hashes are checked before encoding. Views within a query are zero based.",
    )
    if recovery is not None:
        report["recovery"] = recovery
    encoded = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    with (folder / "manifest.json").open("x", encoding="utf8") as stream:
        stream.write(encoded)
    print("VERIFIED", folder, info, flush=True)


if __name__ == "__main__":
    main()
