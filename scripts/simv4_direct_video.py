"""SO-101 и прямая SmolVLA. Два синхронных ракурса из 601 наблюдаемого состояния для каждой сцены."""

from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import sys
import time

for key in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "PXR_WORK_THREAD_LIMIT",
    "NUMEXPR_NUM_THREADS",
    "TBB_NUM_THREADS",
):
    os.environ[key] = "1"
os.environ.update(CUDA_VISIBLE_DEVICES="-1", SIMV4_RTX_WHITE="0")
from simv4_chunk_extra import memory_check
from simv4_chunk_train import require, sha, read

if __name__ == "__main__" and not any(k in sys.argv for k in ("-h", "--help")):
    print("CPU_ONLY", memory_check(1800), flush=True)

import simv4_video as v
import simv4_direct_final as proof
import numpy as np
import av
from PIL import Image, ImageDraw
from src.rabbit_placement import overlap
from src.simv4_cases import CELL, SETUP, TABLE, HZ, vertices


def window(mask, n):
    """Проверяется только текущее состояние и предыдущие n−1 тактов. Начальный сброс исключён."""
    return np.r_[
        np.zeros(n, dtype=bool), np.convolve(mask[1:].astype(int), np.ones(n, int), "valid") == n
    ]


def first(mask):
    indices = np.flatnonzero(mask)
    return int(indices[0]) if len(indices) else None


class Episode:
    def __init__(self, run, index):
        self.index = index
        self.audit, self.states, self.case = proof.audit_episode(run, index)
        self.goal = self.case["goal"]
        self.uid = self.case["id"]
        self.row = run["rows"][index]
        xyz = vertices(self.states[:, 6:13])
        center = 0.5 * (xyz.max(1) + xyz.min(1))
        self.height = (xyz[:, :, 2].min(1) - TABLE) * 1000.0
        self.distance = np.linalg.norm(center[:, :2] - self.goal, axis=1) * 1000.0
        self.force = self.states[:, 19:21]
        self.finger = self.force > 0.005
        self.touch = self.finger.any(1)
        self.grip = self.finger.all(1) & (self.states[:, 5] < 0.65)
        free = (self.force.max(1) < 0.005) & (self.states[:, 5] > 0.8)
        self.contact = first(self.grip[1:])
        if self.contact is not None:
            self.contact += 1
        self.lift = first(window(self.grip & (self.height > 20.0), 6))
        self.release = (
            first(free & (np.arange(len(free)) > self.lift)) if self.lift is not None else None
        )
        still = (
            (abs(self.height) < 8.0)
            & (np.linalg.norm(self.states[:, 13:16], axis=1) < 0.025)
            & (np.linalg.norm(self.states[:, 16:19], axis=1) < 0.5)
            & free
        )
        self.quiet = window(still, 30)
        margin = np.min(
            np.asarray(CELL["goal_size_xy_m"]) / 2 - abs(xyz[:, :, :2] - self.goal), axis=(1, 2)
        )
        self.full = window(still & (margin >= 0), 30)
        inside = np.zeros(len(still), dtype=bool)
        for i in np.flatnonzero(still):
            inside[i] = overlap(xyz[i], self.goal, CELL["goal_size_xy_m"]) > 1.0e-6
        self.placed = window(still & inside, 30)
        for flag in (self.quiet, self.full, self.placed):
            if self.release is None:
                flag[:] = False
            else:
                flag[: self.release + 1] = False
        self.success = first(self.placed)
        self.final = self.row["outcome"]
        require(
            self.states.shape == (601, 21)
            and bool(self.placed[-1]) == self.row["success"]
            and bool(self.full[-1]) == self.row["full"],
            self.uid,
        )
        for key, actual in (
            ("contact_at", self.contact),
            ("lift_confirmed", self.lift),
            ("free_open_at", self.release),
        ):
            recorded = self.audit["timing"][key]
            require(actual == (recorded + 1 if recorded is not None else None), key)
        self.peak = (
            int(np.argmax(np.where(self.grip, self.height, -np.inf))) if self.grip.any() else 300
        )
        self.events = [
            ("Захват", self.contact),
            ("Подъём", self.lift),
            ("Отпускание", self.release),
            ("Устойчивая укладка", self.success),
        ]
        self.assets = {
            0: "start",
            self.contact: "contact",
            self.peak: "lift",
            self.release: "release",
            600: "final",
        }

    def status(self, t):
        if t == 0:
            return "Исходная поза", v.INK
        if self.full[t]:
            return "Целиком в квадрате", v.AQUA
        if self.placed[t]:
            return "Частично в квадрате", v.AQUA
        if self.quiet[t]:
            return "Вне квадрата", v.CORAL
        if t == 600:
            return v.STATUS.get(self.final, self.final), v.CORAL
        if self.grip[t]:
            if self.lift is not None and t >= self.lift:
                if self.height[t] > 20.0:
                    return "На весу", v.AQUA
                return "У стола", v.GOLD
            return "Две точки контакта", v.GOLD
        if self.touch[t]:
            return "Касание", v.GOLD
        if self.release is not None and t >= self.release:
            return "Захват раскрыт", v.INK
        if self.contact is not None and t >= self.contact:
            return "Контакт прерван", v.GOLD
        return "До касания", v.INK


def header(draw, scene):
    v.write(draw, (103, 33), "SO-101", 29, v.INK, "bold")
    v.write(draw, (222, 33), "/", 25, v.DIM, "regular")
    v.write(draw, (249, 33), "SmolVLA", 29, v.AQUA, "bold")
    v.write(draw, (410, 33), "Перенос на белый квадрат", 27, v.INK)
    v.write(draw, (1182, 33), "PhysX   /   30 кадров/с", 20, v.SUB, "regular", "rm")
    v.write(draw, (1393, 33), scene.uid, 21, v.INK, "mono", "rm")
    draw.rounded_rectangle((1415, 12, 1568, 55), radius=10, fill=v.BRAND)
    v.write(draw, (1491, 32), f"Сцена {scene.index + 1} из 3", 20, v.AQUA, anchor="mm")
    v.write(draw, (32, 78), "Сбоку сверху", 20)
    v.write(draw, (792, 78), "Внешнее наблюдение", 18, v.SUB, "regular", "rm")
    v.write(draw, (808, 78), "Камера на запястье", 20)
    v.write(draw, (1568, 78), "Вход модели   /   RGB 640 × 480", 18, v.SUB, "regular", "rm")


def reading(draw, x, title, value, unit):
    v.write(draw, (x, 701), title, 19, v.SUB, "regular")
    v.write(draw, (x, 745), value, 33, v.INK, "mono")
    offset = draw.textlength(value, font=v.font(33, "mono"))
    v.write(draw, (x + offset + 8, 749), unit, 20, v.SUB, "regular")


def force_label(x):
    if x <= 0.005:
        return "0,00"
    return f"{x:.2f}".replace(".", ",")


def compose(renderer, scene, t):
    state = scene.states[t]
    q, pose = state[:6], state[6:13]
    wrist = renderer.wrist(q, pose, scene.goal)
    side = renderer.preview(q, pose, scene.goal)
    require(wrist.shape == (480, 640, 3) and side.shape == (600, 800, 3), "Разрешение камер")
    canvas = Image.new("RGB", v.SIZE, v.BG)
    canvas.paste(v.arm_icon().resize((54, 46), Image.Resampling.LANCZOS), (31, 9))
    for x, image in ((32, side), (808, wrist)):
        canvas.paste(Image.fromarray(image).resize(v.PANEL, Image.Resampling.BILINEAR), (x, 98))
    draw = ImageDraw.Draw(canvas)
    header(draw, scene)
    label, color = scene.status(t)
    v.write(draw, (32, 701), "Состояние фигурки", 19, v.SUB, "regular")
    v.write(draw, (32, 745), label, 30, color, width=355)
    reading(draw, 410, "Высота над столом", v.decimal(scene.height[t]), "мм")
    reading(draw, 639, "До центра цели", v.decimal(scene.distance[t]), "мм")
    v.write(draw, (855, 701), "Сила контакта по губкам", 19, v.SUB, "regular")
    for j, val in enumerate(scene.force[t]):
        x = 855 + 137 * j
        draw.ellipse((x, 738, x + 12, 750), fill=v.AQUA if scene.finger[t, j] else v.DIM)
        v.write(draw, (x + 22, 745), force_label(val) + " Н", 22, v.INK, "mono", width=108)
    reading(draw, 1147, "Блок из 50 команд", str(min(60, 1 + t // 10)), "из 60")
    reading(draw, 1376, "Время в сцене", v.decimal(t / HZ), "из 20 с")
    draw.rounded_rectangle((32, 791, 1568, 800), radius=4, fill=v.LINE)
    if t:
        draw.rounded_rectangle((32, 791, 32 + round(1536 * t / 600), 800), radius=4, fill=v.AQUA)
    for x, (title, k) in zip((32, 411, 781, 1180), scene.events, strict=True):
        seen = k is not None and k <= t
        accent = v.AQUA if seen else v.DIM
        draw.ellipse((x, 841, x + 16, 857), outline=accent, fill=accent if seen else v.BG, width=2)
        v.write(draw, (x + 28, 849), title, 21, v.INK if seen else v.SUB)
        suffix = f"{k / HZ:.2f} с".replace(".", ",") if seen else "—"
        v.write(draw, (x + 315 if x < 1180 else 1568, 849), suffix, 21, accent, "mono", "rm")
    return canvas, wrist


def snapshots(dest, scene, t, frame):
    if t in scene.assets:
        frame.save(dest / f"{scene.index + 1:02d}-{scene.assets[t]}.png")


def record(dest, run, renderer, preview):
    require(HZ == 30 and v.SIZE == (1600, 900) and v.PANEL == (760, 570), "Изменился формат отчёта")
    selected = read(proof.PROTOCOL)["video"]
    require(selected["frames_per_case"] == 601 and selected["hz"] == HZ, "Параметры ролика")
    episodes, serial = [], 0
    started = time.perf_counter()
    partial = dest / "direct-brisk.writing.mp4"
    result = dest / "direct-brisk.mp4"
    with av.open(str(partial), mode="w", options={"movflags": "+faststart"}) as mux:
        stream = mux.add_stream("libx264", rate=HZ)
        stream.width, stream.height = v.SIZE
        stream.pix_fmt = "yuv420p"
        stream.codec_context.thread_count = 1
        stream.options = {
            "crf": "17",
            "preset": "veryfast",
            "tune": "zerolatency",
            "x264-params": "threads=1:lookahead-threads=1",
        }
        for index, registered in enumerate(proof.rgb_frames(run["plan"]["handoff"], 3)):
            scene = Episode(run, index)
            require(scene.uid == selected["ids"][index], "Сцену нельзя заменить после просмотра")
            print("SCENE", scene.uid, scene.final, scene.events, v.guard(), flush=True)
            summary = dict(
                scene.audit,
                frame_start=serial,
                events_tick={key: tick for key, tick in scene.events},
                peak_tick=scene.peak,
            )
            ticks = list(range(601))
            if preview:
                ticks = sorted({0, 600, scene.peak, *[t for _, t in scene.events if t is not None]})
            digest = hashlib.sha256()
            for t in ticks:
                if t and t % 100 == 0:
                    print(
                        "RENDER",
                        index + 1,
                        t,
                        round(time.perf_counter() - started, 1),
                        v.guard(),
                        flush=True,
                    )
                canvas, wrist = compose(renderer, scene, t)
                if t == 0:
                    error = float(np.mean(abs(wrist.astype(np.int16) - registered)))
                    require(
                        error < 1.0 and abs(error - scene.row["initial_mae"]) < 1.0,
                        "Изменение начальной камеры",
                    )
                    summary.update(
                        first_rgb_mae=error,
                        initial_wrist_sha256=hashlib.sha256(wrist.tobytes()).hexdigest(),
                        registered_wrist_sha256=hashlib.sha256(registered.tobytes()).hexdigest(),
                        initial_state=scene.states[0].tolist(),
                    )
                    Image.fromarray(wrist).save(dest / f"{index + 1:02d}-initial-wrist.png")
                digest.update(wrist.tobytes())
                snapshots(dest, scene, t, canvas)
                frame = av.VideoFrame.from_image(canvas)
                frame.pts = serial
                frame.time_base = Fraction(1, HZ)
                for packet in stream.encode(frame):
                    mux.mux(packet)
                serial += 1
            summary.update(
                frame_end_exclusive=serial,
                state_ticks=ticks,
                wrist_stream_sha256=digest.hexdigest(),
            )
            episodes.append(summary)
        for packet in stream.encode():
            mux.mux(packet)
    require([e["id"] for e in episodes] == selected["ids"], "Нарушен набор серий")
    if not preview:
        require(serial == 3 * 601, "Потеря кадров")
    video = v.verify_video(partial, serial, HZ)
    partial.replace(result)
    video["video"] = result.name
    return dict(video=video, episodes=episodes, elapsed_s=time.perf_counter() - started)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--preview", action="store_true", help="Отдельное техническое превью из ключевых кадров"
    )
    p.add_argument("--dest", help="Новое имя каталога direct-... в outputs/rabbit-sim-v4-video")
    a = p.parse_args()
    default = "direct-brisk-preview" if a.preview else "direct-brisk"
    name = a.dest or default
    require(
        Path(name).name == name
        and name.startswith("direct-")
        and not (a.preview and name == "direct-brisk"),
        name,
    )
    dest = v.VIDEOS / name
    require(not dest.exists(), f"Уже существует {dest}")
    print("BUDGET", v.guard(start=True), flush=True)
    run = proof.start_run("test", prefix=True)
    renderer = v.Renderer(v.SO101Kinematics(), SETUP, fast=True)
    dest.mkdir(parents=True, exist_ok=False)
    output = record(dest, run, renderer, a.preview)
    sources = [
        Path(__file__),
        Path(proof.__file__),
        Path(v.__file__),
        v.ROOT / "src/simv4_render.py",
        v.ROOT / ".cache/simv4-render/scene.npz",
        v.ROOT / ".cache/simv4-render/raster_fast.dll",
    ]
    output.update(
        schema="direct-video-v1",
        preview=a.preview,
        cmd=sys.argv[1:],
        selection_sha256=proof.SEAL_SHA,
        run=run["name"],
        run_sha256=sha(run["base"] / "run.json"),
        model_sha256=run["selected"]["sha256"],
        case_list_sha256=sha(proof.LISTING),
        protocol_sha256=sha(proof.PROTOCOL),
        sources={p.name: sha(p) for p in sources},
        camera="Native wrist re-rendered at each measured state. External side preview has presentation shading.",
        overlay="Measured physical signals and events from PhysX, not observations supplied to the policy.",
        units="Timing fields are zero-based track indices. Event ticks and state_ticks include reset as tick 0.",
    )
    with (dest / "index.json").open("x", encoding="utf8") as f:
        json.dump(output, f, ensure_ascii=False, allow_nan=False, indent=2)
    print("VERIFIED_VIDEO", dest, output["video"], round(output["elapsed_s"], 2), flush=True)


if __name__ == "__main__":
    main()
