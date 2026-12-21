"""Покадровый повтор полного цикла в PhysX. Два синхронных ракурса и запись исходного обнаружения."""

from __future__ import annotations
import argparse
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

for k in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "PXR_WORK_THREAD_LIMIT",
    "TBB_NUM_THREADS",
):
    os.environ[k] = "1"
os.environ.update(CUDA_VISIBLE_DEVICES="-1", SIMV4_RTX_WHITE="0")
from simv4_chunk_train import ROOT, require, read, sha
from simv4_chunk_extra import memory_check

if __name__ == "__main__" and not any(k in sys.argv for k in ("-h", "--help")):
    memory_check(2300)

import numpy as np
import av
from PIL import Image, ImageDraw
import simv4_video as v
from simv4_direct_video import first, window
import simv4_sought_core as core
from simv4_sought_env import directory
from simv4_sought_run import load_search
from src.simv4_cases import TABLE, HZ, SETUP, vertices, CELL
from src.rabbit_placement import overlap

# Правая миниатюра показывает только зафиксированный исходный кадр, рамка не переносится на другие кадры.
PIP = (240, 180)
PIP_X, PIP_Y = 1328, 694
BANNER = (32, 804, 1296, 813)


def box(draw, xyxy, anchor, size, color, width):
    x, y = anchor
    w, h = size
    x0, y0, x1, y1 = xyxy
    draw.rectangle(
        (
            round(x + w * x0 / 640),
            round(y + h * y0 / 480),
            round(x + w * x1 / 640),
            round(y + h * y1 / 480),
        ),
        outline=color,
        width=width,
    )


def ticks(n, fps, speed):
    count = max(1, round(n * fps / HZ / speed))
    return [round(n * i / count) for i in range(count + 1)]


def load(name):
    folder = directory(name)
    work = read(folder / "run.json")
    if work["schema"] == "sought-manual-v1":
        from simv4_sought_manual import load as custom

        header, tests, journal = custom(folder)
    else:
        header, tests, journal = load_search(folder)
    report = read(folder / "audit.json")
    require(report["result_sha256"] == sha(folder / "result.json"), "Сменились итоги")
    ledger = read(folder / "result.json")
    require(
        ledger["journal_sha256"] == sha(folder / "episodes.jsonl")
        and ledger["header_sha256"] == sha(folder / "run.json"),
        name,
    )
    rows = [json.loads(s) for s in (folder / "episodes.jsonl").read_bytes().splitlines()]
    require(len(rows) == len(journal) == len(report["episodes"]), name)
    n = min(3, len(rows))
    protocol = ROOT / "experiments/rabbit-sim-v4/sought-register.json"
    if protocol.exists():
        spec = read(protocol)
        if name == spec["test"]["run"]:
            require(
                [r["id"] for r in rows[:n]] == spec["video"]["ids"],
                "Не первые три эпизода протокола",
            )
    entries = [(tests[i], journal[i], rows[i], report["episodes"][i]) for i in range(n)]
    return folder, header, entries


class Episode:
    def __init__(self, folder, entry):
        case, decision, row, proof = entry
        self.uid = case["id"]
        self.goal = case["goal"]
        self.row = row
        self.outcome = row["outcome"]
        path = folder / (self.uid + ".npz")
        scan = folder / "scan" / path.name
        self.track_sha = sha(path)
        self.scan_sha = sha(scan)
        require(self.track_sha == proof["track_sha256"] == row["sha256"], self.uid)
        require(self.scan_sha == proof["scan_sha256"] == decision["sha256"], self.uid)
        with np.load(path, allow_pickle=False) as z:
            self.states = np.vstack([z["initial"], z["scan_track"], z["track"], z["return_track"]])
            self.begin = len(z["scan_track"])
            self.end = self.begin + len(z["track"])
            self.stamps = {
                self.begin + i * core.STEP: s
                for i, s in enumerate(z["rgb_sha256"].astype("U64").tolist())
            }
        self.n = len(self.states) - 1
        require(self.n == row["total_steps"], self.uid)
        self.detections = {}
        self.proposal = decision["decision"].get("proposal", {})
        self.thumbnail = None
        self.rgb = {}
        with np.load(scan, allow_pickle=False) as z:
            self.ticks = z["ticks"].tolist()
            self.found = self.ticks[8]
            images = z["rgb"]
            if "yolo_frame" in self.proposal:
                idx = self.proposal["yolo_frame"]
                self.thumbnail = Image.fromarray(images[idx]).resize(PIP, Image.Resampling.LANCZOS)
                box(
                    ImageDraw.Draw(self.thumbnail),
                    self.proposal["yolo_bbox"],
                    (0, 0),
                    PIP,
                    v.AQUA,
                    3,
                )
            if max(row["replay"]["mae"]) == 0:
                self.rgb = {
                    i: hashlib.sha256(img.tobytes()).hexdigest()
                    for i, img in zip(self.ticks, images)
                }
        for j, c in enumerate(decision["checks"]):
            for k, boxes in enumerate(c["result"]["observations"]):
                self.detections[self.ticks[9 + j * core.FRAMES + k]] = boxes
        points = vertices(self.states[:, 6:13])
        self.z = (points[:, :, 2].min(1) - TABLE) * 1000
        self.dist = (
            np.linalg.norm(
                (points[:, :, :2].min(1) + points[:, :, :2].max(1)) / 2 - self.goal, axis=1
            )
            * 1000
        )
        self.force = self.states[:, 19:21]
        self.pair = (self.force.min(1) > 0.005) & (self.states[:, 5] < 0.65)
        mask = np.arange(self.n + 1)
        policy = (mask > self.begin) & (mask <= self.end)
        self.contact = first(policy & self.pair)
        self.lift = first(window(policy & self.pair & (self.z > 20.0), 6))
        free = (self.force.max(1) < 0.005) & (self.states[:, 5] > 0.8) & policy
        self.release = first(free & (mask > self.lift)) if self.lift is not None else None
        still = (
            (np.abs(self.z) < 8.0)
            & (np.linalg.norm(self.states[:, 13:16], axis=1) < 0.025)
            & (np.linalg.norm(self.states[:, 16:19], axis=1) < 0.5)
            & free
        )
        in_goal = np.zeros(self.n + 1, bool)
        if self.release is not None:
            for j in np.flatnonzero(still & (mask >= self.release)):
                in_goal[j] = overlap(points[j], self.goal, CELL["goal_size_xy_m"]) > 1.0e-6
        self.place = first(window(in_goal, 30))
        self.events = [
            ("Поиск", self.found if self.proposal else None),
            ("Видимость", self.begin if row["started"] else None),
            ("Подъём", self.lift),
            ("В цели", self.place),
            ("Обзор", self.n if row["returned"] else None),
        ]
        self.peak = (
            int(np.argmax(np.where(self.pair & policy, self.z, -np.inf)))
            if self.contact is not None
            else self.begin
        )
        self.posters = {
            0: "start",
            self.found: "detection",
            self.begin: "handoff",
            self.peak: "grasp",
            self.end: "policy",
            self.n: "home",
        }
        require(bool(self.lift is not None) == bool(row.get("lift", False)), self.uid)

    def phase(self, t):
        if t < self.found:
            return (
                "Обзор коврика",
                f"Ракурс {min(9, 1 + sum(j <= t for j in self.ticks[:9]))} из 9",
                v.GOLD,
            )
        if t < self.begin:
            return "Наведение камеры", "Проверка видимости в центре", v.GOLD
        if t < self.end:
            k = (t - self.begin) // core.STEP + 1
            return "Управление SmolVLA", f"Блок 50 × 6  /  {k} из 60", v.AQUA
        if t < self.n:
            return "Возврат в обзор", "Траектория отхода", v.GOLD
        return (
            ("Обзор восстановлен", "Движение завершено", v.AQUA)
            if self.row["returned"]
            else ("Возврат не подтверждён", "Движение завершено", v.CORAL)
        )

    def status(self, t):
        if t >= self.end:
            if self.row["success"] and t == self.n and not self.row["kept"]:
                return "Сдвиг при отходе", v.CORAL
            if self.row["success"]:
                return v.STATUS[self.outcome], v.AQUA
            if not self.row["started"]:
                return "Пропуск захвата", v.CORAL
            return v.STATUS.get(self.outcome, self.outcome), v.CORAL
        if t < self.found:
            return "Поиск фигурки", v.INK
        if t < self.begin:
            return "Заяц найден", v.AQUA
        if self.place is not None and t >= self.place:
            return "Есть пересечение", v.AQUA
        if self.pair[t]:
            if self.lift is not None and t >= self.lift:
                return ("На весу" if self.z[t] > 20.0 else "У стола"), v.AQUA
            return "Две точки контакта", v.GOLD
        if self.release is not None and t >= self.release:
            return "Захват раскрыт", v.INK
        if self.force[t].max() > 0.005:
            return "Касание", v.GOLD
        return (
            ("Подход к зайцу", v.INK)
            if self.contact is None or t < self.contact
            else ("Контакт прерван", v.GOLD)
        )


def compose(renderer, e, t, index, count, speed):
    body = e.states[t]
    q, pose = body[:6], body[6:13]
    image = renderer.wrist(q, pose, e.goal)
    if t in e.rgb or t in e.stamps:
        sha256 = hashlib.sha256(image.tobytes()).hexdigest()
        if t in e.rgb:
            require(sha256 == e.rgb[t], f"Кадр поиска {e.uid} {t}")
        if t in e.stamps:
            require(sha256 == e.stamps[t], f"Вход VLA {e.uid} {t}")
    side = renderer.preview(q, pose, e.goal)
    frame = Image.new("RGB", v.SIZE, v.BG)
    frame.paste(v.arm_icon().resize((54, 46), Image.Resampling.LANCZOS), (31, 9))
    for x, panel in ((32, side), (808, image)):
        frame.paste(Image.fromarray(panel).resize(v.PANEL, Image.Resampling.BILINEAR), (x, 98))
    draw = ImageDraw.Draw(frame)
    phase, subtitle, color = e.phase(t)
    v.write(draw, (103, 33), "SO-101", 29, v.INK, "bold")
    v.write(draw, (224, 33), "/", 25, v.DIM, "regular")
    v.write(draw, (254, 33), "YOLO26s  +  SmolVLA", 28, v.AQUA, "bold")
    v.write(draw, (632, 33), phase, 25, color, width=394)
    v.write(draw, (1100, 33), f"×{speed:g}", 20, v.SUB, "mono", "rm")
    v.write(draw, (1386, 33), e.uid, 20, v.INK, "mono", "rm", width=262)
    draw.rounded_rectangle((1415, 12, 1568, 55), radius=10, fill=v.BRAND)
    v.write(draw, (1491, 32), f"Сцена {index + 1} из {count}", 20, v.AQUA, anchor="mm")
    v.write(draw, (32, 78), "Сбоку сверху", 20)
    v.write(draw, (792, 78), "Физическая симуляция  /  30 Гц", 18, v.SUB, "regular", "rm")
    v.write(draw, (808, 78), "Камера на запястье", 20)
    v.write(draw, (1568, 78), subtitle, 18, v.SUB, "regular", "rm")
    if e.found <= t <= e.begin:
        box(draw, core.GATE["roi_xyxy"], (808, 98), v.PANEL, v.GOLD, 2)
        for candidate in e.detections.get(t, []):
            box(draw, candidate["xyxy"], (808, 98), v.PANEL, v.AQUA, 3)
    if t >= e.found and e.thumbnail is not None:
        frame.paste(e.thumbnail, (PIP_X, PIP_Y))
        tag = f"YOLO   {100 * e.proposal['yolo_conf']:.1f}%".replace(".", ",")
        draw.rounded_rectangle((PIP_X + 6, PIP_Y + 5, PIP_X + 156, PIP_Y + 33), radius=6, fill=v.BG)
        v.write(draw, (PIP_X + 14, PIP_Y + 18), tag, 16, v.AQUA, "mono")
        draw.rectangle((PIP_X, PIP_Y + 151, PIP_X + PIP[0], PIP_Y + 180), fill=v.BRAND)
        v.write(
            draw,
            (PIP_X + 120, PIP_Y + 165),
            "Кадр поиска  " + str(e.proposal["yolo_frame"] + 1) + " / 9",
            17,
            v.INK,
            anchor="mm",
        )
    else:
        draw.rounded_rectangle((PIP_X, PIP_Y, PIP_X + PIP[0], PIP_Y + PIP[1]), 10, fill=v.BRAND)
        label = "Идёт обзор" if t < e.found else "Нет подтверждения"
        v.write(draw, (PIP_X + 120, PIP_Y + 89), label, 19, v.SUB, anchor="mm")
    label, accent = e.status(t)
    measures = [
        (32, "Состояние фигурки", label, accent, 325),
        (390, "Высота над столом", v.decimal(e.z[t]) + " мм", v.INK, 215),
        (630, "До центра цели", v.decimal(e.dist[t]) + " мм", v.INK, 208),
        (
            855,
            "Контакт, Н",
            " / ".join(f"{x:.2f}" for x in e.force[t]).replace(".", ","),
            v.INK,
            219,
        ),
        (1100, "Время в сцене", v.decimal(t / HZ) + " с", v.INK, 187),
    ]
    for x, title, text, ink, width in measures:
        v.write(draw, (x, 708), title, 19, v.SUB, "regular")
        v.write(draw, (x, 753), text, 30, ink, "semibold" if x == 32 else "mono", width=width)
    draw.rounded_rectangle(BANNER, 4, fill=v.LINE)
    x, y, x1, y1 = BANNER
    if t:
        draw.rounded_rectangle((x, y, x + round((x1 - x) * t / e.n), y1), 4, fill=color)
    for at in (e.found, e.begin, e.end):
        xpos = x + round((x1 - x) * at / e.n)
        draw.line((xpos, y - 4, xpos, y1 + 4), fill=v.SUB, width=2)
    for i, (name, mark) in enumerate(e.events):
        xx = 32 + 259 * i
        seen = mark is not None and t >= mark
        dot = v.AQUA if seen else v.DIM
        draw.ellipse((xx, 854, xx + 14, 868), fill=dot if seen else v.BG, outline=dot, width=2)
        v.write(draw, (xx + 26, 861), name, 19, v.INK if seen else v.SUB, width=110)
        text = v.decimal(mark / HZ) + " с" if seen else "—"
        v.write(draw, (xx + 220, 861), text, 19, dot, "mono", "rm", width=84)
    return frame


def make(name, fps, speed, dest=None):
    require(1 <= fps <= 30 and math.isfinite(speed) and 0.1 <= speed <= 12, "Скорость или частота")
    v.guard(start=True)
    folder, header, entries = load(name)
    dest = name if dest is None else directory(dest).name
    target = v.VIDEOS / dest
    target.mkdir(parents=True, exist_ok=False)
    pending = target / "replay.writing.mp4"
    movie = target / "replay.mp4"
    renderer = v.Renderer(v.SO101Kinematics(), SETUP, fast=True)
    serial = 0
    stories = []
    start = time.perf_counter()
    with av.open(str(pending), mode="w", options={"movflags": "+faststart"}) as mux:
        stream = mux.add_stream("libx264", rate=fps)
        stream.width, stream.height = v.SIZE
        stream.pix_fmt = "yuv420p"
        stream.codec_context.thread_count = 1
        stream.options = {
            "crf": "17",
            "preset": "veryfast",
            "tune": "zerolatency",
            "x264-params": "threads=1:lookahead-threads=1",
        }
        for i, entry in enumerate(entries):
            e = Episode(folder, entry)
            schedule = ticks(e.n, fps, speed)
            timeline = dict(
                id=e.uid,
                frame_start=serial,
                states=e.n + 1,
                track_sha256=e.track_sha,
                scan_sha256=e.scan_sha,
                episode_ticks=schedule,
                detector=e.proposal,
                status=e.outcome,
                complete=e.row["complete"],
                events=dict(e.events),
                smolvla_start=e.begin,
                return_start=e.end,
                verified_policy_inputs=len(set(schedule) & set(e.stamps)),
                verified_scan_frames=len(set(schedule) & set(e.rgb)),
            )
            print("RENDER", e.uid, len(schedule), e.outcome, e.events, flush=True)
            snapshots = dict(e.posters)
            timeline["poster_ticks"] = {label: k for k, label in snapshots.items()}
            last = None
            for tick in schedule:
                if not serial % 90:
                    v.guard()
                if tick != last:
                    frame = compose(renderer, e, tick, i, len(entries), speed)
                    if tick in snapshots:
                        frame.save(target / f"{i + 1:02d}-{snapshots[tick]}.png")
                    last = tick
                encoded = av.VideoFrame.from_image(frame)
                encoded.pts = serial
                encoded.time_base = Fraction(1, fps)
                for packet in stream.encode(encoded):
                    mux.mux(packet)
                serial += 1
            # При ускорении некоторые события попадают между кадрами видео.
            # У отдельных PNG всегда исходный такт, даже если он не попал в MP4.
            for tick in sorted(set(snapshots) - set(schedule)):
                poster = compose(renderer, e, tick, i, len(entries), speed)
                poster.save(target / f"{i + 1:02d}-{snapshots[tick]}.png")
            stories.append(timeline)
        for packet in stream.encode():
            mux.mux(packet)
    info = v.verify_video(pending, serial, fps)
    pending.replace(movie)
    info["video"] = movie.name
    log = dict(
        schema="sought-video-v1",
        speed=speed,
        video=info,
        wall_s=time.perf_counter() - start,
        run=name,
        audit_sha256=sha(folder / "audit.json"),
        run_sha256=sha(folder / "run.json"),
        selection="first up to three",
        source=sha(Path(__file__)),
        episodes=stories,
        vision=header["vision"],
        hz=HZ,
        note="Measured states only. The small image is a recorded scan frame. Overlays and side view are for presentation.",
    )
    with (target / "index.json").open("x", encoding="utf8") as f:
        json.dump(log, f, ensure_ascii=False, indent=2, allow_nan=False)
    print("VIDEO", movie, info, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    p.add_argument("--dest")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--speed", type=float, default=1.0)
    args = p.parse_args()
    make(args.run, args.fps, args.speed, args.dest)
