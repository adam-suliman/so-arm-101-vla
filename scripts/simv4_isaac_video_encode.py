"""Синхронные MP4 по двум исходным ракурсам программы simv4_isaac_video.

До монтажа проверяются SHA, состояния на всех тактах и соответствие камер.
Аннотации составлены по физическому треку и занимают только поля вне RGB.
"""

from __future__ import annotations

import argparse
import hashlib
from functools import lru_cache
import os
from pathlib import Path
import re
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import psutil
import simv4_isaac_video as v
from simv4_isaac_compact import file_sha, insist, read, save

BIN = v.c.SIM / "kit/python/Lib/site-packages/imageio_ffmpeg/binaries/ffmpeg-win-x86_64-v9.0.2.exe"
OUTPUT = v.OUT / "export"
NAMES = dict(split="SO101-SmolVLA-RTX", wrist="SO101-wrist", overview="SO101-overview")
SIZES = dict(split=(1280, 640), wrist=(640, 480), overview=(640, 480))
CHECK = (0, 20, 110, 200, 289, 344, 392, 455, 523, 604, 653)
ENCODER = ("libx264", "veryfast", "17")
TITLES = (
    "Поиск зайца",
    "Подход к зайцу",
    "Опускание захвата",
    "Захват",
    "Подъём",
    "Перенос к цели",
    "Опускание на квадрат",
    "Раскрытие захвата",
    "Отход",
    "Проверка укладки",
)
HEADING = "#F0F6FA"
ACCENT = "#70DDCA"
DARK = "#0C2233"
LIGHT = "#F0F5F8"
MIB = 2**20


def memory(child=None):
    commit = v.f.memory()[0]
    own = psutil.Process().memory_info()
    peak = own.peak_pagefile
    if child is not None and child.poll() is None:
        try:
            peak += psutil.Process(child.pid).memory_info().peak_pagefile
        except psutil.NoSuchProcess:
            pass
    insist(
        commit >= 2700 and peak < 180 * MIB,
        f"Недостаточный резерв кодирования {commit} МиБ, пик {peak // MIB}",
    )
    return peak // MIB


def measurements(record, goal):
    # Та же физическая оболочка из 46 вершин, что и в функции оценки.
    hull = np.asarray(read(v.ROOT / "experiments/rabbit-sim-v4/hull.json"), float)
    table = read(v.ROOT / "configs/sim_workcell.json")["table_surface_z_m"]
    rotation = np.stack([v.c.rotate_wxyz(state[9:13]) for state in record])
    pts = hull @ rotation.transpose(0, 2, 1) + record[:, None, 6:9]
    center = (pts.min(1) + pts.max(1)) / 2.0
    height = (pts[:, :, 2].min(1) - table) * 1e3
    distance = np.linalg.norm(center[:, :2] - goal, axis=1) * 1e3
    return np.column_stack((height, distance))


@lru_cache(maxsize=12)
def font(size, bold=False):
    path = Path(os.environ["WINDIR"]) / "Fonts" / ("segoeuib.ttf" if bold else "segoeui.ttf")
    return ImageFont.truetype(str(path), size)


def write(draw, x, y, text, size, bold=False, color=DARK, anchor="lm"):
    draw.text((x, y), text, font=font(size, bold), fill=color, anchor=anchor)


def metric(x):
    return f"{x:.1f}".replace(".", ",")


class Board:
    def __init__(self, meta, record, stops):
        self.meta = meta
        self.stops = stops
        self.metric = measurements(record, meta["goal"])
        insist(
            abs(self.metric[-1, 1] - meta["distance_mm"]) < 0.001
            and abs(np.max(self.metric[:, 0]) - meta["height_mm"]) < 0.02,
            "Изменились физические измерения",
        )
        self.ends = np.array(
            [v.SCAN] + [v.SCAN + k for k in meta["ends"][:-1]] + [v.FRAMES - v.HZ, v.FRAMES]
        )
        insist(len(self.ends) == len(TITLES) and np.all(np.diff(self.ends) > 0), "Порядок событий")
        self.paper = Image.new("RGB", SIZES["split"], LIGHT)
        draw = ImageDraw.Draw(self.paper)
        draw.rectangle((0, 0, 1279, 63), fill=DARK)
        write(draw, 24, 30, "Камера на запястье", 25, True, HEADING)
        write(draw, 664, 30, "Вид сверху и сбоку", 25, True, HEADING)
        write(draw, 1256, 31, "SO-101   ·   YOLO + SmolVLA   ·   RTX", 17, True, ACCENT, "rm")
        draw.line((640, 14, 640, 50), fill="#506574", width=1)
        write(draw, 510, 568, "Высота над столом", 15, False, "#475E6F")
        write(draw, 722, 568, "До центра цели", 15, False, "#475E6F")
        write(draw, 1256, 568, "Время в симуляции", 15, False, "#475E6F", "rm")
        draw.rectangle((24, 621, 1255, 627), fill="#CFDDE4")

    def label(self, i):
        phase = int(np.searchsorted(self.ends, i, side="right"))
        title = TITLES[phase]
        if phase == 0:
            title += "   ·   " + str(1 + np.searchsorted(self.stops, i, side="left")) + " / 9"
        return title

    def compose(self, i, wrist, overview):
        picture = self.paper.copy()
        picture.paste(Image.frombytes("RGB", (640, 480), wrist), (0, 64))
        picture.paste(Image.frombytes("RGB", (640, 480), overview), (640, 64))
        draw = ImageDraw.Draw(picture)
        write(draw, 24, 580, self.label(i), 25, True)
        height, distance = self.metric[i]
        write(draw, 510, 594, metric(max(0.0, height)) + " мм", 21, True)
        write(draw, 722, 594, metric(distance) + " мм", 21, True)
        write(
            draw,
            1256,
            594,
            f"{metric((i + 1) / v.HZ)} / {metric(v.FRAMES / v.HZ)} с",
            21,
            True,
            DARK,
            "rm",
        )
        x = 24 + round(1232 * (i + 1) / v.FRAMES)
        draw.rectangle((24, 621, x - 1, 627), fill="#008776")
        for tick in self.ends[:-1]:
            k = 24 + round(1232 * tick / v.FRAMES)
            draw.rectangle((k - 1, 620, k, 628), fill=LIGHT)
        return picture


class Reader:
    def __init__(self, meta, report):
        self.records = {}
        self.meta = meta
        self.values, self.stops = v.states(meta)
        self.input = {
            int(i): rgb.tobytes() for i, rgb in zip(self.stops, v.scanned(meta), strict=True)
        }
        self.board = Board(meta, self.values, self.stops)
        self.cache = {}
        for entry in report["blocks"]:
            folder = v.c.folder(v.c.BASE, entry["folder"])
            for offset, frame in enumerate(read(folder / "result.json")["views"]):
                self.records[entry["camera"], frame["tick"]] = (
                    folder / "frames.rgb",
                    offset,
                    frame["rgb_sha256"],
                )
        insist(len(self.records) == 2 * v.FRAMES, "Другой набор RGB")

    def get(self, view, i):
        if view == "wrist" and i in self.input:
            # В девяти точках использованы исходные RGB непосредственно из протокола модели.
            return self.input[i]
        path, offset, sha = self.records[view, i]
        if path not in self.cache:
            self.cache[path] = path.open("rb")
        stream = self.cache[path]
        stream.seek(offset * v.BYTES)
        pair = stream.read(v.BYTES)
        insist(
            len(pair) == v.BYTES and hashlib.sha256(pair).hexdigest() == sha, "Подмена видеокадра"
        )
        return pair

    def image(self, mode, index):
        if mode == "split":
            return self.board.compose(
                index, self.get("wrist", index), self.get("overview", index)
            ).tobytes()
        return self.get(mode, index)

    def close(self):
        for stream in self.cache.values():
            stream.close()
        self.cache.clear()


def ffmpeg(args, *, stdin, stdout, stderr):
    return subprocess.Popen(
        [str(BIN), "-hide_banner", "-nostdin", "-nostats", "-filter_threads", "1", *args],
        stdin=stdin,
        stdout=stdout,
        stderr=stderr,
        cwd=v.ROOT,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )


def stop(child):
    if child.poll() is None:
        child.terminate()
        child.wait(10)
    for stream in (child.stdin, child.stdout):
        if stream is not None and not stream.closed:
            try:
                stream.close()
            except BrokenPipeError:
                pass


def encode(mode, count, reader, dst):
    width, height = SIZES[mode]
    codec, preset, crf = ENCODER
    args = [
        "-v",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        f"{width}x{height}",
        "-framerate",
        str(v.HZ),
        "-i",
        "pipe:0",
        "-an",
        "-vf",
        "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
        "-colorspace",
        "bt709",
        "-color_trc",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_range",
        "tv",
        "-c:v",
        codec,
        "-preset",
        preset,
        "-crf",
        crf,
        "-threads",
        "1",
        "-g",
        str(v.HZ),
        "-x264-params",
        "rc-lookahead=0:sync-lookahead=0:threads=1:ref=1:bframes=0",
        "-movflags",
        "+faststart",
        str(dst),
    ]
    peak = memory()
    with dst.with_suffix(".encoder.log").open("wb") as log:
        child = ffmpeg(args, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log)
        try:
            for i in range(count):
                rgb = reader.image(mode, i)
                insist(len(rgb) == width * height * 3, "Формат исходного кадра")
                insist(child.stdin.write(rgb) == len(rgb), "Поток кодировщика")
                del rgb
                if i % 8 == 0:
                    peak = max(peak, memory(child))
            child.stdin.close()
            insist(child.wait(30) == 0, "Ошибка x264")
        finally:
            stop(child)
    return peak


def decode(mode, count, reader, path):
    width, height = SIZES[mode]
    check = sorted(set([v for v in CHECK if v < count] + [count - 1]))
    fields = "+".join(f"eq(n\\,{n})" for n in check)
    filters = f"showinfo,select={fields},scale=in_color_matrix=bt709:in_range=tv:out_range=full,format=rgb24"
    args = [
        "-v",
        "info",
        "-threads",
        "1",
        "-i",
        str(path),
        "-an",
        "-vf",
        filters,
        "-fps_mode",
        "passthrough",
        "-threads",
        "1",
        "-pix_fmt",
        "rgb24",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    log_path = path.with_suffix(".decoder.log")
    quality = []
    peak = memory()
    with log_path.open("wb") as log:
        child = ffmpeg(args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=log)
        try:
            for i in check:
                payload = child.stdout.read(width * height * 3)
                insist(len(payload) == width * height * 3, "Прервано декодирование")
                original = reader.image(mode, i)
                difference = np.abs(
                    np.frombuffer(payload, np.uint8).astype(np.int16)
                    - np.frombuffer(original, np.uint8)
                )
                mae = float(np.mean(difference))
                quality.append(dict(tick=i, mae=round(mae, 3)))
                del payload, original, difference
                peak = max(peak, memory(child))
            insist(
                not child.stdout.read(1) and child.wait(60) == 0,
                "Неправильное число декодированных кадров",
            )
        finally:
            stop(child)
    text = log_path.read_text("utf8", errors="replace")
    decoded = [
        (int(n), float(t), int(w), int(h))
        for n, t, w, h in re.findall(
            r"\bn:\s*(\d+)\s+pts:\s*-?\d+\s+pts_time:([0-9.e+-]+).*?\bs:(\d+)x(\d+)", text
        )
    ]
    insist(
        len(decoded) == count
        and all(
            n == i and abs(t - i / v.HZ) < 0.0001 and (w, h) == (width, height)
            for i, (n, t, w, h) in enumerate(decoded)
        ),
        "Нарушены временные метки или размер",
    )
    insist(max(q["mae"] for q in quality) < 10.0, "Искажённое декодирование")
    return dict(
        frames=count,
        width=width,
        height=height,
        fps=v.HZ,
        duration=count / v.HZ,
        checked=quality,
        decode_peak_mib=peak,
        sha256=file_sha(path),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=tuple(NAMES))
    args = parser.parse_args()
    memory()
    v.settings()
    meta = v.source()
    report = v.verify(meta)
    reader = Reader(meta, report)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    try:
        for mode in (args.only,) if args.only else NAMES:
            dst = OUTPUT / (NAMES[mode] + ".mp4")
            if not dst.exists():
                tmp = next(
                    (
                        OUTPUT / (NAMES[mode] + f".partial-{k:02d}.mp4")
                        for k in range(100)
                        if not (OUTPUT / (NAMES[mode] + f".partial-{k:02d}.mp4")).exists()
                    ),
                    None,
                )
                insist(tmp is not None, "Нет места для отдельной попытки кодирования")
                peak = encode(mode, v.FRAMES, reader, tmp)
                quality = decode(mode, v.FRAMES, reader, tmp)
                tmp.rename(dst)
                quality.update(
                    encoder_peak_mib=peak,
                    encoder_sha256=file_sha(BIN),
                    input_sha256=file_sha(v.OUT / "verify.json"),
                    exact_input_views=reader.stops.tolist() if mode != "overview" else [],
                )
                save(dst.with_suffix(".json"), quality)
            else:
                old = read(dst.with_suffix(".json"))
                insist(
                    old["sha256"] == file_sha(dst)
                    and old["input_sha256"] == file_sha(v.OUT / "verify.json"),
                    "Видеозапись не совпадает",
                )
                quality = decode(mode, v.FRAMES, reader, dst)
            print("VIDEO_OK", mode, quality["frames"], quality["sha256"], flush=True)
        for tick in (20, 110, 390, 553, 653):
            path = OUTPUT / f"still-{tick:03d}.png"
            data = reader.image("split", tick)
            Image.frombytes("RGB", SIZES["split"], data).save(path)
    finally:
        reader.close()


if __name__ == "__main__":
    main()
