"""Видео sx1hold и архив всех фактических наблюдений. Только CPU, исходные состояния 30 Гц."""

from __future__ import annotations

import hashlib
import io
import json
import sys
from zipfile import ZipFile, ZIP_STORED

import numpy as np
from PIL import Image, ImageDraw

import simv4_isaac_horizon_video as hz
import simv4_isaac_video_encode as encode
from simv4_isaac_compact import read, insist, file_sha

v = hz.clip


class Board(encode.Board):
    def __init__(self, meta, record, stops):
        super().__init__(meta, record, stops)
        self.ends = np.array([v.SCAN, *[v.SCAN + k for k in meta["ends"]], 651, v.FRAMES])
        self.titles = (*encode.TITLES[:9], "Завершение переноса", "Возврат в обзор")
        insist(
            len(self.ends) == len(self.titles) and (np.diff(self.ends) > 0).all(), "Фазы протокола"
        )
        draw = ImageDraw.Draw(self.paper)
        draw.rectangle((935, 0, 1279, 63), fill=encode.DARK)
        encode.write(
            draw, 1256, 31, "YOLO + SmolVLA slots-1   ·   RTX", 17, True, encode.ACCENT, "rm"
        )

    def label(self, i):
        phase = int(np.searchsorted(self.ends, i, side="right"))
        title = self.titles[phase]
        if phase == 0:
            return title + "   ·   " + str(1 + np.searchsorted(self.stops, i, side="left")) + " / 9"
        if i < 651:
            return title + "   ·   " + str(1 + (i - v.SCAN) // 10) + " / 45"
        return title


class Reader(encode.Reader):
    def __init__(self, meta, report):
        self.meta = meta
        self.values, self.stops = hz.states(meta)
        self.input = hz.Inputs(meta, self.values)
        self.board = Board(meta, self.values, self.stops)
        self.cache = {}
        self.records = {}
        for entry in report["blocks"]:
            folder = v.c.folder(v.c.BASE, entry["folder"])
            for offset, frame in enumerate(read(folder / "result.json")["views"]):
                self.records[entry["camera"], frame["tick"]] = (
                    folder / "frames.rgb",
                    offset,
                    frame["rgb_sha256"],
                )
        insist(
            len(self.records) == 2 * v.FRAMES and len(self.stops) == 53, "Синхронизация ракурсов"
        )


def input_archive():
    """Сохраняет без потерь исходные 9 + 44 входа. Индексация видео с нуля."""
    encode.memory()
    meta = hz.source()
    track, _ = hz.states(meta)
    actual = hz.Inputs(meta, track)
    dst = encode.OUTPUT / "SO101-slots-1-inputs.zip"
    dst.parent.mkdir(exist_ok=True, parents=True)
    tmp = dst
    if not dst.exists():
        tmp = next(
            dst.with_suffix(f".partial-{i:02d}")
            for i in range(100)
            if not dst.with_suffix(f".partial-{i:02d}").exists()
        )
        rows = []
        with ZipFile(tmp, "x", compression=ZIP_STORED) as z:
            for j, tick in enumerate(hz.INPUTS):
                encode.memory()
                pixels = actual[tick]
                image = Image.frombytes("RGB", (640, 480), pixels)
                buffer = io.BytesIO()
                image.save(buffer, format="PNG", compress_level=2)
                name = f"rgb/frame-{tick:03d}.png"
                z.writestr(name, buffer.getvalue())
                rows.append(
                    dict(
                        path=name,
                        frame_index=tick,
                        simulation_tick=tick + 1,
                        q_rad=track[tick, :6].tolist(),
                        rgb_sha256=hashlib.sha256(pixels).hexdigest(),
                        scan_view=j + 1 if j <= 8 else None,
                        policy_tick=(j - 8) * 10 if j >= 8 else None,
                    )
                )
            z.writestr(
                "inputs.json",
                json.dumps(
                    dict(
                        source="sx1hold",
                        id=hz.ID,
                        track_sha256=hz.TRACK_SHA,
                        verified_sha256=hz.VERIFY_SHA,
                        model_sha256=meta["weights"],
                        width=640,
                        height=480,
                        fps=30,
                        format="RGB uint8",
                        entries=rows,
                    ),
                    indent=2,
                    allow_nan=False,
                )
                + "\n",
            )
    with ZipFile(tmp, "r") as z:
        manifest = json.loads(z.read("inputs.json"))
        entries = manifest["entries"]
        insist(
            manifest["track_sha256"] == hz.TRACK_SHA
            and manifest["verified_sha256"] == hz.VERIFY_SHA
            and len(z.namelist()) == 54
            and len(entries) == 53,
            "Входы модели неполны",
        )
        for j, (tick, row) in enumerate(zip(hz.INPUTS, entries, strict=True)):
            with Image.open(io.BytesIO(z.read(row["path"]))) as im:
                insist(
                    im.mode == "RGB"
                    and im.size == (640, 480)
                    and im.tobytes() == actual[tick]
                    and hashlib.sha256(im.tobytes()).hexdigest() == row["rgb_sha256"],
                    "Несовпадение после PNG",
                )
            np.testing.assert_array_equal(track[tick, :6], row["q_rad"])
            insist(
                row["frame_index"] == tick
                and row["simulation_tick"] == tick + 1
                and row["scan_view"] == (j + 1 if j <= 8 else None)
                and row["policy_tick"] == ((j - 8) * 10 if j >= 8 else None),
                "Нарушена причинная связь",
            )
    if tmp != dst:
        tmp.rename(dst)
    print("VERIFIED_PNG", len(entries), file_sha(dst), flush=True)


def configure():
    hz.configure()
    encode.OUTPUT = v.OUT / "export"
    encode.NAMES = dict(
        split="SO101-SmolVLA-slots-1-RTX",
        wrist="SO101-slots-1-wrist",
        overview="SO101-slots-1-overview",
    )
    encode.CHECK = tuple(
        sorted({0, 200, 291, 331, 361, 401, 501, 541, 571, 611, 651, v.FRAMES - 1, *hz.INPUTS})
    )
    encode.Reader = Reader


if __name__ == "__main__":
    configure()
    if sys.argv[1:] == ["--inputs-only"]:
        input_archive()
    else:
        encode.main()
        input_archive()
