"""Проверить синхронность записей YOLO → SmolVLA и вывести два ракурса и монтаж H.264."""

import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
import sys

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.rabbit_sim import MotionPlan, state_for_policy
from src.rabbit_search import Detection, Search

DARK = "#0D1B28"
INK = "#F3F8FA"
TEAL = "#52EDBE"
BLUE = "#80CFFF"
SECONDARY = "#B4C9D9"
ORANGE = "#FFC270"
EXTENT = (1440, 704)
FONTS = {}
ASSIST = {
    "align": "Наведение",
    "descend": "Подход",
    "close": "Захват",
    "lift": "Подъём",
    "transfer": "Перенос",
    "lower": "Опускание",
    "release": "Отпускание",
    "retreat": "Отвод",
}


def font(size, bold=False):
    key = (size, bold)
    if key not in FONTS:
        FONTS[key] = ImageFont.truetype(
            "C:/Windows/Fonts/" + ("seguisb.ttf" if bold else "segoeui.ttf"), size
        )
    return FONTS[key]


def text(d, at, content, size=19, color=INK, bold=False, align="lm"):
    d.text(at, content, anchor=align, fill=color, font=font(size, bold))


def seconds(s):
    return f"{s:04.1f}".replace(".", ",") + " с"


def bracket(d, roi):
    x, y, r, b = roi
    for px, dx in [(x, 1), (r, -1)]:
        for py, dy in [(y, 1), (b, -1)]:
            pts = [(px + dx * 20, py), (px, py), (px, py + dy * 20)]
            d.line(pts, fill=DARK, width=5)
            d.line(pts, fill=ORANGE, width=3)


def montage(wrist, side, item, run, setup, records):
    k = item["frame"]
    start = run["handoff"]
    n, fps = run["frames"], run["fps"]
    ik = item["phase"] in ASSIST
    active = item["phase"] == "policy" or ik
    color = TEAL if active else BLUE
    img = Image.new("RGB", EXTENT, DARK)
    img.paste(wrist, (0, 96))
    img.paste(side, (640, 96))
    d = ImageDraw.Draw(img)
    idx = run["id"].split("-")[-1]
    text(d, (24, 31), f"Эпизод {idx}", 27, INK, True)
    d.line((193, 20, 193, 43), fill="#42576A", width=2)
    text(d, (214, 32), "LeIsaac    /    SO-101", 20, SECONDARY)
    step = f"{setup['policy'].get('step', 7500):,}".replace(",", " ")
    phase = f"SmolVLA   ·   шаг {step}" if active else "Поиск   ·   YOLO26s"
    if ik:
        phase = "Коррекция   ·   IK"
        if item["phase"] == "retreat" and k >= n - 28:
            flag = {"placed": "Целиком на цели", "overlap": "Пересечение"}.get(
                run["outcome"], "Вне цели"
            )
            text(d, (1085, 32), flag, 18, TEAL if run["success"] else ORANGE, True, "mm")
    d.rounded_rectangle((662, 10, 968, 54), radius=11, fill="#123C36" if active else "#163751")
    d.ellipse((679, 27, 689, 37), fill=color)
    text(d, (705, 31), phase, 21, color, True)
    text(d, (1416, 31), seconds(k / fps) + "  /  " + seconds(n / fps), 21, INK, True, "rm")
    text(d, (24, 75), "Камера на запястье", 18, SECONDARY, True)
    text(d, (618, 75), "RGB   ·   640 × 480", 16, SECONDARY, False, "rm")
    text(d, (663, 75), "Вид сбоку сверху", 18, SECONDARY, True)
    text(d, (1416, 75), "Только для наблюдения", 16, SECONDARY, False, "rm")
    if not active or k == start:
        boxes = item["boxes"]
        for a, b, c, e, conf, _ in boxes:
            box = (max(1, int(a)), max(97, 96 + int(b)), min(638, int(c)), min(574, int(e) + 96))
            d.rectangle(box, outline=DARK, width=5)
            d.rectangle((box[0] + 1, box[1] + 1, box[2] - 1, box[3] - 1), outline=TEAL, width=3)
        x, y, r, b = setup["gate"]["roi_xyxy"]
        bracket(d, (x, y + 96, r, b + 96))
        values = [
            ("Точка поиска", str(item["station"] + 1)),
            ("Уверенность", f"{max(box[4] for box in boxes):.0%}" if boxes else "—"),
            ("В центре ROI", f"{item['confirmations']} из {setup['gate']['min_frames']}"),
        ]
    elif ik:
        values = [
            ("Этап", ASSIST[item["phase"]]),
            ("Раскрытие", f"{item['state'][5]:.0f}%"),
            ("Управление", seconds((k - start) / fps)),
        ]
    else:
        values = [
            ("Блок команд", str(item["chunk"] + 1)),
            ("Раскрытие", f"{item['state'][5]:.0f}%"),
            ("Управление", seconds((k - start) / fps)),
        ]
    for x, (title, value) in zip([25, 217, 425], values):
        text(d, (x, 609), title, 18, SECONDARY)
        text(d, (x, 653), value, 29, color, True)
    d.line((639, 96, 639, 695), fill="#384D5C", width=2)
    d.rectangle((0, 696, 1439, 703), fill="#294252")
    pos = max(1, round(1440 * (k + 1) / n))
    cut = round(1440 * (start if start is not None else n) / n)
    d.rectangle((0, 696, min(cut, pos), 703), fill=BLUE)
    if pos > cut:
        d.rectangle((cut, 696, pos, 703), fill=TEAL)
    d.line((cut, 696, cut, 703), fill=INK, width=3)
    return img


def load(p):
    return json.loads(p.read_bytes())


def checked(directory, manifest):
    r = load(directory / "result.json")
    if not r.get("full_video", True):
        raise ValueError("При отладке физики рендеринг выключен после начального подхода")
    f = [
        json.loads(line)
        for line in (directory / "trajectory.jsonl").read_text(encoding="utf8").splitlines()
    ]
    cfg, setup = manifest["config"], manifest["setup"]
    n = len(f)
    assert n == r["frames"] and r["fps"] == 30
    assert all(i == t["frame"] and abs(t["t"] - i / 30) < 1e-8 for i, t in enumerate(f))
    wrist = np.memmap(directory / "wrist.rgb", dtype=np.uint8, mode="r").reshape(n, 480, 640, 3)
    side = np.memmap(directory / "side.rgb", dtype=np.uint8, mode="r").reshape(n, 600, 800, 3)
    queries = load(directory / "inference.json")
    handoff = r["handoff"]
    assert len(queries) == r["model_calls"]
    assert sum(t["phase"] == "policy" for t in f) == r["policy_steps"]
    assert all(
        t["phase"] in ("move", "settle", "verify", "policy") or t["phase"] in ASSIST for t in f
    )
    if handoff is not None:
        plan = MotionPlan(setup, manifest["limits_rad"], f[handoff - 1]["target_rad"])
        assert handoff == queries[0]["frame"]
        assert f[handoff]["phase"] == "policy"
        k = cfg["gate"]["min_frames"]
        gate = Search(cfg, [0], 0)
        gate.settled(0, 0)
        for j, frame in enumerate(f[handoff - k + 1 : handoff + 1]):
            assert frame["confirmations"] == j + 1 and frame["station"] == f[handoff]["station"]
            t = 1000 * (j + 1) / 30
            ds = [Detection("flora_rabbit", b[4], tuple(b[:4])) for b in frame["boxes"]]
            gate.observe(t, t, t, ds, image_size=(640, 480), pose_ok=True)
        assert gate.phase == "HANDOFF"
    for i, row in enumerate(f):
        assert np.allclose(state_for_policy(row["q_rad"], setup), row["state"])
        if "boxes" in row:
            assert sha256(wrist[i]).hexdigest() == row["yolo_rgb_sha256"]
        if row["phase"] == "policy":
            chunk, index = divmod(i - handoff, cfg["policy"]["actions_per_replan"])
            reply = queries[chunk]
            assert row["chunk"] == chunk and reply["frame"] == i - index
            if index == 0:
                assert (
                    reply["state"] == row["state"]
                    and reply["rgb_sha256"] == sha256(wrist[i]).hexdigest()
                )
                assert np.shape(reply["actions"]) == (50, 6) and np.isfinite(reply["actions"]).all()
                block = plan.block(reply["actions"], cfg["policy"]["actions_per_replan"])
            assert reply["actions"][index] == row["raw_action"]
            cmd, clipped, limited = block[index]
            assert row["clipped"] == clipped and row["limited"] == limited
            assert np.allclose(cmd, row["target_rad"])
    if r.get("correction", {}).get("completed"):
        assert r["correction"]["intersection"] == r["success"]
        assert f[-1]["phase"] == "retreat"
        assert all(t["phase"] in ASSIST for t in f[handoff + r["policy_steps"] :])
        if r["success"]:
            assert all(
                t["resting"] and t["overlap_mm2"] > 1e-6 and t["q_rad"][5] > 0.8
                for t in f[-setup["stable_placement_steps"] :]
            )
    print("Verified", r["id"], n, "frames,", len(queries), "VLA queries", flush=True)
    return r, f, wrist, side


def encode(directory, manifest, out):
    r, records, wrist, side = checked(directory, manifest)
    files = {}
    with ExitStack() as stack:
        for name, w, h in [("dual", *EXTENT), ("wrist", 640, 480), ("side", 800, 600)]:
            path = out / (r["id"] + "-" + name + ".mp4")
            codec = stack.enter_context(av.open(str(path), "w", options={"movflags": "+faststart"}))
            stream = codec.add_stream("libx264", rate=30)
            stream.width, stream.height, stream.pix_fmt = w, h, "yuv420p"
            stream.options = {"preset": "veryfast", "crf": "17", "threads": "3"}
            files[name] = (path, codec, stream, w, h)
        for i, item in enumerate(records):
            a, b = Image.fromarray(wrist[i]), Image.fromarray(side[i])
            dual = montage(a, b, item, r, manifest["config"], records)
            for key, img in [("dual", dual), ("wrist", a), ("side", b)]:
                path, codec, stream, _, _ = files[key]
                frame = av.VideoFrame.from_image(img)
                frame.pts = i
                for packet in stream.encode(frame):
                    codec.mux(packet)
        for _, codec, stream, _, _ in files.values():
            for packet in stream.encode():
                codec.mux(packet)
    metadata = {}
    for name, (path, _, _, w, h) in files.items():
        with av.open(str(path)) as source:
            stream = source.streams.video[0]
            assert stream.average_rate == 30 and stream.codec_context.name == "h264"
            count, highest = 0, 0
            for i, frame in enumerate(source.decode(video=0)):
                assert (
                    frame.width == w
                    and frame.height == h
                    and abs(float(frame.time) - i / 30) < 1e-5
                )
                if i in (0, r["handoff"], r["frames"] // 2, r["frames"] - 1):
                    pixels = frame.to_ndarray(format="rgb24")
                    if name == "dual":
                        if i == r["handoff"]:
                            frame.to_image().save(out / (r["id"] + "-handoff.jpg"), quality=94)
                    else:
                        ref = wrist[i] if name == "wrist" else side[i]
                        highest = max(highest, float(np.abs(pixels.astype(np.int16) - ref).mean()))
                        assert highest < 10
                count += 1
            assert count == r["frames"]
        metadata[name] = dict(
            file=path.name,
            frames=count,
            fps=30,
            size=[w, h],
            sha256=sha256(path.read_bytes()).hexdigest(),
            sampled_rgb_error=round(highest, 3) if name != "dual" else None,
        )
        print("Decoded", path.name, count, flush=True)
    (out / (r["id"] + "-checks.json")).write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf8"
    )


def endings(run, manifest, out):
    """Контрольный лист с одним и тем же участком обзорной камеры на последнем такте."""
    runs = manifest["runs"]
    assert len(runs) == manifest["setup"]["sampling"]["angular_strata"]
    if not runs or not all(r.get("full_video") for r in runs):
        raise ValueError("Требуются полные двухкамерные записи гибридной серии")
    cols = 5
    w = cols * 290 + 16
    canvas = Image.new("RGB", (w, 125 + ((len(runs) + cols - 1) // cols) * 242), DARK)
    d = ImageDraw.Draw(canvas)
    hits = sum(r["success"] for r in runs)
    strict = sum(r["outcome"] == "placed" for r in runs)
    text(d, (20, 35), "SO-101   /   Укладка в LeIsaac", 29, INK, True)
    text(
        d,
        (20, 82),
        "Финальные кадры   ·   Квадрат 80 × 80 мм   ·   Под кадром указано расстояние между центрами",
        19,
        SECONDARY,
    )
    text(d, (w - 23, 35), f"С пересечением  {hits}/{len(runs)}", 26, TEAL, True, "rm")
    text(d, (w - 23, 82), f"Из них целиком   {strict}", 20, SECONDARY, True, "rm")
    for i, r in enumerate(runs):
        x, y = 16 + (i % cols) * 290, 118 + (i // cols) * 242
        raw = np.memmap(run / r["id"] / "side.rgb", dtype=np.uint8, mode="r").reshape(
            r["frames"], 600, 800, 3
        )
        canvas.paste(Image.fromarray(raw[-1, 360:548, 214:490]), (x, y))
        label, color = {"placed": ("Целиком", TEAL), "overlap": ("Частично", BLUE)}.get(
            r["outcome"], ("Промах", ORANGE)
        )
        d.rectangle((x, y + 188, x + 275, y + 228), fill="#192F40")
        text(d, (x + 10, y + 208), f"{i + 1:02d}", 18, SECONDARY, True)
        text(d, (x + 48, y + 208), label, 18, color, True)
        dist = f"{r['final']['distance_mm']:.1f}".replace(".", ",")
        text(d, (x + 264, y + 208), dist + " мм", 17, INK, False, "rm")
    canvas.save(out / "endings.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--episode", type=int)
    mode.add_argument("--endings", action="store_true")
    args = parser.parse_args()
    manifest = load(args.run / "run.json")
    output = args.run / "videos"
    output.mkdir(exist_ok=True)
    if args.endings:
        endings(args.run, manifest, output)
        return
    for r in manifest["runs"]:
        if args.episode and r["id"] != f"episode-{args.episode:02d}":
            continue
        encode(args.run / r["id"], manifest, output)


if __name__ == "__main__":
    main()
