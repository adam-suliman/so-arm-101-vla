"""Добавить к исходной записи рамки и уверенность. Запускается в среде с PyAV."""

import json
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont

RUNS = Path("outputs/rabbit-yolo-v1/nms")
EXP = Path("experiments/rabbit-yolo-v1/nms")
OUT = RUNS / "videos"
DARK = "#101E29"
WHITE = "#F8FBFF"
MUTED = "#ADC2D1"
MINT = "#48F0B2"


def font(size, bold=False):
    face = "seguisb.ttf" if bold else "segoeui.ttf"
    for source in [
        Path("C:/Windows/Fonts") / face,
        Path("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"),
    ]:
        try:
            return ImageFont.truetype(str(source), size)
        except OSError:
            pass
    raise RuntimeError("Нужен шрифт Segoe UI или DejaVu Sans")


TITLE, TEXT, BOLD, SMALL = font(19, True), font(15), font(15, True), font(13, True)


def draw_frame(image, row, i):
    # Вся исходная область 640 × 480 расположена под полосой заголовка.
    boxes = row["predictions"][i]
    d = ImageDraw.Draw(image)
    for x1, y1, x2, y2, conf in boxes:
        x, y = max(0, round(x1)), max(0, round(y1))
        w, h = min(639, round(x2)), min(479, round(y2))
        if w <= x or h <= y:
            raise ValueError((x, y, w, h))
        d.rectangle((x - 1, y - 1, w + 1, h + 1), outline=DARK, width=4)
        d.rectangle((x, y, w, h), outline=MINT, width=2)
        # Для нескольких объектов показываем значение рядом с каждой рамкой.
        if len(boxes) > 1:
            a, b = min(x, 594), y - 21 if y > 22 else min(h + 1, 459)
            d.rectangle((a, b, a + 45, b + 19), fill=MINT)
            d.text((a + 22, b + 9), f"{conf:.0%}", anchor="mm", font=SMALL, fill=DARK)

    out = Image.new("RGB", (640, 532), DARK)
    out.paste(image, (0, 48))
    draw = ImageDraw.Draw(out)
    draw.text((16, 23), "YOLO26s", anchor="lm", font=TITLE, fill=WHITE)
    draw.line((113, 14, 113, 34), fill="#456070")
    draw.text(
        (130, 23),
        f"Эпизод {int(row['uid'].split(':')[-1]):02d}",
        anchor="lm",
        font=TEXT,
        fill=MUTED,
    )
    draw.text(
        (253, 23),
        f"{i / 30:04.1f} / {row['frames'] / 30:04.1f} с".replace(".", ","),
        anchor="lm",
        font=TEXT,
        fill=WHITE,
    )
    label = f"Кролик   {max(z[4] for z in boxes):.0%}" if boxes else "Нет детекции"
    draw.rounded_rectangle((482, 9, 624, 39), radius=8, fill="#124539" if boxes else "#243744")
    draw.text((553, 23), label, anchor="mm", font=BOLD, fill=MINT if boxes else MUTED)
    draw.rectangle((0, 528, 639, 531), fill="#334956")
    draw.rectangle((0, 528, round((i + 1) * 640 / row["frames"]) - 1, 531), fill=MINT)
    return out


def render(name):
    row = json.loads((RUNS / (name + ".json")).read_bytes())
    assert len(row["predictions"]) == row["frames"]
    outpath = OUT / (name + ".mp4")
    with (
        av.open(row["video"]) as src,
        av.open(str(outpath), "w", options={"movflags": "+faststart"}) as out,
    ):
        stream = out.add_stream("libx264", rate=30)
        stream.width, stream.height = 640, 532
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "16", "preset": "fast", "threads": "4"}
        count = 0
        for t, frame in enumerate(src.decode(video=0)):
            i = t - row["video_start"]
            if i < 0:
                continue
            if i >= row["frames"]:
                break
            image = draw_frame(frame.to_image(), row, i)
            video = av.VideoFrame.from_image(image)
            video.pts = i
            for packet in stream.encode(video):
                out.mux(packet)
            count += 1
        for packet in stream.encode():
            out.mux(packet)
        assert count == row["frames"]
    # Независимое полное чтение экспортированного H.264.
    with av.open(str(outpath)) as video:
        stream = video.streams.video[0]
        assert stream.codec_context.name == "h264" and stream.average_rate == 30
        captures = []
        n = 0
        for t, frame in enumerate(video.decode(video=0)):
            assert (frame.width, frame.height) == (640, 532) and abs(
                float(frame.time) - t / 30
            ) < 1e-5
            if t in [15, row["frames"] // 3, 2 * row["frames"] // 3, row["frames"] - 15]:
                captures.append(frame.to_ndarray(format="rgb24"))
            n += 1
        assert n == row["frames"]
        Image.fromarray(np.vstack([np.hstack(captures[:2]), np.hstack(captures[2:])])).save(
            OUT / (name + "-check.jpg"), quality=92
        )
        print(outpath, n, outpath.stat().st_size)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    for report in json.loads((EXP / "replay.json").read_bytes()):
        render(report["name"])
