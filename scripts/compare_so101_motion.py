"""Два независимых запуска в одинаковом масштабе времени, от кадра передачи SmolVLA."""

import argparse
from pathlib import Path

import av
from PIL import Image, ImageDraw

from render_sim_vla import ASSIST, checked, load, text, seconds, DARK, INK, ORANGE, SECONDARY, TEAL


def frame_pair(pair, k, trial):
    frame = Image.new("RGB", (1280, 1080), DARK)
    d = ImageDraw.Draw(frame)
    text(d, (18, 24), "SO-101    /    Эпизод " + trial[-2:], 22, INK, True)
    hybrid = "correction" in pair[1][0]
    title = "После поиска" if hybrid else "SmolVLA"
    text(d, (640, 24), title + "    ·    " + seconds(k / 30) + " из 20 с", 20, INK, True, "mm")
    text(d, (1262, 24), "LeIsaac    /    30 кадров/с    /    1×", 18, SECONDARY, False, "rm")
    for col, (label, color) in enumerate([("До настройки", ORANGE), ("После настройки", TEAL)]):
        x = 640 * col
        info, rows, wrist, side = pair[col]
        j = min(info["handoff"] + k, info["frames"] - 1)
        detail = "Вид сверху  /  Камера на запястье"
        if hybrid:
            label = "SmolVLA + IK" if col else "SmolVLA"
            detail = ASSIST.get(rows[j]["phase"], "Управляет SmolVLA")
            if info["handoff"] + k >= info["frames"]:
                outcome = {"placed": "Целиком", "overlap": "Пересечение"}.get(
                    info["outcome"], "Промах"
                )
                detail = outcome + "   /   Стоп-кадр"
        frame.paste(Image.fromarray(side[j]).resize((640, 480), Image.Resampling.BILINEAR), (x, 90))
        frame.paste(Image.fromarray(wrist[j]), (x, 574))
        d.rectangle((x, 47, x + 639, 89), fill="#302A26" if not col else "#103530")
        text(d, (x + 18, 67), label, 22, color, True)
        text(d, (x + 621, 67), detail, 17, SECONDARY, False, "rm")
    d.line((639, 47, 639, 1054), fill=DARK, width=4)
    d.rectangle((0, 1064, 1279, 1071), fill="#314B61")
    d.rectangle((0, 1064, round(1279 * (k + 1) / 600), 1071), fill=INK)
    return frame


def main(before, after):
    out = after / "videos"
    out.mkdir(exist_ok=True)
    path = out / "before-after.mp4"
    b, a = [load(p / "run.json") for p in (before, after)]
    for key in ("config", "scene", "model_sha256", "limits_rad"):
        assert a[key] == b[key]
    assert len(a["runs"]) == len(b["runs"]) > 0
    count = 0
    with av.open(str(path), "w", options={"movflags": "+faststart"}) as codec:
        stream = codec.add_stream("libx264", rate=30)
        stream.width, stream.height, stream.pix_fmt = 1280, 1080, "yuv420p"
        stream.options = {"preset": "veryfast", "crf": "17", "threads": "4"}
        for old, new in zip(b["runs"], a["runs"]):
            for key in ("reset", "seed", "id"):
                assert old[key] == new[key]
            trial = old["id"]
            pair = [checked(before / trial, b), checked(after / trial, a)]
            assert old["policy_steps"] == 600
            if "assist" in a["setup"]:
                assert old["initial"] == new["initial"] and old["handoff"] == new["handoff"]
                assert new["frames"] - new["handoff"] <= 600
            else:
                assert new["policy_steps"] == 600
            for k in range(600):
                img = frame_pair(pair, k, trial)
                if count == 37:
                    img.save(out / "preview.jpg", quality=95)
                frame = av.VideoFrame.from_image(img)
                frame.pts = count
                for packet in stream.encode(frame):
                    codec.mux(packet)
                count += 1
        for packet in stream.encode():
            codec.mux(packet)
    with av.open(str(path)) as video:
        assert video.streams.video[0].average_rate == 30
        frames = 0
        for frame in video.decode(video=0):
            assert (frame.width, frame.height) == (1280, 1080)
            assert abs(frame.time - frames / 30) < 1e-5
            frames += 1
        assert frames == count == 600 * len(a["runs"])
        print("Decoded", path, frames)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    params = parser.parse_args()
    main(params.before, params.after)
