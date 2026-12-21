"""Одна запись USB-камеры от открытия окна до закрытия. Без склеек и синтетических кадров."""

from fractions import Fraction
import argparse
import csv
import json
from pathlib import Path
import av


def export(folder, *, from_search=False):
    with (folder / "live.csv").open(encoding="ascii", newline="") as f:
        rows = list(csv.DictReader(f))
    serial = [int(row["frame"]) for row in rows]
    recorded = [float(row["time_s"]) for row in rows]
    if (
        not recorded
        or any(y <= x for x, y in zip(serial, serial[1:]))
        or any(y <= x for x, y in zip(recorded, recorded[1:]))
    ):
        raise ValueError("Непоследовательная запись")
    first = 0
    if from_search:
        # Одна непрерывная последовательность. Удаляем только ожидание до поиска.
        events = [json.loads(line) for line in (folder / "events.jsonl").read_bytes().splitlines()]
        run = next(
            (row["run"] for row in events if row["event"] == "play" and row["stage"] == "scan"),
            None,
        )
        if not run or not run.startswith("scan-") or Path(run).name != run:
            raise ValueError("Не найдено начало поиска")
        with (folder.parent / run / "steps.jsonl").open("rb") as f:
            first_frame = json.loads(f.readline())["cam_index"]
        first = max(0, serial.index(first_frame) - 8)
    offset = recorded[first] - recorded[0]
    out = folder / ("episode.mp4" if from_search else "continuous.mp4")
    tmp = out.with_suffix(".part.mp4")
    tb = Fraction(1, 90000)
    with (
        av.open(str(folder / "live.avi")) as inp,
        av.open(str(tmp), "w", options={"movflags": "+faststart"}) as dst,
    ):
        stream = dst.add_stream("libx264", rate=30)
        stream.width, stream.height = 640, 480
        stream.pix_fmt = "yuv420p"
        stream.time_base = stream.codec_context.time_base = tb
        stream.codec_context.thread_count = 3
        stream.options = {"crf": "18", "preset": "veryfast"}
        last = -1
        for i, (t, frame) in enumerate(zip(recorded, inp.decode(video=0), strict=True)):
            if i < first:
                continue
            clean = frame.reformat(width=640, height=480, format="yuv420p")
            last = max(last + 1, round((t - recorded[first]) / tb))
            clean.pts = last
            clean.time_base = tb
            for packet in stream.encode(clean):
                dst.mux(packet)
        for packet in stream.encode():
            dst.mux(packet)
    serial, recorded = serial[first:], recorded[first:]
    with av.open(str(tmp)) as v:
        times = [float(f.pts * f.time_base) for f in v.decode(video=0)]
    drift = max(abs(t - (r - recorded[0])) for t, r in zip(times, recorded, strict=True))
    if drift > 0.001:
        raise ValueError("Изменилась временная шкала")
    tmp.replace(out)
    summary = dict(
        path=out.name,
        frames=len(times),
        duration_s=times[-1],
        max_timestamp_error_s=drift,
        skipped_camera_frames=serial[-1] - serial[0] + 1 - len(serial),
        max_gap_s=max((y - x for x, y in zip(recorded, recorded[1:])), default=0.0),
    )
    summary.update(
        camera_first=serial[0], camera_last=serial[-1], source_start_s=offset, source="live.avi"
    )
    (folder / ("episode.json" if from_search else "video.json")).write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf8"
    )
    print(out, summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument(
        "--from-search",
        action="store_true",
        help="Дополнительная копия от начала сканирования до закрытия окна",
    )
    args = parser.parse_args()
    export(args.session, from_search=args.from_search)
