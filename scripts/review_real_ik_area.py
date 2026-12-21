"""Создаёт сводку и ускоренный разбор проходов из журналов. Подключений к стенду нет."""

import argparse
import json
from pathlib import Path
import av
import cv2
import numpy as np


def records(p):
    return [json.loads(line) for line in p.read_bytes().splitlines()]


def review(root, output, continuation=None, stride=2, append=()):
    events = records(root / "events.jsonl")
    health = records(root / "health.jsonl")
    folders = {root.name: root}
    if continuation:
        follow = records(continuation / "events.jsonl")
        if follow[0].get("previous") != events[-1].get("run") or root.parent != continuation.parent:
            raise ValueError("Не связанные друг с другом проходы")
        previous_trial = events[-1]["trial"]
        events.extend(dict(e, trial=previous_trial, series=continuation.name) for e in follow)
        folders[continuation.name] = continuation
        health.extend(records(continuation / "health.jsonl"))
    for first, folder in append:
        if folder.parent != root.parent or folder.name in folders or first < events[-1]["trial"]:
            raise ValueError("Порядок проходов или каталог")
        extra = records(folder / "events.jsonl")
        if extra[0]["t"] < events[-1]["t"] or extra[0]["trial"] != 1:
            raise ValueError("Время или номер прохода")
        folders[folder.name] = folder
        events.extend(dict(e, trial=first + e["trial"] - 1, series=folder.name) for e in extra)
        health.extend(records(folder / "health.jsonl"))
    report = dict(
        series=root.name,
        peak_temperature_c=np.max([r["temp"] for r in health], axis=0).tolist(),
        motion=[],
        observations=[],
        results=[],
        speed=stride,
        series_order=list(folders),
        continuation=continuation.name if continuation else None,
    )
    with av.open(str(output), "w") as dst:
        stream = dst.add_stream("libx264", rate=30)
        stream.width, stream.height = 640, 480
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "18", "preset": "veryfast"}

        def emit(img, title):
            buf = img.copy()
            cv2.rectangle(buf, (0, 0), (640, 29), (24, 24, 24), -1)
            cv2.putText(
                buf,
                title,
                (10, 21),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.56,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            for pkt in stream.encode(av.VideoFrame.from_ndarray(buf, format="bgr24")):
                dst.mux(pkt)

        for e in events:
            title = f"SO101   |   {e['trial']}   |   "
            if e["event"] == "play":
                folder = root.parent / e["run"]
                file = folder / "steps.jsonl"
                if not file.exists():
                    continue
                rows = records(file)
                if not rows:
                    continue
                if (folder / "wrist.bgr").stat().st_size != len(rows) * 480 * 640 * 3:
                    raise ValueError(f"Размер видео расходится с журналом {folder}")
                raw = np.memmap(
                    folder / "wrist.bgr", dtype=np.uint8, mode="r", shape=(len(rows), 480, 640, 3)
                )
                ts = np.array([r["time"] for r in rows])
                x, u = [np.array([r[k] for r in rows]) for k in ("state", "action")]
                report["motion"].append(
                    dict(
                        trial=e["trial"],
                        run=e["run"],
                        frames=len(rows),
                        elapsed_s=round(ts[-1] - ts[0], 3),
                        max_gap_s=float(np.max(np.diff(ts), initial=0)),
                        last_phase=rows[-1]["phase"],
                        max_error=np.max(abs(u - x), axis=0).round(3).tolist(),
                    )
                )
                for i in range(0, len(rows), stride):
                    r = rows[i]
                    text = r["phase"] if r["phase"].isascii() else "scan"
                    if i >= stride and ts[i] - ts[i - stride] > 0.5:
                        for _ in range(18):
                            emit(raw[i - stride], title + "Operator pause (shortened)")
                    emit(raw[i], title + f"{text}   |   {i}/{len(rows)}   |   {stride}x")
                if (folder / "failure.json").exists():
                    report["motion"][-1]["stop"] = json.loads(
                        (folder / "failure.json").read_bytes()
                    )
                    for _ in range(48):
                        emit(
                            raw[-1],
                            title + ("STOP   |   resume from hold" if continuation else "STOP"),
                        )
                if (folder / "end-release.png").exists():
                    for _ in range(36):
                        emit(raw[-1], title + "After release")
            elif e["event"] == "seen":
                d = folders[e.get("series", root.name)] / e["folder"]
                data = json.loads((d / "detections.json").read_bytes())
                boxes = data["history"][-1]["boxes"]
                caption = f"YOLO   {boxes[0][4]:.2f}" if boxes else "YOLO   -"
                if e["obs"]:
                    caption += "   |   accepted"
                img = cv2.imread(str(d / "display.png"))
                for _ in range(20):
                    emit(img, title + caption)
                report["observations"].append(
                    dict(
                        trial=e["trial"],
                        series=d.parent.name,
                        view=e["folder"],
                        det=boxes,
                        obs=e["obs"],
                        hint=e["hint"],
                        ms=[r["ms"] for r in data["history"]],
                    )
                )
            elif e["event"] in ("result", "unreachable"):
                report["results"].append(e)
        for pkt in stream.encode():
            dst.mux(pkt)
    with av.open(str(output)) as src:
        report["video_frames"] = sum(1 for _ in src.decode(video=0))
    output.with_suffix(".json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8"
    )
    print(output, report["video_frames"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("series", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--continuation", type=Path)
    parser.add_argument(
        "--append", nargs=2, action="append", default=[], metavar=("FIRST_TRIAL", "SERIES")
    )
    parser.add_argument("--speed", type=int, choices=[1, 2], default=2)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".json").exists():
        raise FileExistsError(args.output)
    review(
        args.series.resolve(),
        args.output,
        args.continuation.resolve() if args.continuation else None,
        args.speed,
        [(int(n), Path(s).resolve()) for n, s in args.append],
    )
