"""Видеоповтор реальной последовательности PhysX. Первая попытка, возврат и новая локализация."""

from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
from fractions import Fraction
from time import perf_counter

for key in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "PXR_WORK_THREAD_LIMIT",
    "TBB_NUM_THREADS",
):
    os.environ[key] = "1"
os.environ.update(CUDA_VISIBLE_DEVICES="-1", SIMV4_RTX_WHITE="0")
from simv4_chunk_train import read, sha, require, ROOT, OUT
from simv4_chunk_extra import memory_check
from simv4_sought_retry import load_review, FINAL, LOCK
from simv4_sought_retry_audit import original_proof


def clip(name):
    base, out, head, scans = load_review(name)
    primary = original_proof(base)
    checked = read(out / "audit.json")
    result = read(out / "result.json")
    require(
        checked["result_sha256"] == sha(out / "result.json")
        and result["journal_sha256"] == sha(out / "episodes.jsonl")
        and result["header_sha256"] == sha(out / "run.json")
        and checked["script_sha256"] == sha(ROOT / "scripts/simv4_sought_retry_audit.py"),
        name,
    )
    rows = [json.loads(line) for line in (out / "episodes.jsonl").read_bytes().splitlines()]
    preferred = next((r for r in rows if r["cell"] == "rescued"), None)
    if preferred is None:
        preferred = next((r for r in rows if r["retry"]), rows[0])
    require(preferred["id"] == checked["video_id"], "Изменился выбор видео")
    i = head["ids"].index(preferred["id"])
    j = head["picks"][i]
    entries = [
        (base.folder, (base.cases[j], base.journal[j], base.records[j], primary["episodes"][j]))
    ]
    if preferred["retry"]:
        entries.append((out, (base.cases[j], scans[i], preferred, checked["episodes"][i])))
    return preferred, entries


def sampled(length, fps, speed):
    require(0 < length and 1 <= fps <= 30 and 0.1 <= speed <= 12, "Темп и длительность")
    n = max(1, round(length * fps / 30 / speed))
    return [round(length * j / n) for j in range(n + 1)]


def make(name, fps, speed, destination=None):
    memory_check(2900)
    import numpy as np
    import av
    from PIL import ImageDraw
    import simv4_sought_video as video
    from simv4_sought_env import directory, renderer

    v = video.v
    v.guard(start=True)
    row, entries = clip(name)
    scenes = [video.Episode(path, info) for path, info in entries]
    if len(scenes) == 2:
        require(np.array_equal(scenes[0].states[-1], scenes[1].states[0]), "Разрыв между попытками")
    dest = v.VIDEOS / directory(destination or name).name
    dest.mkdir(exist_ok=False, parents=True)
    temp = dest / "replay.writing.mp4"
    final = dest / "replay.mp4"
    camera = renderer()
    total = sum(s.n for s in scenes)
    ticks = sampled(total, fps, speed)
    layers = []
    for i, s in enumerate(scenes):
        layers.append(
            dict(
                attempt=i + 1,
                physical_ticks=s.n,
                tick_start=0 if not i else scenes[0].n,
                id=s.uid,
                events=dict(s.events),
                status=s.outcome,
                selected=s.row["selected"],
                exact_frames_verified=[],
                track_sha256=s.track_sha,
                scan_sha256=s.scan_sha,
                first_query=s.begin,
                return_start=s.end,
                detector=s.proposal,
            )
        )
    start = perf_counter()

    def canvas(i, t):
        state = scenes[i]
        frame = video.compose(camera, state, t, i, len(scenes), speed)
        d = ImageDraw.Draw(frame)
        d.rectangle((1410, 7, 1578, 60), fill=v.BG)
        d.rounded_rectangle((1415, 12, 1568, 55), radius=10, fill=v.BRAND)
        v.write(d, (1491, 32), f"Попытка {i + 1}/{len(scenes)}", 19, v.AQUA, anchor="mm", width=142)
        if len(scenes) > 1:
            d.rectangle((1100, 684, 1308, 733), fill=v.BG)
            v.write(d, (1100, 708), "От начала попытки", 19, v.SUB, "regular", width=198)
        if t in state.stamps or t in state.rgb:
            layers[i]["exact_frames_verified"].append(t)
        return frame

    last = None
    posters = [dict(s.posters) for s in scenes]
    with av.open(str(temp), mode="w", options={"movflags": "+faststart"}) as mux:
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
        for serial, stamp in enumerate(ticks):
            if serial % 90 == 0:
                memory_check(1800)
                v.guard()
            if serial % 360 == 0:
                print("RENDER", serial, len(ticks), round(perf_counter() - start, 1), flush=True)
            i = int(stamp > scenes[0].n)
            t = stamp - layers[i]["tick_start"]
            if last != stamp:
                frame = canvas(i, t)
                if t in posters[i]:
                    frame.save(dest / f"{i + 1:02d}-{posters[i].pop(t)}.png")
                last = stamp
            packet = av.VideoFrame.from_image(frame)
            packet.pts = serial
            packet.time_base = Fraction(1, fps)
            for pkt in stream.encode(packet):
                mux.mux(pkt)
        for pkt in stream.encode():
            mux.mux(pkt)
    for i, missing in enumerate(posters):
        for t, label in sorted(missing.items()):
            canvas(i, t).save(dest / f"{i + 1:02d}-{label}.png")
        layer = layers[i]
        observed = set(layer.pop("exact_frames_verified"))
        layer["verified_search_frames"] = len(set(scenes[i].rgb) & observed)
        layer["verified_vla_frames"] = len(set(scenes[i].stamps) & observed)
        if fps == 30 and speed == 1.0:
            require(
                len(scenes[i].stamps) == layer["verified_vla_frames"]
                and len(scenes[i].rgb) == layer["verified_search_frames"],
                "Потеря входов",
            )
    info = v.verify_video(temp, len(ticks), fps)
    temp.replace(final)
    info["video"] = final.name
    data = dict(
        schema="sought-retry-video-v1",
        uid=row["id"],
        cell=row["cell"],
        run=name,
        video=info,
        speed=speed,
        sim_hz=30,
        frames=ticks,
        attempts=layers,
        signal=row["gate"],
        first=row["primary_outcome"],
        retry=row["second_outcome"],
        protocol_sha256=sha(LOCK) if name == FINAL else None,
        script_sha256=sha(Path(__file__)),
        audit_sha256=sha(OUT / name / "audit.json"),
        wall_s=round(perf_counter() - start, 3),
        peak_mib=memory_check(1500)["peak_commit_mib"],
        selection="first rescue by index, otherwise first actual repeat or first scene",
        note="Two measured tracks joined at identical overview states. Contact and placement labels are retrospective.",
    )
    with (dest / "index.json").open("x", encoding="utf8") as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False, indent=2)
    print("VIDEO", final, info, flush=True)
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    p.add_argument("--dest")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--speed", type=float, default=1.0)
    a = p.parse_args()
    make(a.run, a.fps, a.speed, a.dest)
