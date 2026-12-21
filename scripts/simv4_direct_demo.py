"""Пользовательский режим --direct. Только SO-101 в PhysX и заранее видимая фигурка."""

from __future__ import annotations
import argparse
from datetime import datetime
from fractions import Fraction
import json
import math
import secrets
import subprocess
import sys
from simv4_budget import ROOT, OUT, SIM, check, free
from simv4_chunk_train import require, read, sha

CHECKPOINT = "direct-brisk"
PACK = 128


def validate_arguments(args):
    count = args.count
    begin = args.begin
    fps = getattr(args, "fps", 24)
    speed = getattr(args, "speed", 2.0)
    if not isinstance(count, int) or not 1 <= count <= 10000:
        raise ValueError("Количество эпизодов должно быть от 1 до 10 000")
    if begin is not None and (not isinstance(begin, int) or begin < 0 or begin + count > 1_000_000):
        raise ValueError("Начало и конец серии должны помещаться в диапазон индексов 0–999999")
    if (
        not isinstance(fps, int)
        or not 1 <= fps <= 30
        or not math.isfinite(speed)
        or not 0.1 <= speed <= 12
    ):
        raise ValueError("Укажите от 1 до 30 кадров/с и скорость от 0,1 до 12")
    return count, begin, fps, speed


def verify_assets(extended=False):
    import simv4_direct_final as proof
    from simv4_direct_register import CHOICE
    from src.benchmark_sources import matches_source

    require(sha(CHOICE) == proof.SEAL_SHA, "Изменён выбор прямой модели")
    choice = read(CHOICE)
    selected = choice["chosen"]
    require(selected["checkpoint"] == CHECKPOINT, CHECKPOINT)
    for path, digest in choice["runtime"].items():
        require(matches_source(path, sha(ROOT / path), digest), "Изменился файл " + path)
    d = OUT / CHECKPOINT
    weights = d / "best.safetensors"
    require(
        sha(weights) == selected["sha256"]
        and sha(d / "info.json") == selected["adapter_info_sha256"]
        and sha(d / "result.json") == selected["adapter_result_sha256"],
        "Изменились параметры адаптера",
    )
    info = read(d / "info.json")
    require(
        info["schema"] == "simv4-raw-50" and info["trainer"] == "direct-v1", "Не тот тип адаптера"
    )
    source = read(ROOT / "experiments/rabbit-real-v3-sim-v1/setup.json")["policy_bundle"]
    base = ROOT / source["checkpoint"] / "model.safetensors"
    require(info["source"]["sha256"] == source["sha256"], "Изменился путь к исходной модели")
    assets = [
        SIM / "python.bat",
        ROOT / ".cache/backbone/4cde9d208e19519c36917aa170fffc7e381aa0ad/config.json",
        ROOT / ".cache/simv4-render/raster_fast.dll",
        ROOT / ".cache/simv4-render/scene.npz",
        base,
    ]
    for path in assets:
        if not path.is_file():
            raise FileNotFoundError(path)
    if extended:
        require(sha(base) == source["sha256"], "Изменена базовая модель")
        for entry in source["files"]:
            if entry["path"] != "model.safetensors":
                require(sha(base.parent / entry["path"]) == entry["sha256"], entry["path"])
        print("Сверено файлов исполнения", len(choice["runtime"]))
        print("Исходная модель", base.relative_to(ROOT))
        print("Адаптер", CHECKPOINT, selected["sha256"])
    return selected


def call_physx(name, mode, begin, count, handoff):
    path = OUT / (name + ".log")
    cmd = [
        sys.executable,
        "-X",
        "utf8",
        "-B",
        "-u",
        "scripts/simv4_physx.py",
        "--run",
        name,
        "--mode",
        mode,
        "--split",
        "sector",
        "--begin",
        str(begin),
        "--count",
        str(count),
    ]
    if mode == "native":
        cmd.extend(["--checkpoint", CHECKPOINT, "--save-tracks", "--handoff", handoff])
    with path.open("xb") as log:
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        try:
            for line in proc.stdout:
                log.write(line)
                if line.startswith((b"CPU_READY", b"CLIENT_READY", b"BASELINE ", b"SIMV4_RESULT")):
                    print(line.decode("utf8", errors="replace").rstrip(), flush=True)
                    log.flush()
        finally:
            code = proc.wait()
    if code != 0:
        print(
            "\n".join(path.read_text("utf8", errors="replace").splitlines()[-18:]), file=sys.stderr
        )
        raise RuntimeError(f"Сбой симуляции, журнал {path}")


def inspect(name, handoff, begin, count, selected):
    import numpy as np
    from simv4_direct_final import audit_episode
    from simv4_chunk_extra import memory_check
    from src.simv4_cases import SETUP, cases, fingerprint
    from src.simv4_score import summary

    expected = cases("sector", count, begin)
    ids = [c["id"] for c in expected]
    source, base = OUT / handoff, OUT / name
    input_spec, spec = read(source / "run.json"), read(base / "run.json")
    args = spec["args"]
    require(
        input_spec["cases"] == spec["cases"] == expected
        and input_spec["hash"] == spec["hash"] == spec["source_sha"] == fingerprint(expected),
        name,
    )
    require(
        spec["sha256"] == selected["sha256"] and spec["setup"] == SETUP and spec["horizon"] == 10,
        name,
    )
    require(
        args["mode"] == "native"
        and args["checkpoint"] == CHECKPOINT
        and args["handoff"] == handoff,
        name,
    )
    with np.load(source / "initial.npz", allow_pickle=False) as f:
        require(f["uid"].tolist() == ids, handoff)
        home, poses = f["home"], f["pose_wxyz"]
    with np.load(source / "input.npz", allow_pickle=False) as f:
        require(f["uid"].tolist() == ids, handoff)
        q = f["q_rad"]
    with (base / "episodes.jsonl").open("rb") as stream:
        rows = [json.loads(line) for line in stream]
    result = read(base / "result.json")
    require(
        len(rows) == count and all(result[k] == v for k, v in summary(rows).items()),
        "Расхождение итогов",
    )
    data = dict(
        base=base,
        name=name,
        rows=rows,
        spec=spec,
        home=home,
        poses=poses,
        q=q,
        selected=selected,
        plan=dict(handoff=handoff),
    )
    details = []
    for i in range(count):
        if not i % 8:
            memory_check(1600)
        detail, _, _ = audit_episode(data, i)
        details.append(detail)
    audit = dict(
        name=name,
        source=handoff,
        initial_sha256=sha(source / "initial.npz"),
        camera_sha256=sha(source / "input.npz"),
        run_sha256=sha(base / "run.json"),
        episode_sha256=sha(base / "episodes.jsonl"),
        model_sha256=selected["sha256"],
        results=result,
        details=details,
    )
    with (base / "direct-audit.json").open("x", encoding="utf8") as stream:
        json.dump(audit, stream, ensure_ascii=False, allow_nan=False, indent=2)
    print(
        f"Проверено физических траекторий {count}, воспроизведено команд {count * 600}", flush=True
    )
    return data


def samples(fps, speed):
    # Ближайшие измеренные состояния, без интерполяции движений и вымышленных промежуточных кадров.
    frames = max(1, round(20 * fps / speed))
    return [round(600 * k / frames) for k in range(frames + 1)]


def render(data, fps, speed):
    from simv4_chunk_extra import memory_check

    memory_check(1800)
    from simv4_direct_video import Episode, compose, v
    from simv4_direct_final import rgb_frames
    from PIL import ImageDraw, Image
    import av
    import numpy as np

    v.guard(start=True)
    renderer = v.Renderer(v.SO101Kinematics(), data["spec"]["setup"], fast=True)
    dest = v.VIDEOS / data["name"]
    dest.mkdir(parents=True, exist_ok=False)
    tmp = dest / "replay.writing.mp4"
    movie = dest / "replay.mp4"
    n = min(len(data["rows"]), 3)
    ticks = samples(fps, speed)
    clips, serial = [], 0
    with av.open(str(tmp), mode="w", options={"movflags": "+faststart"}) as mux:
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
        for i, expected in enumerate(rgb_frames(data["plan"]["handoff"], n)):
            scene = Episode(data, i)
            print("Видео", scene.uid, f"{i + 1}/{n}", flush=True)
            clip = dict(
                id=scene.uid,
                track_sha256=scene.audit["track_sha256"],
                frame_start=serial,
                event_ticks=dict(scene.events),
                outcome=scene.final,
            )
            poster = min(ticks, key=lambda t: abs(t - scene.peak))
            previous = None
            for tick in ticks:
                if not serial % 50:
                    v.guard()
                if previous != tick:
                    canvas, wrist = compose(renderer, scene, tick)
                    draw = ImageDraw.Draw(canvas)
                    draw.rectangle((915, 8, 1189, 58), fill=v.BG)
                    v.write(
                        draw,
                        (1182, 33),
                        f"PhysX   /   {fps} кадров/с   /   ×{speed:g}".replace(".", ","),
                        19,
                        v.SUB,
                        "regular",
                        "rm",
                        width=265,
                    )
                    draw.rounded_rectangle((1415, 12, 1568, 55), radius=10, fill=v.BRAND)
                    v.write(draw, (1491, 32), f"Сцена {i + 1} из {n}", 20, v.AQUA, anchor="mm")
                    if tick == 0:
                        clip["first_rgb_mae"] = float(
                            np.abs(wrist.astype(np.int16) - expected).mean()
                        )
                        require(clip["first_rgb_mae"] < 1.0, scene.uid)
                        Image.fromarray(wrist).save(dest / f"{i + 1:02d}-initial-wrist.png")
                    if tick == poster:
                        canvas.save(dest / f"{i + 1:02d}-poster.png")
                    if tick == 600:
                        canvas.save(dest / f"{i + 1:02d}-final.png")
                    previous = tick
                frame = av.VideoFrame.from_image(canvas)
                frame.pts = serial
                frame.time_base = Fraction(1, fps)
                for packet in stream.encode(frame):
                    mux.mux(packet)
                serial += 1
            clip.update(frame_end_exclusive=serial)
            clips.append(clip)
        for packet in stream.encode():
            mux.mux(packet)
    require(serial == len(ticks) * n and len(clips) == n, "Неверное число кадров")
    video = v.verify_video(tmp, serial, fps)
    tmp.replace(movie)
    video["video"] = movie.name
    with (dest / "index.json").open("x", encoding="utf8") as stream:
        json.dump(
            dict(
                run=data["name"], video=video, speed=speed, frames_per_episode=ticks, episodes=clips
            ),
            stream,
            ensure_ascii=False,
            allow_nan=False,
            indent=2,
        )
    print("Два ракурса", movie, flush=True)
    return movie


def run(args, check_only=False):
    """Вход для rabbit-sim.cmd --direct. Этот путь не подключается к реальному SO-101."""
    count, begin, fps, speed = validate_arguments(args)
    print("SO-101 | PhysX | SmolVLA 50 × 6 |", CHECKPOINT, flush=True)
    print(
        "Заяц уже в поле зрения, белый квадрат фиксирован. Камера на запястье, суставы и постоянная фраза.",
        flush=True,
    )
    selected = verify_assets(extended=check_only)
    needed = dict(ram=5200, commit=5380, vram=3650, disk=1200 + 2 * count)
    if check_only:
        available = free()
        print("Сейчас доступно, МиБ", available)
        if any(available.get(k, 10**8) < v for k, v in needed.items()):
            print("Файлы проверены. Сейчас мало памяти для новой симуляции. Требуется, МиБ", needed)
        else:
            print("Проверка файлов и начального запаса памяти пройдена.")
        return
    if begin is None:
        begin = 910000 + secrets.randbelow(90000 - count + 1)
    name = "direct-demo-" + datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(3)
    repeat = [r".\rabbit-sim.cmd", "--direct", "--begin", str(begin), "--count", str(count)]
    if args.video:
        repeat.extend(["--video", "--speed", str(speed), "--fps", str(fps)])
    print("Повторить командой", " ".join(repeat), flush=True)
    check(**needed)
    OUT.mkdir(parents=True, exist_ok=True)
    first = None
    results = []
    packs = []
    for off in range(0, count, PACK):
        size = min(count - off, PACK)
        group = name if count <= PACK else f"{name}-{1 + off // PACK:03d}"
        source = group + "-input"
        print("Постановка камеры и запись стартовых наблюдений", size, flush=True)
        check(3100, 0, 1024, commit=2600)
        call_physx(source, "sector", begin + off, size, source)
        print("Прямое управление из SmolVLA. Журнал", OUT / group / "episodes.jsonl", flush=True)
        check(5200, 3650, 1024, commit=5380)
        call_physx(group, "native", begin + off, size, source)
        data = inspect(group, source, begin + off, size, selected)
        if first is None:
            first = data
        packs.append(group)
        results.extend(data["rows"])
    from src.simv4_score import summary

    total = summary(results)
    print(
        f"Подъёмов {total['lift']}/{count}, с пересечением {total['success']}/{count}, целиком {total['full']}/{count}",
        flush=True,
    )
    report = OUT / (name + "-summary.json")
    with report.open("x", encoding="utf8") as file:
        json.dump(
            dict(
                model=selected,
                begin=begin,
                count=count,
                packs=packs,
                totals=total,
                repeat=" ".join(repeat),
            ),
            file,
            ensure_ascii=False,
            allow_nan=False,
            indent=2,
        )
    print("Сводка", report, flush=True)
    if args.video:
        if count > 3:
            print("В видео записываются первые три эпизода независимо от результата.", flush=True)
        render(first, fps, speed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--begin", type=int)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--speed", type=float, default=2.0)
    args = parser.parse_args()
    run(args, check_only=args.check)


if __name__ == "__main__":
    main()
