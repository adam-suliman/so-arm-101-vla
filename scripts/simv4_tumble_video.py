"""Свободное падение и перенос на одной временной шкале. Только подтверждённые треки."""

from __future__ import annotations

import argparse
from copy import copy
from fractions import Fraction
import json
from pathlib import Path
from time import perf_counter

import simv4_video as v
from simv4_tumble import PLAN, frozen
from simv4_tumble_audit import audit_drop
from src.simv4_render import _camera
from src.simv4_cases import HZ, TABLE, vertices
import numpy as np
from scipy.spatial.transform import Rotation


class Scene:
    def __init__(self, source, spec, row, local):
        self.folder = source
        self.split = spec["args"]["split"]
        self.index = spec["args"]["begin"] + local
        self.replay = ep = v.Replay(source, spec, local, {row["id"]: row})
        self.path = source / "drops" / ep.path.name
        if v.digest(ep.path) != row["track_sha256"] or v.digest(self.path) != row["drop_sha256"]:
            raise ValueError(f"Хеш записи расходится с журналом {ep.uid}")
        with np.load(self.path, allow_pickle=False) as data:
            pose, track = data["pose"], data["track"]
        if not audit_drop(ep.case, row, pose, track):
            raise ValueError("При непригодном сбросе нет траектории переноса")
        # До первого тика известны заданная обзорная поза и исходное состояние тела.
        reset = np.r_[v.read(source / "policy.json")["views"][0], pose, np.zeros(8)]
        self.track = np.vstack([reset, track])
        self.xyz = vertices(self.track[:, 6:13])
        self.height = (self.xyz[:, :, 2].min(1) - TABLE) * 1000
        centers = (self.xyz.min(1) + self.xyz.max(1))[:, :2] / 2
        self.drift = np.linalg.norm(centers - centers[0], axis=1) * 1000
        rot = Rotation.from_quat(np.roll(self.track[:, 9:13], -1, axis=1))
        self.angle = np.degrees((rot * rot[0].inv()).magnitude())
        moving = (
            (abs(self.height) >= 8)
            | (np.linalg.norm(self.track[:, 13:16], axis=1) >= 0.025)
            | (np.linalg.norm(self.track[:, 16:19], axis=1) >= 0.5)
        )
        self.still = int(np.flatnonzero(moving)[-1] + 1)
        self.last = len(track)
        if self.still > self.last - HZ + 1:
            raise ValueError("Слишком короткий интервал покоя")
        self.zoom = detail_camera(self.xyz)

    def samples(self, fps):
        # Точное начальное состояние и каждый измеренный такт движения. Сжимаем только покой.
        lead = np.zeros(max(1, round(fps * 0.4)), dtype=int)
        motion = np.arange(1, self.still + 1)
        rest = np.rint(np.linspace(self.still, self.last, max(2, round(fps * 0.5)) + 1)[1:]).astype(
            int
        )
        return np.r_[lead, motion, rest]

    def info(self):
        return dict(
            self.replay.info(),
            source=self.folder.name,
            split=self.split,
            index=self.index,
            original_run_sha256=v.digest(self.folder / "run.json"),
            drop_sha256=v.digest(self.path),
            drop_ticks_recorded=self.last,
            first_still_tick=self.still,
            release_pose_wxyz=self.track[0, 6:13].tolist(),
            settled_pose_wxyz=self.track[-1, 6:13].tolist(),
            clearance_mm=float(self.height[0]),
            reset_shift_mm=float(self.drift[-1]),
            reset_rotation_deg=float(self.angle[-1]),
        )


def detail_camera(xyz):
    """Один фиксированный план с запасом по проекциям всех вершин на протяжении падения."""
    points = xyz.reshape(-1, 3)
    center = (points.min(0) + points.max(0)) / 2
    eye = center + [0.225, 0.164 if center[1] > 0 else -0.164, 0.155]
    camera = _camera(eye, center)
    view = (points - eye) @ camera[:3, :3]
    if (view[:, 2] < 0.02).any():
        raise ValueError("Объект пересекает ближнюю плоскость")
    extent = np.abs(view[:, :2] / view[:, 2:]).max(axis=0)
    focal = float(np.min(np.array([312.0, 192.0]) / extent))
    return camera, (*v.PANEL, focal)


def selection(runs, indices):
    sources = {}
    requested_split = None
    for name in runs:
        root = (v.RUNS / name).resolve()
        if root.parent != v.RUNS.resolve():
            raise ValueError("Запрошен каталог вне эксперимента")
        run = v.read(root / "run.json")
        args = run["args"]
        split = args["split"]
        if (
            split not in ("dev", "control")
            or args["mode"] != "feedback"
            or args["vision"] != "yolo-gpu-retry-aim"
        ):
            raise ValueError("Нужна серия свободных сбросов key4")
        if requested_split is not None and requested_split != split:
            raise ValueError("Показ серий разработки и контроля выполняется отдельно")
        requested_split = split
        if split == "control":
            report = v.read(root / "audit.json")
            if (
                not report["rgb_replayed"]
                or report["n"] != args["count"]
                or report["cases"] != run["hash"]
            ):
                raise ValueError("Сначала завершите проверку контрольной серии с RGB")
        cases = frozen(split, args["begin"], args["count"])
        if (
            cases != run["cases"]
            or v.fingerprint(cases) != run["hash"]
            or v.read(root / "policy.json")["sha256"] != v.read(PLAN)["policy_sha256"]
        ):
            raise ValueError("Условия или контрольная точка не совпали с протоколом")
        if v.read(root / "result.json")["logs_sha256"] != v.digest(root / "episodes.jsonl"):
            raise ValueError("Нарушена целостность журнала")
        with (root / "episodes.jsonl").open(encoding="utf8") as stream:
            for local, (case, line) in enumerate(zip(cases, stream, strict=True)):
                index = args["begin"] + local
                if index in indices:
                    row = json.loads(line)
                    if row["id"] != case["id"] or index in sources:
                        raise ValueError(f"Неверный или повторный индекс {index}")
                    sources[index] = (root, run, row, local)
    missing = set(indices) - sources.keys()
    if missing:
        raise ValueError(f"В заданных частях серии отсутствуют сцены {sorted(missing)}")
    return [Scene(*sources[i]) for i in indices]


def draw_drop(renderer, scene, tick, fps, number, count):
    ep = scene.replay
    state = scene.track[tick]
    camera = copy(renderer)
    camera._side_pose, camera._side = scene.zoom
    image = v.Image.new("RGB", v.SIZE, v.BG)
    image.paste(v.arm_icon(), (28, 23))
    for x, view in ((32, renderer), (808, camera)):
        pixels = view.preview(state[:6], state[6:13], ep.goal)
        view_image = v.Image.fromarray(pixels).resize(v.PANEL, v.Image.Resampling.BILINEAR)
        image.paste(view_image, (x, 92))
    draw = v.ImageDraw.Draw(image)
    v.write(draw, (108, 46), "SO-101", 31, v.INK, "bold")
    v.write(draw, (233, 46), "/", 27, v.DIM, "regular")
    v.write(draw, (264, 46), ep.controller, 31, v.AQUA)
    v.write(draw, (628, 46), "Сброс перед поиском", 27, v.GOLD, width=333)
    v.write(draw, (1108, 47), "Повтор траектории PhysX", 21, v.SUB, "regular", "mm")
    v.write(draw, (1451, 48), f"{number}/{count}   {ep.uid}", 21, v.INK, "mono", "rm", width=208)
    tag = (
        "Старт"
        if tick == 0
        else "Покой"
        if tick >= scene.still
        else f"×{fps / HZ:.2g}".replace(".", ",")
    )
    draw.rounded_rectangle((1470, 26, 1568, 68), radius=9, fill=v.BRAND)
    v.write(draw, (1519, 46), tag, 22, v.GOLD, anchor="mm", width=86)
    v.camera_label(draw, 48, "Вид сбоку", "До начала поиска")
    v.camera_label(draw, 824, "Крупный план", "Заданная поза" if tick == 0 else "Измерения PhysX")
    for x in (438, 700, 977, 1243):
        draw.line((x, 701, x, 779), fill=v.LINE, width=2)
    status = (
        "Заданный старт"
        if tick == 0
        else "На коврике"
        if tick >= scene.still
        else "Свободное падение"
    )
    v.card(draw, 32, "До включения политики", status, color=v.GOLD, limit=386)
    v.card(draw, 468, "Высота над столом", v.decimal(max(0, scene.height[tick])), "мм")
    v.card(draw, 734, "Сдвиг центра", v.decimal(scene.drift[tick]), "мм")
    v.card(draw, 1010, "Поворот от старта", v.decimal(scene.angle[tick]) + "°")
    v.card(draw, 1278, "От начала сброса", str(round(tick / HZ * 1000)), "мс")
    # График показывает измеренное смещение по коврику от начала до текущего такта.
    v.write(draw, (32, 842), "Сдвиг по коврику", 21, v.SUB, "regular")
    x = np.linspace(254, 1556, scene.last + 1)
    y = 871 - scene.drift / max(float(scene.drift.max()), 1.0) * 55
    curve = list(zip(x.tolist(), y.tolist()))
    draw.line((254, 871, 1556, 871), fill=v.LINE, width=1)
    draw.line(curve, fill=v.LINE, width=3)
    if tick:
        draw.line(curve[: tick + 1], fill=v.GOLD, width=3, joint="curve")
    a, b = curve[tick]
    draw.ellipse((a - 6, b - 6, a + 6, b + 6), fill=v.GOLD)
    return image


def record(renderer, scenes, folder, args):
    tmp, target = folder / "replay.writing.mp4", folder / "replay.mp4"
    manifest = []
    serial = 0
    with v.av.open(str(tmp), "w", options={"movflags": "+faststart"}) as mux:
        encoder = mux.add_stream("libx264", rate=args.fps)
        encoder.width, encoder.height = v.SIZE
        encoder.pix_fmt = "yuv420p"
        encoder.codec_context.thread_count = 1
        encoder.options = {
            "crf": "17",
            "preset": "veryfast",
            "tune": "zerolatency",
            "x264-params": "threads=1:lookahead-threads=1",
        }

        def emit(image, n=1):
            nonlocal serial
            for _ in range(n):
                frame = v.av.VideoFrame.from_image(image)
                frame.pts = serial
                frame.time_base = Fraction(1, args.fps)
                for packet in encoder.encode(frame):
                    mux.mux(packet)
                serial += 1

        for number, scene in enumerate(scenes, 1):
            ep = scene.replay
            print("RENDER", number, ep.uid, v.guard(), flush=True)
            ep.verify_observations(renderer)
            intro = scene.samples(args.fps)
            part = dict(
                scene.info(),
                frame_start=serial,
                drop_ticks=intro.tolist(),
                sample_ticks=[],
                detections=[],
            )
            manifest.append(part)
            for i, tick in enumerate(intro):
                if i and i % 30 == 0:
                    v.guard()
                if not i or tick != intro[i - 1]:
                    image = draw_drop(renderer, scene, int(tick), args.fps, number, len(scenes))
                if i in (0, len(intro) - 1):
                    tag = "start" if i == 0 else "landed"
                    image.save(folder / f"{number:02d}-{tag}.png")
                emit(image)
            part["search_start"] = serial
            samples = ep.sequence(args.fps, args.speed)
            poster = int(np.argmin(abs(samples - ep.poster())))
            shown = set()
            for i, tick in enumerate(samples):
                if i % 40 == 0:
                    print("TRANSFER", number, i, len(samples), v.guard(), flush=True)
                tick = int(tick)
                image = v.compose(renderer, ep, tick, args.speed, number, len(scenes))
                count = 1
                if tick in ep.detections and tick not in shown:
                    shown.add(tick)
                    det = ep.detections[tick]
                    count += round(args.fps * args.highlight)
                    part["detections"].append(
                        dict(tick=tick + 1, frame=serial, frames=count, **det)
                    )
                    image.save(folder / f"{number:02d}-yolo-{det['trial']}.png")
                if i == poster:
                    part["poster_frame"] = serial
                    image.save(folder / f"{number:02d}-poster.png")
                part["sample_ticks"].extend([tick + 1] * count)
                emit(image, count)
            if shown != set(ep.detections):
                raise ValueError("Уменьшите ускорение, пропущен кадр YOLO")
            part["summary_start"] = serial
            final = v.compose(
                renderer, ep, ep.length - 1, args.speed, number, len(scenes), final=True
            )
            final.save(folder / f"{number:02d}-final.png")
            emit(final, round(args.fps * args.hold))
            part["frame_end_exclusive"] = serial
        for packet in encoder.encode():
            mux.mux(packet)
    tmp.replace(target)
    return v.verify_video(target, serial, args.fps), manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", nargs="+", default=["tumble4pilot", "tumble4rest"])
    p.add_argument(
        "--indices",
        nargs="+",
        type=int,
        default=[0, 1, 2, 42],
        help="Общие индексы от начала серии",
    )
    p.add_argument("--name", default="tumble4-dev")
    p.add_argument("--fps", type=int, default=12)
    p.add_argument("--speed", type=float, default=2.5)
    p.add_argument("--hold", type=float, default=2.0)
    p.add_argument("--highlight", type=float, default=0.85)
    flag = p.add_mutually_exclusive_group()
    flag.add_argument("--check-only", action="store_true")
    flag.add_argument("--stills-only", action="store_true")
    args = p.parse_args()
    if not __debug__:
        p.error("Отключать проверки через -O нельзя")
    if not (
        1 <= args.fps <= HZ
        and 0.1 <= args.speed <= 12
        and 0 <= args.hold <= 30
        and 0 <= args.highlight <= 10
    ):
        p.error("Некорректные параметры воспроизведения")
    if not args.check_only:
        print("VIDEO_BUDGET", v.guard(start=True), flush=True)
    scenes = selection(args.runs, args.indices)
    for scene in scenes:
        ep = scene.replay
        samples = ep.sequence(args.fps, args.speed)
        if not set(ep.detections).issubset(samples):
            p.error("Уменьшите ускорение или повысьте fps для показа всех детекций")
        target = len(scene.samples(args.fps)) + len(samples) + round(args.hold * args.fps)
        target += len(ep.detections) * round(args.highlight * args.fps)
        print(
            "CHECKED",
            ep.uid,
            "drop_mm",
            round(scene.drift[-1], 2),
            "rotation_deg",
            round(scene.angle[-1], 2),
            ep.result["outcome"],
            "planned_frames",
            target,
            flush=True,
        )
    if args.check_only:
        return
    folder = (v.VIDEOS / args.name).resolve()
    if folder.parent != v.VIDEOS.resolve():
        p.error("Недопустимое имя каталога")
    folder.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    renderer = v.Renderer(
        v.SO101Kinematics(),
        v.read(scenes[0].folder / "run.json")["setup"],
        fast=True,
        cache_views=0,
    )
    if args.stills_only:
        for number, scene in enumerate(scenes, 1):
            v.guard()
            ep = scene.replay
            ep.verify_observations(renderer)
            for label, tick in (
                ("start", 0),
                ("turn", int(np.argmax(scene.angle))),
                ("landed", scene.last),
            ):
                draw_drop(renderer, scene, tick, args.fps, number, len(scenes)).save(
                    folder / f"{number:02d}-{label}.png"
                )
            v.compose(
                renderer, ep, ep.length - 1, args.speed, number, len(scenes), final=True
            ).save(folder / f"{number:02d}-final.png")
        print("STILLS", folder)
        return
    info, clips = record(renderer, scenes, folder, args)
    result = dict(
        args=vars(args),
        playback=info,
        episodes=clips,
        render_seconds=perf_counter() - start,
        protocol_sha256=v.digest(PLAN),
        script_sha256=v.digest(Path(__file__)),
        parent_video_sha256=v.digest(Path(v.__file__)),
        policy_sha256=v.read(PLAN)["policy_sha256"],
        observation="CPU replay of PhysX. Detail camera used only before search. No additional policy input.",
        indexing="Video frames and series indices start at zero. Drop tick 0 is commanded reset, "
        "ticks 1..N are measured at 30 Hz. Search starts a new 1-based track at zero elapsed time.",
    )
    (folder / "manifest.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", "utf8"
    )
    print("VERIFIED", folder, info, flush=True)


if __name__ == "__main__":
    main()
