"""Два ракурса одного исполненного трека pair100. Входы двигателя и IK здесь не вычисляются."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

import simv4_isaac_capped as base
from simv4_isaac_compact import file_sha, insist, read, save
from src.benchmark_sources import matches_source

c, f = base.c, base.f
SELF = Path(__file__).resolve()
RUN = "pair100-clip"
OUT = c.BASE / RUN
SOURCE = c.BASE / "pair100"
ORIGINAL = c.BASE / "pair100-rgb"
ID = "rtx_test-000000"
VERIFY_SHA = "9b845f3ff10418662b2a196a2ee4e05107616befee27d6bd5a8ac6b8eb814fb3"
TRACK = SOURCE / "replay" / (ID + ".npz")
TRACK_SHA = "a6ed16e8932ede305502251c0ef0dd78697eb2c43578c7ac46c113fa757bc34a"
CAMERAS = ("wrist", "overview")
HZ = 30
FRAMES = 654
SCAN = 201
BYTES = 640 * 480 * 3
BATCH = 132
STARTS = tuple(range(0, FRAMES, BATCH))
MINIMUM = 7720
NEW_LOOK_Z = 0.780
PROFILE = base.PROFILE
ROOT = c.ROOT
SETUP = c.SETTING
DEADLINE_RESERVES = (f.SOFT, f.HARD)


def settings():
    base.SELF = SELF
    base.REQUIRED = dict(base.REQUIRED, commit=MINIMUM, disk=2500)
    base.WINDOWS = {5: (MINIMUM, 150)}
    base.settings()


def chunks():
    for start in STARTS:
        for camera in CAMERAS:
            yield start, camera, min(BATCH, FRAMES - start)


def row(path):
    with path.open("r", encoding="utf8") as stream:
        first = json.loads(stream.readline())
    insist(first["id"] == ID, "Первый эпизод не совпадает")
    return first


def source():
    insist(
        file_sha(SOURCE / "verify.json") == VERIFY_SHA and file_sha(TRACK) == TRACK_SHA,
        "Изменился исходный физический трек",
    )
    verified = read(SOURCE / "verify.json")
    for path, expected in verified["series_sha256"].items():
        insist(file_sha(SOURCE / path) == expected, "Изменилась исходная серия " + path)
    for kind in ("predict", "replay"):
        folder = SOURCE / kind
        insist(
            file_sha(folder / "episodes.jsonl") == read(folder / "result.json")["episodes_sha256"],
            "Изменился журнал " + kind,
        )
    entry = row(SOURCE / "replay/episodes.jsonl")
    pred = row(SOURCE / "predict/episodes.jsonl")
    job = read(SOURCE / "submission.json")
    case = job["cases"][0]
    insist(
        case["id"] == ID
        and entry["track_sha256"] == TRACK_SHA
        and entry["prediction"] == pred["prediction"]
        and entry["search_steps"] == SCAN
        and entry["steps"] + SCAN == FRAMES
        and entry["outcome"] == "full"
        and verified["episodes"][0]["id"] == ID
        and verified["episodes"][0]["identical_scan"]
        and verified["render_profile"] == PROFILE
        and verified["split"] == "rtx_test",
        "Не та серия",
    )
    config = read(SETUP)
    overview = dict(config["overview"])
    overview["camera_look_at_xyz_m"] = [*overview["camera_look_at_xyz_m"][:2], NEW_LOOK_Z]
    overview["camera_resolution"] = [640, 480]
    files = [
        SELF,
        Path(base.__file__),
        Path(f.__file__),
        Path(c.__file__),
        Path(base.trim.__file__),
        c.JOINTS,
        c.PERFORMANCE,
        SETUP,
        c.USD,
        ROOT / "sim/workcell.usda",
        ROOT / "sim/robot.usda",
        ROOT / "sim/vendor/leisaac/assets/robots/so101_follower.usd",
        ROOT / "sim/vendor/leisaac/assets/scenes/table_with_cube/scene.usd",
        ROOT / "sim/vendor/flora_rabbit/source/flora_rabbit_family.usd",
    ]
    assets = {p.absolute().relative_to(ROOT).as_posix(): file_sha(p) for p in files}
    for p, expected in job["job"]["files"].items():
        if p in assets:
            insist(matches_source(p, assets[p], expected), "Другой файл рендера " + p)
    return dict(
        id=ID,
        verify_sha256=VERIFY_SHA,
        track_sha256=TRACK_SHA,
        render_profile=PROFILE,
        files=assets,
        size_wh=[640, 480],
        fps=HZ,
        frames=FRAMES,
        scan=SCAN,
        ends=entry["ends"],
        goal=case["goal"],
        height_mm=entry["height_mm"],
        margin_mm=entry["margin_mm"],
        distance_mm=entry["distance_mm"],
        wrist=config["wrist"],
        overview=overview,
        light_intensity=config["light_intensity"],
        scan_q_sha256=pred["q_sha256"],
        scan_rgb_sha256=pred["rgb_sha256"],
        weights=verified["weights"],
        block_starts=list(STARTS),
        warmup=24,
        hold=5,
        minimum_commit=MINIMUM,
        reserve_commit=f.SOFT,
    )


def states(meta):
    """Исходные состояния 30 Гц, без начального сброса, повторов и промежуточных кадров."""
    import numpy as np

    insist(file_sha(TRACK) == meta["track_sha256"] == TRACK_SHA, "Не тот SHA трека")
    with np.load(TRACK, allow_pickle=False) as d:
        scan = d["scan_track"]
        picked = d["track"]
        events = d["observations"]
        np.testing.assert_array_equal(d["ends"], meta["ends"])
    insist(
        scan.shape == (SCAN, 21) and picked.shape == (FRAMES - SCAN, 21), "Число шагов изменилось"
    )
    np.testing.assert_array_equal(events, [21, 42, 67, 90, 111, 133, 154, 178, 201])
    recording = np.concatenate((scan, picked), axis=0)
    insist(np.isfinite(recording).all(), "Пустые состояния")
    np.testing.assert_allclose(np.linalg.norm(recording[:, 9:13], axis=1), 1.0, atol=1e-5, rtol=0)
    q = scan[events - 1, :6].astype(np.float32)
    insist(c.digest(q) == meta["scan_q_sha256"], "Нарушен порядок углов скана")
    return np.ascontiguousarray(recording[:, :13]), events - 1


def overview_matrix(info):
    """Камера OpenGL. Локальное направление взгляда −Z, ось вверх +Y."""
    import numpy as np

    eye = np.array(info["camera_eye_xyz_m"], float)
    target = np.array(info["camera_look_at_xyz_m"], float)
    z = eye - target
    insist(np.linalg.norm(z) > 1e-8, "Совпали центр камеры и точка взгляда")
    z /= np.linalg.norm(z)
    x = np.cross([0.0, 0.0, 1.0], z)
    insist(np.linalg.norm(x) > 1e-8, "Нужен наклонный ракурс")
    x /= np.linalg.norm(x)
    result = np.eye(4)
    result[:3, :3] = np.column_stack((x, np.cross(z, x), z))
    result[:3, 3] = eye
    return result


def transforms(rig, q, p, view, offset, overview):
    import numpy as np

    insist(view in CAMERAS, "Неизвестный ракурс")
    matrices = rig.forward(q)
    rabbit = np.eye(4)
    rabbit[:3, :3] = c.rotate_wxyz(p[3:])
    rabbit[:3, 3] = p[:3]
    matrices["rabbit"] = rabbit
    matrices["camera"] = matrices["gripper"] @ offset if view == "wrist" else overview
    return matrices


def project(points, camera, fov):
    import numpy as np

    local = (np.asarray(points) - camera[:3, 3]) @ camera[:3, :3]
    insist(np.max(local[..., 2]) < 0.0, "Проекция за камерой")
    xy = local[..., :2] / (-local[..., 2:])
    focal = 320.0 / np.tan(np.deg2rad(fov) * 0.5)
    return np.array([320.0, 240.0]) + xy * [focal, -focal]


def plan(meta):
    import numpy as np

    track, events = states(meta)
    camera = overview_matrix(meta["overview"])
    fov = meta["overview"]["camera_horizontal_fov_deg"]
    mat = np.array([[x, y, 0.7202] for x in (0.06, 0.36) for y in (-0.21, 0.21)])
    rig = c.Rig()
    points = np.vstack([m[:3, 3] for state in track for m in rig.forward(state[:6]).values()])
    uv = project(np.vstack((mat, track[:, 6:9], points)), camera, fov)
    insist(np.all((uv > 0) & (uv < [640, 480])), "За границей в боковом ракурсе")
    for view in CAMERAS:
        ticks = [i for begin, v, n in chunks() if v == view for i in range(begin, begin + n)]
        insist(ticks == list(range(FRAMES)), "Пропуск или повтор кадров")
    jobs = len(tuple(chunks()))
    print(
        "VIDEO_PLAN",
        meta["id"],
        len(track),
        HZ,
        f"{len(track) / HZ:.2f}s",
        2 * len(track),
        "views",
        jobs,
        "jobs",
        uv.min(0).round(1),
        uv.max(0).round(1),
        "stations",
        events.tolist(),
        flush=True,
    )


def request(meta, d, start, view, count):
    insist((start, view, count) in chunks(), "Незаявленный диапазон")
    return dict(
        meta,
        run=d.name,
        start=start,
        camera=view,
        count=count,
        serial=True,
        requested_settings=c.profile(True, d),
        shader_seed=c.shader_seed(),
        rendered_inputs="replay.scan_track + replay.track",
    )


class ClipStage(f.SingleStage):
    def __init__(self, app, d, mark, job):
        self.view = job["camera"]
        self.overview = overview_matrix(job["overview"])
        super().__init__(app, d, mark)
        from pxr import UsdGeom
        import math

        cam = UsdGeom.Camera(self.stage.GetPrimAtPath(c.CAM))
        width = float(cam.GetHorizontalApertureAttr().Get())
        target_fov = (
            job["overview"]["camera_horizontal_fov_deg"]
            if self.view == "overview"
            else job["wrist"]["horizontal_fov_deg"]
        )
        if self.view == "overview":
            insist(
                cam.GetFocalLengthAttr().Set(width / (2 * math.tan(math.radians(target_fov) / 2))),
                "Не установлено фокусное расстояние",
            )
        focal = float(cam.GetFocalLengthAttr().Get())
        measured = math.degrees(2 * math.atan(width / (2 * focal)))
        insist(abs(measured - target_fov) < 0.0001, "Угол обзора")
        self.fov = measured

    def pose(self, q, p, goal):
        import numpy as np
        from pxr import UsdGeom, Gf, Usd

        matrices = transforms(self.model, q, p, self.view, self.relative, self.overview)
        self.stage.SetEditTarget(self.session)
        for name, matrix in matrices.items():
            insist(
                self.ops[name].Set(Gf.Matrix4d(*matrix.T.ravel().tolist())),
                "Не применена поза " + name,
            )
        insist(
            self.zone.Set(Gf.Vec3d(float(goal[0]), float(goal[1]), self.zone.Get()[2])),
            "Не применена цель",
        )
        cache = UsdGeom.XformCache(Usd.TimeCode.Default())
        for name, matrix in matrices.items():
            actual = np.asarray(
                cache.GetLocalToWorldTransform(self.stage.GetPrimAtPath(self.paths[name]))
            ).T
            np.testing.assert_allclose(actual, matrix, rtol=0, atol=1e-7)
        if self.tex is None:
            self.create_texture()
        return matrices["camera"].tolist()


def stream(stage, d, job, track, mark):
    import numpy as np

    results = []
    start = job["start"]
    count = job["count"]
    samples = track[start : start + count]
    insist(samples.shape == (count, 13), "Длина трека")
    with (d / "frames.rgb").open("xb", buffering=0) as stream:
        for i, state in enumerate(samples):
            f.ensure_budget(d)
            observed = stage.pose(state[:6], state[6:13], job["goal"])
            if not i:
                mark("texture_created")
            rgb, fmt = stage.image(job["warmup"] if not i else job["hold"])
            stage.buffer = None
            insist(
                rgb.shape == (480, 640, 3)
                and rgb.dtype == np.uint8
                and rgb.flags.c_contiguous
                and rgb.max() != rgb.min(),
                "Нет изображения",
            )
            if not i:
                mark("first_rgb")
            data = memoryview(rgb).cast("B")
            insist(stream.write(data) == BYTES, "Длина RGB")
            results.append(
                dict(
                    tick=start + i,
                    state_sha256=c.digest(state),
                    rgb_sha256=hashlib.sha256(data).hexdigest(),
                    camera_world_matrix=observed,
                    format=fmt,
                )
            )
            del data, rgb
            if (i + 1) % 30 == 0 or (i + 1) == count:
                print("VIDEO_TICK", job["camera"], start + i, "of", FRAMES, flush=True)
                save(d / "progress.json", dict(first=start, count=i + 1))
    insist(
        len(results) == count and len({r["rgb_sha256"] for r in results}) >= 2, "Нет новых кадров"
    )
    return results


def worker(d):
    app = stage = None
    try:
        gate = read(d / "gate.json")
        mx = f.ceiling(gate["samples"])
        insist(
            gate["max_job_mib"] == mx and gate["soft"] == f.SOFT and gate["hard"] == f.HARD,
            "Другие ограничения памяти",
        )
        limit = f.OwnLimit(mx)
        save(d / "limit.json", dict(pid=os.getpid(), **limit.read()))
        c.STOP["commit"] = f.SOFT
        c.ensure_budget = f.ensure_budget
        with (d / "phases.jsonl").open("x", encoding="utf8", buffering=1) as log:

            def mark(name):
                f.marker(log, limit, name)

            mark("attached")
            job = read(d / "job.json")
            insist(
                job == request(source(), d, job["start"], job["camera"], job["count"]),
                "Изменён источник или профиль рендера",
            )
            insist(
                f.memory()[0] + base.trim.private_bytes() // f.MIB >= mx + f.SOFT - 64,
                "Изменился резерв при запуске",
            )
            f.ensure_budget(d)
            if job["camera"] == "overview":
                c.CAM = "/World/CompactOverview"
            app = c.boot(d, True)
            mark("boot")
            track, _ = states(job)
            stage = ClipStage(app, d, mark, job)
            mark("usd")
            rows = stream(stage, d, job, track, mark)
            mark("saved")
            f.ensure_budget(d)
            heavy = sorted(c.BANNED & sys.modules.keys())
            insist(not heavy, "Лишние модули " + str(heavy))
            save(
                d / "result.json",
                dict(
                    views=rows,
                    job_sha256=file_sha(d / "job.json"),
                    fov=stage.fov,
                    hardware_renderer="rtx",
                    render_profile=PROFILE,
                    loaded_heavy=heavy,
                    events=stage.count,
                    camera=job["camera"],
                    **limit.read(),
                ),
            )
    except BaseException:
        (d / "error.txt").write_text(traceback.format_exc(), encoding="utf8")
        raise
    finally:
        if stage is not None:
            stage.close()
        if app is not None:
            app.shutdown()


def proof(d, job):
    insist(
        read(d / "job.json") == job
        and file_sha(d / "job.json") == read(d / "result.json")["job_sha256"],
        "Изменены условия задания",
    )
    gate = read(d / "gate.json")
    record = base.reserve(gate["samples"])
    cap = record["max_job_mib"] * f.MIB
    safety = read(d / "guard.json")
    stats = read(d / "resources.json")
    result = read(d / "result.json")
    applied = read(d / "settings.json")
    phases = [json.loads(line) for line in (d / "phases.jsonl").read_bytes().splitlines()]
    labels = [p["event"] for p in phases]
    insist(
        not (d / "STOP").exists()
        and not safety["stop"]
        and not safety["killed"]
        and not stats["stop"]
        and stats["exit_code"] == 0
        and safety["minimum"] >= f.SOFT
        and stats["reserve"]["commit"] == gate["soft"] == safety["soft"] == f.SOFT
        and stats["kill_commit"] == gate["hard"] == safety["hard"] == f.HARD
        and read(d / "limit.json")["job_limit"]
        == result["job_limit"]
        == gate["max_job_mib"] * f.MIB
        == cap
        and result["peak_job"] <= cap
        and all(m["job_limit"] == cap and m["commit"] >= f.SOFT for m in phases),
        "Запуск остановлен или не подтверждён лимит Job",
    )
    insist(
        result["hardware_renderer"] == "rtx"
        and not result["loaded_heavy"]
        and applied["render_profile"]
        == result["render_profile"]
        == job["render_profile"]
        == PROFILE
        and applied["requested"] == job["requested_settings"]
        and applied["observed"]["/renderer/active"] == "rtx"
        and applied["observed"]["/rtx/post/aa/op"] == 0
        and not stats["engine"]["registry_mismatch"]
        and stats["engine"]["compiler_limit_confirmed"] is True,
        "Иной профиль RTX",
    )
    expected = list(range(job["start"], job["start"] + job["count"]))
    insist(
        [r["tick"] for r in result["views"]] == expected
        and (d / "frames.rgb").stat().st_size == len(expected) * BYTES
        and job["camera"] == result["camera"]
        and labels.count("aov_readback") == len(expected)
        and labels[-1] == "saved"
        and "first_rgb" in labels,
        "Не все кадры сохранены",
    )
    names = (
        "job.json",
        "frames.rgb",
        "result.json",
        "gate.json",
        "guard.json",
        "phases.jsonl",
        "resources.json",
        "limit.json",
        "settings.json",
        "kit_options.json",
        "engine.log",
        "allocator.json",
    )
    return dict(
        folder=d.name,
        start=job["start"],
        camera=job["camera"],
        count=job["count"],
        limit_mib=cap // f.MIB,
        peak_mib=round(result["peak_job"] / f.MIB, 2),
        min_commit=safety["minimum"],
        elapsed_s=stats["wall"],
        files={name: file_sha(d / name) for name in names},
    )


def label(start, camera):
    return f"{camera}-{start:03d}"


def log_event(start, camera, event, **data):
    with (OUT / "attempts.jsonl").open("a", encoding="utf8", buffering=1) as h:
        h.write(
            json.dumps(
                dict(time_ns=time.time_ns(), start=start, camera=camera, event=event, **data)
            )
            + "\n"
        )


def block(meta, start, camera, count):
    item = read(OUT / (label(start, camera) + ".json"))
    d = c.folder(c.BASE, item["folder"])
    insist(d.name.startswith(RUN + "-" + label(start, camera) + "-r"), "Нарушен порядок каталога")
    expected = request(meta, d, start, camera, count)
    insist(proof(d, expected) == item, "Не совпадает сохранённый блок")
    return d, item


def render(meta, limit):
    OUT.mkdir(parents=True, exist_ok=True)
    header = OUT / "source.json"
    if header.exists():
        insist(read(header) == meta, "Исходные данные видео изменились")
    else:
        save(header, meta)
    done = 0
    for start, camera, count in chunks():
        key = label(start, camera)
        checkpoint = OUT / (key + ".json")
        if checkpoint.exists():
            block(meta, start, camera, count)
            print("VIDEO_CONFIRMED", key, flush=True)
            continue
        if done >= limit:
            print("VIDEO_PAUSED", key, flush=True)
            return
        for attempt in range(100):
            d = c.folder(c.BASE, f"{RUN}-{key}-r{attempt:02d}")
            if not d.exists():
                break
        else:
            raise RuntimeError("Нет допустимого номера запуска")
        task = request(meta, d, start, camera, count)
        log_event(start, camera, "begin", folder=d.name)
        try:
            print("VIDEO_BEGIN", key, count, flush=True)
            samples = base.preflight()
            log_event(start, camera, "gate", samples=samples)
            f.launch(d, task, samples)
            item = proof(d, task)
            save(checkpoint, item)
            log_event(start, camera, "complete", folder=d.name, sha256=file_sha(checkpoint))
            done += 1
            print("VIDEO_SAVED", key, count, item["min_commit"], flush=True)
        except BaseException as exc:
            trace = {
                file: read(d / file)
                for file in ("guard.json", "budget.json", "resources.json")
                if (d / file).exists()
            }
            log_event(start, camera, "interrupted", folder=d.name, reason=repr(exc), trace=trace)
            raise
    print("VIDEO_RENDERED", FRAMES, "x", len(CAMERAS), flush=True)


def checked_frames(stream, rows):
    for expected in rows:
        payload = stream.read(BYTES)
        insist(
            len(payload) == BYTES and hashlib.sha256(payload).hexdigest() == expected["rgb_sha256"],
            f"Нарушен кадр {expected['tick']}",
        )
        yield expected, payload
    insist(not stream.read(1), "Лишние байты в конце блока")


def scanned(meta):
    import numpy as np

    path = ORIGINAL / (ID + "-frames.npz")
    with np.load(path, allow_pickle=False) as fp:
        rgb, q = fp["rgb"], fp["q_rad"]
    insist(
        rgb.shape == (9, 480, 640, 3)
        and c.digest(rgb) == meta["scan_rgb_sha256"]
        and c.digest(q) == meta["scan_q_sha256"],
        "Не совпадают исходные кадры поиска",
    )
    return rgb


def verify(meta):
    import numpy as np

    insist(read(OUT / "source.json") == meta, "Изменена конфигурация")
    record, stops = states(meta)
    original = scanned(meta)
    rig = c.Rig()
    fixed = overview_matrix(meta["overview"])
    offset = np.eye(4)
    offset[:3, 3] = meta["wrist"]["position"]
    offset[:3, :3] = c.rotate_wxyz(meta["wrist"]["rotation_opengl_wxyz"])
    blocks = []
    comparisons = []
    ticks = {v: [] for v in CAMERAS}
    for start, camera, count in chunks():
        d, summary = block(meta, start, camera, count)
        blocks.append(summary)
        result = read(d / "result.json")
        fov = (
            meta[camera]["horizontal_fov_deg"]
            if camera == "wrist"
            else meta[camera]["camera_horizontal_fov_deg"]
        )
        insist(abs(result["fov"] - fov) < 0.0001, "Изменён FOV")
        with (d / "frames.rgb").open("rb") as stream:
            for item, image in checked_frames(stream, result["views"]):
                i = item["tick"]
                state = record[i]
                insist(item["state_sha256"] == c.digest(state), "Неверное состояние")
                camera_matrix = transforms(rig, state[:6], state[6:13], camera, offset, fixed)[
                    "camera"
                ]
                np.testing.assert_allclose(
                    camera_matrix, item["camera_world_matrix"], rtol=0, atol=1e-10
                )
                ticks[camera].append(i)
                if camera == "wrist" and i in stops:
                    j = int(np.where(stops == i)[0][0])
                    frame = np.frombuffer(image, np.uint8).reshape(480, 640, 3)
                    diff = np.abs(frame.astype(np.int16) - original[j])
                    comparisons.append(
                        dict(
                            tick=i,
                            view=j,
                            mae=round(float(diff.mean()), 5),
                            source_sha256=c.digest(original[j]),
                            clip_sha256=item["rgb_sha256"],
                        )
                    )
    insist(
        all(seq == list(range(FRAMES)) for seq in ticks.values()) and len(comparisons) == 9,
        "Пропуск синхронного ракурса",
    )
    report = dict(
        id=ID,
        source_sha256=file_sha(OUT / "source.json"),
        track_sha256=TRACK_SHA,
        attempts_sha256=file_sha(OUT / "attempts.jsonl"),
        views=list(CAMERAS),
        hz=HZ,
        frames_each=FRAMES,
        duration_s=FRAMES / HZ,
        blocks=blocks,
        original_scan=comparisons,
    )
    proof_path = OUT / "verify.json"
    if proof_path.exists():
        insist(read(proof_path) == report, "Изменено подтверждённое видео")
    else:
        save(proof_path, report)
    print(
        "VERIFIED_VIEWS",
        len(ticks["wrist"]),
        len(ticks["overview"]),
        "scan_MAE",
        [r["mae"] for r in comparisons],
        flush=True,
    )
    return report


def main():
    settings()
    child = os.environ.pop(f.WORKER, None)
    if child:
        return worker(c.folder(c.BASE, child))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "render", "verify"))
    parser.add_argument("--blocks", type=int, default=len(tuple(chunks())))
    args = parser.parse_args()
    meta = source()
    if args.mode == "plan":
        return plan(meta)
    if args.mode == "verify":
        return verify(meta)
    insist(1 <= args.blocks <= len(tuple(chunks())), "Неверное число блоков")
    render(meta, args.blocks)


if __name__ == "__main__":
    main()
