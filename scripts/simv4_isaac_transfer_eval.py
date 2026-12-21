"""Диагностика 20 старых передач RTX. Метки применяются только при сбросе и оценке."""

from __future__ import annotations

import hashlib
import json
import os
from types import SimpleNamespace

import numpy as np

from simv4_isaac_contract import file_sha, policy_contract, read
from src.simv4_cases import (
    CELL,
    SETUP,
    ROOT,
    TABLE,
    HZ,
    REST_WXYZ,
    hull,
    reset_pose,
    vertices,
    save,
)
from src.simv4_action import motion
from src.simv4_score import score, summary

IDS = tuple(f"episode-{i:02d}" for i in range(1, 21))
MODES = ("drop", "nominal", "fitted")
PRIMARY = "fitted"
VISION = "yolo-gpu-retry-aim"
WEIGHTS = "key4"
ARCHIVE = ROOT / "outputs/sim/vla-ir9vav0j"
FITS = ROOT / "outputs/rabbit-sim-v4-render/validation.json"
GOAL = np.asarray(CELL["goal_center_xy_m"], dtype=float)
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
ALIGN = dict(q_deg=0.1, center_mm=1.0, bottom_mm=1.0, angle_deg=1.0)
CODE = (
    "scripts/simv4_isaac_transfer.py",
    "scripts/simv4_isaac_transfer_eval.py",
    "scripts/simv4_isaac_contract.py",
    "scripts/simv4_isaac_archive.py",
    "scripts/simv4_physx.py",
    "scripts/so101_vla_task.py",
    "scripts/run_leisaac_pick_place.py",
    "scripts/simv4_render_validate.py",
    "src/simv4_cases.py",
    "src/simv4_score.py",
    "src/rabbit_placement.py",
    "src/simv4_action.py",
    "experiments/rabbit-sim-v4/hull.json",
    "sim/so101_pick_place.usda",
    "sim/robot.usda",
    "sim/workcell.usda",
    "configs/sim_workcell.json",
    "configs/sim_rabbit_vla_smooth.json",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(x):
    return hashlib.sha256(memoryview(np.ascontiguousarray(x)).cast("B")).hexdigest()


def checked(path, expected):
    require(file_sha(path) == expected, "Не совпадает SHA " + str(path))
    return path


def rows(path):
    result = [json.loads(x) for x in path.read_bytes().splitlines()]
    require(tuple(r["id"] for r in result) == IDS, "Изменён состав серии")
    return result


def qdistance(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    dot = float(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.rad2deg(2 * np.arccos(np.clip(abs(dot), 0, 1))))


def geometry(pose):
    p = vertices(pose)
    return 0.5 * (p.min(1) + p.max(1)), (p[:, :, 2].min(1) - TABLE) * 1000.0


def aligned_pose(center, yaw):
    center = np.asarray(center)
    p = reset_pose({"start": center[:2], "yaw": yaw})
    p[:3] += center - geometry(p)[0][0]
    np.testing.assert_allclose(geometry(p)[0][0], center, rtol=0, atol=1e-10)
    return p


def frame_record(uid, q, rgb):
    require(
        q.ndim == 2
        and 0 < len(q) <= 9
        and q.shape[1] == 6
        and q.dtype == np.float32
        and np.isfinite(q).all(),
        "Некорректные углы",
    )
    require(rgb.shape == (len(q), 480, 640, 3) and rgb.dtype == np.uint8, "Некорректные кадры")
    require(all(im.min() != im.max() for im in rgb), "Пустой кадр")
    return dict(id=uid, views=len(q), q_sha256=digest(q), rgb_sha256=digest(rgb))


def observation(folder, info):
    name = info["id"] + ".npz"
    with np.load(checked(folder / name, info["file_sha256"]), allow_pickle=False) as data:
        require(set(data.files) == {"q_rad", "rgb"}, "Постороннее поле у модели")
        q, rgb = data["q_rad"], data["rgb"]
    rec = frame_record(info["id"], q, rgb)
    require(info == dict(rec, file_sha256=info["file_sha256"]), "Искажено наблюдение")
    return q, rgb


def inputs(folder):
    x = read(folder / "items.json")
    require(tuple(r["id"] for r in x) == IDS, "Нужны все 20 передач")
    return x


def distribution(values):
    v = np.asarray(values, float)
    require(v.ndim == 1 and v.size and np.isfinite(v).all(), "Некорректная выборка")
    return np.percentile(v, [50, 90, 100]).round(6).tolist()


def prepare_episode(index, meta, fit, folder):
    from simv4_isaac_archive import frames_at, scan_ids

    uid = IDS[index]
    path = ARCHIVE / uid
    old = read(path / "result.json")
    h = old["handoff"]
    require(
        isinstance(h, int) and h > 0 and old["id"] == uid and old["fps"] == HZ,
        "Некорректная передача",
    )
    require(
        fit["episode"] == index + 1 and fit["frame"] == h and fit["yaw_fitted"],
        "Ошибочная подгонка",
    )
    x, y, yaw = old["reset"]
    require(
        old["reset"] == meta["setup"]["reset_xy_yaw"][index] and yaw == fit["reset_yaw"], "Сброс"
    )
    with (path / "trajectory.jsonl").open("rb") as log:
        prefix = [json.loads(next(log)) for _ in range(h + 1)]
    require(
        prefix[h]["phase"] == "policy" and prefix[h - 1]["phase"] == "verify",
        "Неизвестная граница поиска",
    )
    require(
        all(v["frame"] == i and abs(v["t"] - i / HZ) < 1e-7 for i, v in enumerate(prefix)),
        "Время поиска",
    )
    # frames_at проверяет длину исходной видеозаписи. После h не распаковывается ни одной строки журнала.
    capped = prefix + [None] * (old["frames"] - h - 1)
    take = scan_ids(prefix, h)
    require(
        take == sorted(set(take)) and take[-1] == h and take[0] >= 0,
        "В модель попал кадр после handoff",
    )
    images = np.empty((len(take), 480, 640, 3), "u1")
    angles = np.empty((len(take), 6), np.float32)
    for j, (q, image) in enumerate(frames_at(path / "wrist.rgb", capped, take, True)):
        angles[j], images[j] = q, image
    record = frame_record(uid, angles, images)
    dest = folder / "observations" / (uid + ".npz")
    if dest.is_file():
        with np.load(dest, allow_pickle=False) as olddata:
            require(
                set(olddata.files) == {"q_rad", "rgb"}
                and digest(olddata["rgb"]) == record["rgb_sha256"]
                and digest(olddata["q_rad"]) == record["q_sha256"],
                "Конфликт с неполной подготовкой",
            )
    else:
        np.savez(dest, q_rad=angles, rgb=images)
    record["file_sha256"] = file_sha(dest)
    del images
    observed = np.asarray([v["q_rad"] for v in prefix], np.float32)
    targets = np.asarray([v["target_rad"] for v in prefix[:h]], np.float64)
    centers = np.asarray([v["center_m"] for v in prefix], float)
    bottoms = np.asarray([v["bottom_mm"] for v in prefix], float)
    np.testing.assert_array_equal(observed[take], angles)
    np.testing.assert_allclose(fit["q_rad"], observed[h], rtol=0, atol=1e-7)
    # В старом сравнении рендеров использовали центр при frame=0, но изображение при frame=h.
    np.testing.assert_allclose(fit["center_m"], centers[0], rtol=0, atol=1e-8)
    require(np.isfinite(targets).all() and targets.shape == (h, 6), "Команды до передачи")
    home = np.deg2rad([meta["setup"]["scan_pan_deg"][0], *meta["setup"]["scan_remaining_deg"]])
    np.testing.assert_allclose(home, targets[0], rtol=0, atol=1e-7)
    nominal = aligned_pose(centers[h], yaw)
    fitted = aligned_pose(centers[h], fit["recovered_yaw"])
    np.testing.assert_allclose(
        fitted[:3] + centers[0] - centers[h], fit["pose_wxyz"][:3], rtol=0, atol=1e-6
    )
    require(qdistance(fitted[3:], fit["pose_wxyz"][3:]) < 0.001, "Ошибка системы координат")
    destination = folder / "reconstruction" / (uid + ".npz")
    np.savez(
        destination,
        home=home,
        observed=observed,
        targets=targets,
        centers=centers,
        bottoms=bottoms,
        take=np.array(take),
        nominal=nominal,
        fitted=fitted,
        reset=np.array([x, y, yaw]),
    )
    case = dict(
        id=uid,
        handoff=h,
        indices=take,
        reference_sha256=file_sha(destination),
        historical_result_sha256=file_sha(path / "result.json"),
        trajectory_sha256=file_sha(path / "trajectory.jsonl"),
        source="sim",
        task=old["task"],
        reset=old["reset"],
        fitted_yaw=fit["recovered_yaw"],
        angle_delta_deg=qdistance(nominal[3:], fitted[3:]),
        chroma_iou=fit["chroma_iou"],
        prehandoff_drift_mm=float(np.max(np.linalg.norm(centers - centers[-1], axis=1)) * 1000),
        drop_xy_shift_mm=float(np.linalg.norm(centers[h, :2] - [x, y]) * 1000),
    )
    return record, case


def prepare(folder, guard):
    guard()
    stage = folder / "prepare"
    meta = read(ARCHIVE / "run.json")
    fits = read(FITS)
    require(
        fits["source"] == ARCHIVE.relative_to(ROOT).as_posix()
        and len(fits["episodes"]) == len(IDS),
        "Не те исходные измерения",
    )
    require(
        meta["scene"]["control_hz"] == HZ
        and meta["scene"]["physics_hz"] == 120
        and tuple(meta["joint_names"]) == JOINTS,
        "Порядок суставов или частота",
    )
    for key in ("drives", "wrist", "light_intensity"):
        require(meta["setup"][key] == SETUP[key], "Изменилась настройка " + key)
    for key in (
        "table_surface_z_m",
        "goal_center_xy_m",
        "goal_size_xy_m",
        "robot_base_xyz_m",
        "figure_center_xyz_m",
    ):
        require(meta["scene"][key] == CELL[key], "Изменена сцена " + key)
    require(len(meta["setup"]["reset_xy_yaw"]) == len(IDS), "Не все сцены")
    require(not (stage / "result.json").exists(), "Подготовка уже завершена")
    stage.mkdir(parents=True, exist_ok=True)
    (stage / "observations").mkdir(exist_ok=True)
    (stage / "reconstruction").mkdir(exist_ok=True)
    items, cases = [], []
    for i, fit in enumerate(fits["episodes"]):
        guard()
        item, ref = prepare_episode(i, meta, fit, stage)
        items.append(item)
        cases.append(ref)
    save(stage / "observations/items.json", items)
    save(stage / "reconstruction/cases.json", cases)
    report = dict(
        schema="rtx-transfer-v1",
        n=len(cases),
        archive=meta["setup"]["policy_bundle"]["checkpoint"],
        archive_path=ARCHIVE.relative_to(ROOT).as_posix(),
        archive_sha256=file_sha(ARCHIVE / "run.json"),
        poses_sha256=file_sha(FITS),
        nominal_rest_wxyz=REST_WXYZ,
        goal=GOAL.tolist(),
        hz=HZ,
        approximation="Archive stores hull AABB but no rigid quaternion. Fitted yaw is an independent RGB fit.",
        alignment_limits=ALIGN,
        primary=PRIMARY,
        variants=list(MODES),
        input_sha256=file_sha(stage / "observations/items.json"),
        reconstruction_sha256=file_sha(stage / "reconstruction/cases.json"),
        total_views=sum(i["views"] for i in items),
        p50_p90_max={
            k: distribution([r[k] for r in cases])
            for k in ("angle_delta_deg", "prehandoff_drift_mm", "drop_xy_shift_mm", "chroma_iou")
        },
    )
    save(stage / "result.json", report)
    print("PREPARED", json.dumps(report), flush=True)


def predict(observations, stage, factory=None):
    # Нет обращений к журналам, файлам физики, исходным позам или целям при прогнозе.
    require(
        os.environ.get("SIMV4_RTX_WHITE") == "1"
        and os.environ.get("SIMV4_VISION") == VISION
        and os.environ.get("NVIDIA_TF32_OVERRIDE") == "0",
        "Неверная конфигурация зрения",
    )
    items = inputs(observations)
    if factory is None:
        from simv4_predict import make_policy

        contract = policy_contract(WEIGHTS, VISION)
        factory = make_policy
    else:
        require(stage.parent.name.startswith("fixture-"), "Только для unit tests")
        contract = dict(sha256="fixture", fixture=True)
    model = factory(SimpleNamespace(checkpoint=WEIGHTS, vision=VISION, budget=2150))
    require(model.sha == contract["sha256"], "Изменилась модель")
    stage.mkdir(exist_ok=False)
    save(stage / "policy.json", contract)
    count = 0
    with (stage / "episodes.jsonl").open("x", encoding="utf8", buffering=1) as out:
        for info in items:
            q, rgb = observation(observations, info)
            try:
                prediction = model.predict(list(zip(q, rgb, strict=True)))
                actions = np.asarray(prediction["actions"], float)
                require(
                    actions.shape == (8, 6) and np.isfinite(actions).all(), "Некорректные команды"
                )
                count += 1
            except ValueError as exc:
                prediction = dict(error=str(exc))
            row = dict(**info, prediction=prediction)
            out.write(json.dumps(row, allow_nan=False) + "\n")
            print("KEY4", info["id"], prediction.get("error", "predicted"), flush=True)
            del q, rgb
    report = dict(
        n=len(items),
        predicted=count,
        no_search=len(items) - count,
        input_sha256=file_sha(observations / "items.json"),
        policy_sha256=file_sha(stage / "policy.json"),
        weights_sha256=model.sha,
        predictions_sha256=file_sha(stage / "episodes.jsonl"),
        code={
            p: file_sha(ROOT / p)
            for p in (
                "scripts/simv4_predict.py",
                "scripts/simv4_smol.py",
                "src/simv4_features.py",
                "scripts/simv4_isaac_transfer_eval.py",
            )
        },
    )
    save(stage / "result.json", report)
    print("PREDICTIONS", json.dumps(report), flush=True)


def raw_usd_default():
    # Тот же расчёт начального центра USD, что в run_leisaac_pick_place.make_env_config.
    from run_leisaac_pick_place import cube_geometry

    cube = SimpleNamespace(prim_path="{ENV_REGEX_NS}/Scene/cube/cube", init_state=SimpleNamespace())
    corners = cube_geometry(ROOT / "sim/workcell.usda", cube, CELL["figure_center_xyz_m"])
    np.testing.assert_allclose(corners, hull(), atol=1e-6, rtol=0)
    return np.array([*cube.init_state.pos, *cube.init_state.rot], np.float32)


def drop_pose(raw, original):
    # so101_vla_task.reset_for_search, float32. Специализация quat_mul из Isaac Lab 2.3 для yaw.
    p = np.asarray(raw, dtype=np.float32).copy()
    p[:2] += np.asarray(original[:2] - np.array(CELL["figure_center_xyz_m"][:2]), np.float32)
    c, s = np.array([np.cos(original[2] / 2), np.sin(original[2] / 2)], np.float32)
    w, x, y, z = p[3:]
    a, b, d = s * (x + y), c * (w + z), c * (w - z)
    t = a + b + d
    k = np.float32(0.5) * (t + s * (x - y))
    p[3:] = [k - a + s * (y - z), k - t + c * (x + w), k - b + c * (y + z), k - d + s * (w - x)]
    return p


def reference(folder, item):
    path = folder / "prepare/reconstruction" / (item["id"] + ".npz")
    with np.load(checked(path, item["reference_sha256"]), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def prepare_metadata(folder):
    d = folder / "prepare"
    report = read(d / "result.json")
    require(
        report["n"] == len(IDS)
        and report["variants"] == list(MODES)
        and report["primary"] == PRIMARY
        and report["alignment_limits"] == ALIGN
        and report["goal"] == GOAL.tolist(),
        "Изменён протокол",
    )
    checked(d / "observations/items.json", report["input_sha256"])
    refs = read(checked(d / "reconstruction/cases.json", report["reconstruction_sha256"]))
    require(tuple(r["id"] for r in refs) == IDS, "Состав сцен")
    return report, refs


def predictions(folder, preparation, *, fixture=False):
    stage = folder / "predict"
    info = read(stage / "result.json")
    policy = read(checked(stage / "policy.json", info["policy_sha256"]))
    if fixture:
        require(folder.name.startswith("fixture-") and policy.get("fixture"), "Тестовый прогноз")
    else:
        require(
            policy["vision"] == VISION
            and policy["SIMV4_RTX_WHITE"] == "1"
            and policy["checkpoint"] == WEIGHTS
            and policy["sha256"] == info["weights_sha256"],
            "Подмена политики",
        )
    require(info["input_sha256"] == preparation["input_sha256"], "Прогнозы из другого архива")
    records = rows(checked(stage / "episodes.jsonl", info["predictions_sha256"]))
    for row, item in zip(records, inputs(folder / "prepare/observations"), strict=True):
        require(
            set(row) == set(item) | {"prediction"} and all(row[k] == v for k, v in item.items()),
            "Несовпадение SHA наблюдений",
        )
    return {r["id"]: r["prediction"] for r in records}


def search_alignment(ref, track):
    require(
        track.shape == (len(ref["observed"]), 21) and np.isfinite(track).all(),
        "Ошибка трека поиска",
    )
    centers, bottoms = geometry(track[:, 6:13])
    delta = np.linalg.norm(centers - ref["centers"], axis=1) * 1000
    qerr = np.abs(np.rad2deg(track[:, :6] - ref["observed"])).max(1)
    err = dict(
        q_deg=float(max(qerr[ref["take"]])),
        center_mm=float(max(delta[ref["take"]])),
        bottom_mm=float(max(abs(bottoms - ref["bottoms"]))),
        angle_deg=qdistance(track[-1, 9:13], ref["fitted"][3:]),
    )
    stable = bool(
        np.linalg.norm(track[-1, 13:16]) < 0.025 and np.linalg.norm(track[-1, 16:19]) < 0.5
    )
    return dict(
        **err,
        stable=stable,
        aligned=stable and all(err[k] <= v for k, v in ALIGN.items()),
        q_handoff_deg=float(qerr[-1]),
        q_all_deg=float(max(qerr)),
        center_handoff_mm=float(delta[-1]),
        center_delta_mm=((centers[-1] - ref["centers"][-1]) * 1000).tolist(),
        center_all_mm=float(max(delta)),
        angle_nominal_deg=qdistance(track[-1, 9:13], ref["nominal"][3:]),
        actual_pose_wxyz=track[-1, 6:13].tolist(),
        actual_q=track[-1, :6].tolist(),
    )


def reproduce(sim, ref, pose):
    # reset выполняет 30 тактов, reset_for_search выполнял 40. В журнале наблюдение до действия.
    first = sim.reset(pose, ref["home"], GOAL)
    require(np.isfinite(first).all(), "Некорректный сброс")
    tail = sim.step(np.tile(ref["home"], (10, 1)))
    search = sim.step(ref["targets"])
    return np.vstack([tail[-1], search]).astype(np.float32)


def control(pred, ref):
    if "error" in pred:
        return None, dict(outcome="no_search", success=False, full=False, detail=pred["error"])
    keys = np.array(pred["actions"], dtype=float)
    require(keys.shape == (8, 6) and np.isfinite(keys).all(), "Прогноз вне формата")
    try:
        commands, ends = motion(ref["targets"][-1], keys)
        if len(commands) + len(ref["targets"]) > 75 * HZ:
            raise ValueError("timeout")
    except ValueError as exc:
        return None, dict(outcome="unreachable", success=False, full=False, detail=str(exc))
    return commands, dict(keys=keys.tolist(), ends=ends.tolist())


def compare_repeated(search, original):
    q = float(np.max(abs(np.rad2deg(original[:, :6] - search[:, :6]))))
    center = float(np.max(np.linalg.norm(original[:, 6:9] - search[:, 6:9], axis=1)) * 1000)
    deg = qdistance(original[-1, 9:13], search[-1, 9:13])
    return dict(
        q_deg=q,
        center_mm=center,
        angle_deg=deg,
        matched=bool(q <= 0.1 and center <= 1.0 and deg <= 1.0),
    )


def aggregate(records, replay):
    r = dict(
        n=len(records),
        aligned=sum(row["start"]["aligned"] for row in records),
        p50_p90_max={
            k: distribution([row["start"][k] for row in records])
            for k in (*ALIGN, "angle_nominal_deg", "center_handoff_mm", "q_handoff_deg")
        },
    )
    if replay:
        r.update(summary(records))
        matched = [row for row in records if row["start"]["aligned"] and row["repeat"]["matched"]]
        r.update(
            repeat_matched=sum(row["repeat"]["matched"] for row in records),
            matched_n=len(matched),
            matched_success=sum(int(x["success"]) for x in matched),
            matched_full=sum(int(x["full"]) for x in matched),
        )
    return r


def proof(directory):
    return dict(
        episodes_sha256=file_sha(directory / "episodes.jsonl"),
        tracks_sha256={uid: file_sha(directory / (uid + ".npz")) for uid in IDS},
    )


def physical(folder, sim, stage, *, default=None, fixture=False):
    require(stage in ("reset", "replay"), "Неизвестный режим")
    if fixture or default is not None:
        require(fixture and folder.name.startswith("fixture-"), "Только unit tests")
    preparation, items = prepare_metadata(folder)
    dest = folder / stage
    replay = stage == "replay"
    raw = raw_usd_default() if default is None else default
    report = dict(
        n=len(items),
        stage=stage,
        primary=PRIMARY,
        default_pose=raw.tolist(),
        alignment_limits=ALIGN,
        prepare_sha256=file_sha(folder / "prepare/result.json"),
        code={p: file_sha(ROOT / p) for p in CODE},
        results={},
        files={},
        fixture=fixture,
    )
    if replay:
        pred = predictions(folder, preparation, fixture=fixture)
        reset = read(folder / "reset/result.json")
        for k in (
            "n",
            "default_pose",
            "prepare_sha256",
            "fixture",
            "primary",
            "alignment_limits",
            "code",
        ):
            require(reset[k] == report[k], "Изменилась настройка сброса " + k)
        report.update(
            reset_sha256=file_sha(folder / "reset/result.json"),
            predict_sha256=file_sha(folder / "predict/result.json"),
        )
    dest.mkdir(exist_ok=False)
    for mode in MODES:
        directory = dest / mode
        directory.mkdir()
        records = []
        with (directory / "episodes.jsonl").open("x", encoding="utf8", buffering=1) as out:
            for item in items:
                uid = item["id"]
                ref = reference(folder, item)
                pose = drop_pose(raw, ref["reset"]) if mode == "drop" else ref[mode]
                search = reproduce(sim, ref, pose)
                row = dict(id=uid, start=search_alignment(ref, search), handoff=item["handoff"])
                arrays = dict(initial_pose=pose, search=search)
                if replay:
                    path = folder / "reset" / mode / (uid + ".npz")
                    with np.load(
                        checked(path, reset["files"][mode]["tracks_sha256"][uid]),
                        allow_pickle=False,
                    ) as old:
                        row["repeat"] = compare_repeated(search, old["search"])
                    commands, meta = control(pred[uid], ref)
                    row.update(meta)
                    if commands is not None:
                        track = sim.step(commands)
                        row.update(score(track, GOAL))
                        arrays.update(commands=commands, track=track, ends=np.asarray(row["ends"]))
                np.savez(directory / (uid + ".npz"), **arrays)
                records.append(row)
                out.write(json.dumps(row, allow_nan=False) + "\n")
                print(
                    stage,
                    mode,
                    uid,
                    round(row["start"]["center_mm"], 4),
                    round(row["start"]["angle_deg"], 4),
                    row["start"]["aligned"],
                    row.get("outcome", ""),
                    flush=True,
                )
        report["results"][mode] = aggregate(records, replay)
        report["files"][mode] = proof(directory)
        print("PHYSICAL", mode, json.dumps(report["results"][mode]), flush=True)
    save(dest / "result.json", report)


def equal(a, b):
    if isinstance(a, dict):
        require(set(a) == set(b), "Изменены поля результата")
        for k, v in a.items():
            equal(v, b[k])
    elif isinstance(a, (list, float, np.floating)):
        np.testing.assert_allclose(a, b, atol=2e-5, rtol=1e-7)
    else:
        require(a == b, f"Расхождение {a} != {b}")


def verify(folder, guard, *, fixture=False):
    if fixture:
        require(folder.name.startswith("fixture-"), "Только для тестов")
    prep, items = prepare_metadata(folder)
    checked(ARCHIVE / "run.json", prep["archive_sha256"])
    checked(FITS, prep["poses_sha256"])
    observations = folder / "prepare/observations"
    obs = inputs(observations)
    pred = predictions(folder, prep, fixture=fixture)
    policy_info = read(folder / "predict/result.json")
    require(
        policy_info["n"] == len(IDS)
        and sum("actions" in x for x in pred.values()) == policy_info["predicted"],
        "Несовпадение числа прогнозов",
    )
    for p, sha in policy_info["code"].items():
        checked(ROOT / p, sha)
    # Проверяем входные пары по исходным RGB независимо от файлов экспорта.
    from simv4_isaac_archive import frames_at, scan_ids

    for item, info in zip(items, obs, strict=True):
        guard()
        uid = item["id"]
        ref = reference(folder, item)
        q, rgb = observation(observations, info)
        path = ARCHIVE / uid
        source = read(checked(path / "result.json", item["historical_result_sha256"]))
        h = source["handoff"]
        with checked(path / "trajectory.jsonl", item["trajectory_sha256"]).open("rb") as f:
            prefix = [json.loads(next(f)) for _ in range(h + 1)]
        indices = scan_ids(prefix, h)
        require(
            h == item["handoff"] and indices == item["indices"] and indices[-1] == h,
            "Граница передачи",
        )
        np.testing.assert_array_equal(ref["take"], indices)
        np.testing.assert_array_equal(
            ref["targets"], np.array([x["target_rad"] for x in prefix[:h]])
        )
        np.testing.assert_array_equal(ref["centers"], np.array([x["center_m"] for x in prefix]))
        np.testing.assert_array_equal(
            ref["observed"], np.array([x["q_rad"] for x in prefix], np.float32)
        )
        src = prefix + [None] * (source["frames"] - len(prefix))
        for j, (measured, image) in enumerate(frames_at(path / "wrist.rgb", src, indices, True)):
            require(
                np.array_equal(q[j], measured) and np.array_equal(rgb[j], image),
                "Несовпадение наблюдения",
            )
        del rgb, q
    results = {}
    for stage in ("reset", "replay"):
        replay = stage == "replay"
        report = read(folder / stage / "result.json")
        checked(folder / "prepare/result.json", report["prepare_sha256"])
        require(
            report["stage"] == stage
            and report["fixture"] == fixture
            and report["primary"] == PRIMARY
            and report["alignment_limits"] == ALIGN,
            "Изменён режим",
        )
        for p, sha in report["code"].items():
            checked(ROOT / p, sha)
        if replay:
            for dep in ("reset", "predict"):
                checked(folder / dep / "result.json", report[dep + "_sha256"])
        results[stage] = {}
        for mode in MODES:
            d = folder / stage / mode
            require(report["files"][mode] == proof(d), "Изменены треки или журнал")
            entries = rows(d / "episodes.jsonl")
            for item, row in zip(items, entries, strict=True):
                guard()
                uid = item["id"]
                ref = reference(folder, item)
                with np.load(d / (uid + ".npz"), allow_pickle=False) as z:
                    pose = (
                        drop_pose(report["default_pose"], ref["reset"])
                        if mode == "drop"
                        else ref[mode]
                    )
                    np.testing.assert_allclose(z["initial_pose"], pose, rtol=0, atol=1e-7)
                    search = z["search"]
                    equal(search_alignment(ref, search), row["start"])
                    expected = {"initial_pose", "search"}
                    if replay:
                        with np.load(
                            folder / "reset" / mode / (uid + ".npz"), allow_pickle=False
                        ) as original:
                            equal(compare_repeated(search, original["search"]), row["repeat"])
                        commands, meta = control(pred[uid], ref)
                        if commands is not None:
                            expected.update(("commands", "track", "ends"))
                            np.testing.assert_array_equal(z["ends"], meta["ends"])
                            np.testing.assert_allclose(z["commands"], commands, rtol=0, atol=1e-7)
                            require(z["track"].shape == (len(commands), 21), "Неполный трек")
                            meta.update(score(z["track"], GOAL))
                        equal(meta, {k: row[k] for k in meta})
                    require(set(z.files) == expected, "Неожиданные поля трека")
            aggregate_result = aggregate(entries, replay)
            equal(aggregate_result, report["results"][mode])
            results[stage][mode] = aggregate_result
    report = dict(
        verified=True,
        n=len(items),
        views=sum(x["views"] for x in obs),
        stages={
            s: file_sha(folder / s / "result.json")
            for s in ("prepare", "reset", "predict", "replay")
        },
        primary=PRIMARY,
        results=results,
    )
    save(folder / "verify.json", report)
    print("VERIFIED", json.dumps(report["results"]["replay"]), flush=True)
