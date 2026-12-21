"""Протокол сравнения LeIsaac с simv4_run.evaluate без импорта симулятора или политики."""

from __future__ import annotations

import hashlib
import json
import os
import time
from types import SimpleNamespace

import numpy as np

from src.simv4_action import motion, scan_motion
from src.simv4_cases import CELL, HZ, ROOT, SETUP, SEEDS, cases, fingerprint, reset_pose, save
from src.simv4_score import score, summary
from src.simv4_wrist import stations
from simv4_isaac_contract import RTX_WHITE, file_sha, inside, policy_contract

SOURCE = (
    "scripts/simv4_isaac.py",
    "scripts/simv4_isaac_env.py",
    "scripts/simv4_isaac_eval.py",
    "scripts/simv4_isaac_contract.py",
    "scripts/simv4_budget.py",
    "src/rabbit_sim.py",
    "sim/vendor/leisaac/assets/robots/so101_follower.usd",
    "sim/vendor/leisaac/assets/scenes/table_with_cube/scene.usd",
    "scripts/run_leisaac_pick_place.py",
    "scripts/so101_vla_task.py",
    "scripts/simv4_client.py",
    "scripts/simv4_predict.py",
    "scripts/simv4_smol.py",
    "scripts/simv4_teacher.py",
    "experiments/rabbit-sim-v4/teacher_reference.py",
    "src/simv4_action.py",
    "src/simv4_cases.py",
    "src/simv4_score.py",
    "src/simv4_wrist.py",
    "src/simv4_features.py",
    "src/rabbit_placement.py",
    "scripts/so101_kinematics.py",
    "experiments/rabbit-sim-v4/hull.json",
    "experiments/rabbit-sim-v4-wrist/shape.json",
    "sim/robot.usda",
    "sim/workcell.usda",
    "sim/so101_pick_place.usda",
    "configs/sim_rabbit_vla_smooth.json",
    "configs/sim_workcell.json",
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(arr):
    return sha(np.ascontiguousarray(arr).tobytes())


def plan(a):
    if a.split not in SEEDS and a.split not in (
        "dev_base",
        "dev_tip",
        "dev_goal",
        "dev_near",
        "demo",
        "train_flush",
        "train_anywhere",
        "dev_flush",
        "dev_anywhere",
        "test_flush",
        "test_anywhere",
        "demo_anywhere",
        "sides_train",
        "sides_dev",
        "sides_demo",
        "sides_test",
    ):
        raise ValueError("Некорректная выборка " + a.split)
    commands, observations = scan_motion(stations())
    return dict(
        mode=a.mode,
        run=a.run,
        split=a.split,
        count=a.count,
        begin=a.begin,
        hz=HZ,
        physics_profile=a.physics_profile,
        device=a.device,
        search_steps=len(commands),
        vision=a.vision,
        checkpoint=a.checkpoint,
        from_scan=a.from_scan,
        predictions=a.predictions,
        SIMV4_RTX_WHITE=RTX_WHITE,
        observations=observations.tolist(),
        views=len(observations),
        render_tail=a.render_tail,
        lean=a.lean,
        rtx=a.mode != "predict" and not (a.mode == "replay" and a.lean),
    )


def protocol(a):
    return dict(
        seed=a.seed,
        device=a.device,
        physics_profile=a.physics_profile,
        hz=HZ,
        SIMV4_RTX_WHITE=RTX_WHITE,
        setup=fingerprint(SETUP),
        cell=fingerprint(CELL),
        render_tail=a.render_tail,
        lean=a.lean,
        scan_sha256=digest(scan_motion(stations())[0]),
    )


def read(path):
    return json.loads(path.read_bytes())


def episodes(directory):
    rows = [
        json.loads(line) for line in (directory / "episodes.jsonl").read_text("utf8").splitlines()
    ]
    if len(rows) != len({r["id"] for r in rows}):
        raise ValueError("Повторный идентификатор сцены")
    return rows


def same_scenes(actual, expected):
    """Допускаем округление младших разрядов scipy в Python 3.11 Kit и 3.12 политики."""
    if len(actual) != len(expected):
        return False
    for row, ref in zip(actual, expected, strict=True):
        if row.keys() != ref.keys():
            return False
        for k, value in row.items():
            if k in ("start", "goal", "yaw"):
                if np.shape(value) != np.shape(ref[k]) or not np.allclose(
                    value, ref[k], rtol=0.0, atol=1e-12
                ):
                    return False
            elif value != ref[k]:
                return False
    return True


def source_files(split):
    files = SOURCE
    if split.startswith("sides_"):
        files = (*files, "src/simv4_support.py", "experiments/rabbit-sim-v4/supports.json")
    return {p: file_sha(ROOT / p) for p in files}


def metadata_files(directory, a):
    names = ["run.json", "episodes.jsonl"]
    if a.mode in ("learned", "predict", "replay"):
        names.append("policy.json")
    if (directory / "submission.json").is_file():
        names.append("submission.json")
    return {name: file_sha(directory / name) for name in names}


def input_hashes(a, base):
    return {
        run: file_sha(inside(base, run) / "result.json")
        for run in (a.from_scan, a.predictions)
        if run
    }


def check_metadata(directory):
    meta = read(directory / "run.json")
    result = read(directory / "result.json")
    a = SimpleNamespace(**meta["args"])
    if (
        a.run != directory.name
        or result.get("files") != metadata_files(directory, a)
        or meta.get("inputs") != input_hashes(a, directory.parent)
    ):
        raise ValueError("Не совпали SHA исходных данных или отчёта " + directory.name)
    if (
        meta["protocol"] != protocol(a)
        or meta["source"] != source_files(a.split)
        or meta["hash"] != fingerprint(meta["cases"])
        or not same_scenes(meta["cases"], cases(a.split, a.count, a.begin))
    ):
        raise ValueError("Изменены параметры поиска, исходники или сцены " + directory.name)
    if (directory / "submission.json").is_file():
        submission = read(directory / "submission.json")
        if submission["args"] != meta["args"]:
            raise ValueError("Параметры запуска изменились")
        if a.checkpoint and submission["policy"] != policy_contract(a.checkpoint, a.vision):
            raise ValueError("Конфигурация модели изменилась")
    if a.mode in ("learned", "predict", "replay"):
        policy = read(directory / "policy.json")
        if (
            policy["vision"] != a.vision
            or policy["SIMV4_RTX_WHITE"] != RTX_WHITE
            or policy["views"] != stations().tolist()
            or (a.checkpoint and policy["checkpoint"] != a.checkpoint)
        ):
            raise ValueError("Конфигурация политики не совпадает")
        if a.mode == "replay" and policy != read(
            inside(directory.parent, a.predictions) / "policy.json"
        ):
            raise ValueError("Воспроизводится другая политика")
        if (directory / "submission.json").is_file():
            expected = policy_contract(policy["checkpoint"], a.vision)
            if policy != dict(expected, views=stations().tolist()):
                raise ValueError("Модель или её конфигурация изменены")
        elif not directory.parent.name.startswith("fixture-"):
            raise ValueError("Нет заявки на запуск политики")
    return meta, result


def validate_inputs(a, base):
    if not a.from_scan:
        return
    selected = cases(a.split, a.count, a.begin)
    for run, mode in [(a.from_scan, "scan"), (a.predictions, "predict")]:
        if not run:
            continue
        directory = inside(base, run)
        meta, result = check_metadata(directory)
        if meta["args"]["mode"] != mode or meta["protocol"] != protocol(a):
            raise ValueError(f"{run} содержит другой режим или параметры поиска")
        if mode == "predict" and (
            meta["args"]["from_scan"] != a.from_scan or meta["args"]["vision"] != a.vision
        ):
            raise ValueError("Прогнозы от другого скана или алгоритма распознавания")
        if (
            not same_scenes(meta["cases"], selected)
            or result["n"] != len(selected)
            or [c["id"] for c in selected] != [r["id"] for r in episodes(directory)]
        ):
            raise ValueError(f"{run} содержит другие или неполные сцены")


def frames_path(directory, uid):
    return directory / (uid + "-frames.npz")


def load_frames(directory, uid):
    with np.load(frames_path(directory, uid), allow_pickle=False) as data:
        if set(data.files) != {"q_rad", "rgb"}:
            raise ValueError("Посторонние поля в наблюдении")
        return data["q_rad"], data["rgb"]


def frame_hashes(q, rgb):
    if (
        q.shape != (9, 6)
        or q.dtype != np.float32
        or not np.isfinite(q).all()
        or rgb.shape != (9, 480, 640, 3)
        or rgb.dtype != np.uint8
    ):
        raise ValueError("Некорректная форма наблюдения или тип данных")
    if len({digest(im) for im in rgb}) < len(rgb) or any(im.max() == im.min() for im in rgb):
        raise ValueError("Пустой или повторный кадр RTX")
    return {"q_sha256": digest(q), "rgb_sha256": digest(rgb)}


def compare_scan(search, archived, observations):
    # Измеряем расхождение по всем девяти моментам съёмки, учитываем знак кватерниона.
    x, y = search[observations - 1].astype(float), archived[observations - 1].astype(float)
    q = float(np.max(np.abs(np.rad2deg(x[:, :6] - y[:, :6]))))
    xyz = float(np.max(np.linalg.norm(x[:, 6:9] - y[:, 6:9], axis=1)) * 1000)
    u, v = x[:, 9:13], y[:, 9:13]
    dot = np.sum(u * v, axis=1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1))
    angle = float(np.rad2deg(2 * np.arccos(np.clip(abs(dot), 0.0, 1.0))).max())
    return dict(
        q_max_deg=q,
        pos_max_mm=xyz,
        rot_max_deg=angle,
        matched=bool(q <= 0.1 and xyz <= 1.0 and angle <= 1.0),
    )


def smooth_keys(initial, goal):
    # Только проверка контакта в явном режиме smooth. В learned/replay эта функция недоступна.
    from simv4_teacher import anchors
    from src.simv4_cases import labels
    from src.simv4_features import spatial

    xy, angle = labels(initial[6:13])
    return anchors(spatial(xy[0], angle[0], goal))[0][0]


def metrics(a, records):
    if a.mode in ("scan", "predict"):
        observed = sum("rgb_sha256" in r for r in records)
        return dict(
            n=len(records),
            observed=observed,
            views=observed * 9,
            predictions=sum(r["outcome"] == "predicted" for r in records),
            errors=sum(r["outcome"] == "no_search" for r in records),
            reset_unstable=sum(r["outcome"] == "reset_unstable" for r in records),
            success=None,
            full=None,
        )
    return summary(records)


def rollout(sim, a, base, case, scan_commands, observations, client, scans, preds):
    uid = case["id"]
    directory = base / a.run
    row = dict(id=uid)
    extra = {}
    skipped = bool(scans and scans[uid]["outcome"] == "reset_unstable")
    if sim is None and skipped:
        return dict(row, outcome="reset_unstable", success=False, full=False)
    if sim is not None:
        original, home = reset_pose(case), stations()[0]
        initial = sim.reset(original, home, case["goal"])
        delay = 0
        while (
            np.linalg.norm(initial[13:16]) > 0.025 or np.linalg.norm(initial[16:19]) > 0.5
        ) and delay < 90:
            initial = sim.step(np.tile(home, (15, 1)))[-1]
            delay += 15
        if not np.isfinite(initial).all():
            raise ValueError("Нечисловое состояние при сбросе " + uid)
        row.update(
            initial=initial.tolist(),
            extra_settle_steps=delay,
            reset_xy_drift_mm=round(float(np.linalg.norm(initial[6:8] - original[:2]) * 1000), 5),
        )
        if (
            skipped
            or np.linalg.norm(initial[13:16]) > 0.025
            or np.linalg.norm(initial[16:19]) > 0.5
        ):
            np.savez(directory / (uid + ".npz"), reset=initial)
            return dict(row, outcome="reset_unstable", success=False, full=False)
        row.update(search_steps=len(scan_commands))
        if a.mode == "replay":
            search = sim.step(scan_commands)
        else:
            search, rgb = sim.scan(scan_commands, observations)
            q = search[observations - 1, :6].copy()
            row.update(frame_hashes(q, rgb))
            np.savez(frames_path(directory, uid), q_rad=q, rgb=rgb)
            if getattr(sim, "overview", None) is not None:
                from PIL import Image

                Image.fromarray(sim.overview).save(directory / (uid + "-overview.png"))
        extra = dict(scan_track=search, scan_commands=scan_commands, observations=observations)
        if a.mode == "scan":
            np.savez(directory / (uid + ".npz"), **extra)
            return dict(row, outcome="scanned")
    if a.from_scan:
        source = base / a.from_scan
        q, rgb = load_frames(source, uid)
        row.update(frame_hashes(q, rgb))
        for k in ("q_sha256", "rgb_sha256"):
            if row[k] != scans[uid][k] or (preds and row[k] != preds[uid][k]):
                raise ValueError("Нарушена привязка прогноза к наблюдению " + uid)
    if a.mode in ("learned", "predict"):
        # В отдельный процесс передаются исключительно измеренные суставы и RGB.
        pred = client.predict(list(zip(q, rgb, strict=True)))
        if pred["rgb_sha256"] != row["rgb_sha256"]:
            raise ValueError("Нарушена целостность изображения " + uid)
        row.update(prediction=pred)
        if a.mode == "predict":
            return dict(row, outcome="no_search" if "error" in pred else "predicted")
    elif a.mode == "replay":
        pred = preds[uid]["prediction"]
        if pred["rgb_sha256"] != row["rgb_sha256"]:
            raise ValueError("Прогноз относится к другому изображению " + uid)
        with np.load(source / (uid + ".npz"), allow_pickle=False) as data:
            np.testing.assert_array_equal(data["scan_commands"], scan_commands)
            np.testing.assert_array_equal(data["observations"], observations)
            if file_sha(source / (uid + ".npz")) != scans[uid]["track_sha256"]:
                raise ValueError("Изменилась траектория исходного поиска " + uid)
            archived = data["scan_track"]
            np.testing.assert_array_equal(archived[observations - 1, :6], q)
        comparison = compare_scan(search, archived, observations)
        row.update(prediction=pred, replay=comparison)
        if not comparison["matched"]:
            np.savez(directory / (uid + ".npz"), **extra)
            return dict(row, outcome="replay_mismatch", success=False, full=False)
    elif a.mode == "smooth":
        pred = {"actions": smooth_keys(initial, case["goal"]).tolist()}
    else:
        raise ValueError(a.mode)
    try:
        if "error" in pred:
            raise ValueError(pred["error"])
        keys = np.asarray(pred["actions"], dtype=float)
        if keys.shape != (8, 6) or not np.isfinite(keys).all():
            raise ValueError("Ожидались 8 × 6 уставок")
        commands, ends = motion(scan_commands[-1], keys)
        if len(commands) + len(scan_commands) > 75 * HZ:
            raise ValueError("timeout")
    except ValueError as exc:
        row.update(
            outcome="no_search" if "error" in pred else "unreachable",
            detail=str(exc),
            success=False,
            full=False,
        )
    else:
        track = sim.step(commands)
        row.update(score(track, case["goal"]))
        row.update(
            ends=ends.tolist(),
            keys=keys.tolist(),
            forces=track[:, 19:].max(0).tolist(),
            close=track[ends[2] - 1, :6].tolist(),
            after=track[-1].tolist(),
        )
        extra.update(track=track, commands=commands, ends=ends)
    np.savez(directory / (uid + ".npz"), **extra)
    return row


def evaluate(sim, a, base, client_factory=None):
    if (sim is None) != (a.mode == "predict"):
        raise ValueError("Отдельный predict выполняется без симулятора")
    validate_inputs(a, base)
    selected = (
        read(inside(base, a.from_scan) / "run.json")["cases"]
        if a.from_scan
        else cases(a.split, a.count, a.begin)
    )
    directory = base / a.run
    source = source_files(a.split)
    save(
        directory / "run.json",
        dict(
            args=vars(a),
            cases=selected,
            hash=fingerprint(selected),
            hz=HZ,
            setup=SETUP,
            cell=CELL,
            source=source,
            protocol=protocol(a),
            inputs=input_hashes(a, base),
            simulator=sim.metadata if sim is not None else None,
        ),
    )
    scans = {r["id"]: r for r in episodes(base / a.from_scan)} if a.from_scan else {}
    preds = {r["id"]: r for r in episodes(base / a.predictions)} if a.predictions else {}
    scan_commands, observations = scan_motion(stations())
    records = []
    started = time.perf_counter()
    client = None
    try:
        if a.mode in ("learned", "predict"):
            if client_factory is None:
                from simv4_client import Client

                client_factory = Client
                spec = policy_contract(a.checkpoint, a.vision)
                if (
                    spec != read(directory / "submission.json")["policy"]
                    or os.environ.get("SIMV4_VISION") != a.vision
                    or os.environ.get("SIMV4_RTX_WHITE") != spec["SIMV4_RTX_WHITE"]
                ):
                    raise ValueError("Параметры процесса политики не совпали с заявкой")
            else:
                if not base.name.startswith("fixture-"):
                    raise ValueError("Тестовая политика вне тестовой папки")
                spec = dict(
                    checkpoint=a.checkpoint,
                    vision=a.vision,
                    fixture=True,
                    SIMV4_RTX_WHITE=RTX_WHITE,
                )
            if (directory / "STOP").exists():
                raise InterruptedError("STOP перед запуском модели")
            client = client_factory(a.checkpoint, directory)
            if client.sha != spec.setdefault("sha256", client.sha):
                raise ValueError("SHA-256 реально загруженной модели отличается от заявленной")
            save(directory / "policy.json", dict(spec, views=stations().tolist()))
        elif a.mode == "replay":
            save(directory / "policy.json", read(base / a.predictions / "policy.json"))
        with (directory / "episodes.jsonl").open("x", encoding="utf8", buffering=1) as log:
            for index, case in enumerate(selected):
                if (directory / "STOP").exists():
                    raise InterruptedError("STOP перед эпизодом")
                t = time.perf_counter()
                row = rollout(sim, a, base, case, scan_commands, observations, client, scans, preds)
                if sim is not None:
                    row["track_sha256"] = file_sha(directory / (case["id"] + ".npz"))
                row["wall"] = round(time.perf_counter() - t, 4)
                log.write(json.dumps(row, allow_nan=False) + "\n")
                print(
                    "EP",
                    index,
                    case["id"],
                    row["outcome"],
                    row.get("height_mm"),
                    row.get("offset_mm"),
                    row.get("pair_steps"),
                    row["wall"],
                    flush=True,
                )
                records.append(row)
                save(directory / "progress.json", metrics(a, records))
    finally:
        if client is not None:
            client.close()
    result = dict(
        metrics(a, records), wall=time.perf_counter() - started, files=metadata_files(directory, a)
    )
    save(directory / "result.json", result)
    print("SIMV4_ISAAC_RESULT", result, flush=True)
    return result


def verify(directory):
    meta, result = check_metadata(directory)
    a = SimpleNamespace(**meta["args"])
    validate_inputs(a, directory.parent)
    rows = episodes(directory)
    if meta["hash"] != fingerprint(meta["cases"]) or len(rows) != a.count:
        raise ValueError("Состав выборки не совпадает")
    commands, ends = scan_motion(stations())
    prediction_rows = (
        {r["id"]: r for r in episodes(directory.parent / a.predictions)} if a.predictions else {}
    )
    for row, case in zip(rows, meta["cases"], strict=True):
        uid = case["id"]
        if row["id"] != uid:
            raise ValueError(uid)
        source = directory.parent / a.from_scan if a.from_scan else directory
        if a.mode != "predict" and file_sha(directory / (uid + ".npz")) != row["track_sha256"]:
            raise ValueError("SHA траектории не совпадает " + uid)
        if row["outcome"] == "reset_unstable":
            if "prediction" in row or "rgb_sha256" in row or row.get("success") or row.get("full"):
                raise ValueError("Ложная оценка при неустойчивом сбросе " + uid)
            if a.mode != "predict":
                with np.load(directory / (uid + ".npz"), allow_pickle=False) as data:
                    np.testing.assert_array_equal(data["reset"], row["initial"])
            continue
        q, rgb = load_frames(source, uid)
        if any(row[k] != v for k, v in frame_hashes(q, rgb).items()):
            raise ValueError("SHA кадра или суставов не совпадает " + uid)
        if "prediction" in row and row["prediction"]["rgb_sha256"] != row["rgb_sha256"]:
            raise ValueError("SHA прогноза не совпадает " + uid)
        if a.mode == "predict":
            continue
        with np.load(directory / (uid + ".npz"), allow_pickle=False) as data:
            np.testing.assert_array_equal(data["scan_commands"], commands)
            np.testing.assert_array_equal(data["observations"], ends)
            if a.mode == "replay":
                if prediction_rows[uid]["prediction"] != row["prediction"]:
                    raise ValueError("Прогноз изменился до воспроизведения " + uid)
                with np.load(source / (uid + ".npz"), allow_pickle=False) as old:
                    comparison = compare_scan(data["scan_track"], old["scan_track"], ends)
                    if comparison["matched"] != row["replay"]["matched"]:
                        raise ValueError("Расхождение повторного поиска " + uid)
            else:
                np.testing.assert_array_equal(data["scan_track"][ends - 1, :6], q)
            if "track" not in data:
                if row["outcome"] not in ("scanned", "no_search", "unreachable", "replay_mismatch"):
                    raise ValueError("Нет траектории " + uid)
                continue
            if "prediction" in row and row["keys"] != row["prediction"]["actions"]:
                raise ValueError("Команды изменены после прогноза " + uid)
            act, stops = motion(commands[-1], np.asarray(row["keys"], float))
            np.testing.assert_allclose(data["commands"], act, atol=2e-6, rtol=0)
            np.testing.assert_array_equal(data["ends"], stops)
            scored = score(data["track"], case["goal"])
            if any(row[k] != v for k, v in scored.items()):
                raise ValueError("Метрика не совпадает " + uid)
    if any(result[k] != v for k, v in metrics(a, rows).items()):
        raise ValueError("Агрегаты не совпадают")
    return result
