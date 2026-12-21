"""Проверка соответствия между двумя сериями. Никаких команд реальному роботу."""

from __future__ import annotations

from collections import Counter
import json
from types import SimpleNamespace

import numpy as np

import simv4_isaac_compact as compact
from simv4_isaac_compact import insist, save
from simv4_isaac_contract import file_sha, policy_contract, read
from simv4_isaac_eval import (
    episodes,
    same_scenes,
    frame_hashes,
    load_frames,
    compare_scan,
    rollout,
    metrics,
)
from src.simv4_action import scan_motion, motion
from src.simv4_cases import ROOT, EXP, HZ, CELL, SETUP, cases, fingerprint
from src.simv4_score import score, summary
from src.simv4_wrist import stations

VISION = "yolo-gpu-retry-aim"
PROTOCOL = "paired-rtx-1"
SCRIPTS = (
    "isaac_paired",
    "isaac_paired_eval",
    "isaac_compact",
    "isaac_eval",
    "isaac_contract",
    "isaac",
)


def identify(a, sub):
    insist(sub["job"]["reserve_commit"] == (2250 if a.reserve_2250 else 2450), "Другой резерв")
    insist(
        (
            sub["protocol"],
            sub["run"],
            sub["source"],
            sub["split"],
            sub["policy"]["checkpoint"],
            sub["policy"]["vision"],
            sub["policy"]["SIMV4_RTX_WHITE"],
        )
        == (PROTOCOL, a.run, a.source, a.split, a.checkpoint, VISION, "1"),
        "Другая заявка",
    )


def check_policy(sub):
    insist(
        policy_contract(sub["policy"]["checkpoint"], VISION) == sub["policy"],
        "Изменились веса или модель",
    )


def equal_command(actual, expected):
    # Идентичные целевые значения на границе API PhysX независимо от версии NumPy.
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-10)
    np.testing.assert_array_equal(np.asarray(actual, np.float32), np.asarray(expected, np.float32))


def source_criteria(a, m, benchmark):
    b = m["args"]
    n = b["count"]
    insist(
        b["mode"] == "learned"
        and b["run"] == a.source
        and b["split"] == a.split
        and b["checkpoint"] == a.checkpoint
        and b["vision"] == VISION
        and b["begin"] == 0
        and b["save_tracks"]
        and not b.get("scene")
        and not b.get("debug")
        and 1 <= n <= 128
        and m["setup"] == SETUP
        and m["cell"] == CELL
        and m["hz"] == HZ,
        "Нужна полная CPU-серия learned со снимками каждого скана",
    )
    insist(a.split in ("rtx_dev", "rtx_test"), "Неподдерживаемая выборка")
    if a.split == "rtx_test":
        ref = benchmark["splits"][a.split]
        insist(
            n == ref["count"] == 100 and m["hash"] == ref["sha256"],
            "Требуется весь неизменный rtx_test",
        )
    insist(
        m["hash"] == fingerprint(m["cases"]) and same_scenes(m["cases"], cases(a.split, n, 0)),
        "Сцены не совпадают с исходной генерацией или порядком",
    )


def recover_views(case, track, prediction, renderer, folder):
    """Только отсутствующие данные. Копии принимаются лишь при точном совпадении SHA исходного RGB."""
    with np.load(track, allow_pickle=False) as data:
        commands, ends = scan_motion(stations())
        equal_command(data["scan_commands"], commands)
        np.testing.assert_array_equal(data["observations"], ends)
        views = data["scan_track"][ends - 1]
    q = views[:, :6]
    frames = np.stack([renderer.wrist(v[:6], v[6:13], case["goal"]) for v in views])
    hashes = frame_hashes(q, frames)
    insist(
        hashes["rgb_sha256"] == prediction["rgb_sha256"],
        "Восстановленный RGB отличается от входа модели",
    )
    uid = case["id"]
    with (folder / (uid + "-frames.npz")).open("xb") as f:
        np.savez(f, q_rad=q, rgb=frames)
    return dict(id=uid, track_sha256=file_sha(track), **hashes)


def recover(a, raw):
    from src.simv4_manifest import files
    from src.simv4_render import Renderer
    from so101_kinematics import SO101Kinematics

    m = read(raw / "run.json")
    source_criteria(a, m, read(EXP / "benchmark.json") if a.split == "rtx_test" else None)
    insist(
        files(SimpleNamespace(**m["args"])) == m["files"],
        "Для восстановления нужен исходный рендер",
    )
    folder = compact.folder(compact.BASE, a.run + "-cpu")
    folder.mkdir(parents=True)
    renderer = Renderer(SO101Kinematics(), SETUP, fast=True)
    result = []
    for c, row in zip(m["cases"], episodes(raw), strict=True):
        uid = c["id"]
        insist(uid == row["id"], "Другой порядок восстановления")
        if row["outcome"] == "reset_unstable" or (raw / (uid + "-frames.npz")).exists():
            continue
        result.append(recover_views(c, raw / (uid + ".npz"), row["prediction"], renderer, folder))
        print("RECOVER_CPU", uid, result[-1]["rgb_sha256"], flush=True)
    save(folder / "result.json", dict(raw_sha256=file_sha(raw / "run.json"), restored=result))


def submission(a, raw, rgb):
    from src.simv4_manifest import files

    m = read(raw / "run.json")
    source_criteria(a, m, read(EXP / "benchmark.json") if a.split == "rtx_test" else None)
    insist(
        files(SimpleNamespace(**m["args"])) == m["files"],
        "Во время опыта изменились исходники CPU-серии",
    )
    policy = policy_contract(a.checkpoint, VISION)
    pobj = read(raw / "policy.json")
    insist(
        pobj["checkpoint"] == a.checkpoint and policy["sha256"] == pobj["sha256"],
        "Нужны те же веса",
    )
    equal_command(pobj["views"], stations())
    rows = episodes(raw)
    base = read(raw / "result.json")
    insist(summary(rows) == {k: base[k] for k in summary(rows)}, "Изменилась статистика CPU")
    commands, ends = scan_motion(stations())
    targets, observations = [], []
    for c, r in zip(m["cases"], rows, strict=True):
        uid = c["id"]
        insist(r["id"] == uid, "Другой порядок эпизодов CPU")
        path = raw / (uid + ".npz")
        reset_consistency(r)
        entry = dict(id=uid, file_sha256=file_sha(path))
        if r["outcome"] == "reset_unstable":
            with np.load(path, allow_pickle=False) as fp:
                insist(set(fp.files) == {"reset"}, "Ожидалось состояние сброса")
                np.testing.assert_array_equal(fp["reset"], r["initial"])
            observations.append(dict(entry, outcome="reset_unstable"))
            continue
        with np.load(path, allow_pickle=False) as fp:
            equal_command(fp["scan_commands"], commands)
            np.testing.assert_array_equal(fp["observations"], ends)
            search = fp["scan_track"]
        insist(search.shape == (201, 21) and np.isfinite(search).all(), "Неполный скан")
        frames_source = raw
        if not (raw / (uid + "-frames.npz")).is_file():
            frames_source = compact.folder(compact.BASE, a.run + "-cpu")
            report = frames_source / "result.json"
            insist(
                report.is_file(),
                "Отсутствует снимок " + uid + ". Сначала выполните стадию recover.",
            )
            metadata = read(report)
            restored = [e for e in metadata["restored"] if e["id"] == uid]
            insist(
                metadata["raw_sha256"] == file_sha(raw / "run.json")
                and len(restored) == 1
                and restored[0]["track_sha256"] == entry["file_sha256"],
                "Снимок восстановлен по другому скану",
            )
            entry["recovery_sha256"] = file_sha(report)
        q, frames = load_frames(frames_source, uid)
        np.testing.assert_array_equal(q, search[ends - 1, :6])
        hashes = frame_hashes(q, frames)
        insist(
            hashes["rgb_sha256"] == r["prediction"]["rgb_sha256"],
            "Подмена входного CPU-изображения",
        )
        observations.append(dict(entry, outcome="scanned", **hashes))
        targets.append(dict(id=uid, file_sha256=entry["file_sha256"], goal=c["goal"]))
    insist(targets, "Не завершён ни один скан")
    dependencies = [ROOT / "scripts" / f"simv4_{s}.py" for s in SCRIPTS]
    dependencies.extend(
        [
            compact.PERFORMANCE,
            compact.JOINTS,
            ROOT / "sim/vendor/leisaac/assets/robots/so101_follower.usd",
            ROOT / "sim/vendor/leisaac/assets/scenes/table_with_cube/scene.usd",
            ROOT / "sim/vendor/flora_rabbit/source/flora_rabbit_family.usd",
        ]
    )
    dependencies.extend(
        raw / k for k in ("run.json", "policy.json", "episodes.jsonl", "result.json")
    )
    job = dict(
        source=a.source,
        run=rgb.name,
        protocol=PROTOCOL,
        split=a.split,
        count=len(targets),
        cases=targets,
        serial=True,
        hold=5,
        warmup=24,
        requested_settings=compact.profile(True, rgb),
        render_profile=compact.PROFILE,
        reserve_commit=2250 if getattr(a, "reserve_2250", False) else 2450,
        shader_seed=compact.shader_seed(),
        fps=HZ,
        image_shape=[480, 640, 3],
        files={p.relative_to(ROOT).as_posix(): file_sha(p) for p in dependencies},
    )
    return dict(
        protocol=PROTOCOL,
        run=a.run,
        source=a.source,
        split=a.split,
        cases=m["cases"],
        policy=policy,
        observations=observations,
        job=job,
        scene_sha256=m["hash"],
    )


def render_record(home, rgb, raw, sub, create=False):
    job = read(rgb / "job.json")
    run = read(rgb / "result.json")
    memory = read(rgb / "resources.json")
    settings = read(rgb / "settings.json")
    insist(
        sub["job"] == job
        and run["job_sha256"] == file_sha(rgb / "job.json")
        and run["hardware_renderer"] == "rtx"
        and not run["loaded_heavy"]
        and run["n"] == job["count"]
        and memory["stop"] is None
        and memory["exit_code"] == 0
        and run["render_profile"]
        == settings["render_profile"]
        == job["render_profile"]
        == compact.PROFILE
        and settings["requested"] == job["requested_settings"]
        and settings["observed"]["/renderer/active"] == "rtx"
        and settings["observed"]["/rtx/post/aa/op"] == 0,
        "Нет завершённой съёмки RTX",
    )
    if job.get("reserve_commit") == 2250:
        insist(
            compact.stable_budget(read(rgb / "reserve.json")["samples"])
            and memory["reserve"]["commit"] == 2250
            and memory["kill_commit"] == 1900,
            "Нарушен профиль резерва памяти",
        )
    usable = iter(run["episodes"])
    scans = []
    for row in sub["observations"]:
        uid = row["id"]
        if row["outcome"] == "reset_unstable":
            scans.append(dict(id=uid, outcome="reset_unstable"))
            continue
        rec = next(usable, None)
        insist(
            rec
            and rec["id"] == uid
            and file_sha(rgb / (uid + "-frames.npz")) == rec["file_sha256"],
            "Нарушен порядок кадров RTX",
        )
        data = raw / (uid + ".npz")
        insist(file_sha(data) == row["file_sha256"], "Изменён трек CPU")
        path = rgb / (uid + ".npz")
        with np.load(data, allow_pickle=False) as fp:
            src = {k: fp[k] for k in ("scan_commands", "observations", "scan_track")}
        if create:
            with path.open("xb") as f:
                np.savez(f, **src)
        with np.load(path, allow_pickle=False) as check:
            insist(set(check.files) == set(src), "Лишние команды или метки")
            for k, v in src.items():
                np.testing.assert_array_equal(check[k], v)
        q, frames = load_frames(rgb, uid)
        poses = src["scan_track"][src["observations"] - 1]
        np.testing.assert_array_equal(q, poses[:, :6])
        hashes = frame_hashes(q, frames)
        insist(
            row["q_sha256"] == hashes["q_sha256"]
            and all(rec[k] == v for k, v in hashes.items())
            and rec["poses_sha256"] == compact.digest(poses[:, 6:13].astype(np.float64)),
            "Разные позы рендера",
        )
        scans.append(dict(id=uid, outcome="scanned", track_sha256=file_sha(path), **hashes))
    insist(next(usable, None) is None, "Лишние кадры RTX")
    return dict(
        submission_sha256=file_sha(home / "submission.json"),
        scans=scans,
        render_profile=compact.PROFILE,
        renderer={
            k: file_sha(rgb / k)
            for k in (
                "result.json",
                "settings.json",
                "resources.json",
                "engine.log",
                "kit_options.json",
            )
        },
    )


def predictions(home, sub):
    d = home / "predict"
    info = read(d / "result.json")
    insist(
        info["render_sha256"] == file_sha(home / "render.json")
        and info["weights"] == sub["policy"]["sha256"]
        and info["episodes_sha256"] == file_sha(d / "episodes.jsonl"),
        "Изменены прогнозы",
    )
    rows = episodes(d)
    for p, s in zip(rows, read(home / "render.json")["scans"], strict=True):
        insist(p["id"] == s["id"], "Порядок прогнозов не совпадает")
        if s["outcome"] == "reset_unstable":
            insist(p["outcome"] == "reset_unstable", "Подстановка отсутствующего скана")
        else:
            insist(
                s["q_sha256"] == p["q_sha256"]
                and s["rgb_sha256"] == p["rgb_sha256"] == p["prediction"]["rgb_sha256"],
                "Нарушена привязка к RGB или q",
            )
    return {r["id"]: r for r in rows}


def rollouts(home, rgb, sub, mode, sim, client=None):
    predict = mode == "predict"
    insist(
        (predict and sim is None and client is not None)
        or (mode == "replay" and sim is not None and client is None),
        "Неверная стадия",
    )
    d = home / mode
    if not predict:
        d.mkdir()
    a = SimpleNamespace(run=d.relative_to(compact.BASE).as_posix(), mode=mode, from_scan=rgb.name)
    render = read(home / "render.json")
    insist(
        render["submission_sha256"] == file_sha(home / "submission.json"), "Другая заявка на съёмку"
    )
    scans = {r["id"]: r for r in render["scans"]}
    preds = {} if predict else predictions(home, sub)
    commands, indices = scan_motion(stations())
    rows = []
    with (d / "episodes.jsonl").open("x", encoding="utf8", buffering=1) as log:
        for case in sub["cases"]:
            row = rollout(sim, a, compact.BASE, case, commands, indices, client, scans, preds)
            if not predict:
                row["track_sha256"] = file_sha(d / (case["id"] + ".npz"))
            log.write(json.dumps(row, allow_nan=False) + "\n")
            print(mode, case["id"], row["outcome"], flush=True)
            rows.append(row)
    result = dict(
        metrics(a, rows),
        weights=sub["policy"]["sha256"],
        render_sha256=file_sha(home / "render.json"),
        render_profile=compact.PROFILE,
        episodes_sha256=file_sha(d / "episodes.jsonl"),
    )
    if not predict:
        result["predict_sha256"] = file_sha(home / "predict/result.json")
    save(d / "result.json", result)


def failed(row, status):
    insist(
        row["outcome"] == status and not row["success"] and not row["full"],
        "Сбой ошибочно засчитан",
    )


def reset_consistency(row, *, inherited=False):
    state = np.asarray(row["initial"], np.float32)
    delay = row["extra_settle_steps"]
    insist(
        state.shape == (21,) and np.isfinite(state).all() and delay in range(0, 91, 15),
        "Некорректное состояние сброса",
    )
    unstable = np.linalg.norm(state[13:16]) > 0.025 or np.linalg.norm(state[16:19]) > 0.5
    if row["outcome"] == "reset_unstable":
        insist(inherited or (unstable and delay == 90), "Не подтверждён сбой сброса")
    else:
        insist(not unstable, "Начат поиск при неустойчивом сбросе")


def audit_physics(row, case, data, actions, *, comparison=None, inherited=False):
    """Проверить всю траекторию, включая недосягаемые команды и ошибки локализации."""
    reset_consistency(row, inherited=inherited)
    if row["outcome"] == "reset_unstable":
        np.testing.assert_array_equal(data["reset"], row["initial"])
        failed(row, "reset_unstable")
        return
    scan, ends = scan_motion(stations())
    equal_command(data["scan_commands"], scan)
    np.testing.assert_array_equal(data["observations"], ends)
    insist(len(data["scan_track"]) == row["search_steps"] == len(scan), "Пропуск тактов поиска")
    if comparison is not None:
        for k, v in comparison.items():
            np.testing.assert_allclose(v, row["replay"][k], atol=1e-5, rtol=1e-7)
        if not comparison["matched"]:
            failed(row, "replay_mismatch")
            insist("track" not in data.files, "Движение после несовпадения скана")
            return
    insist(actions == row["prediction"], "Подменены действия")
    if "error" in actions:
        failed(row, "no_search")
        insist("track" not in data.files, "Исполнение без прогноза")
        return
    keys = np.asarray(actions["actions"], float)
    insist(keys.shape == (8, 6) and np.isfinite(keys).all(), "Ожидалось восемь конечных поз")
    try:
        commands, steps = motion(scan[-1], keys)
        if len(commands) + len(scan) > 75 * HZ:
            raise ValueError("timeout")
    except ValueError:
        failed(row, "unreachable")
        insist("track" not in data.files, "Исполнение отклонённой команды")
        return
    np.testing.assert_array_equal(keys, row["keys"])
    equal_command(data["commands"], commands)
    np.testing.assert_array_equal(data["ends"], steps)
    track = data["track"]
    insist(len(track) == len(commands), "Расходится число тактов")
    np.testing.assert_array_equal(track[-1], row["after"])
    np.testing.assert_array_equal(track[steps[2] - 1, :6], row["close"])
    np.testing.assert_array_equal(track[:, 19:].max(0), row["forces"])
    for key, v in score(track, case["goal"]).items():
        if isinstance(v, (list, float)):
            np.testing.assert_allclose(v, row[key], atol=2e-5, rtol=1e-7)
        else:
            insist(v == row[key], "Не воспроизводится метрика " + key)


def paired_counts(cpu, rtx):
    insist([r["id"] for r in cpu] == [r["id"] for r in rtx], "Изменён порядок эпизодов")
    counts = {}
    for key in ("lift", "success", "full"):
        table = Counter()
        for x, y in zip(cpu, rtx, strict=True):
            table[
                ("neither", "rtx_only", "cpu_only", "both")[2 * bool(x.get(key)) + bool(y.get(key))]
            ] += 1
        counts[key] = {k: table[k] for k in ("neither", "rtx_only", "cpu_only", "both")}
    return counts


def verify(home, raw, sub):
    d = home / "replay"
    prior = predictions(home, sub)
    info = read(d / "result.json")
    insist(
        info["episodes_sha256"] == file_sha(d / "episodes.jsonl")
        and info["predict_sha256"] == file_sha(home / "predict/result.json")
        and info["render_sha256"] == file_sha(home / "render.json")
        and info["weights"] == sub["policy"]["sha256"],
        "Изменён журнал исполнения",
    )
    cpu, rtx = episodes(raw), episodes(d)
    records = []
    for case, c, r in zip(sub["cases"], cpu, rtx, strict=True):
        uid = case["id"]
        insist(uid == c["id"] == r["id"], "Изменён порядок")
        path = d / (uid + ".npz")
        insist(file_sha(path) == r["track_sha256"], "Изменился трек исполнения")
        record = dict(id=uid, cpu=c["outcome"], rtx=r["outcome"])
        with (
            np.load(raw / path.name, allow_pickle=False) as a,
            np.load(path, allow_pickle=False) as b,
        ):
            audit_physics(c, case, a, c.get("prediction"))
            comparison = None
            if c["outcome"] == "reset_unstable":
                failed(r, "reset_unstable")
            elif r["outcome"] != "reset_unstable":
                x, y = a["scan_track"], b["scan_track"]
                comparison = compare_scan(y, x, a["observations"])
                record.update(
                    comparison,
                    identical_q=bool(np.array_equal(x[:, :6], y[:, :6])),
                    identical_poses=bool(np.array_equal(x[:, 6:13], y[:, 6:13])),
                    identical_scan=bool(np.array_equal(x, y)),
                )
            audit_physics(
                r,
                case,
                b,
                prior[uid].get("prediction"),
                comparison=comparison,
                inherited=c["outcome"] == "reset_unstable",
            )
            records.append(record)
    result = summary(rtx)
    insist(result == {k: info[k] for k in result}, "Искажены агрегаты")
    hashes = {
        f: file_sha(home / f)
        for f in ("submission.json", "render.json", "predict/result.json", "replay/result.json")
    }
    return dict(
        protocol=PROTOCOL,
        split=sub["split"],
        scene_sha256=sub["scene_sha256"],
        render_profile=compact.PROFILE,
        image_shape=[480, 640, 3],
        dlss=False,
        sync_loads=True,
        reserve_commit=sub["job"].get("reserve_commit", 2450),
        series_sha256=hashes,
        weights=info["weights"],
        vision=VISION,
        SIMV4_RTX_WHITE="1",
        cpu=summary(cpu),
        rtx=result,
        paired=paired_counts(cpu, rtx),
        eligibility={
            k: sum(bool(r.get(k)) for r in records)
            for k in ("matched", "identical_q", "identical_poses", "identical_scan")
        },
        worst={
            k: max((r[k] for r in records if k in r), default=None)
            for k in ("q_max_deg", "pos_max_mm", "rot_max_deg")
        },
        episodes=records,
    )
