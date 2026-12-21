"""Строгий причинный повтор SO-101. Работает с физикой или уже записанными траекториями."""

from __future__ import annotations

from types import SimpleNamespace
import numpy as np

import simv4_horizon_run as h
from simv4_isaac_compact import digest, file_sha, insist, read, folder


def initialize(opts, files):
    """Эта функция не импортирует драйвер ни одной камеры, GPU или Kit."""
    from src.simv4_horizon import STEPS, XT, ENDS
    from so101_kinematics import JOINTS

    a = SimpleNamespace(**opts)
    insist(
        a.split in ("rtx_dev", "rtx_test") and 1 <= a.count <= 64 and a.attempts == 1,
        "Нужны от 1 до 64 сцен и одна попытка",
    )
    insist(
        (a.split == "rtx_dev" and 0 <= a.begin and a.begin + a.count <= 16)
        or (a.split == "rtx_test" and 100 <= a.begin and a.begin + a.count <= 1000000),
        "Используйте rx_dev 0…15 либо новую часть rtx_test начиная со 100",
    )
    seq = h.requested_cases(a)
    if a.split == "rtx_dev":
        archived = read(h.OUT / "rx_dev/run.json")["cases"]
        insist(
            h.fingerprint(archived)
            == "198f5ddfc73a4338ddd8b6a92724da09bae80c9ac2f5b3b76fc3296199498a0c"
            and seq == archived[a.begin : a.begin + a.count],
            "Изменились исходные позиции rx_dev",
        )
    source = h.dependencies(a)
    source.update(files)
    checkpoint = h.OUT / a.checkpoint
    info = read(checkpoint / "info.json")
    sha = read(checkpoint / "result.json")["weights_sha256"]
    insist(
        info["schema"] == "horizon-50x6"
        and info["args"]["run"] == a.checkpoint
        and sha == file_sha(checkpoint / "best.safetensors"),
        "Нет подходящей модели horizon-50x6",
    )
    scan, stops = h.scan_motion(h.stations())
    insist(
        (h.HZ, h.HORIZON, h.STRIDE, STEPS) == (30, 50, 10, 450)
        and list(XT) == list(range(0, 450, 10))
        and len(scan) == 201
        and stops.tolist() == [21, 42, 67, 90, 111, 133, 154, 178, 201],
        "Изменились такты",
    )
    return dict(
        protocol="causal-rtx-v1",
        options=opts,
        cases=seq,
        scene_sha256=h.fingerprint(seq),
        weights=sha,
        files=source,
        steps=STEPS,
        ends=ENDS.tolist(),
        scan=stops.tolist(),
        rounds=len(XT),
        stride=h.STRIDE,
        hz=h.HZ,
        horizon=h.HORIZON,
        renderer="rtx",
        shape=[480, 640, 3],
        scan_rgb_reused_at_zero=True,
        white="1",
        attempts=1,
        setup=h.SETUP,
        cell=h.CELL,
        joint_order=list(JOINTS),
        angles="rad",
        position="m",
        timing="measurement after command, control 30 Hz, PhysX 4 x 1/120 s",
        camera="wrist",
        channels="RGB",
        physics="new CPU scene per case per generation",
    )


def previous(d, case):
    path = d / (case["id"] + ".npz")
    with np.load(path, allow_pickle=False) as f:
        insist(
            set(f.files) == {"initial", "track", "commands", "outputs"},
            "Лишние или недостающие данные",
        )
        return {name: f[name] for name in f.files}


def same_prefix(cur, old):
    """Полное равенство, включая скорости тела и обе измеренные контактные силы."""
    for key in ("track", "commands", "outputs", "initial"):
        target = old[key]
        value = cur[key] if key == "initial" else cur[key][: len(target)]
        insist(
            value.dtype == target.dtype
            and value.shape == target.shape
            and value.tobytes() == target.tobytes(),
            "Повтор физической истории разошёлся в " + key,
        )


class AwaitFrame(Exception):
    pass


def episode(sim, case, generation, prior, reply, check):
    """Переигрывает те же команды с reset до первого ещё неизвестного наблюдения."""
    uid = case["id"]
    initial = sim.reset(h.reset_pose(case), h.stations()[0], case["goal"])
    outputs = []
    history = []
    if prior:
        row, previous_data = prior
        insist(uid == row["id"] and row["generation"] + 1 == generation, "Другая сцена или раунд")
        history.extend(row["calls"])
        outputs.extend(previous_data["outputs"])
        if row["complete"]:
            insist(reply is None, "Выполненная сцена не требует запроса")
        else:
            insist(reply is not None and reply["tick"] == 10 * (generation - 1), "Пропущен прогноз")
            if generation == 1:
                history.append(reply["scan"])
            if "block" in reply:
                history.append(reply["block"])
                outputs.append(np.asarray(reply["actions"], np.float64))
            else:
                insist(generation == 1 and "error" in reply["scan"], "Нет 50 команд")
    else:
        insist(generation == 0 and reply is None, "Пропущен первый скан")
    actions = np.asarray(outputs, np.float64).reshape(-1, h.HORIZON, 6)
    insist(np.isfinite(actions).all(), "Пустое предсказание")
    parts = []
    commands = []
    events = []
    calls = ticks = 0
    capture = None
    decisions = None

    def drive(commands_now, name):
        nonlocal ticks
        check()
        block = sim.step(commands_now)
        insist(
            block.shape == (len(commands_now), 21) and np.isfinite(block).all(),
            "Неверное состояние",
        )
        commands.append(commands_now)
        parts.append(block)
        events.append(dict(name=name, begin=ticks, end=ticks + len(block)))
        ticks += len(block)
        return block[:, :6].copy()

    def ask(rows):
        nonlocal calls, capture
        if calls == len(history):
            insist(
                (generation == 0 and len(rows) == 9) or (generation > 0 and len(rows) == 1),
                "Неверное количество запрошенных кадров",
            )
            capture = np.ascontiguousarray([r[1] for r in rows])
            raise AwaitFrame
        answer = dict(history[calls])
        if calls:
            insist(answer["tick"] == (calls - 1) * 10, "Нарушена хронология прогноза")
            answer["actions"] = actions[calls - 1].tolist()
        calls += 1
        return answer

    try:
        decisions = h.controller(
            drive, lambda idx: [(r[:6].copy(), r[:13].copy()) for r in parts[-1][idx]], ask, 1
        )
    except AwaitFrame:
        pass
    insist(
        calls == len(history) and (capture is None) == (decisions is not None),
        "История контроллера",
    )
    track = np.vstack(parts)
    cmd = np.vstack(commands)
    arrays = dict(track=track, commands=cmd, initial=initial, outputs=actions)
    if prior:
        same_prefix(arrays, previous_data)
    insist(events[0] == dict(name="scan", begin=0, end=201), "Неверная длина скана")
    base = dict(
        id=uid,
        generation=generation,
        calls=history,
        complete=decisions is not None,
        initial=initial.tolist(),
        events=events,
        n_actions=len(actions),
        total_steps=ticks,
        seconds=ticks / h.HZ,
        eval_from=201,
        scans=1,
        track_digest=digest(track),
        command_digest=digest(cmd),
    )
    if capture is not None:
        insist(
            generation < 45 and ticks == 201 + 10 * generation and generation == len(actions),
            "Кадр запрошен не в тот момент",
        )
        if not generation:
            np.testing.assert_array_equal(capture[-1], track[-1, :13])
        return arrays, base, capture
    insist(events[-1]["name"] == "home", "Нет завершения возврата")
    if decisions[-1]["outcome"] == "no_search":
        metrics = dict(outcome="no_search", success=False, full=False)
    else:
        insist(len(actions) == 45 and generation == 45, "Прогнозы неполные")
        metrics = h.score(track[201:], case["goal"])
    err = np.abs(np.rad2deg(track[-1, :5] - h.stations()[0, :5]))
    returned = bool(err.max() <= 3.0)
    base.update(metrics)
    base.update(
        scored_seconds=metrics.get("seconds"),
        seconds=ticks / h.HZ,
        decisions=decisions,
        returned=returned,
        home_error_deg=err.tolist(),
        completed=metrics["success"] and returned,
        strict=metrics["full"] and returned,
    )
    return arrays, base, None


def physics(d, job, sim, check):
    """Из нового CPU PhysX в каждом раунде. Состояние предмета выставляется только при reset."""
    generation = job["generation"]
    cases = job["cases"]
    if generation:
        prev = folder(d.parent, job["previous"])
        answers = folder(d.parent, job["response"])
        insist(
            file_sha(prev / "result.json") == job["previous_sha256"]
            and file_sha(answers / "result.json") == job["response_sha256"],
            "Другой вход в повтор",
        )
        old = read(prev / "result.json")["rows"]
        replies = read(answers / "result.json")["replies"]
    rows = []
    views = []
    for slot, case in enumerate(cases):
        check()
        prior = reply = None
        if generation:
            uid = case["id"]
            insist(
                file_sha(prev / (uid + ".npz")) == old[slot]["track_sha"], "Изменился исходный трек"
            )
            prior = (old[slot], previous(prev, case))
            reply = replies.get(str(slot))
        # Новый мир устраняет накопленные пары контактов и время другой сцены.
        # Иначе история сцены n могла бы зависеть от длины префикса предыдущей.
        scene = sim()
        try:
            arrays, row, capture = episode(scene, case, generation, prior, reply, check)
        finally:
            scene.close()
            del scene
        path = d / (case["id"] + ".npz")
        with path.open("xb") as stream:
            np.savez(stream, **arrays)
        row["track_sha"] = file_sha(path)
        if capture is not None:
            views.append(
                dict(
                    slot=slot,
                    goal=case["goal"],
                    states=capture.tolist(),
                    state_sha256=digest(capture),
                )
            )
        rows.append(row)
        print(
            "CPU_SCENE",
            generation,
            slot,
            row["total_steps"],
            row.get("outcome", "next"),
            flush=True,
        )
    if generation:
        insist(
            set(replies) == {str(i) for i, o in enumerate(old) if not o["complete"]},
            "Ответы клиентов",
        )
    return dict(
        rows=rows,
        views=views,
        matched_prefixes=len(rows) if generation else 0,
        metrics=h.stats(rows) if not views else None,
    )


def verify_run(run, meta, stages):
    """Проверить каждый переход, затем независимым оценщиком разобрать полный цикл."""
    from simv4_horizon_audit import replay
    from simv4_audit import interval
    from src.simv4_features import observed_features

    last = stages[-1]
    insist(last["kind"] == "cpu", "Ещё нет полного физического ответа")
    end = last["generation"]
    final = folder(run, last["folder"])
    results = read(final / "result.json")
    insist(
        results["metrics"] is not None and len(results["rows"]) == len(meta["cases"]),
        "Есть незавершённые сцены",
    )
    captures = {}
    predicted = {}
    cpu = {}
    for step in stages:
        d = folder(run, step["folder"])
        result = read(d / "result.json")
        gen = step["generation"]
        if step["kind"] == "render":
            for item in result["views"]:
                key = gen, item["slot"]
                insist(key not in captures, "Повторный вход зрения")
                captures[key] = d, item
        elif step["kind"] == "predict":
            for slot, item in result["replies"].items():
                key = gen, int(slot)
                insist(key not in predicted, "Повторный ответ модели")
                reference = dict(item)
                if "actions" in reference:
                    reference["action_hash"] = digest(
                        np.asarray(reference.pop("actions"), np.float64)
                    )
                predicted[key] = reference
        else:
            cpu[gen] = d
    insist(
        captures.keys() == predicted.keys() and sorted(cpu) == list(range(end + 1)),
        "Пропуски раундов",
    )
    n_images = 0
    n_references = 0
    prefixes = 0
    options = SimpleNamespace(**meta["options"])
    for slot, (case, row) in enumerate(zip(meta["cases"], results["rows"], strict=True)):
        data = previous(final, case)
        verified_calls = []
        refs = []
        action_count = 0
        for gen in range(end + 1):
            part = previous(cpu[gen], case)
            same_prefix(data, part)
            expected = 201 + gen * 10
            prefixes += int(gen > 0)
            key = gen, slot
            if key not in captures:
                insist(gen >= row["n_actions"] and gen > 0, "Ожидался запрос")
                continue
            insist(len(part["track"]) == expected, "Состояния из будущего")
            d, view = captures.pop(key)
            response = predicted.pop(key)
            ids = np.asarray(meta["scan"]) - 1 if gen == 0 else np.array([expected - 1])
            states = np.ascontiguousarray(data["track"][ids, :13])
            insist(
                digest(states) == view["state_sha256"] and case["goal"] == view["goal"],
                "Поза рендера",
            )
            path = d / view["path"]
            with np.load(path, allow_pickle=False) as obj:
                insist(set(obj.files) == {"q_rad", "rgb"}, "Лишние входы")
                pixels = obj["rgb"]
                q = obj["q_rad"]
            np.testing.assert_array_equal(q, states[:, :6])
            insist(
                q.dtype == np.float32
                and q.shape == (len(ids), 6)
                and pixels.shape == (len(ids), 480, 640, 3)
                and pixels.dtype == np.uint8
                and digest(pixels) == view["rgb_sha256"] == response["input_rgb"]
                and digest(q) == view["q_sha256"] == response["input_q"]
                and response["tick"] == gen * 10,
                "Не совпадает вход модели",
            )
            refs.extend((path, i, states[i]) for i in range(len(ids)))
            n_images += len(ids)
            if gen == 0:
                scan = response["scan"]
                verified_calls.append(scan)
                insist(scan["rgb_sha256"] == digest(pixels), "Проверка детектора")
                if "error" in scan:
                    insist(
                        row["outcome"] == "no_search" and "action_hash" not in response,
                        "Действие без детекции",
                    )
                    continue
                refs.append((path, len(ids) - 1, states[-1]))
                feats = observed_features(scan["estimate"])
                np.testing.assert_array_equal(feats, scan["features"])
            np.testing.assert_array_equal(response["features"], feats)
            block = response["block"]
            insist(
                block["rgb_sha256"] == digest(pixels[-1:]) and block["tick"] == gen * 10,
                "Неверный кадр в блоке",
            )
            verified_calls.append(block)
            insist(digest(data["outputs"][gen]) == response["action_hash"], "Другой блок действий")
            action_count += 1
        insist(
            verified_calls == row["calls"] and action_count == row["n_actions"], "Архив прогнозов"
        )

        class CameraReplay:
            def wrist(self, q, pose, goal):
                path, i, state = refs.pop(0)
                np.testing.assert_array_equal(np.r_[q, pose], state)
                np.testing.assert_array_equal(goal, case["goal"])
                with np.load(path, allow_pickle=False) as f:
                    return f["rgb"][i].copy()

        n_references += replay(final, case, row, CameraReplay(), options)
        if row["outcome"] != "no_search":
            scores = h.score(data["track"][row["eval_from"] :], case["goal"])
            insist(scores.pop("seconds") == row["scored_seconds"], "Длительность переноса")
            insist(all(row[k] == v for k, v in scores.items()), "Не совпали метрики трека")
        insist(not refs, "Лишний запрос в истории")
    metrics = h.stats(results["rows"])
    insist(
        metrics == results["metrics"] and not captures and not predicted,
        "Итоговый пересчёт не сошёлся",
    )
    return dict(
        **metrics,
        rounds=end,
        rendered_images=n_images,
        referenced_images=n_references,
        matching_prefixes=prefixes,
        model=meta["options"]["checkpoint"],
        weights=meta["weights"],
        split=meta["options"]["split"],
        vision=meta["options"]["vision"],
        scene_sha256=meta["scene_sha256"],
        attempts=1,
        renderer="rtx",
        physics="cpu-physx",
        fps=30,
        verified_horizon=50,
        stride=10,
        completion_ci95=interval(metrics["completed"], len(results["rows"])),
        full_ci95=interval(metrics["full_cycle"], len(results["rows"])),
    )
