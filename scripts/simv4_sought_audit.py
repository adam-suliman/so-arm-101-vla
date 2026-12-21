"""Офлайн-аудит поиска, 50 × 6, траекторий и возврата без управления симулятором или роботом."""

from __future__ import annotations
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import time

os.environ.update(
    OPENBLAS_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    CUDA_VISIBLE_DEVICES="-1",
    SIMV4_RTX_WHITE="0",
)

from simv4_chunk_train import require, read, sha
from simv4_chunk_extra import memory_check
import numpy as np
from simv4_audit import independent, rectangle, interval, stats
from src.simv4_cases import CELL, SETUP, HZ, TABLE, labels, vertices, save
from src.rabbit_sim import MotionPlan
from simv4_sought_env import directory, sources
import simv4_sought_core as core
import simv4_sought_run as run


def compatible(x, y):
    if isinstance(x, dict):
        return x.keys() == y.keys() and all(compatible(v, y[k]) for k, v in x.items())
    if isinstance(x, list):
        return len(x) == len(y) and all(compatible(v, w) for v, w in zip(x, y))
    if isinstance(x, float):
        return abs(x - y) <= 1e-6
    return x == y


def packet_check(images, actual, locator):
    require(core.frames_sha(images) == actual["rgb_sha256"], "SHA-256 RGB поиска")
    if locator is not None:
        expected = locator.process(images)
        stripped = {k: v for k, v in actual.items() if k not in ("peak_mib", "vision_ms")}
        require(compatible(expected, stripped), "Изменилось решение локализатора")


def audit_search(folder, row, method, locator):
    uid = row["id"]
    path = folder / "scan" / (uid + ".npz")
    require(sha(path) == row["sha256"], uid)
    with np.load(path, allow_pickle=False) as z:
        ticks, q, imgs = z["ticks"], z["q"], z["rgb"]
        initial, cmd, trace = z["initial"], z["commands"], z["track"]
    n = len(ticks)
    require(
        initial.shape == (21,)
        and trace.shape == (row["steps"], 21)
        and cmd.shape == (row["steps"], 6),
        uid,
    )
    require(imgs.shape == (n, 480, 640, 3) and q.shape == (n, 6) and np.isfinite(trace).all(), uid)
    require(np.array_equal(trace[ticks - 1, :6], q), uid)
    search = row["decision"]
    accepted = row["selected"] is not None
    require(
        search["ok"] == bool(search["ranked"]) and accepted == (row["reason"] == "confirmed"), uid
    )
    if search["ok"]:
        pose = search["proposal"]
        xy, _ = labels(trace[ticks[8] - 1, 6:13])
        delta = float(np.linalg.norm(xy[0] - pose["xy"]) * 1000.0)
        if method.startswith("yolo"):
            require(
                pose["yolo_conf"] > core.GATE["min_confidence"]
                and pose["yolo_attempted"] == len(search["attempts"])
                and pose["yolo_frame"] == search["attempts"][-1]["index"]
                and dict(score=pose["yolo_conf"], xyxy=pose["yolo_bbox"])
                in search["attempts"][-1]["boxes"],
                uid,
            )
        if locator is not None:
            canonical = core.rank(locator.model, xy[0])[0]["index"]
        else:
            canonical = None
    else:
        delta = canonical = None
    offset = at = 0
    for commands, marks, decision in run.route(row):
        end = offset + len(commands)
        stop = at + len(marks)
        require(
            np.array_equal(cmd[offset:end], commands)
            and np.array_equal(ticks[at:stop], offset + marks),
            uid,
        )
        packet_check(list(zip(q[at:stop], imgs[at:stop])), decision, locator)
        if at and method == "yolo-roi" and decision["ok"]:
            require(all(v["score"] > core.GATE["min_confidence"] for v in decision["picked"]), uid)
        at, offset = stop, end
    require(at == n and offset == len(cmd) and len(search["ranked"]) <= core.ATTEMPTS, uid)
    require(
        len(row["checks"]) <= core.ATTEMPTS and (not accepted or row["checks"][-1]["result"]["ok"]),
        uid,
    )
    seen = bool((trace[:, 19:] > 0.005).any())
    inspected = dict(
        id=uid,
        scan_sha256=row["sha256"],
        vision=method,
        selected=row["selected"],
        status=row["reason"],
        checks=len(row["checks"]),
        scan_steps=offset,
        frames=at,
        first_view=search["ranked"][0]["index"] if search["ok"] else None,
        yolo_attempts=len(search["attempts"]),
        yolo_conf=search.get("proposal", {}).get("yolo_conf"),
        xy_error_mm=delta,
        posthoc_view=canonical,
        search_contact=seen,
    )
    return inspected, (initial, cmd, trace, ticks, q, imgs)


def replay_measure(scan_observations, trace, case, row, scene, uid):
    initial, cmd, old, ticks, q, imgs = scan_observations
    delta = np.rad2deg(np.abs(trace[ticks - 1, :6] - q)).max(1)
    same = np.array_equal(old, trace)
    if scene:
        mae, hashes = [], []
        n = 0
        for _, marks, decision in run.route(row):
            packet = []
            for j in range(n, n + len(marks)):
                obs = trace[ticks[j] - 1]
                rgb = scene.wrist(obs[:6], obs[6:13], case["goal"])
                packet.append((obs[:6], rgb.copy()))
                mae.append(float(np.abs(rgb.astype("i2") - imgs[j]).mean()))
            hashes.append(core.frames_sha(packet))
            n += len(marks)
    else:
        mae, hashes = None, None
    return delta, same, mae, hashes


def audit_park(initial, depart, goal, score):
    last = depart[-HZ:]
    close = np.max(np.abs(last[:, :6] - initial[:6])) <= np.deg2rad(run.MAX_HOME_ERROR_DEG)
    frozen = np.max(np.abs(np.diff(last[:, :6], axis=0))) < np.deg2rad(0.1)
    free = last[:, 19:].max() < 0.005
    returned = bool(close and frozen and free)
    require(score["returned"] == returned, "Неверная оценка возврата")
    body = vertices(last[:, 6:13])
    stable = bool(
        free
        and np.max(abs(body[:, :, 2].min(1) - TABLE)) < 0.008
        and np.max(np.linalg.norm(last[:, 13:16], axis=1)) < 0.025
        and np.max(np.linalg.norm(last[:, 16:19], axis=1)) < 0.5
    )
    inside = (np.abs(body[:, :, :2] - goal) <= np.asarray(CELL["goal_size_xy_m"]) / 2).all()
    touches = bool(np.max(depart[:, 19:]) >= 0.005)
    retained = bool(
        score["success"] and stable and not touches and all(rectangle(v, goal) for v in body)
    )
    require(
        retained == score["kept"] and (retained and returned) == score["complete"], "Итог удержания"
    )
    require(
        bool(retained and returned and inside and score["full"]) == score["complete_full"],
        "Итог полной укладки",
    )


def audit_episode(folder, j, case, row, record, scan, measurements, scene):
    uid = case["id"]
    require(uid == scan["id"] == row["id"] == record["id"], "Сценарии перепутаны")
    path = folder / (uid + ".npz")
    require(sha(path) == record["sha256"] and record["scan_sha256"] == row["sha256"], uid)
    with np.load(path, allow_pickle=False) as z:
        initial, issued, scanned = z["initial"], z["scan_commands"], z["scan_track"]
        policy, cmd, raw, inputs = z["track"], z["commands"], z["raw"], z["q"]
        hashes, latencies = z["rgb_sha256"].astype("U64").tolist(), z["policy_ms"]
        park, pcmd, ends = z["return_track"], z["return_commands"], z["return_ends"]
    require(np.isfinite(np.r_[initial[None], scanned, policy, park]).all(), uid)
    require(
        np.array_equal(issued, measurements[1])
        and len(scanned) == len(issued) == record["scan_steps"],
        uid,
    )
    require(
        initial.shape == (21,) and np.allclose(initial, measurements[0], atol=1.0e-5, rtol=0), uid
    )
    delta, same, mae, recreated = replay_measure(measurements, scanned, case, row, scene, uid)
    replay = record["replay"]
    require(np.allclose(delta, replay["q_error_deg"], atol=1.0e-7, rtol=0), uid)
    if scene:
        require(recreated == replay["rgb_sha256"] and mae == replay["mae"], uid)
    if same:
        batches = [row["decision"]] + [c["result"] for c in row["checks"]]
        require(
            replay["rgb_sha256"] == [b["rgb_sha256"] for b in batches]
            and max(replay["mae"]) == 0.0,
            uid,
        )
    ok = max(replay["mae"]) < run.MAX_REPLAY_MAE and max(delta) < run.MAX_REPLAY_DEG
    active = ok and row["selected"] is not None
    require(
        ok == replay["ok"]
        and active == record["started"]
        and row["selected"] == record["selected"],
        uid,
    )
    require(record["confirmed"] == (row["selected"] is not None), uid)
    n = core.CYCLE if active else 0
    m = n // core.STEP
    require(
        cmd.shape == (n, 6)
        and policy.shape == (n, 21)
        and inputs.shape == (m, 6)
        and raw.shape == (m, 50, 6),
        uid,
    )
    require(len(hashes) == len(latencies) == record["queries"] == m and np.isfinite(raw).all(), uid)
    err = 0.0
    if active:
        expected_seed = run.NOISE + int(uid.split("-")[-1])
        require(record["noise_seed"] == expected_seed and all(len(v) == 64 for v in hashes), uid)
        states = np.vstack([scanned[-1], policy[:-1]])[:: core.STEP]
        require(np.array_equal(states[:, :6], inputs) and np.isfinite(latencies).all(), uid)
        if scene:
            for obs, cert in zip(states, hashes):
                rgb = scene.wrist(obs[:6], obs[6:13], case["goal"])
                require(core.frames_sha([(obs[:6], rgb)]) == cert, "Неверный вход SmolVLA " + uid)
        plan = MotionPlan(SETUP, core.LIMITS, core.bank()[row["selected"]])
        reproduced = np.stack([q for block in raw for q, _, _ in plan.block(block, core.STEP)])
        err = float(abs(reproduced - cmd).max())
        require(err < 1.0e-7, "Команды не воспроизводятся " + uid)
        control, _ = independent(policy, case["goal"])
        require(all(record[k] == v for k, v in control.items()), "Независимая оценка " + uid)
    else:
        require(record["noise_seed"] is None and not record["success"], uid)
    home, expected_ends = core.go_home(cmd[-1] if active else issued[-1])
    require(np.array_equal(ends, expected_ends) and np.array_equal(home, pcmd), uid)
    require(park.shape == (len(home), 21) and len(park) == record["return_steps"], uid)
    require(record["total_steps"] == len(scanned) + len(policy) + len(park), uid)
    failure = "search_" + row["reason"] if row["selected"] is None else "replay_mismatch"
    check = run.evaluate(initial, policy, park, case["goal"], failure)
    require(all(record[k] == v for k, v in check.items()), "Отличие в отчёте физики " + uid)
    audit_park(initial, park, case["goal"], check)
    return dict(
        **scan,
        track_sha256=record["sha256"],
        exact_search_physics=same,
        raw_error_rad=err,
        outcome=record["outcome"],
        started=active,
        returned=record["returned"],
        complete=record["complete"],
        complete_full=record["complete_full"],
        return_error_deg=record["return_error_deg"],
        steps=record["total_steps"],
        replay_max_mae=max(replay["mae"]),
        replay_max_q_deg=max(replay["q_error_deg"]),
    )


def audit(name, scan_only=False, vision=False, rerender=False):
    memory_check(3400 if vision or rerender else 2400)
    folder = directory(name)
    header, tests, journal = run.load_search(folder)
    method = header["vision"]
    model = scene = None
    started = time.perf_counter()
    if vision:
        from simv4_sought_vision import Localizer

        model = Localizer(method)
    if rerender:
        from simv4_sought_env import renderer

        scene = renderer()
    proof = dict(
        schema="sought-audit-v1",
        name=name,
        hash=header["hash"],
        count=len(tests),
        begin=header["begin"],
        method=method,
        scan_only=scan_only,
        recomputed_vision=vision,
        recomputed_rgb=rerender,
        scan_sha256=sha(folder / "scan/result.json"),
        audit_sha256=sha(Path(__file__)),
    )
    records = []
    if not scan_only:
        selected = run.choice()
        h = read(folder / "run.json")
        result = read(folder / "result.json")
        records = [
            json.loads(line) for line in (folder / "episodes.jsonl").read_bytes().splitlines()
        ]
        require(
            h["choice_sha256"] == run.CHOICE
            and h["chosen"] == selected
            and h["schema"] == "sought-native-v1",
            name,
        )
        require(h["run"] == name and h["split"] == "sector" and h["hash"] == header["hash"], name)
        require(
            h["sources"] == sources(method, play=True) and h["scan_sha256"] == proof["scan_sha256"],
            name,
        )
        require(
            h["vision"] == method
            and h["hz"] == HZ
            and h["setup"] == SETUP
            and h["noise_base"] == run.NOISE,
            name,
        )
        require(
            h["cycle"] == core.CYCLE
            and h["stride"] == core.STEP
            and h["count"] == len(tests) == len(records),
            name,
        )
        require(
            sha(folder / "run.json") == result["header_sha256"]
            and sha(folder / "episodes.jsonl") == result["journal_sha256"],
            name,
        )
        counted = run.totals(records)
        require(all(result[k] == v for k, v in counted.items()), name)
        proof.update(
            result_sha256=sha(folder / "result.json"),
            weights_sha256=selected["sha256"],
            totals=counted,
            interval_95_pct={
                k: interval(counted[k], len(records))
                for k in ("success", "full", "complete", "complete_full")
            },
        )
    rows = []
    for j, (case, row) in enumerate(zip(tests, journal)):
        if not j % 8:
            memory_check(1700)
        entry, measurements = audit_search(folder, row, method, model)
        if scan_only and scene:
            track, ticks, q, imgs = measurements[2:]
            for tick, qi, img in zip(ticks, q, imgs):
                rgb = scene.wrist(qi, track[tick - 1, 6:13], case["goal"])
                require(np.array_equal(img, rgb), "Ошибка рендера " + case["id"])
            del imgs
        if not scan_only:
            entry = audit_episode(folder, j, case, row, records[j], entry, measurements, scene)
        del measurements
        rows.append(entry)
        if (j + 1) % 16 == 0:
            print("AUDITED", j + 1, "/", len(tests), flush=True)

    def stats_of(key):
        return stats([r[key] for r in rows if r.get(key) is not None])

    proof.update(
        status=dict(Counter(r["status"] for r in rows)),
        camera_views=len({r["selected"] for r in rows if r["selected"] is not None}),
        first_pass=sum(r["checks"] == 1 and r["status"] == "confirmed" for r in rows),
        search_contact=sum(r["search_contact"] for r in rows),
        frame_count=sum(r["frames"] for r in rows),
        xy_error_mm=stats_of("xy_error_mm"),
        yolo_confidence=stats_of("yolo_conf"),
        vision_ms=stats(
            [
                r["decision"]["vision_ms"] + sum(c["result"]["vision_ms"] for c in r["checks"])
                for r in journal
            ]
        ),
        search_steps=stats_of("scan_steps"),
    )
    if vision:
        proof.update(
            first_same_as_oracle=sum(
                r["first_view"] == r["posthoc_view"] and r["posthoc_view"] is not None for r in rows
            ),
            selected_same_as_oracle=sum(
                r["selected"] == r["posthoc_view"] and r["posthoc_view"] is not None for r in rows
            ),
        )
    if not scan_only:
        proof.update(
            search_exact=sum(r["exact_search_physics"] for r in rows),
            raw_error_rad=stats_of("raw_error_rad"),
            return_deg=stats_of("return_error_deg"),
            query_count=sum(r["queries"] for r in records),
            commands_total=sum(r["steps"] for r in rows),
            policy_wall_s=read(folder / "result.json")["wall"],
        )
    proof.update(
        peak_mib=memory_check(1500)["peak_commit_mib"], wall_s=time.perf_counter() - started
    )
    filename = (
        ("scan-" if scan_only else "")
        + "audit"
        + ("-vision" if vision else "")
        + ("-rgb" if rerender else "")
        + ".json"
    )
    target = folder / filename
    save(target, dict(**proof, episodes=rows))
    print("AUDIT", target, json.dumps(proof, ensure_ascii=False), flush=True)
    return proof


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    p.add_argument("--scan-only", action="store_true")
    p.add_argument(
        "--vision", action="store_true", help="Заново вычислить все решения распознавания на CPU"
    )
    p.add_argument(
        "--rgb", action="store_true", help="Снова отрисовать RGB из физических треков на CPU"
    )
    a = p.parse_args()
    audit(a.run, a.scan_only, a.vision, a.rgb)


if __name__ == "__main__":
    main()
