"""Сверка решения о повторе, двух физических префиксов, выходов VLA и парных результатов."""

from __future__ import annotations
import argparse
import json
import os
from pathlib import Path

os.environ.update(
    CUDA_VISIBLE_DEVICES="-1",
    SIMV4_RTX_WHITE="0",
    OPENBLAS_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
)
from simv4_chunk_extra import memory_check
from simv4_chunk_train import sha, read
import numpy as np
from src.simv4_cases import SETUP, save
from src.rabbit_sim import MotionPlan
from simv4_audit import independent, interval
from simv4_sought_pair import mcnemar
from simv4_sought_audit import packet_check, audit_park
from simv4_sought_env import renderer
from simv4_sought_core import STEP, CYCLE, LIMITS, bank, go_home, frames_sha
from simv4_sought_run import route, evaluate
from simv4_sought_retry_core import NOISE, proposals
from simv4_sought_retry import need, load_review, prefix, history, compare, summarize


def prefix_check(z, initial, track, commands, uid):
    need(
        np.array_equal(z["prefix_initial"], initial)
        and np.array_equal(z["prefix_track"], track)
        and np.array_equal(z["prefix_commands"], commands)
        and np.array_equal(z["initial"], track[-1]),
        "Отличается начальное движение " + uid,
    )


def verify_second(root, base, decision, row, commands, vision, scene):
    j = decision["index"]
    case = base.cases[j]
    uid = case["id"]
    first, prior = history(base, j)
    scan = root / "scan" / (uid + ".npz")
    path = root / scan.name
    need(sha(path) == row["sha256"] and row["scan_sha256"] == decision["sha256"] == sha(scan), uid)
    need(row["prefix_exact"] and row["prefix_steps"] == len(prior) == len(commands), uid)
    need(decision["previous"] == base.journal[j]["selected"], uid)
    revised, why = proposals(decision["original"], decision["previous"])
    need(revised == decision["decision"] and why == decision["ordering"], uid)
    with np.load(scan, allow_pickle=False) as z:
        prefix_check(z, first, prior, commands, uid)
        u, x, q, images, ticks = (z[k] for k in ("commands", "track", "q", "rgb", "ticks"))
    with np.load(path, allow_pickle=False) as z:
        prefix_check(z, first, prior, commands, uid)
        need(np.array_equal(z["scan_commands"], u) and np.array_equal(z["scan_track"], x), uid)
        policy, cmd, raw, inputs = z["track"], z["commands"], z["raw"], z["q"]
        park, pcmd, ends = z["return_track"], z["return_commands"], z["return_ends"]
        hashes = z["rgb_sha256"].astype("U64").tolist()
    need(np.array_equal(q, x[ticks - 1, :6]) and len(q) == len(images) == len(ticks), uid)
    need(np.isfinite(x).all() and np.isfinite(policy).all() and np.isfinite(park).all(), uid)
    cursor = at = 0
    verified = []
    for block, marks, reply in route(decision):
        n, stop = cursor + len(block), at + len(marks)
        need(
            np.array_equal(block, u[cursor:n]) and np.array_equal(ticks[at:stop], cursor + marks),
            uid,
        )
        packet = list(zip(q[at:stop], images[at:stop]))
        packet_check(packet, decision["original"] if at == 0 else reply, vision)
        if scene:
            for k, img in zip(ticks[at:stop], images[at:stop]):
                actual = scene.wrist(x[k - 1, :6], x[k - 1, 6:13], case["goal"])
                need(
                    np.array_equal(actual, img),
                    "Изменено фактическое изображение повторного поиска " + uid,
                )
        verified.append(frames_sha(packet))
        cursor, at = n, stop
    need(
        row["scan_steps"] == len(x) == len(u) == cursor == decision["steps"] and at == len(ticks),
        uid,
    )
    expected = row["replay"]
    need(
        max(expected["mae"]) == max(expected["q_error_deg"]) == 0
        and expected["ok"]
        and expected["rgb_sha256"] == verified
        and len(expected["mae"]) == len(ticks),
        uid,
    )
    idx = decision["selected"]
    active = idx is not None
    need(row["selected"] == idx and row["confirmed"] == row["started"] == active, uid)
    size = CYCLE if active else 0
    count = size // STEP
    need(len(hashes) == row["queries"] == count and raw.shape == (count, 50, 6), uid)
    need(cmd.shape == (size, 6) and policy.shape == (size, 21) and inputs.shape == (count, 6), uid)
    error = 0.0
    if active:
        need(row["noise_seed"] == NOISE + int(uid.split("-")[-1]) and np.isfinite(raw).all(), uid)
        obs = np.vstack([x[-1], policy[:-1]])[::STEP]
        need(
            np.array_equal(obs[:, :6], inputs) and hashes[0] == frames_sha([(q[-1], images[-1])]),
            uid,
        )
        if scene:
            for h, state in zip(hashes, obs, strict=True):
                rgb = scene.wrist(state[:6], state[6:13], case["goal"])
                need(h == frames_sha([(state[:6], rgb)]), "Изменён повторный вход политики " + uid)
        plan = MotionPlan(SETUP, LIMITS, bank()[idx])
        rebuilt = np.stack([v for a in raw for v, _, _ in plan.block(a, STEP)])
        error = float(abs(rebuilt - cmd).max())
        need(error < 1.0e-7, uid)
        check, _ = independent(policy, case["goal"])
        need(all(row[k] == v for k, v in check.items()), "Независимая оценка второй попытки " + uid)
    end, marks = go_home(cmd[-1] if active else u[-1])
    need(
        np.array_equal(end, pcmd)
        and np.array_equal(ends, marks)
        and len(park) == len(pcmd) == row["return_steps"],
        uid,
    )
    need(row["total_steps"] == len(u) + len(cmd) + len(park), uid)
    answer = evaluate(prior[-1], policy, park, case["goal"], "search_" + decision["reason"])
    need(
        all(row[k] == v for k, v in answer.items()) and row["second_outcome"] == answer["outcome"],
        uid,
    )
    audit_park(prior[-1], park, case["goal"], answer)
    former = base.journal[j]["decision"].get("proposal")
    present = decision["original"].get("proposal")
    movement = (
        float(1000 * np.linalg.norm(np.subtract(former["xy"], present["xy"])))
        if former and present
        else None
    )
    return answer, dict(
        track_sha256=sha(path),
        scan_sha256=sha(scan),
        prefix_frames=len(prior),
        replay_identical=True,
        frame_count=len(ticks),
        selected=idx,
        previous=decision["previous"],
        estimated_shift_mm=movement,
        raw_error_rad=error,
        queries=count,
    )


def original_proof(data):
    path = data.folder
    spec = read(path / "audit.json")
    need(spec["result_sha256"] == data.identity["result_sha256"], "Нет исходной проверки")
    need(
        spec["weights_sha256"] == data.identity["model"]
        and len(spec["episodes"]) == len(data.records),
        path,
    )
    for item, row in zip(spec["episodes"], data.records, strict=True):
        need(
            item["track_sha256"] == row["sha256"]
            and item["id"] == row["id"]
            and item["complete"] == row["complete"],
            item["id"],
        )
    return spec


def audit(name, recognize=False, rgb=False):
    memory_check(3400 if recognize or rgb else 2400)
    base, directory, header, review = load_review(name)
    original_proof(base)
    spec = read(directory / "run.json")
    result = read(directory / "result.json")
    need(
        spec
        == dict(
            schema="sought-retry-v1", plan=header, review_sha256=sha(directory / "scan/result.json")
        ),
        name,
    )
    need(
        result["header_sha256"] == sha(directory / "run.json")
        and result["journal_sha256"] == sha(directory / "episodes.jsonl"),
        name,
    )
    rows = [json.loads(line) for line in (directory / "episodes.jsonl").read_bytes().splitlines()]
    need(len(rows) == len(review) and all(result[k] == v for k, v in summarize(rows).items()), name)
    vision = scene = None
    if recognize:
        from simv4_sought_vision import Localizer

        vision = Localizer("yolo")
    if rgb:
        scene = renderer()
    episodes = []
    for j, (decision, row) in enumerate(zip(review, rows, strict=True)):
        if not j % 8:
            memory_check(1750)
        i = header["picks"][j]
        key, issued = prefix(base, i)
        uid = key["id"]
        need(
            all(decision[k] == v and row[k] == v for k, v in key.items()),
            "Сменилось решение о повторе " + uid,
        )
        need(row["retry"] == key["gate"]["retry"], uid)
        second = None
        extras = {}
        if row["retry"]:
            second, extras = verify_second(directory, base, decision, row, issued, vision, scene)
        else:
            need(
                not row["started"]
                and not row["queries"]
                and not row["total_steps"]
                and not (directory / (uid + ".npz")).exists()
                and not (directory / "scan" / (uid + ".npz")).exists(),
                uid,
            )
        assessment = compare(base.records[i], second)
        need(all(row[k] == v for k, v in assessment.items()), "Парная оценка " + uid)
        episodes.append(dict(**key, **extras, **assessment, second_outcome=row["second_outcome"]))
    count = len(rows)
    totals = summarize(rows)
    for key in ("before", "after", "before_full", "after_full"):
        need(sum(int(r[key]) for r in episodes) == totals[key], key)
    matrix = totals["matrix"]
    need(
        matrix["kept"] + matrix["lost"] == totals["before"]
        and matrix["kept"] + matrix["rescued"] == totals["after"]
        and sum(matrix.values()) == count,
        name,
    )
    best = next((r["id"] for r in episodes if r["cell"] == "rescued"), None)
    first = next((r["id"] for r in episodes if r["gate"]["retry"]), None)
    proof = dict(
        schema="sought-retry-audit-v1",
        name=name,
        result_sha256=sha(directory / "result.json"),
        source_sha256=base.identity["result_sha256"],
        recomputed_vision=recognize,
        recomputed_rgb=rgb,
        script_sha256=sha(Path(__file__)),
        totals=totals,
        delta_pp=round(100 * (totals["after"] - totals["before"]) / count, 5),
        mcnemar_p=mcnemar(matrix["rescued"], matrix["lost"]),
        ci_95={
            k: interval(totals[k], count) for k in ("before", "after", "before_full", "after_full")
        },
        video_id=best or first or episodes[0]["id"],
        peak_mib=memory_check(1500)["peak_commit_mib"],
    )
    filename = "audit" + ("-vision" if recognize else "") + ("-rgb" if rgb else "") + ".json"
    save(directory / filename, dict(**proof, episodes=episodes))
    print("RETRY_AUDIT", proof, flush=True)
    return proof


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    p.add_argument("--vision", action="store_true")
    p.add_argument("--rgb", action="store_true")
    a = p.parse_args()
    audit(a.run, a.vision, a.rgb)
