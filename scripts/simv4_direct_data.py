"""Сбор окон прямой политики из новых экспертных и корректирующих траекторий в PhysX."""

from __future__ import annotations
import json
import os
from pathlib import Path

os.environ.update(
    PXR_WORK_THREAD_LIMIT="2", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1"
)
from simv4_chunk_train import ROOT, OUT, array_hash, read, require, sha
from simv4_chunk_extra import convert, memory_check
import numpy as np
from simv4_direct_profile import STRIDE, HORIZON, TICKS, OFFSETS, generated, start_plan, play_full
from src.simv4_cases import SETUP, HZ, CELL, fingerprint
from src.simv4_score import score

CORRECT = {"dagger", "recovery"}
TRAIN = {"train", "train2"} | CORRECT
PARTS = ("sim-val", "sim-train")


def folder(name):
    require(
        Path(name).name == name and name.startswith("direct-"),
        "Нужен каталог direct- в outputs/rabbit-sim-v4",
    )
    return OUT / name


def check_rows(meta, part):
    """Дубли, случайные начальные значения и соседство проверяем также при повторном использовании кэша."""
    allowed = TRAIN if part == "sim-train" else {"val"}
    require(part in PARTS and meta["part"] == part and meta["hz"] == HZ == 30, part)
    require(
        meta["horizon"] == HORIZON and meta["stride"] == STRIDE and meta["size"] == [640, 480], part
    )
    require(
        meta["task"] == CELL["task_instruction"]
        and meta["units"] == "real-v3"
        and meta["camera"] == "wrist",
        part,
    )
    require(
        len(set(map(tuple, meta["rows"]))) == len(meta["rows"]) == meta["n"] > 0,
        "Повтор или потеря окна",
    )
    seen = set()
    episodes = meta["episodes"]
    for uid, tick in meta["rows"]:
        ep = episodes[uid]
        split = ep["split"]
        require(split in allowed and ep["seed"] - 53000000 == int(uid.removeprefix("sector-")), uid)
        require(OFFSETS[split] <= ep["seed"] - 53000000 < OFFSETS[split] + 10000, uid)
        require(tick % STRIDE == 0 and ep["first"] <= tick <= TICKS - HORIZON, uid)
        seen.add(uid)
    require(seen == set(episodes), part)


def journal(name, part):
    d = folder(name)
    info, result = read(d / "run.json"), read(d / "result.json")
    require(
        info["setup"] == SETUP and info["cell"] == CELL and info["tick_count"] == TICKS,
        "Настройки PhysX",
    )
    a = info["args"]
    split = "val" if part == "sim-val" else a["split"]
    require(split in (TRAIN if part == "sim-train" else {"val"}), split)
    code = "direct-dagger-v1" if split in CORRECT else "direct-expert-v1"
    require(code == info["schema"] == result["schema"] and not a.get("pilot"), code)
    path = d / (split + ".jsonl")
    trace_hash = sha(path)
    require(trace_hash == result["splits"][split]["sha256"], "Изменён исходный журнал")
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    count = a["val"] if split == "val" else a["train"]
    seq = generated(split, count, a["offset"] if split != "val" else 0)
    require(len(rows) == len(seq) and fingerprint(seq) == info["splits"][split], name)
    for item, case in zip(rows, seq, strict=True):
        require(item["case"] == case and item["split"] == split, case["id"])
    return rows, dict(
        name=name,
        split=split,
        run_sha256=sha(d / "run.json"),
        rows_sha256=trace_hash,
        result_sha256=sha(d / "result.json"),
        count=len(seq),
        seeds=[seq[0]["seed"], seq[-1]["seed"]],
    )


def windows(path, row, replay):
    """В коррекциях храним весь физический эпизод, но учитель начинает размечать только с first."""
    case, start, end = row["case"], row["first"], row["motion_end"]
    uid = case["id"]
    require(path.name == row["file"] and sha(path) == row["sha256"], uid)
    require(0 <= start < end and start % STRIDE == 0 and end + HORIZON + STRIDE <= TICKS, uid)
    with np.load(path, allow_pickle=False) as z:
        initial, trace, raw, command, home = (
            z[k] for k in ("initial", "track", "raw", "commands", "home")
        )
        actor = z["actor"] if start else np.empty((0, HORIZON, 6))
        ends = z["ends"]
    require(
        initial.shape == (21,) and trace.shape == (TICKS, 21) and command.shape == (TICKS, 6), uid
    )
    require(raw.shape == (TICKS - start, 6) and actor.shape == (start // STRIDE, HORIZON, 6), uid)
    require(int(ends[-1]) == end and np.isfinite(raw).all() and np.isfinite(command).all(), uid)
    require((start > 0) == (row["split"] in CORRECT), uid)
    if replay:
        measured = score(trace, case["goal"])
        require(
            measured["success"]
            and all(measured[k] == row[k] for k in ("full", "lift", "release", "settled")),
            uid,
        )
        planner = start_plan(home)
        if start:
            prefix = np.array(
                [q for block in actor for q, _, _ in planner.block(block, STRIDE)], dtype="f"
            )
            require(np.array_equal(prefix, command[:start]), "Расхождение в префиксе " + uid)
        require(
            np.array_equal(play_full(planner, raw), command[start:]),
            "Расхождение в демонстрации " + uid,
        )
    # Два дополнительных наблюдения покоя учат завершению. Не заполняем выборку сотнями одинаковых кадров.
    stop = ((end - 1) // STRIDE + 1) * STRIDE
    frames = np.arange(start, stop + 1, STRIDE)
    if stop < 490:
        frames = np.r_[frames, 500, 510]
    require(len(frames) >= 2 and frames[-1] + HORIZON <= TICKS, uid)
    indices = frames[:, None] - start + np.arange(HORIZON)
    action = convert(raw, SETUP).astype("f")
    qpose = np.vstack([initial[:13], trace[:, :13]])[frames]
    observed = convert(qpose[:, :6], SETUP).astype("f")
    before = convert((home if start == 0 else command[start - 1])[None, :], SETUP)[0, 5]
    moving = np.abs(np.diff(action[:, 5], prepend=before)) > 0.05
    arrays = dict(
        action=action[indices],
        state=observed,
        edge=moving[indices],
        valid=np.full(len(frames), HORIZON, "i4"),
    )
    return frames, qpose, arrays


def prepare(name, part, limit=0, verify_all=False, partial=False):
    rows, source = journal(name, part)
    eligible = [
        row
        for row in rows
        if row.get("full") or (partial and row["split"] in CORRECT and row.get("success"))
    ]
    if limit:
        eligible = eligible[:limit]
    require(eligible, f"Нет подходящих успешных демонстраций {part} {name}")
    labels, observations, goals = [], [], []
    meta = dict(
        part=part,
        hz=HZ,
        horizon=HORIZON,
        stride=STRIDE,
        units="real-v3",
        task=CELL["task_instruction"],
        camera="wrist",
        size=[640, 480],
        rows=[],
        episodes={},
        sources=[source],
    )
    for i, row in enumerate(eligible):
        if i % 8 == 0:
            memory_check(2600)
        uid = row["case"]["id"]
        path = folder(name) / row["file"]
        require(path.parent == folder(name), uid)
        frames, qpose, chunk = windows(path, row, verify_all or i == 0)
        observations.append(qpose)
        goals.append(np.tile(row["case"]["goal"], (len(frames), 1)))
        labels.append(chunk)
        meta["rows"].extend([[uid, int(frame)] for frame in frames])
        meta["episodes"][uid] = dict(
            split=row["split"],
            seed=row["case"]["seed"],
            first=row["first"],
            end=row["motion_end"],
            profile=row["profile"],
            full=row["full"],
            sha256=row["sha256"],
        )
    meta["n"] = len(meta["rows"])
    check_rows(meta, part)
    data = {key: np.concatenate([v[key] for v in labels]) for key in labels[0]}
    source.update(
        episodes=len(eligible), windows=meta["n"], target_sha256=array_hash(data["action"])
    )
    print("TABLE", part, source, flush=True)
    return meta, data, np.vstack(observations), np.vstack(goals)


def load_index(name, check_visual=True):
    d = folder(name)
    index = read(d / "index.json")
    source = read(ROOT / "experiments/rabbit-real-v3-sim-v1/setup.json")["policy_bundle"]["sha256"]
    require(
        index["schema"] == "direct-cache-v1"
        and index["source"] == source
        and index["width"] == 512,
        name,
    )
    tables = {}
    for part in PARTS:
        entry = index["sets"][part]
        path = d / (part + ".rows.json")
        image = d / (part + ".bf16")
        label = d / (part + ".safetensors")
        require(sha(path) == entry["sha256"] and sha(label) == entry["label_hash"], part)
        tables[part] = meta = read(path)
        check_rows(meta, part)
        require(
            entry["shape"] == [meta["n"], 64, 960]
            and image.stat().st_size == meta["n"] * 64 * 960 * 2,
            part,
        )
        if check_visual:
            require(sha(image) == entry["image_hash"], part)
    require(
        not set(tables["sim-val"]["episodes"]) & set(tables["sim-train"]["episodes"]),
        "Повтор сидов",
    )
    require(sha(d / "probe.npz") == index["probe_sha256"], "Изменён контрольный набор")
    return index, tables
