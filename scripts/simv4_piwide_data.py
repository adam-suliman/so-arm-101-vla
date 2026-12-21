"""Учебные пары тех же запястных кадров и четырёх целей, что в keyset4."""

from __future__ import annotations
from collections import Counter
import argparse
import json
import numpy as np
import simv4_piwide_base as b
from simv4_piwide_base import ORIGINAL, TRAIN, TRAIN_SEED, SETUP, need, read, sha, save, light

BASE = ORIGINAL / "keyset4"
FAMILIES = ("keyset1", "keyextra", "keyinner")
OFFSET = (0, 6144, 9216, 9272)
QUOTA = (112, 64, 64, 16)
TAGS = ("train", "train_flush", "train_anywhere", "inner")


def normalized(q):
    v = (q / np.pi) * 180.0
    v[..., :5] -= np.array(SETUP["sim_zero_deg"])
    lo, hi = SETUP["gripper_deg"]
    v[..., 5] = (v[..., 5] - lo) * 100 / (hi - lo)
    return (v - np.array([0, -50, 30, 90, 0, 30])) / np.array([40, 35, 30, 45, 45, 45])


def clean_range():
    examined = matched = 0
    conflicts = []
    reserved = {"dev_anywhere": (b.BEGIN, 64), "test_anywhere": (b.BEGIN, 128)}
    for file in ORIGINAL.rglob("run.json"):
        if not examined % 80:
            light()
        examined += 1
        if file.stat().st_size > 24 * 2**20:
            with file.open("rb") as f:
                for line in f:
                    if b"dev_anywhere-6100" in line or b"test_anywhere-610" in line:
                        raise ValueError(file)
            continue
        buf = file.read_bytes()
        if b"test_anywhere" not in buf and b"dev_anywhere" not in buf:
            continue
        matched += 1
        spec = json.loads(buf)
        args = spec.get("args", spec)
        name = args.get("split")
        if name in reserved:
            seek, n = reserved[name]
            start = int(args.get("begin", 0) or 0)
            count = int(args.get("count", 0) or 0)
            if start < seek + n and start + count > seek:
                conflicts.append(str(file))
        for row in spec.get("cases", []):
            if isinstance(row, dict):
                uid = row.get("id", "")
                for split, (start, n) in reserved.items():
                    if uid.startswith(split + "-") and start <= int(uid.split("-")[-1]) < start + n:
                        conflicts.append((str(file), uid))
    need(not conflicts, conflicts[:5])
    return dict(examined=examined, anywhere=matched, begins=reserved, overlap=conflicts)


def material():
    from src.simv4_cases import fingerprint

    info = read(BASE / "index.json")
    spec = info["sets"]["train"]
    data = BASE / "train.safetensors"
    ok = sha(data)
    need(info["schema"] == "simv4-key-4" and ok == spec["sha256"], data)
    records = read(BASE / "train-scenes.json")["cases"]
    need(fingerprint(records) == spec["scenes_sha256"], "Изменены исходные сцены")
    start, header = b.header(data)
    arrays = {}
    for key in ("seed", "q", "x", "y"):
        cfg = header[key]
        dtype = {"I64": "<i8", "F32": "<f4"}[cfg["dtype"]]
        arrays[key] = np.memmap(
            data,
            dtype=dtype,
            mode="r",
            shape=tuple(cfg["shape"]),
            offset=start + cfg["data_offsets"][0],
        )
    seed = arrays.pop("seed")
    need(len(seed) == spec["count"] == OFFSET[-1] and len(np.unique(seed)) == len(seed))
    need(np.array_equal(seed, [c["seed"] for c in records]))
    need(
        not ((59610000 <= seed) & (seed < 59610064)).any()
        and not ((63610000 <= seed) & (seed < 63610128)).any()
    )
    pools = {name: [] for name in TAGS}
    for j, item in enumerate(records):
        pools[item["id"].rsplit("-", 1)[0]].append(j)
    arrays = {k: v.reshape(len(seed), 2, *v.shape[1:]) for k, v in arrays.items()}
    return records, pools, arrays, ok


def select():
    records, pools, x, source = material()
    rng = np.random.default_rng(TRAIN_SEED)
    features = x["x"].reshape(-1, 6)
    scale = np.array([0.080, 0.70, 1.1, 0.080, 0.7, 0.56], float)
    center = np.array([0.2, 0.0, 0.0, 0.2, 0.0, 0.0], float)
    feat = (features - center) / scale
    picks = []
    for key, quota in zip(TAGS, QUOTA, strict=True):
        pool = np.array(pools[key])
        candidates = feat[pool]
        # Половина стартов равномерно по исходным сценам, половина с максимальным
        # расстоянием до уже отобранных. Эталонные команды в отборе не используются.
        choose = list(rng.choice(len(pool), quota // 2, replace=False))
        best = np.full(len(pool), np.inf)
        for start in range(quota):
            if start == len(choose):
                choose.append(int(best.argmax()))
            best = np.minimum(best, np.square(candidates - candidates[choose[start]]).sum(1))
        picks.extend(pool[choose].tolist())
    need(len(set(picks)) == TRAIN and all(k < len(records) for k in picks))
    picks = np.array(rng.permutation(picks))
    selected = [records[i] for i in picks]
    return selected, picks, {k: v[picks] for k, v in x.items()}, source


def packets(picks):
    family = [read(ORIGINAL / key / "index.json")["sets"]["train"] for key in FAMILIES]
    order = {}
    for i, value in enumerate(picks):
        j = next(k for k in range(len(FAMILIES)) if OFFSET[k] <= value < OFFSET[k + 1])
        shard, entry = divmod(int(value) - OFFSET[j], 56 if j == 2 else 32)
        order.setdefault((j, shard), []).append((i, entry))
    for (j, shard), ids in sorted(order.items()):
        light()
        part = family[j]["hashes"][shard]
        file = ORIGINAL / FAMILIES[j] / part["name"]
        need(sha(file) == part["sha256"], file)
        with np.load(file, allow_pickle=False) as z:
            rgb, q, seeds = z["rgb"], z["q"], z["seed"]
        for idx, entry in ids:
            yield idx, rgb[entry], q[entry], int(seeds[entry]), part["sha256"]


def build(write=False):
    light()
    clean = clean_range()
    rows, picks, training, source = select()
    print("PIWIDE_DATA", clean, Counter(c["id"].rsplit("-", 1)[0] for c in rows), flush=True)
    folder = b.source("train")
    if write:
        need(not (folder / "index.json").exists(), folder)
        folder.mkdir(exist_ok=True, parents=True)
    refs = [None] * len(picks)
    for i, rgb, q, seed, checksum in packets(picks):
        need(rows[i]["seed"] == seed, (i, seed, rows[i]))
        np.testing.assert_allclose(normalized(q), training["q"][i], atol=2.0e-6, rtol=0)
        need(rgb.shape == (2, 240, 320, 3) and rgb.dtype == np.uint8 and q.shape == (2, 6))
        refs[i] = dict(key=f"{i:04d}", source=rows[i]["id"], seed=seed, packet_sha256=checksum)
        if write:
            dst = folder / (refs[i]["key"] + ".npz")
            b.save_npz(dst, rgb=rgb, q_rad=q, x=training["x"][i])
            refs[i]["sha256"] = sha(dst)
    need(all(refs))
    digest = b.fingerprint([c["seed"] for c in refs])
    if write:
        labels = folder.parent / "teacher.npz"
        b.save_npz(labels, y=training["y"], indices=picks, seed=np.array([r["seed"] for r in refs]))
        meta = dict(
            schema="piwide-input-v1",
            stage="train",
            task=b.ORIGINAL_TASK,
            rows=refs,
            input_seed=TRAIN_SEED,
            source_sha256=source,
            counts=dict(zip(TAGS, QUOTA)),
            teacher_sha256=sha(labels),
            cohort=digest,
            preflight=clean,
            prepared_by=sha(__file__),
        )
        save(folder / "index.json", meta)
    print("PIWIDE_TRAIN", len(refs), digest, light(), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if a.quick:
        light()
        rows, picks, x, source = select()
        print("PIWIDE_QUICK", picks[:6], x["x"].shape, x["y"].shape, source, light())
    else:
        build(a.build)
