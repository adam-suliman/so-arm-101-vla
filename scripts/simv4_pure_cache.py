"""Offline imitation data. The simulator and demonstration helpers are never imported by the actor."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from collections import deque
import json
import struct
from threading import local
from time import perf_counter

import numpy as np

from simv4_pure_common import (
    BASE,
    SENSOR,
    SENSOR_SHA,
    CHUNK,
    STRIDE,
    WIDTH,
    OUT,
    ROOT,
    HERE,
    check,
    code_hash,
    directory,
    guard,
    hashes,
    read,
    require_asserts,
    sha,
    write,
)

TEACHERS = ("horizon-1024", "horizon-extreme")
TLS = local()
# The following layout exists only while preparing demonstration arrays.
VIEWS, BLOCKS = 9, 27
MOTION = (VIEWS - 1) * STRIDE
TOTAL = BLOCKS * STRIDE


def teacher_scan():
    """Eight moves connecting the nine measured scan frames, padded by holding their final commands."""
    from src.simv4_wrist import stations
    from src.simv4_action import scan_motion

    original, stops = scan_motion(stations())
    chunks = []
    for left, right in zip(stops[:-1], stops[1:], strict=True):
        assert 0 < right - left <= STRIDE
        segment = original[left:right]
        chunks.append(np.pad(segment, ((0, STRIDE - len(segment)), (0, 0)), mode="edge"))
    return np.vstack(chunks), stops


def dense_readout():
    """Training targets from the independently fitted command readout. No readout table at deployment."""
    scan, _ = teacher_scan()
    source = OUT / "latent-basis"
    assert sha(source / "readout.npz") == read(source / "fit.json")["sha256"]
    with np.load(source / "readout.npz", allow_pickle=False) as x:
        raw = np.transpose(x["weight"], (1, 0, 2)).copy()
        assert raw.shape == (546, 6, 9)
    # The jaw demonstration is invariant over training scenes. Fit this constant independently.
    reference = open_tensor(OUT / "keyset4/train.safetensors", "y").reshape(-1, 8, 6)
    jaw = reference[:, :, 5].mean(0, dtype=np.float64)
    assert np.abs(reference[:, :, 5] - jaw).max() < 1e-5
    raw[:, 5, 8] += raw[:, 5, :8] @ jaw
    raw[:, 5, :8] = 0.0
    first = np.zeros((len(scan), 6, 9), np.float32)
    first[:, :, 8] = scan
    table = np.concatenate((first, raw))
    table = np.pad(table, ((0, TOTAL + CHUNK - len(table)), (0, 0), (0, 0)), mode="edge")
    return table[np.arange(BLOCKS)[:, None] * STRIDE + np.arange(CHUNK)]


def open_tensor(path, name):
    """Take just one training column. In particular, no cached x/world/projection array is read."""
    with path.open("rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        assert 0 < size <= 2**20
        item = json.loads(f.read(size))[name]
        a, b = item["data_offsets"]
        dtype = {"I64": "<i8", "I32": "<i4", "F32": "<f4", "F64": "<f8"}[item["dtype"]]
        assert b - a == int(np.prod(item["shape"])) * np.dtype(dtype).itemsize <= 64 * 2**20
        f.seek(8 + size + a)
        return np.frombuffer(f.read(b - a), dtype=dtype).reshape(item["shape"])


def demonstrations(part, small, count):
    rng = np.random.default_rng(221_000_011 if part == "train" else 221_000_019)
    available = []
    for source in TEACHERS:
        path = OUT / source
        metadata = read(path / "result.json")
        assert metadata["spec"] == sha(path / "run.json")
        rows = []
        for field in ["train", "edges"] if part == "train" else ["val"]:
            log = path / (field + ".jsonl")
            assert sha(log) == metadata["parts"][field]["sha"]
            with log.open(encoding="utf8") as stream:
                rows.extend((path, r) for r in map(json.loads, stream) if r["success"])
        rng.shuffle(rows)
        available.extend(rows)
    rng.shuffle(available)
    n = (48 if part == "train" else 12) if small else count
    return available[:n]


def prepare(path, row, scan, stops):
    """Return measured states for rendering, action labels and seeds only. No inferred object features."""
    from src.simv4_feedback import home

    file = path / row["file"]
    if sha(file) != row["sha256"]:
        raise ValueError(file)
    with np.load(file, allow_pickle=False) as data:
        q, measured, keys = data["commands"], data["track"], data["keys"]
        search = np.vstack((data["reset"], data["scan"][stops[1:] - 1]))
    assert q.shape == (450, 6) and measured.shape == (450, 21) and keys.shape == (8, 6)
    retreat = home(q[-1])
    assert len(retreat) <= TOTAL - MOTION - len(q)
    # The old demonstrations end while observing the settled object. The camera on the synthetic
    # remainder follows the demonstrated return commands, with the object left in its settled pose.
    commands = np.vstack((scan, q, retreat))
    commands = np.pad(commands, ((0, TOTAL + CHUNK - len(commands)), (0, 0)), mode="edge")
    states = np.vstack((search, measured[STRIDE - 1 :: STRIDE]))
    extras = np.repeat(measured[-1:], BLOCKS - len(states), axis=0)
    extras[:, :6] = commands[np.arange(len(states), BLOCKS) * STRIDE - 1]
    states = np.vstack((states, extras))
    index = STRIDE * np.arange(BLOCKS)[:, None] + np.arange(CHUNK)
    targets = commands[index].astype(np.float32)
    assert targets.shape == (BLOCKS, CHUNK, 6) and states.shape == (BLOCKS, 21)
    return states, targets, keys.astype(np.float32)


def render(path, row, scan, stops):
    import cv2
    from src.simv4_cases import SETUP
    from src.simv4_render import Renderer
    from so101_kinematics import SO101Kinematics

    if not hasattr(TLS, "camera"):
        TLS.camera = Renderer(SO101Kinematics(), SETUP, fast=True, cache_views=0)
    states, targets, keys = prepare(path, row, scan, stops)
    frames = np.stack(
        [
            cv2.resize(
                TLS.camera.wrist(r[:6], r[6:13], row["case"]["goal"]),
                (160, 120),
                interpolation=cv2.INTER_AREA,
            )
            for r in states
        ]
    )
    return frames, states[:, :6].astype(np.float32), targets, keys, row["case"]["seed"]


def marks(part, folder, small, batch, encoder):
    import torch
    from safetensors.numpy import save_file

    ref = OUT / "marks1"
    table = OUT / "eye-data"
    raw = read(ref / "index.json")["sets"][part]
    prepared = read(table / "index.json")["sets"][part]
    groups = raw["files"]
    if small:
        groups = groups[: 8 if part == "train" else 2]
    file = table / (part + ".safetensors")
    assert sha(file) == prepared["sha256"]
    seed = open_tensor(file, "seed")
    keys = open_tensor(file, "y").reshape(-1, 8, 6).astype(np.float32)
    order, images, joints = [], [], []
    start = perf_counter()
    for i, (item, digest) in enumerate(groups):
        f = ref / item
        assert sha(f) == digest
        with np.load(f, allow_pickle=False) as z:
            pixels = z["rgb"]
            order.extend(z["seed"].tolist())
            joints.append(np.tile(z["q"].astype(np.float32)[None], (len(pixels), 1, 1)))
        shape = (len(pixels), VIEWS)
        flat = pixels.reshape(-1, 120, 160, 3)
        desc = torch.cat(
            [
                encoder(torch.as_tensor(flat[k : k + batch], device="cuda"))
                for k in range(0, len(flat), batch)
            ]
        )
        images.append(desc.view(*shape, 4, -1).half().cpu().numpy())
        if not i % 40:
            print(
                "PURE_MARKS",
                part,
                i + 1,
                len(groups),
                round(perf_counter() - start, 2),
                guard(),
                flush=True,
            )
    n = len(order)
    assert order == seed[:n].tolist() and len(set(order)) == n
    data = dict(
        seed=seed[:n].copy(),
        descriptor=np.concatenate(images),
        q=np.concatenate(joints),
        keys=keys[:n].copy(),
    )
    assert all(np.isfinite(x).all() for x in data.values())
    path = folder / (part + "-marks.safetensors")
    save_file(data, str(path))
    return dict(n=n, sha=sha(path)), set(order)


def episodes(part, folder, rows, pool, batch, workers, encoder, policy):
    import torch
    from safetensors.numpy import save_file
    from simv4_smol import CAM

    scan, stops = teacher_scan()
    t0 = perf_counter()
    queue = deque()

    def dispatch(i):
        if i < len(rows):
            queue.append(pool.submit(render, *rows[i], scan, stops))

    for j in range(workers * 2):
        dispatch(j)
    numeric = folder / (part + ".safetensors")
    visual = folder / (part + ".bf16")
    rows_kept = []
    with visual.open("xb") as dest:
        for index in range(len(rows)):
            images, q, target, keys, seed = queue.popleft().result()
            dispatch(index + workers * 2)
            parts = []
            for offset in range(0, BLOCKS, batch):
                x = torch.as_tensor(images[offset : offset + batch], device="cuda")
                parts.append(encoder(x))
                pixels = x.permute(0, 3, 1, 2).float().div_(255.0)
                padded = policy.prepare_images({CAM: pixels})[0][0]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    tokens = policy.model.vlm_with_expert.embed_image(padded)
                assert tokens.shape[1:] == ((WIDTH // 64) ** 2, 960)
                tokens.to(torch.bfloat16).contiguous().view(torch.int16).cpu().numpy().tofile(dest)
            features = torch.cat(parts).half().cpu().numpy()
            rows_kept.append((features, q, target, keys, seed))
            if not index % 64:
                print(
                    "PURE_CACHE",
                    part,
                    index + 1,
                    len(rows),
                    round(perf_counter() - t0, 2),
                    guard(),
                    flush=True,
                )
    data = dict(
        zip(
            ("descriptor", "q", "target", "keys", "seed"),
            map(np.stack, zip(*rows_kept, strict=True)),
            strict=True,
        )
    )
    assert len(data["seed"]) == len(set(data["seed"])) == len(rows)
    assert all(np.isfinite(x).all() for x in data.values())
    assert visual.stat().st_size == len(rows) * BLOCKS * (WIDTH // 64) ** 2 * 960 * 2
    save_file(data, str(numeric))
    return dict(n=len(rows), sha=sha(numeric), visual=sha(visual)), set(data["seed"])


def build(a):
    target = directory(a.run)
    if target.exists():
        raise FileExistsError(target)
    room = check(6200, a.budget + 1320, 960 + (80 if a.pilot else a.train + a.val), commit=6290)
    from simv4_smol import base_policy, resource_setup, BASE_SPEC
    import torch
    import cv2
    from simv4_pure_model import Frame
    from safetensors.numpy import save_file

    resource_setup(a.budget)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    paths = [
        BASE,
        SENSOR,
        OUT / "marks1/index.json",
        OUT / "eye-data/index.json",
        OUT / "latent-basis/fit.json",
        OUT / "latent-basis/readout.npz",
        OUT / "keyset4/index.json",
        OUT / "keyset4/train.safetensors",
        HERE / "simv4_smol.py",
        HERE / "simv4_marks_net.py",
        HERE / "so101_kinematics.py",
        ROOT / "src/simv4_render.py",
        ROOT / "src/simv4_wrist.py",
        ROOT / "src/simv4_action.py",
        ROOT / "src/simv4_feedback.py",
        ROOT / ".cache/simv4-render/scene.npz",
        ROOT / ".cache/simv4-render/raster_fast.dll",
        *(OUT / teacher / "result.json" for teacher in TEACHERS),
    ]
    info = dict(
        schema="pure-data-1",
        args=vars(a),
        initial=room,
        sets={},
        files=hashes(paths),
        code=code_hash("_common", "_cache", "_model"),
        source=BASE_SPEC["sha256"],
        width=WIDTH,
    )
    assert sha(SENSOR) == SENSOR_SHA
    assert (
        info["files"]["outputs/rabbit-sim-v4/keyset4/train.safetensors"]
        == read(OUT / "keyset4/index.json")["sets"]["train"]["sha256"]
    )
    target.mkdir(exist_ok=False)
    net = Frame().cuda().eval()
    policy = base_policy()
    vision = policy.model.vlm_with_expert.get_vlm_model()
    vision.vision_model.cuda()
    vision.connector.cuda()
    policy.config.resize_imgs_with_padding = (WIDTH, WIDTH)
    print("PURE_IMAGES", a.run, guard(), flush=True)
    records = OUT / "keyset4/train.safetensors"
    keys = open_tensor(records, "y").reshape(-1, 8, 6)
    ids = open_tensor(records, "seed")
    labels = target / "trajectories.safetensors"
    save_file(dict(keys=keys.copy(), seed=ids.copy(), readout=dense_readout()), str(labels))
    info["readout"] = sha(labels)
    seen = set(ids.tolist())
    held = set()
    started = perf_counter()
    with torch.inference_mode(), ThreadPoolExecutor(max_workers=a.workers) as pool:
        for part in ("val", "train"):
            branch = seen if part == "train" else held
            small, labels = marks(part, target, a.pilot, a.batch * 2, net)
            branch.update(labels)
            rows = demonstrations(part, a.pilot, a.train if part == "train" else a.val)
            full, labels = episodes(part, target, rows, pool, a.batch, a.workers, net, policy)
            branch.update(labels)
            info["sets"][part] = dict(**full, marks=small)
            assert seen.isdisjoint(held)
    info.update(
        seconds=round(perf_counter() - started, 3),
        final=guard(),
        peak_reserved=int(torch.cuda.max_memory_reserved() / 2**20),
    )
    write(target / "index.json", info)
    print("PURE_DATA", target, info["sets"], info["seconds"], flush=True)


if __name__ == "__main__":
    require_asserts()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--train", type=int, default=1920)
    parser.add_argument("--val", type=int, default=160)
    parser.add_argument("--batch", type=int, default=18)
    parser.add_argument("--workers", type=int, default=2, choices=(1, 2, 3))
    parser.add_argument("--budget", type=int, default=2520)
    a = parser.parse_args()
    assert 16 <= a.train <= 4096 and 12 <= a.val <= 192 and 1 <= a.batch <= 27
    build(a)
