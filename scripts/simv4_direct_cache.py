"""Рендер и кэширование исходного RGB 640×480 и ровно шести наблюдаемых суставов для SmolVLA."""

from __future__ import annotations
import argparse
import concurrent.futures as cf
import collections
import os
from pathlib import Path
import shutil
import sys
import threading
import time

from simv4_direct_data import folder, prepare, check_rows, load_index, PARTS, CORRECT
from simv4_chunk_train import ROOT, require, sha, check, free
from simv4_chunk_extra import memory_check
from src.simv4_cases import SETUP, save
import numpy as np


def control():
    live = free()
    if min(live["ram"], live.get("commit", 9999)) < 1400 or live["vram"] < 1200:
        raise RuntimeError(f"Малый запас при формировании кэша {live}")
    return live


def render_batches(robot, poses, goals, batch, workers):
    """Ровно по одному растеризатору на поток. Очередь ограничена двумя батчами."""
    from src.simv4_render import Renderer

    local = threading.local()

    def create():
        local.renderer = Renderer(robot, SETUP, fast=True)

    def render(i):
        obs = poses[i]
        return local.renderer.wrist(obs[:6], obs[6:13], goals[i])

    pending = collections.deque()
    with cf.ThreadPoolExecutor(workers, initializer=create) as pool:
        for start in range(0, len(poses), batch):
            pending.append(
                (
                    start,
                    [pool.submit(render, j) for j in range(start, min(start + batch, len(poses)))],
                )
            )
            if len(pending) >= 2:
                offset, jobs = pending.popleft()
                yield offset, np.stack([f.result() for f in jobs])
        while pending:
            offset, jobs = pending.popleft()
            yield offset, np.stack([f.result() for f in jobs])


def checksum_entry(dest, part, meta, wall):
    image, labels, table = (dest / (part + s) for s in (".bf16", ".safetensors", ".rows.json"))
    require(image.stat().st_size == meta["n"] * 64 * 960 * 2, part)
    return dict(
        source=part,
        shape=[meta["n"], 64, 960],
        sha256=sha(table),
        label_hash=sha(labels),
        image_hash=sha(image),
        elapsed=wall,
    )


def engine(a, loaded, prior, initial):
    import simv4_smol as s
    import torch
    from safetensors.numpy import save_file, load_file
    from so101_kinematics import SO101Kinematics

    s.resource_setup(a.budget)
    robot = SO101Kinematics()
    policy = s.base_policy()
    vlm = policy.model.vlm_with_expert.get_vlm_model()
    vlm.vision_model.cuda()
    vlm.connector.cuda()
    policy.eval()
    require(
        policy.config.chunk_size == 50
        and not policy.config.empty_cameras
        and list(policy.config.resize_imgs_with_padding) == [512, 512],
        "Не та версия базовой политики",
    )
    dest = folder(a.run)
    dest.mkdir(exist_ok=False)
    sources = [
        Path(__file__),
        ROOT / "scripts/simv4_direct_data.py",
        ROOT / "scripts/simv4_direct_profile.py",
        ROOT / "src/simv4_render.py",
        ROOT / ".cache/simv4-render/raster_fast.dll",
        ROOT / ".cache/simv4-render/scene.npz",
        ROOT / "scripts/so101_kinematics.py",
    ]
    index = dict(
        schema="direct-cache-v1",
        source=s.BASE_SPEC["sha256"],
        width=512,
        initial=initial,
        args=vars(a),
        cmd=sys.argv[1:],
        files={str(p.name): sha(p) for p in sources},
        sets={},
    )
    previous = folder(a.prior) if a.prior else None
    if previous:
        old_cache, old_tables = prior
        index.update(prior_sha256=sha(previous / "index.json"))
        for ext in (".bf16", ".safetensors", ".rows.json"):
            shutil.copyfile(previous / ("sim-val" + ext), dest / ("sim-val" + ext))
        shutil.copyfile(previous / "probe.npz", dest / "probe.npz")
        index["sets"]["sim-val"] = checksum_entry(dest, "sim-val", old_tables["sim-val"], 0.0)
        for key in ("shape", "sha256", "label_hash", "image_hash"):
            require(index["sets"]["sim-val"][key] == old_cache["sets"]["sim-val"][key], key)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for part, (meta, data, poses, goals) in loaded.items():
            start = time.perf_counter()
            control()
            if previous:
                require(
                    part == "sim-train" and meta["sources"][0]["split"] in CORRECT,
                    "Нужны коррекции",
                )
                old = old_tables[part]
                require(
                    not set(old["episodes"]) & set(meta["episodes"]),
                    "Эпизод уже есть в старом кэше",
                )
                labels = load_file(str(previous / (part + ".safetensors")))
                require(set(labels) == set(data), "Различные поля")
                data = {k: np.concatenate((labels[k], v)) for k, v in data.items()}
                meta = dict(
                    meta,
                    rows=old["rows"] + meta["rows"],
                    sources=old["sources"] + meta["sources"],
                    n=old["n"] + meta["n"],
                    episodes={**old["episodes"], **meta["episodes"]},
                )
            check_rows(meta, part)
            save(dest / (part + ".rows.json"), meta)
            save_file(
                {k: np.ascontiguousarray(v) for k, v in data.items()},
                str(dest / (part + ".safetensors")),
            )
            require(
                data["action"].shape == (meta["n"], 50, 6)
                and data["state"].shape == (meta["n"], 6),
                part,
            )
            if part == "sim-val":
                probe_ids = np.unique(np.linspace(0, len(poses) - 1, 16, dtype=np.int64))
                samples = []
            path = dest / (part + ".bf16")
            with path.open("xb") as stream:
                if previous:
                    with (previous / (part + ".bf16")).open("rb") as src:
                        shutil.copyfileobj(src, stream, length=2**20)
                for start_id, rgb in render_batches(robot, poses, goals, a.batch, a.threads):
                    require(rgb.dtype == np.uint8 and rgb.shape[1:] == (480, 640, 3), part)
                    if part == "sim-val":
                        for idx in probe_ids[
                            (probe_ids >= start_id) & (probe_ids < start_id + len(rgb))
                        ]:
                            samples.append(rgb[idx - start_id].copy())
                    x = torch.as_tensor(rgb, device="cuda").permute(0, 3, 1, 2).float() / 255.0
                    prepared = policy.prepare_images({s.CAM: x})[0][0]
                    out = policy.model.vlm_with_expert.embed_image(prepared)
                    require(
                        tuple(out.shape) == (len(rgb), 64, 960) and bool(torch.isfinite(out).all()),
                        part,
                    )
                    stream.write(
                        out.bfloat16().view(torch.uint16).cpu().contiguous().numpy().tobytes()
                    )
                    if start_id % (a.batch * 24) == 0:
                        print(
                            "CACHE",
                            part,
                            start_id,
                            len(poses),
                            round(time.perf_counter() - start, 3),
                            int(torch.cuda.max_memory_reserved() // 2**20),
                            control(),
                            flush=True,
                        )
            if part == "sim-val":
                require(len(samples) == len(probe_ids), part)
                np.savez(dest / "probe.npz", ids=probe_ids, rgb=np.asarray(samples))
            entry = checksum_entry(dest, part, meta, time.perf_counter() - start)
            index["sets"][part] = entry
            print("DONE", part, entry, flush=True)
    index.update(
        probe_sha256=sha(dest / "probe.npz"),
        peak_vram_mib=int(torch.cuda.max_memory_reserved() // 2**20),
    )
    save(dest / "index.json", index)
    print("CACHED", a.run, index["peak_vram_mib"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tracks", required=True)
    p.add_argument("--run")
    p.add_argument(
        "--prior", help="Для DAgger. Новый кэш включает исходную обучающую выборку и дополнения."
    )
    p.add_argument("--train-limit", type=int, default=0)
    p.add_argument("--val-limit", type=int, default=0)
    p.add_argument("--allow-partial-corrections", action="store_true")
    p.add_argument("--batch", type=int, default=16, choices=(4, 8, 12, 16, 24))
    p.add_argument("--budget", type=int, default=2120)
    p.add_argument("--threads", type=int, default=2, choices=(1, 2, 3, 4))
    p.add_argument("--min-commit", type=int, default=5100)
    p.add_argument(
        "--check-data",
        action="store_true",
        help="Только CPU. Проверяет все траектории без рендера.",
    )
    a = p.parse_args()
    os.environ["SIMV4_RTX_WHITE"] = "0"
    require(
        min(a.train_limit, a.val_limit) >= 0 and min(a.budget, a.min_commit) > 0,
        "Проверьте параметры",
    )
    if not a.check_data:
        require(a.run and not folder(a.run).exists(), "Нужен новый каталог --run direct-...")
    memory_check(2600)
    prior = load_index(a.prior) if a.prior else None
    loaded = {
        part: prepare(
            a.tracks,
            part,
            a.val_limit if part == "sim-val" else a.train_limit,
            a.check_data,
            a.allow_partial_corrections,
        )
        for part in PARTS
        if not (a.prior and part == "sim-val")
    }
    if a.check_data:
        print("CHECKED", memory_check(2600), flush=True)
        return
    count = sum(x[0]["n"] for x in loaded.values())
    if prior:
        count += sum(x["n"] for x in prior[1].values())
    initial = check(
        5550, a.budget + 1350, 1200 + count * 64 * 960 * 2 // 2**20, commit=a.min_commit
    )
    engine(a, loaded, prior, initial)


if __name__ == "__main__":
    main()
