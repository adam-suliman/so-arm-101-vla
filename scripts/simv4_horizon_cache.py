"""Кэш токенов исходного VLM и 50 последовательных действий для демонстраций с обзором."""

from concurrent.futures import ThreadPoolExecutor
from threading import local
from pathlib import Path
import argparse
import json
import sys
from time import perf_counter

from simv4_budget import ROOT, OUT, check, free

sys.path.insert(0, str(ROOT))
from src.simv4_cases import SETUP, save
from src.simv4_horizon import HORIZON, XT
from src.simv4_manifest import digest
from src.benchmark_sources import matches_source
import numpy as np

TLS = local()


def read(p):
    return json.loads(p.read_bytes())


def samples(d, validation, pilot):
    info = read(d / "result.json")
    assert info["schema"] == "horizon-1" and info["spec"] == digest(d / "run.json")
    meta = read(d / "run.json")
    for path, sha in meta["files"].items():
        assert matches_source(path, digest(ROOT / path), sha), path
    rows = []
    use = ["pilot"] if pilot else ["val"] if validation else ["train", "edges"]
    for group in use:
        path = d / (group + ".jsonl")
        assert digest(path) == info["parts"][group]["sha"]
        part = [json.loads(x) for x in path.read_bytes().splitlines()]
        assert len(part) == info["parts"][group]["n"]
        valid = [r for r in part if r["success"]]
        if pilot:
            valid = valid[-3:] if validation else valid[:-3]
        rows += valid
    assert len({r["case"]["seed"] for r in rows}) == len(rows) > 0
    return rows


def load(d, row):
    if not hasattr(TLS, "camera"):
        from src.simv4_render import Renderer
        from so101_kinematics import SO101Kinematics

        TLS.camera = Renderer(SO101Kinematics(), SETUP, fast=True, cache_views=0)
    path = d / row["file"]
    assert digest(path) == row["sha256"]
    with np.load(path, allow_pickle=False) as s:
        state = np.vstack((s["initial"], s["track"]))[XT]
        raw = np.pad(s["raw"], ((0, HORIZON), (0, 0)), mode="edge")
        actions = raw[XT[:, None] + np.arange(HORIZON)[None]]
        feats = s["f"]
    images = np.stack([TLS.camera.wrist(p[:6], p[6:13], row["case"]["goal"]) for p in state])
    assert images.shape == (len(XT), 480, 640, 3) and images.dtype == np.uint8
    return (images, state[:, :6].copy(), feats, actions, row["case"]["seed"])


def process(a):
    dest = OUT / a.run
    d = OUT / a.data
    parts = {k: samples(d, k == "val", a.pilot) for k in ["val", "train"]}
    first = check(
        5790,
        a.budget + 1200,
        1800 + int(sum(map(len, parts.values())) * len(XT) * 0.04),
        commit=5980,
    )
    import simv4_smol as s
    import torch
    from safetensors.numpy import save_file

    s.resource_setup(a.budget)
    torch.set_num_threads(2)
    policy = s.base_policy()
    vlm = policy.model.vlm_with_expert.get_vlm_model()
    vlm.vision_model.cuda()
    vlm.connector.cuda()
    policy.config.resize_imgs_with_padding = (a.width, a.width)
    dest.mkdir(exist_ok=a.resume)
    files = [
        Path(__file__).resolve(),
        ROOT / "src/simv4_horizon.py",
        d / "result.json",
        ROOT / "src/simv4_render.py",
        ROOT / ".cache/simv4-render/scene.npz",
        ROOT / ".cache/simv4-render/raster_fast.dll",
        ROOT / "scripts/simv4_smol.py",
    ]
    info = dict(
        schema="horizon-vision-1",
        source=s.BASE_SPEC["sha256"],
        width=a.width,
        args=vars(a),
        initial=first,
        files={p.relative_to(ROOT).as_posix(): digest(p) for p in files},
        sets={},
    )
    with (
        torch.no_grad(),
        torch.autocast("cuda", dtype=torch.bfloat16),
        ThreadPoolExecutor(max_workers=a.workers) as pool,
    ):
        for name, rows in parts.items():
            stamp = dest / (name + ".json")
            labels = dest / (name + ".safetensors")
            images = dest / (name + ".bf16")
            if a.resume and stamp.exists():
                saved = read(stamp)
                assert saved["files"] == info["files"] and saved["width"] == a.width
                assert digest(images) == saved["visual"] and digest(labels) == saved["numeric"]
                info["sets"][name] = saved
                continue
            begun = perf_counter()
            pending = []
            n = len(rows)
            tensors = []

            # По одному небольшому буферу на поток. Не кэшируем сырые 640×480 в оперативной памяти.
            def dispatch(i):
                if i < n:
                    pending.append(pool.submit(load, d, rows[i]))

            for j in range(a.workers):
                dispatch(j)
            nv = (a.width // 64) ** 2
            with images.open("wb") as f:
                for i in range(n):
                    rgb, *data = pending.pop(0).result()
                    dispatch(i + a.workers)
                    tensors.append(data)
                    for off in range(0, len(rgb), a.batch):
                        x = (
                            torch.as_tensor(rgb[off : off + a.batch], device="cuda")
                            .permute(0, 3, 1, 2)
                            .float()
                            .div_(255.0)
                        )
                        view = policy.prepare_images({s.CAM: x})[0][0]
                        emb = policy.model.vlm_with_expert.embed_image(view)
                        assert emb.shape[1:] == (nv, 960) and torch.isfinite(emb).all()
                        f.write(
                            emb.bfloat16().contiguous().view(torch.uint16).cpu().numpy().tobytes()
                        )
                    del rgb
                    if not i % 32 or i == n - 1:
                        sample = free()
                        print(
                            "VISION",
                            name,
                            i + 1,
                            n,
                            round(perf_counter() - begun, 2),
                            int(torch.cuda.max_memory_reserved() / 2**20),
                            sample,
                            flush=True,
                        )
                        if (
                            sample["ram"] < 1650
                            or sample.get("commit", 1e9) < 1200
                            or sample["vram"] < 1150
                        ):
                            raise RuntimeError(
                                "Мало памяти, используйте --resume после освобождения"
                            )
            q, feat, target, seed = map(np.stack, zip(*tensors))
            assert (
                q.shape == (n, len(XT), 6)
                and feat.shape == (n, 2, 3)
                and target.shape == (n, len(XT), 50, 6)
            )
            save_file(
                {
                    "q": q.astype("f"),
                    "feat": feat.astype("f"),
                    "target": target.astype("f"),
                    "seed": seed,
                },
                str(labels),
            )
            assert images.stat().st_size == n * len(XT) * nv * 960 * 2
            info["sets"][name] = dict(
                n=n,
                width=a.width,
                files=info["files"],
                times=XT.tolist(),
                shape=[n, len(XT), nv, 960],
                visual=digest(images),
                numeric=digest(labels),
                wall=perf_counter() - begun,
            )
            save(stamp, info["sets"][name])
    save(dest / "index.json", info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="horizon-1024")
    parser.add_argument("--run", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--width", type=int, default=256, choices=(192, 256, 320))
    parser.add_argument("--workers", type=int, default=3, choices=range(1, 6))
    parser.add_argument("--batch", type=int, default=24, choices=range(1, 49))
    parser.add_argument("--budget", type=int, default=2600, choices=range(1800, 4001))
    a = parser.parse_args()
    if not __debug__ or any(
        Path(n).name != n or not n.startswith("horizon-") for n in (a.data, a.run)
    ):
        parser.error("Проверьте имена пакетов horizon-*")
    process(a)
