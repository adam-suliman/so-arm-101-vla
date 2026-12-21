"""Подготовка зрительных признаков и меток движений, без исполнения политики."""

from pathlib import Path
import argparse
import json
import re
import sys
import time
from simv4_budget import ROOT, OUT, check, free

sys.path.insert(0, str(ROOT))
from src.simv4_cases import save, EXP, fingerprint
from src.simv4_manifest import digest


def targets(shards):
    import numpy as np
    from src.simv4_features import spatial
    from simv4_inner_train import candidate_keys

    world = []
    for path, sha in shards:
        if digest(path) != sha:
            raise ValueError(path)
        with np.load(path, allow_pickle=False) as z:
            world.append(z["world"])
    pts = np.concatenate(world).astype(float)
    xy = pts[:, 0] * 0.001
    axis = pts[:, 1] - pts[:, 2]
    angle = np.arctan2(-axis[:, 0], axis[:, 1])
    goal = pts[:, 3] * 0.001
    keys, valid = candidate_keys(spatial(xy, angle, goal))
    assert np.isfinite(keys).all()
    return keys.reshape(-1, 2, 4, 6).astype("f"), int(valid.sum())


def process(d, a, initial):
    import numpy as np
    import torch
    from safetensors.torch import save_file
    import simv4_eye as eye

    t = time.perf_counter()
    raw = OUT / "marks1"
    index = json.loads((raw / "index.json").read_bytes())
    cfg = dict(
        config=vars(a),
        source=eye.s.BASE_SPEC["sha256"],
        device=torch.cuda.get_device_name(0),
        start=initial,
        files={
            p.relative_to(ROOT).as_posix(): digest(p)
            for p in (
                Path(__file__).resolve(),
                ROOT / "scripts/simv4_eye.py",
                ROOT / "scripts/simv4_smol.py",
                ROOT / "scripts/simv4_marks_net.py",
                ROOT / "scripts/simv4_teacher.py",
                ROOT / "src/simv4_features.py",
                ROOT / "scripts/simv4_inner_train.py",
                EXP / "local7.json",
                raw / "index.json",
                OUT / "marksselect/choice.json",
                eye.sensor_weights() / "mapping.npz",
                eye.sensor_weights() / "best.safetensors",
            )
        },
        sets={},
    )
    eye.s.resource_setup(a.budget)
    sensor = eye.SoftEye().cuda().eval()
    embed = eye.Embed().cuda().eval()
    policy = eye.s.base_policy()
    policy.config.resize_imgs_with_padding = (256, 256)
    vision = policy.model.vlm_with_expert.get_vlm_model()
    vision.vision_model.cuda()
    vision.connector.cuda()
    print("ENCODER", free(), flush=True)
    seen = set()
    with torch.inference_mode():
        for split in ("val", "train"):
            meta = index["sets"][split]
            shards = [(raw / p, sha) for p, sha in meta["files"]]
            if a.pilot:
                shards = shards[: 2 if split == "val" else 8]
            y, valid = targets(shards)
            label = json.loads((raw / (split + "-scenes.json")).read_bytes())
            rows = label["cases"][: len(y)]
            assert fingerprint(label["cases"]) == label["sha256"] == meta["scene_hash"]
            print("LABELS", split, len(y), valid, free(), flush=True)
            parts = []
            for i, (path, _) in enumerate(shards):
                with np.load(path, allow_pickle=False) as z:
                    rgb = torch.as_tensor(z["rgb"], device="cuda")
                    q = torch.as_tensor(z["q"], dtype=torch.float32, device="cuda")[None].expand(
                        len(rgb), -1, -1
                    )
                    seed = torch.from_numpy(z["seed"].copy()).long()
                assert q.shape == (32, 9, 6)
                for j in range(0, len(rgb), a.batch):
                    image = rgb[j : j + a.batch]
                    uv, sc = sensor(image)
                    confidence, which = eye.select(sc)
                    obs, rep = embed(q[j : j + a.batch], uv, sc)
                    vis = eye.image_tokens(policy, image, which)
                    parts.append(
                        dict(
                            visual=vis.cpu(),
                            q=obs.view(-1, 2, 6).cpu(),
                            features=rep.view(-1, 2, 5).cpu(),
                            scores=confidence.cpu(),
                            frame=which.cpu(),
                            seed=seed[j : j + a.batch],
                        )
                    )
                if (i + 1) % 20 == 0 or i == 0:
                    metrics = free()
                    print(
                        "CACHED",
                        split,
                        i + 1,
                        len(shards),
                        round(time.perf_counter() - t, 2),
                        metrics,
                        flush=True,
                    )
                    if (
                        metrics["ram"] < 1800
                        or metrics.get("commit", 10000) < 1580
                        or metrics["vram"] < 1300
                    ):
                        raise MemoryError(metrics)
            batch = {k: torch.cat([x[k] for x in parts]).contiguous() for k in parts[0]}
            batch["y"] = torch.from_numpy(y)
            assert all(torch.isfinite(z).all() for z in batch.values())
            assert batch["seed"].tolist() == [r["seed"] for r in rows]
            ids = set(batch["seed"].tolist())
            assert len(ids) == len(y) and ids.isdisjoint(seen)
            seen.update(ids)
            data = d / (split + ".safetensors")
            save_file(batch, str(data), metadata={"source": cfg["source"], "schema": "eye-cache-1"})
            save(d / (split + "-scenes.json"), dict(cases=rows, sha256=fingerprint(rows)))
            cfg["sets"][split] = dict(
                n=len(y),
                valid=valid,
                sha256=digest(data),
                cases=fingerprint(rows),
                conf_low=(batch["scores"] < torch.tensor([0.4, 0.12])).sum(0).tolist(),
                peak_vram=torch.cuda.max_memory_reserved() // 2**20,
            )
            del parts, batch
    cfg["total_s"] = time.perf_counter() - t
    save(d / "index.json", cfg)
    print("READY", cfg["sets"], cfg["total_s"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    p.add_argument("--batch", type=int, default=8, choices=[2, 4, 8, 16])
    p.add_argument("--budget", type=int, default=2390)
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()
    if not re.fullmatch("[A-Za-z0-9_-]+", args.run):
        p.error("Выберите простое имя")
    initial = check(5900, args.budget + 1500, 1900, commit=5620)
    dest = OUT / args.run
    dest.mkdir(exist_ok=False)
    process(dest, args, initial)
