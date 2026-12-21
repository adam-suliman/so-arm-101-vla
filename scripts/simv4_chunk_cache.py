"""Общие зрительные признаки исходной SmolVLA для парной проверки real и real+sim."""

import sys
from pathlib import Path
import json
import argparse
import time
from simv4_budget import ROOT, OUT, check, free

sys.path.insert(0, str(ROOT))
from src.simv4_manifest import digest
from src.simv4_cases import save, CELL


def run(a):
    initial = check(5450, a.budget + 1300, 4600, commit=4780)
    import simv4_smol as s
    import torch
    import numpy as np
    from safetensors.numpy import save_file

    s.resource_setup(a.budget)
    policy = s.base_policy()
    vlm = policy.model.vlm_with_expert.get_vlm_model()
    vlm.vision_model.cuda()
    vlm.connector.cuda()
    assert policy.config.chunk_size == 50 and policy.config.empty_cameras == 0
    policy.config.resize_imgs_with_padding = (a.width, a.width)
    dest = OUT / a.run
    dest.mkdir(exist_ok=a.resume)
    info = dict(
        source=s.BASE_SPEC["sha256"],
        initial=initial,
        cmd=sys.argv[1:],
        width=a.width,
        sets={},
        script=digest(Path(__file__).resolve()),
    )
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for name in ["real-val", "sim-val", "real-train", "sim-train"]:
            sub = OUT / a.data / name
            src = sub / "index.json"
            meta = json.loads(src.read_bytes())
            assert (
                meta["task"] == CELL["task_instruction"]
                and meta["horizon"] == 50
                and meta["hz"] == 30
            )
            marker = dest / (name + ".json")
            if marker.exists() and a.resume:
                old = json.loads(marker.read_bytes())
                assert old["sha256"] == digest(src) and old["shape"][1] == (a.width // 64) ** 2
                assert old["image_hash"] == digest(dest / (name + ".bf16"))
                assert old["label_hash"] == digest(dest / (name + ".safetensors"))
                info["sets"][name] = old
                continue
            start = time.perf_counter()
            img = dest / (name + ".bf16")
            label = dest / (name + ".safetensors")
            records = []
            with img.open("wb") as stream:
                for i, (file, sha, n) in enumerate(meta["shards"]):
                    path = sub / file
                    assert digest(path) == sha
                    with np.load(path) as shard:
                        rgb = shard["rgb"]
                        records.append([shard[k] for k in ("state", "action", "valid")])
                    assert len(rgb) == n
                    for j in range(0, n, a.batch):
                        x = (
                            torch.as_tensor(rgb[j : j + a.batch], device="cuda")
                            .permute(0, 3, 1, 2)
                            .float()
                            / 255.0
                        )
                        frame = policy.prepare_images({s.CAM: x})[0][0]
                        y = policy.model.vlm_with_expert.embed_image(frame)
                        assert (
                            y.shape[1:] == ((a.width // 64) ** 2, 960) and torch.isfinite(y).all()
                        )
                        stream.write(
                            y.bfloat16().view(torch.uint16).cpu().contiguous().numpy().tobytes()
                        )
                    if not i % 20:
                        av = free()
                        print(
                            "CACHE",
                            name,
                            i,
                            len(meta["shards"]),
                            round(time.perf_counter() - start, 3),
                            round(torch.cuda.max_memory_reserved() / 2**20),
                            av,
                            flush=True,
                        )
                        if av["ram"] < 1600 or av.get("commit", 9999) < 775 or av["vram"] < 1200:
                            raise RuntimeError("Закончился запас ресурсов")
            q, u, valid = map(np.concatenate, zip(*records))
            assert q.shape == (meta["n"], 6) and u.shape == (len(q), 50, 6)
            shape = [len(q), (a.width // 64) ** 2, 960]
            assert img.stat().st_size == int(np.prod(shape)) * 2
            save_file(dict(state=q, action=u, valid=valid), str(label))
            item = dict(
                source=name,
                sha256=digest(src),
                shape=shape,
                image_hash=digest(img),
                label_hash=digest(label),
                elapsed=time.perf_counter() - start,
            )
            save(marker, item)
            info["sets"][name] = item
            print("DONE", name, item, flush=True)
    save(dest / "index.json", info)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    p.add_argument("--data", default="chunkset")
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--budget", type=int, default=2120)
    p.add_argument("--resume", action="store_true")
    run(p.parse_args())
