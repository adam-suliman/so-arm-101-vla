"""Кэш неизменённого выхода SigLIP для отдельного эксперимента с flow matching."""

import argparse
import hashlib
import json
import time
from simv4_budget import OUT, check, free


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", default="native256")
    p.add_argument("--base", default="keyset1")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--budget", type=int, default=2280)
    args = p.parse_args()
    before = check(5500, args.budget + 1500, 2000, commit=4800)
    import numpy as np
    import simv4_smol as s
    from src.simv4_cases import save

    torch = s.torch
    s.resource_setup(args.budget)
    policy = s.base_policy()
    vlm = policy.model.vlm_with_expert.get_vlm_model()
    vlm.vision_model.cuda()
    vlm.connector.cuda()
    policy.config.resize_imgs_with_padding = (args.width, args.width)
    folder = OUT / args.base
    spec = json.loads((folder / "index.json").read_bytes())
    dest = OUT / args.run
    dest.mkdir(exist_ok=False)
    meta = dict(args=vars(args), source=s.BASE_SPEC["sha256"], before=before, sets={})
    print("VISION_ONLY", torch.cuda.memory_allocated() / 2**20, free(), flush=True)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for split in ["val", "train"]:
            count = 2 * spec["sets"][split]["count"]
            d = dest / (split + ".bf16")
            start = time.perf_counter()
            records = 0
            seeds = []
            digest = hashlib.sha256()
            with d.open("xb") as out:
                for i, item in enumerate(spec["sets"][split]["hashes"]):
                    shard = folder / item["name"]
                    with shard.open("rb") as f:
                        assert hashlib.file_digest(f, "sha256").hexdigest() == item["sha256"]
                    with np.load(shard) as data:
                        rgb = data["rgb"].reshape(-1, 240, 320, 3)
                        seeds.extend(data["seed"].tolist())
                    for j in range(0, len(rgb), args.batch):
                        x = (
                            torch.as_tensor(rgb[j : j + args.batch], device="cuda")
                            .permute(0, 3, 1, 2)
                            .float()
                            .div_(255)
                        )
                        img = policy.prepare_images({s.CAM: x})[0][0]
                        y = (
                            policy.model.vlm_with_expert.embed_image(img)
                            .to(dtype=torch.bfloat16)
                            .contiguous()
                            .cpu()
                        )
                        assert (
                            y.shape == (len(x), (args.width // 64) ** 2, 960)
                            and torch.isfinite(y).all()
                        ), y.shape
                        buf = y.view(torch.int16).numpy().tobytes()
                        digest.update(buf)
                        out.write(buf)
                        records += len(x)
                    if i % 16 == 0:
                        sample = free()
                        print(
                            "CACHED",
                            split,
                            i,
                            records,
                            round(time.perf_counter() - start, 2),
                            sample,
                            flush=True,
                        )
                        if (
                            sample["vram"] < 1150
                            or sample["ram"] < 1500
                            or sample.get("commit", 9999) < 1850
                        ):
                            raise RuntimeError("Device margin low")
            assert records == count and len(set(seeds)) * 2 == count
            meta["sets"][split] = dict(
                rows=count,
                shape=[count, *y.shape[1:]],
                sha256=digest.hexdigest(),
                seconds=time.perf_counter() - start,
                seeds=seeds,
                peak_reserved=torch.cuda.max_memory_reserved() / 2**20,
            )
            save(dest / "cache.json", meta)
            print("DONE", split, records, meta["sets"][split]["seconds"], flush=True)


if __name__ == "__main__":
    main()
