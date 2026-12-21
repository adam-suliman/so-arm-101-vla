"""Сжатые визуальные токены замороженной SmolVLA для обучения."""

import argparse
from simv4_budget import check, OUT
import time
import json


def encode(policy, folder, split, batch, limit=None):
    import hashlib
    import torch
    import numpy as np
    import simv4_smol as smol

    visual, q, x, y, seed = [], [], [], [], []
    started = time.perf_counter()
    files = sorted(folder.glob(split + "-*.npz"))
    if not limit:
        idx = json.loads((folder / "index.json").read_bytes())["sets"][split]["hashes"]
        assert [p.name for p in files] == [d["name"] for d in idx]
    for i, p in enumerate(files[:limit]):
        if not limit:
            with p.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != idx[i]["sha256"]:
                    raise ValueError(p.name)
        with np.load(p) as data:
            imgs = data["rgb"].reshape(-1, 240, 320, 3)
            for j in range(0, len(imgs), batch):
                v = smol.visual_features(policy, imgs[j : j + batch])
                visual.append(v.cpu().to(torch.float16))
            q.append(smol.normalize_q(data["q"].reshape(-1, 6)))
            x.append(data["features"].reshape(-1, 3))
            y.append(data["keys"].reshape(-1, 4, 6))
            seed.append(data["seed"])
        if i % 8 == 0:
            print(
                "EMBED",
                split,
                i + 1,
                len(files),
                round(time.perf_counter() - started, 2),
                "MiB",
                torch.cuda.max_memory_reserved() / 2**20,
                "free",
                torch.cuda.mem_get_info()[0] // 2**20,
                flush=True,
            )
            from simv4_budget import free

            remaining = free()
            if (
                torch.cuda.mem_get_info()[0] < 1152 * 2**20
                or remaining["vram"] < 1100
                or remaining["ram"] < 1400
                or remaining.get("commit", 9999) < 670
            ):
                raise RuntimeError("Недостаточно запаса памяти")
    data = dict(
        visual=torch.cat(visual),
        q=torch.tensor(np.concatenate(q), dtype=torch.float32),
        x=torch.tensor(np.concatenate(x), dtype=torch.float32),
        y=torch.tensor(np.concatenate(y), dtype=torch.float32),
        seed=torch.tensor(np.concatenate(seed)),
    )
    n = len(data["seed"])
    assert len(data["visual"]) == 2 * n and all(
        torch.isfinite(v).all().item() for v in data.values()
    )
    print("CACHE", split, n, round(time.perf_counter() - started, 2), flush=True)
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--set", default="keyset1")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--budget", type=int, default=3100)
    p.add_argument("--vision-only", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--splits", nargs="+", choices=["val", "train"], default=["val", "train"])
    args = p.parse_args()
    check(4400, args.budget + 1400, 1024, commit=4580 if args.vision_only else 5380)
    import simv4_smol as s
    from safetensors.torch import save_file

    s.resource_setup(args.budget)
    policy = s.base_policy()
    if args.vision_only:
        vlm = policy.model.vlm_with_expert.get_vlm_model()
        vlm.vision_model.cuda()
        vlm.connector.cuda()
    else:
        policy.cuda()
    folder = OUT / args.set
    for split in args.splits:
        dest = folder / (split + ".safetensors")
        if dest.exists():
            if args.resume:
                from safetensors import safe_open

                with safe_open(str(dest), framework="pt") as src:
                    assert src.metadata()["source"] == s.BASE_SPEC["sha256"]
                    assert (
                        len(src.get_tensor("seed"))
                        == json.loads((folder / "index.json").read_bytes())["sets"][split]["count"]
                    )
                continue
            raise FileExistsError(dest)
        data = encode(policy, folder, split, args.batch)
        tmp = dest.with_suffix(".partial")
        save_file(
            data, str(tmp), metadata={"source": s.BASE_SPEC["sha256"], "schema": "simv4-key-1"}
        )
        tmp.replace(dest)
        del data


if __name__ == "__main__":
    main()
