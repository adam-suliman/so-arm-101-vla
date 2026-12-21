"""Общий контракт данных и весов локального запуска SmolVLA."""

from prepare_rabbit_v3 import ROOT, DEST, STATE as STATE, WRIST, EXP, read, write, digest, SPLIT
from pathlib import Path
import os
import time
import numpy as np
import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.io_utils import load_stats
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

REV = "5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6"
VLM = "4cde9d208e19519c36917aa170fffc7e381aa0ad"
BASE = Path(".cache/smolvla-base") / REV
BASE_HASH = "7cd549ac2351fb069c0ddb3c34ad2d09cfc92b56a15dccdfc2e41467aaca01eb"
BACKBONE = (ROOT / ".cache/backbone" / VLM).resolve(strict=True)
CACHE = Path(".cache/rabbit-real-v3")
OUT = Path("outputs/rabbit-real-v3")
OLD = Path("models/real-baseline-step-007500/pretrained_model")
DATA = read(DEST / SPLIT)
N = DATA["train_frames"]
TASK = DATA["task"]
CAM = "observation.images.camera2"
MAP = {WRIST: CAM}
DT = torch.bfloat16
torch.set_num_threads(3)
torch.set_autocast_dtype("cuda", DT)
os.environ["TOKENIZERS_PARALLELISM"] = "false"


def load(path=BASE, steps=10000):
    local = str(path.resolve(strict=True))
    cfg = PreTrainedConfig.from_pretrained(local)
    cfg.vlm_model_name = str(BACKBONE)
    cfg.device = "cuda"
    cfg.use_amp = True
    cfg.push_to_hub = False
    cfg.scheduler_warmup_steps = 300
    cfg.scheduler_decay_steps = steps
    assert (
        cfg.train_expert_only
        and cfg.train_state_proj
        and cfg.freeze_vision_encoder
        and cfg.empty_cameras == 0
    )
    assert (
        cfg.chunk_size == cfg.n_action_steps == 50
        and cfg.n_obs_steps == 1
        and not cfg.adapt_to_pi_aloha
    )
    model = SmolVLAPolicy.from_pretrained(local, config=cfg, strict=True).cuda()
    kwargs = dict(
        preprocessor_overrides={
            "tokenizer_processor": {"tokenizer_name": str(BACKBONE)},
            "device_processor": {"device": "cuda"},
            "rename_observations_processor": {"rename_map": MAP},
        }
    )
    if path == BASE:
        stats = load_stats(DEST)
        kwargs["preprocessor_overrides"]["normalizer_processor"] = dict(
            stats=stats,
            features={**cfg.input_features, **cfg.output_features},
            norm_map=cfg.normalization_mapping,
        )
        kwargs["postprocessor_overrides"] = dict(
            unnormalizer_processor=dict(
                stats=stats, features=cfg.output_features, norm_map=cfg.normalization_mapping
            )
        )
    pre, post = make_pre_post_processors(cfg, local, **kwargs)
    return model, pre, post


def autocast():
    return torch.autocast("cuda", dtype=DT)


def save_bundle(bundle, dest, record):
    policy, pre, post = bundle
    dest.mkdir(exist_ok=False, parents=True)
    policy.save_pretrained(dest)
    pre.save_pretrained(dest)
    post.save_pretrained(dest)
    for name in ["config", "policy_preprocessor"]:
        file = dest / (name + ".json")
        doc = read(file)
        if name == "config":
            doc["vlm_model_name"] = read(BASE / "config.json")["vlm_model_name"]
        else:
            for step in doc["steps"]:
                if step["registry_name"] == "tokenizer_processor":
                    step["config"]["tokenizer_name"] = read(BASE / "config.json")["vlm_model_name"]
        write(file, doc)
    write(dest / "local_train_config.json", record)


def decoded():
    import av

    last = None
    cursor = 0
    video = None
    try:
        for ep in DATA["episodes"][:85]:
            assert ep["split"] == "train"
            idx = ep["video_id"]
            if video is None or idx != last or ep["video_start"] < cursor:
                if video:
                    video.close()
                video = av.open(str(DEST / f"videos/{WRIST}/chunk-000/file-{idx:03d}.mp4"))
                stream = video.streams.video[0]
                stream.thread_type = "AUTO"
                stream.thread_count = 4
                frames = video.decode(stream)
                last, cursor = idx, 0
            while cursor < ep["video_start"]:
                next(frames)
                cursor += 1
            for i in range(ep["frames"]):
                frame = next(frames)
                if abs(frame.time * 30 - cursor) > 0.01:
                    raise ValueError((idx, cursor, frame.time))
                cursor += 1
                yield ep["start"] + i, frame.to_ndarray(format="rgb24")
    finally:
        if video:
            video.close()


def cache_batches(batch):
    buf = np.empty((batch, 480, 640, 3), dtype=np.uint8)
    for j, (i, rgb) in enumerate(decoded()):
        assert j == i
        buf[i % batch] = rgb
        if i % batch == batch - 1 or i + 1 == N:
            yield i - i % batch, torch.from_numpy(buf[: i % batch + 1]).pin_memory()
    assert j + 1 == N


@torch.no_grad()
def encode(batch=48):
    from concurrent.futures import ThreadPoolExecutor
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    CACHE.mkdir(parents=True, exist_ok=True)
    assert digest(BASE / "model.safetensors") == BASE_HASH
    target = CACHE / "train.bf16"
    meta = CACHE / "cache.json"
    if meta.exists():
        assert read(meta)["sha256"] == digest(target) and read(meta)["split"] == digest(
            DEST / SPLIT
        )
        return
    policy, pre, post = load()
    policy.eval()
    encoder = policy.model.vlm_with_expert
    assert not any(p.requires_grad for p in encoder.vlm.parameters())
    ds = LeRobotDataset(
        DATA["dataset_id"],
        root=DEST.resolve(),
        episodes=DATA["train_episode_indices"],
        video_backend="pyav",
    )
    probes = {k: ds[k][WRIST] for k in (0, 42, 11630, 15641, 25000, N - 1)}
    print("Vision cache", N, "batch", batch, flush=True)
    fp = np.memmap(target, dtype=np.uint16, mode="w+", shape=(N, 64, 960))
    started = time.perf_counter()
    batches = iter(cache_batches(batch))
    with ThreadPoolExecutor(1) as pool, autocast():
        fut = pool.submit(next, batches, None)
        while (data := fut.result()) is not None:
            fut = pool.submit(next, batches, None)
            start, buf = data
            rgb = buf.to("cuda", non_blocking=True).permute(0, 3, 1, 2).contiguous().float() / 255
            for k in probes:
                if start <= k < start + len(buf):
                    assert torch.allclose(rgb[k - start].cpu(), probes[k], atol=1e-6), k
            images, _ = policy.prepare_images({CAM: rgb})
            emb = encoder.embed_image(images[0])
            assert emb.shape[1:] == (64, 960) and emb.dtype == DT and torch.isfinite(emb).all()
            fp[start : start + len(buf)] = emb.contiguous().view(torch.uint16).cpu().numpy()
            if start % (batch * 32) == 0:
                print(
                    "frames",
                    start + len(buf),
                    "elapsed",
                    round(time.perf_counter() - started, 1),
                    flush=True,
                )
    fp.flush()
    rec = dict(
        shape=list(fp.shape),
        dtype="bfloat16",
        seconds=time.perf_counter() - started,
        split=digest(DEST / SPLIT),
        base=BASE_HASH,
        batch=batch,
        rgb_checks=list(probes),
        sha256=digest(target),
    )
    write(meta, rec)
    write(EXP / "vision.json", rec)
    print("Vision cache ready", rec)


if __name__ == "__main__":
    encode()
