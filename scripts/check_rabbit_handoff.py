"""Сверить PNG с LeRobotDataset и проверить SmolVLA на записях. Нет подключения к роботу."""

import argparse
from collections import defaultdict
import csv
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
from time import perf_counter

from fetch_rabbit_sources import ARCHIVE, DATA, MODEL, verify
from h200_train_entry import CAMERA_MAP, STATE, WRIST

EXP = Path("experiments/rabbit-search-v1")
FRAMES = Path("datasets/rabbit-search-v1")
REVISION = "4cde9d208e19519c36917aa170fffc7e381aa0ad"
SEED = 42


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def observations(torch, np):
    from PIL import Image
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    task = read(Path("configs/sim_workcell.json"))["task_instruction"]
    manifest = FRAMES / "manifest.csv"
    if (
        hashlib.sha256(manifest.read_bytes()).hexdigest()
        != read(EXP / "summary.json")["manifest_sha256"]
    ):
        raise ValueError("Манифест отличается от rabbit-search-v1")
    groups = defaultdict(list)
    with manifest.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            groups[row["dataset"]].append(row)
    samples = {}
    errors = []
    for name, rows in groups.items():
        root = DATA if name == DATA.name else Path(".cache/rabbit-review/raw") / name
        ds = LeRobotDataset("local/" + name, root=root.resolve(strict=True), video_backend="pyav")
        for row in rows:
            ep, t = int(row["episode_index"]), int(row["frame_index"])
            idx = int(ds.meta.episodes[ep]["dataset_from_index"]) + t
            frame = ds[idx]
            state, rgb = frame[STATE], frame[WRIST]
            if (
                int(frame["episode_index"]) != ep
                or int(frame["frame_index"]) != t
                or abs(float(frame["timestamp"]) - t / 30) > 1e-4
                or frame["task"] != task
                or state.shape != (6,)
                or not torch.isfinite(state).all()
                or rgb.shape != (3, 480, 640)
                or not (0 <= rgb.min() <= rgb.max() <= 1)
            ):
                raise ValueError(row["file"])
            path = FRAMES / "images" / row["file"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
                raise ValueError(path)
            with Image.open(path) as image:
                pixels = np.array(image, dtype=np.int16)
            actual = (rgb.numpy().transpose(1, 2, 0) * 255).round().astype(np.int16)
            errors.append(float(np.abs(actual - pixels).mean()))
            if errors[-1] > 1.0:
                raise ValueError(f"{path} RGB MAE {errors[-1]}")
            if row["split"] == "train" and row["pool"] == "rabbit" and row["uid"] not in samples:
                samples[row["uid"]] = (row["file"], rgb, state)
        print(name, len(rows), "OK", flush=True)
    return list(samples.values()), {
        "compared_png": len(errors),
        "max_frame_mean_abs_rgb_255": max(errors),
    }


def check_policy(cfg, backbone, samples, torch, np):
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    settings = cfg["policy"]
    checkpoint = Path(settings["checkpoint"])
    if (
        checkpoint != Path(MODEL)
        or settings["camera"] != WRIST
        or settings["camera_alias"] != CAMERA_MAP[WRIST]
        or settings["control_hz"] != 30
    ):
        raise ValueError("Ожидался контракт real-baseline-step-007500")
    files = [
        r
        for r in read(ARCHIVE / "evidence/server-artifact-manifest.json")
        if r["path"].startswith(MODEL)
    ]
    if len(files) != 7:
        raise ValueError("Неполный комплект SmolVLA")
    for row in files:
        verify(Path(row["path"]), row)
    model_sha = next(r["sha256"] for r in files if r["path"] == MODEL + "model.safetensors")
    local = str(checkpoint.resolve(strict=True))
    vlm = str(backbone.resolve(strict=True))
    config = PreTrainedConfig.from_pretrained(local)
    hf = read(ARCHIVE / "evidence/hf-versions.json")["repositories"][config.vlm_model_name]
    if (
        hf["main_revision"] != REVISION
        or not config.use_amp
        or config.chunk_size != 50
        or config.n_obs_steps != 1
        or config.num_steps != 10
        or CAMERA_MAP[WRIST] not in config.image_features
    ):
        raise ValueError("Конфигурация SmolVLA изменилась")
    config.vlm_model_name = vlm
    policy = SmolVLAPolicy.from_pretrained(local, config=config, strict=True).eval()
    pre, post = make_pre_post_processors(
        config,
        local,
        preprocessor_overrides={
            "tokenizer_processor": {"tokenizer_name": vlm},
            "device_processor": {"device": "cuda"},
            "rename_observations_processor": {"rename_map": CAMERA_MAP},
        },
    )
    task = read(Path("configs/sim_workcell.json"))["task_instruction"]
    warmup = 5
    torch.manual_seed(SEED)
    ms = []
    with torch.inference_mode():
        for i, (_, rgb, state) in enumerate(samples[:warmup] + samples):
            if i == warmup:
                torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            start = perf_counter()
            policy.reset()
            batch = {WRIST: rgb.unsqueeze(0), STATE: state.unsqueeze(0), "task": [task]}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                output = post(policy.predict_action_chunk(pre(batch)))
            torch.cuda.synchronize()
            elapsed = 1000 * (perf_counter() - start)
            if (
                output.shape != (1, 50, 6)
                or not torch.isfinite(output).all()
                or output.device.type != "cpu"
            ):
                raise ValueError("Неверная форма, устройство или значения предсказания")
            if i >= warmup:
                ms.append(elapsed)
    return {
        "checkpoint": checkpoint.as_posix(),
        "model_sha256": model_sha,
        "vlm_revision": REVISION,
        "seed": SEED,
        "precision": "autocast bfloat16",
        "warmup": warmup,
        "iterations": len(ms),
        "sample": "first selected rabbit per train episode, sorted by dataset and manifest order",
        "input_sha256": hashlib.sha256("\n".join(x[0] for x in samples).encode()).hexdigest(),
        "output_shape": list(output.shape),
        "all_finite": True,
        "denoising_steps": config.num_steps,
        "peak_torch_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20, 1),
        **{f"p{p}_ms": round(float(np.percentile(ms, p)), 3) for p in (50, 95, 99, 100)},
        "over_five_periods": sum(x > 5000 / 30 for x in ms),
        "over_ten_periods": sum(x > 10000 / 30 for x in ms),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=EXP / "smolvla.json")
    args = parser.parse_args()
    os.environ.update(
        HF_HOME=str(Path(".cache/huggingface").resolve()),
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
    )
    import numpy as np
    import torch

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("Нужен GPU с поддержкой BF16")
    torch.set_num_threads(2)
    samples, checks = observations(torch, np)
    checks.update(
        check_policy(
            read(Path("configs/rabbit_search.json")),
            Path(".cache/backbone") / REVISION,
            samples,
            torch,
            np,
        )
    )
    checks.update(
        schema_version=1,
        gpu=torch.cuda.get_device_name(0),
        python=platform.python_version(),
        os=platform.platform(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        versions={
            k: version(k)
            for k in (
                "lerobot",
                "torchvision",
                "transformers",
                "av",
                "datasets",
                "numpy",
                "pyarrow",
                "safetensors",
            )
        },
    )
    args.output.write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")
    print(checks)


if __name__ == "__main__":
    main()
