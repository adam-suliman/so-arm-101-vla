"""Локальный процесс одной модели. На вход поступают только RGB и, для VLA, положения суставов."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
os.environ.update(
    HF_HOME=str(ROOT / ".cache/huggingface"),
    HF_HUB_OFFLINE="1",
    HF_DATASETS_OFFLINE="1",
    HF_HUB_DISABLE_TELEMETRY="1",
    HF_HUB_DISABLE_PROGRESS_BARS="1",
    YOLO_OFFLINE="true",
    YOLO_AUTOINSTALL="false",
    YOLO_VERBOSE="false",
    OMP_NUM_THREADS="2",
    YOLO_CONFIG_DIR=str(ROOT / ".cache/ultralytics"),
    MPLCONFIGDIR=str(ROOT / ".cache/ultralytics/mpl"),
)
import numpy as np
import torch

CONFIG = json.loads((ROOT / "configs/rabbit_search.json").read_bytes())


def detector(diagnostic=False):
    import cv2
    from ultralytics import YOLO

    cv2.setNumThreads(1)
    profile = json.loads((ROOT / CONFIG["detector"]["inference_profile"]).read_bytes())
    weights = ROOT / profile["weights"]
    if sha256(weights.read_bytes()).hexdigest() != profile["sha256"] or profile["variant"] != "rgb":
        raise ValueError("Неверная версия YOLO")
    model = YOLO(weights)
    options = profile["predict"].copy()
    if diagnostic:
        options["conf"] = 0.01
    if model.names != {0: "flora_rabbit"}:
        raise ValueError(model.names)

    def detect(rgb, message):
        result = model.predict(np.ascontiguousarray(rgb[:, :, ::-1]), **options)[0]
        return {"boxes": result.boxes.data.cpu().tolist()}

    return detect, profile["sha256"]


def policy_worker(vla_setup=None):
    from check_rabbit_handoff import (
        ARCHIVE,
        MODEL,
        REVISION,
        CAMERA_MAP,
        STATE,
        WRIST,
        verify,
        read,
    )
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    if vla_setup is not None:
        bundle = read(vla_setup)["policy_bundle"]
        selection = read(ROOT / "experiments/rabbit-real-v3/selection.json")
        chosen = selection["candidates"][selection["winner"]]
        if (
            bundle["variant"] != selection["winner"]
            or bundle["checkpoint"] != chosen["path"]
            or bundle["step"] != chosen["step"]
            or bundle["sha256"] != chosen["sha256"]
        ):
            raise ValueError("Профиль не соответствует выбранной real-v3")
        checkpoint = ROOT / chosen["path"]
        files = {row["path"]: row for row in bundle["files"]}
        required = {
            p.name
            for p in checkpoint.iterdir()
            if p.is_file() and p.suffix in (".json", ".safetensors")
        }
        if (
            set(files) != required
            or len(files) != 7
            or files["model.safetensors"]["sha256"] != chosen["sha256"]
        ):
            raise ValueError("Неполный комплект real-v3")
        for name, row in files.items():
            verify(checkpoint / name, row)
        digest = chosen["sha256"]
    else:
        checkpoint = ROOT / CONFIG["policy"]["checkpoint"]
        if checkpoint != ROOT / MODEL:
            raise ValueError(checkpoint)
        rows = [
            r
            for r in read(ARCHIVE / "evidence/server-artifact-manifest.json")
            if r["path"].startswith(MODEL)
        ]
        if len(rows) != 7:
            raise ValueError("Неполный комплект")
        for row in rows:
            verify(ROOT / row["path"], row)
        digest = next(r["sha256"] for r in rows if r["path"] == MODEL + "model.safetensors")
    local, vlm = str(checkpoint), str((ROOT / ".cache/backbone" / REVISION).resolve(strict=True))
    cfg = PreTrainedConfig.from_pretrained(local)
    if (
        cfg.chunk_size != 50
        or cfg.n_obs_steps != 1
        or cfg.num_steps != 10
        or CAMERA_MAP[WRIST] not in cfg.image_features
    ):
        raise ValueError("Проверьте параметры политики")
    cfg.vlm_model_name = vlm
    model = SmolVLAPolicy.from_pretrained(local, config=cfg, strict=True).eval()
    pre, post = make_pre_post_processors(
        cfg,
        local,
        preprocessor_overrides={
            "tokenizer_processor": {"tokenizer_name": vlm},
            "device_processor": {"device": "cuda"},
            "rename_observations_processor": {"rename_map": CAMERA_MAP},
        },
    )
    task = read(ROOT / "configs/sim_workcell.json")["task_instruction"]

    def predict(rgb, message):
        if "seed" in message:
            model.reset()
            torch.manual_seed(message["seed"])
        state = torch.tensor(message["state"], dtype=torch.float32)
        if state.shape != (6,) or not torch.isfinite(state).all():
            raise ValueError("Неверное состояние")
        image = torch.from_numpy(rgb.copy()).permute(2, 0, 1).float().div_(255)
        obs = {WRIST: image[None], STATE: state[None], "task": [task]}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output = post(model.predict_action_chunk(pre(obs)))
        if output.shape != (1, 50, 6) or not torch.isfinite(output).all():
            raise ValueError("Неверные команды")
        return {"actions": output[0].cpu().tolist()}

    return predict, digest


def emit(answer):
    print("VLA_REPLY " + json.dumps(answer, allow_nan=False, separators=(",", ":")), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["yolo", "policy"])
    parser.add_argument("--probe", type=Path)
    parser.add_argument("--vla-setup", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    infer, digest = (
        detector(args.probe is not None) if args.model == "yolo" else policy_worker(args.vla_setup)
    )
    with torch.inference_mode():
        if args.probe:
            from PIL import Image

            for i, path in enumerate(sorted(args.probe.glob("wrist-*.png"))):
                rgb = np.asarray(Image.open(path).convert("RGB"))
                reply = infer(rgb, {"state": [-19.0, 5.0, 13.0, 69.0, 5.0, 33.0], "seed": 42})
                print(path.name, str(reply)[:220], flush=True)
                if args.model == "policy":
                    break
            return
        emit({"ready": args.model, "sha256": digest})
        while line := sys.stdin.buffer.readline():
            msg = json.loads(line)
            if msg.get("close"):
                return
            data = sys.stdin.buffer.read(640 * 480 * 3)
            rgb = np.frombuffer(data, dtype=np.uint8).reshape(480, 640, 3)
            started = perf_counter()
            result = infer(rgb, msg)
            torch.cuda.synchronize()
            emit(
                {
                    **result,
                    "ms": round(1000 * (perf_counter() - started), 3),
                    "rgb_sha256": sha256(data).hexdigest(),
                }
            )


if __name__ == "__main__":
    main()
