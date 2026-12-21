"""Контроль параметров модели перед запуском. Без Kit, torch и обращения к GPU."""

from __future__ import annotations

from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
VISIONS = ("wrist", "rgb", "multi", "multi-aim", "yolo-gpu", "yolo-gpu-aim", "yolo-gpu-retry-aim")
RTX_WHITE = "1"


def read(path):
    return json.loads(path.read_bytes())


def inside(root, relative):
    folder = Path(root).resolve()
    path = (folder / relative).resolve()
    if not path.is_relative_to(folder):
        raise ValueError(f"Файл вне каталога {folder}")
    return path


@lru_cache(maxsize=128)
def _digest(path, size, modified):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
        return h.hexdigest()


def file_sha(path):
    path = Path(path)
    s = path.stat()
    return _digest(path, s.st_size, s.st_mtime_ns)


def header(path):
    with path.open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        if not 2 < n <= 8 * 1024 * 1024 or path.stat().st_size <= n + 8:
            raise ValueError("Некорректный заголовок safetensors")
        return json.loads(f.read(n))["__metadata__"]


def policy_contract(checkpoint, vision, root=ROOT):
    if vision not in VISIONS or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,90}", checkpoint):
        raise ValueError("Некорректная модель или режим распознавания")
    root = Path(root).resolve()
    folder = inside(root / "outputs/rabbit-sim-v4", checkpoint)
    exp = root / "experiments/rabbit-sim-v4"
    digests = {}

    def add(path, expected=None):
        path = inside(root, path)
        digest = file_sha(path)
        if expected is not None and digest != expected:
            raise ValueError(f"Не совпал SHA-256 {path}")
        digests[path.relative_to(root).as_posix()] = digest
        return digest

    def config(path):
        add(path)
        return read(path)

    info = config(folder / "info.json")
    trained = config(folder / "result.json")
    cfg = info["config"]
    spec = config(root / "experiments/rabbit-real-v3-sim-v1/setup.json")["policy_bundle"]
    ckpt = folder / "best.safetensors"
    data = header(ckpt)
    if (
        info["id"] != checkpoint
        or cfg["run"] != checkpoint
        or data["config"] != checkpoint
        or cfg["depth"] != int(data["depth"])
        or trained["best"] != int(data["step"])
        or info["checkpoint"]["checkpoint"] != spec["checkpoint"]
        or info["checkpoint"]["sha256"] != spec["sha256"]
        or data["source"] != spec["sha256"]
    ):
        raise ValueError("Не совпали run, step, depth или базовая модель SmolVLA")
    inner = cfg.get("inner", False)
    if not isinstance(inner, bool) or (checkpoint == "key4" and not inner):
        raise ValueError("Некорректный профиль ближнего захвата")
    digest = add(ckpt, trained["weights_sha256"])
    model = inside(root, spec["checkpoint"])
    add(model / "model.safetensors", spec["sha256"])
    add(
        model / "config.json",
        next(f["sha256"] for f in spec["files"] if f["path"] == "config.json"),
    )
    add(root / "src/simv4_intent.py")
    if inner:
        add(root / "src/simv4_inner.py")
        profile = config(exp / "inner_train.json")
    if vision.endswith("-aim"):
        add(root / "src/simv4_aim.py")
        add(exp / "aim.npz")
        if inner and config(exp / "inner_aim.json")["modes"] != profile["modes"]:
            raise ValueError("Коррекция и профиль ближнего захвата не согласованы")
    if vision != "wrist":
        add(root / "src/simv4_rgb.py")
        rgb_sha = add(root / "experiments/rabbit-sim-v4-rgb/weights.npz")
    if vision.startswith(("multi", "yolo-gpu")):
        import numpy as np

        add(root / "src/simv4_multiface.py")
        weights = root / "experiments/rabbit-sim-v4-multiface/weights.npz"
        add(weights)
        with np.load(weights, allow_pickle=False) as archive:
            if str(archive["base_sha256"]) != rgb_sha:
                raise ValueError("Несовместимые веса RGB и multiface")
    if vision.startswith("yolo-gpu"):
        add(root / "src/simv4_yolo.py")
        add(root / "src/simv4_yolo_torch.py")
        if vision.startswith("yolo-gpu-retry"):
            add(root / "src/simv4_yolo_retry.py")
        yolo = root / "experiments/rabbit-sim-v4-yolo"
        info = config(yolo / "torchscript.json")
        profile = config(root / "models/rabbit-yolo26s-nms-v1/inference.json")
        if (
            info["profile"] != profile
            or info["end2end"]
            or info["dtype"] != "float32"
            or profile["predict"]["iou"] != 0.7
            or profile["class_id"] != 0
        ):
            raise ValueError("Несовместимый профиль YOLO TorchScript")
        add(inside(yolo, info["file"]), info["sha256"])
    return dict(
        checkpoint=checkpoint,
        sha256=digest,
        vision=vision,
        inner=inner,
        files=digests,
        SIMV4_RTX_WHITE=RTX_WHITE,
    )
