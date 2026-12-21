"""Локальный процесс прогноза SmolVLA. Получает только измеренные суставы и снимки с запястья."""

from pathlib import Path
import sys
import argparse
import json
import time
import hashlib
import os
import numpy as np
from simv4_budget import check, OUT, ROOT

sys.path.insert(0, str(ROOT))
from src.simv4_features import observed_features
from src.simv4_cases import CELL, SETUP
from src.simv4_wrist import estimate
from so101_kinematics import SO101Kinematics


class Policy:
    localizer = staticmethod(estimate)

    def __init__(self, checkpoint, budget=2150, task=CELL["task_instruction"]):
        check(3600, budget + 1200, commit=850)
        import cv2

        cv2.setNumThreads(1)
        import simv4_smol as s
        from safetensors import safe_open
        from safetensors.torch import load_file

        self.s = s
        self.model = SO101Kinematics()
        s.resource_setup(budget)
        f = OUT / checkpoint / "best.safetensors"
        self.sha = hashlib.sha256(f.read_bytes()).hexdigest()
        with safe_open(str(f), framework="pt") as h:
            meta = h.metadata()
        assert meta["source"] == s.BASE_SPEC["sha256"]
        self.policy = s.base_policy().cuda()
        self.net = s.KeyPolicy(self.policy, int(meta["depth"]), task)
        self.net.restore(load_file(str(f)))
        self.net.eval().requires_grad_(False)

    def batch(self, images, q, features, ablate=None):
        s = self.s
        torch = s.torch
        with torch.inference_mode():
            count = len(q) // 2
            assert q.shape == (2 * count, 6) and features.shape == (count, 2, 3)
            vis = s.visual_features(self.policy, images)
            state = torch.tensor(s.normalize_q(q), device="cuda", dtype=torch.float32)
            feats = torch.tensor(features.reshape(-1, 3), device="cuda", dtype=torch.float32)
            role = (torch.arange(2 * count, device="cuda") % 2).float() * 2 - 1
            if ablate == "vision":
                vis.zero_()
            if ablate == "spatial":
                feats.zero_()
            if ablate == "states":
                state.zero_()
            out = self.net(vis, state, feats, role) * self.net.std + self.net.mean
            vals = out.cpu().numpy().reshape(count, 8, 6)
        if not np.isfinite(vals).all():
            raise ValueError("nonfinite_actions")
        return vals

    def predict(self, frames):
        t = time.perf_counter()
        loc = self.localizer(self.model, frames, SETUP["wrist"])
        obs_time = time.perf_counter()
        selected = [frames[loc[key]] for key in ("frame", "goal_frame")]
        q = np.stack([v[0] for v in selected])
        visual = self.s.compress_images([v[1] for v in selected])
        feats = observed_features(loc)[None]
        result = self.batch(visual, q, feats)[0]
        return dict(
            estimate=loc,
            actions=result.tolist(),
            vision_ms=(obs_time - t) * 1e3,
            policy_ms=(time.perf_counter() - obs_time) * 1e3,
            peak_vram_mb=round(self.s.torch.cuda.max_memory_reserved() / 2**20),
        )


def send(payload):
    print("SIMV4_REPLY " + json.dumps(payload, allow_nan=False, separators=(",", ":")), flush=True)


def make_policy(args):
    # В TorchScript свёртки содержат флаг TF32 из трассировки. Локальная настройка
    # только для процесса инференса, до первой инициализации CUDA.
    if getattr(args, "vision", "").startswith("yolo-gpu"):
        os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    native = args.checkpoint == "real-v3-native"
    if native:
        from simv4_native import Native

        return Native(args.budget)
    info = json.loads((OUT / args.checkpoint / "info.json").read_bytes())
    if info.get("schema") == "simv4-raw-50":
        from simv4_native import Native

        return Native(args.budget, args.checkpoint)
    if info.get("schema") == "simv4-flow-1":
        check(4100, args.budget + 1350, commit=3680)
        from simv4_flow import FlowPredict

        model = FlowPredict(args.checkpoint, args.budget)
    else:
        model = Policy(args.checkpoint, args.budget)
    version = args.vision.removesuffix("-aim")
    if version == "rgb":
        from src.simv4_rgb import estimate as localizer
    elif version == "multi":
        from src.simv4_multiface import estimate as localizer
    elif version in ("yolo", "yolo25"):
        from functools import partial
        from src.simv4_yolo import estimate as yolo

        localizer = partial(yolo, confidence=0.70 if version == "yolo" else 0.25)
    elif version == "yolo-gpu":
        from src.simv4_yolo_torch import estimate as localizer
    elif version == "yolo-gpu-retry":
        from src.simv4_yolo_retry import estimate as localizer
    elif version == "marks":
        from simv4_marks_net import MarksDetector

        localizer = MarksDetector(OUT / "marksnet1")
    elif version == "landmarks":
        from simv4_marks_net import MarksDetector
        from src.simv4_manifest import digest

        spec = json.loads((OUT / "marksselect/choice.json").read_bytes())
        choice = spec["selected"]
        name = choice["network"]
        assert name in ("marksnet1", "marksnet2")
        assert digest(OUT / name / "best.safetensors") == spec["weights"][name]
        localizer = MarksDetector(OUT / name, choice["threshold"])
    elif version == "wrist":
        localizer = estimate
    else:
        raise ValueError("Unknown vision backend")
    from src.simv4_intent import prepare_observation

    inner = bool(info["config"].get("inner", False))
    compensate = args.vision.endswith("-aim")

    def corrected(m, frames, wrist):
        return prepare_observation(localizer(m, frames, wrist), inner, compensate)

    model.localizer = corrected if inner or compensate else localizer
    return model


def serve(args):
    model = make_policy(args)
    native = getattr(model, "native_chunks", False)
    send(dict(ready=True, digest=model.sha))
    while line := sys.stdin.buffer.readline():
        msg = json.loads(line)
        if msg.get("end"):
            break
        states = np.array(msg["q_rad"])
        assert states.shape[1] == 6 and 0 < len(states) <= 32 and np.isfinite(states).all()
        data = sys.stdin.buffer.read(len(states) * 640 * 480 * 3)
        frames = np.frombuffer(data, np.uint8).reshape(len(states), 480, 640, 3)
        try:
            observed = list(zip(states, frames))
            result = model.predict(observed, msg.get("seed")) if native else model.predict(observed)
        except ValueError as e:
            result = dict(error=str(e))
        send(dict(**result, rgb_sha256=hashlib.sha256(data).hexdigest()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--budget", type=int, default=2150)
    from simv4_budget import VISION

    parser.add_argument("--vision", choices=VISION, default=os.environ.get("SIMV4_VISION", "wrist"))
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.input is None:
        serve(args)
    else:
        from src.simv4_cases import save

        with np.load(args.input) as f:
            frames = list(zip(f["q_rad"], f["rgb"], strict=True))
        model = make_policy(args)
        out = model.predict(frames)
        if args.output:
            save(args.output, out)
        else:
            send(out)


if __name__ == "__main__":
    main()
