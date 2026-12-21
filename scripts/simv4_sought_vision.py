"""Изолированный CPU-локализатор. Единственный вход запроса — измеренные q и запястные RGB."""

from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from simv4_budget import ROOT
from simv4_client import Client

sys.path.insert(0, str(ROOT))


class Vision(Client):
    def __init__(self, method, folder):
        env = {
            k: v
            for k, v in os.environ.items()
            if not k.upper().startswith(
                (
                    "PYTHON",
                    "CARB_",
                    "ISAAC",
                    "OMNI_",
                    "PXR_",
                    "USD_",
                    "CUDA_VISIBLE_DEVICES",
                    "SIMV4_",
                )
            )
        }
        env["PATH"] = os.pathsep.join(
            p
            for p in env["PATH"].split(os.pathsep)
            if ".cache/isaac" not in p.lower().replace(chr(92), "/")
        )
        env.update(
            PYTHONPATH=os.pathsep.join(
                str(ROOT / p) for p in [".cache/simv4-extra", "scripts", "."]
            ),
            PYTHONUTF8="1",
            PXR_WORK_THREAD_LIMIT="1",
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
            CUDA_VISIBLE_DEVICES="-1",
            SIMV4_RTX_WHITE="0",
        )
        self.log = (folder / "vision.log").open("xb")
        self.proc = subprocess.Popen(
            [
                str(ROOT / ".cache/policy-env/Scripts/python.exe"),
                "-X",
                "utf8",
                "-B",
                "-u",
                str(Path(__file__).resolve()),
                "--worker",
                method,
            ],
            cwd=ROOT,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.log,
            env=env,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            self.hello = self.receive()
            if not self.hello["ready"]:
                raise RuntimeError(self.hello)
            self.sha = self.hello["digest"]
            print("SEARCH_READY", method, self.hello["peak_mib"], self.sha, flush=True)
        except Exception:
            self.close()
            raise


def digest(method):
    from src.simv4_cases import fingerprint
    from src.simv4_manifest import digest as sha

    paths = [
        "scripts/simv4_sought_core.py",
        "scripts/simv4_sought_vision.py",
        "scripts/so101_kinematics.py",
        "configs/rabbit_search.json",
        "configs/sim_rabbit_vla_smooth.json",
        "src/simv4_rgb.py",
        "src/simv4_multiface.py",
        "src/simv4_wrist.py",
        "src/rabbit_sim.py",
        "experiments/rabbit-sim-v4-rgb/weights.npz",
        "experiments/rabbit-sim-v4-multiface/weights.npz",
    ]
    if method.startswith("yolo"):
        profile = "experiments/rabbit-sim-v4-yolo/export.json"
        paths.extend(
            [
                "src/simv4_yolo.py",
                "models/rabbit-yolo26s-nms-v1/inference.json",
                profile,
                "experiments/rabbit-sim-v4-yolo/"
                + json.loads((ROOT / profile).read_bytes())["file"],
            ]
        )
    return fingerprint(dict(method=method, files={p: sha(ROOT / p) for p in paths}))


def peak():
    import psutil

    info = psutil.Process().memory_info()
    private = getattr(info, "peak_pagefile", info.rss) // 2**20
    if private > 1228 or "torch" in sys.modules:
        raise RuntimeError(f"Unexpected vision process memory/import {private} MiB")
    return private


class Localizer:
    def __init__(self, method):
        import cv2
        from so101_kinematics import SO101Kinematics
        from simv4_sought_core import VISION
        from src import simv4_rgb as rgb
        from simv4_chunk_extra import memory_check

        if method not in VISION:
            raise ValueError(method)
        cv2.setNumThreads(1)
        self.method = method
        self.model = SO101Kinematics()
        self.table = rgb.load()["lookup"]
        if method.startswith("yolo"):
            memory_check(1400)
            from src.simv4_yolo import session

            session()
        peak()

    def _find(self, frames):
        from src import simv4_multiface as multi
        from simv4_sought_core import rank, SETUP, GATE

        attempts = []
        try:
            loc = multi.estimate_object(self.model, frames, SETUP["wrist"])
            if self.method.startswith("yolo"):
                from src import simv4_yolo as yolo

                order = [loc["frame"]] + [j for j in range(len(frames)) if j != loc["frame"]]

                def detect():
                    for j in order:
                        boxes = yolo.detect(frames[j][1], confidence=GATE["min_confidence"])
                        attempts.append(dict(index=int(j), boxes=boxes))
                        yield j, boxes

                loc = yolo.associate(
                    self.model,
                    frames,
                    SETUP["wrist"],
                    detect(),
                    strategy="confirm",
                    confidence=GATE["min_confidence"],
                    target=False,
                )
            ranked = rank(self.model, loc["xy"])
        except ValueError as e:
            if str(e) not in ("yolo_missing", "yolo_unmatched", "rabbit_missing", "no_camera_view"):
                raise
            return dict(ok=False, reason=str(e), ranked=[], attempts=attempts)
        return dict(ok=True, proposal=loc, ranked=ranked, attempts=attempts)

    def _confirm(self, frames):
        from src import simv4_rgb as rgb
        from simv4_sought_core import gate, GATE

        observations = []
        for q, img in frames:
            if self.method == "yolo-roi":
                from src.simv4_yolo import detect

                boxes = detect(img, confidence=GATE["min_confidence"])
            else:
                xy = rgb.region(self.table[rgb.indices(img)])
                boxes = (
                    []
                    if xy is None
                    else [dict(xyxy=xy.min(0).tolist() + xy.max(0).tolist(), pixels=len(xy))]
                )
            observations.append(boxes)
        return dict(**gate(observations), observations=observations)

    def process(self, frames):
        from simv4_sought_core import frames_sha, FRAMES

        sha = frames_sha(frames)
        if len(frames) not in (9, FRAMES):
            raise ValueError("Invalid camera packet")
        result = self._find(frames) if len(frames) == 9 else self._confirm(frames)
        return dict(**result, rgb_sha256=sha)


def reply(obj):
    def scalar(x):
        if isinstance(x, np.generic):
            return x.item()
        raise TypeError(type(x).__name__)

    print("SIMV4_REPLY " + json.dumps(obj, allow_nan=False, default=scalar), flush=True)


def serve(method):
    from simv4_sought_core import FRAMES

    localizer = Localizer(method)
    reply(dict(ready=True, method=method, digest=digest(method), peak_mib=peak()))
    for header in sys.stdin.buffer:
        h = json.loads(header)
        q = np.array(h["q_rad"], dtype=float)
        if (
            set(h) != {"q_rad", "seed"}
            or h["seed"] is not None
            or q.shape not in ((9, 6), (FRAMES, 6))
        ):
            raise ValueError("Bad camera protocol")
        data = sys.stdin.buffer.read(len(q) * 480 * 640 * 3)
        rgb = np.frombuffer(data, dtype=np.uint8).reshape(len(q), 480, 640, 3)
        started = time.perf_counter()
        result = localizer.process(list(zip(q, rgb)))
        reply(dict(**result, vision_ms=(time.perf_counter() - started) * 1000, peak_mib=peak()))
        del rgb, data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worker", required=True)
    serve(p.parse_args().worker)
