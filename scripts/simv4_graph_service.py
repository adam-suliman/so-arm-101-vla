"""CUDA Graph для переменного числа входных ракурсов и одного двухкадрового запроса key4."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import numpy as np
from simv4_budget import ROOT, OUT
from simv4_client import Client

VERIFIED = OUT / "graph4b" / "verification.json"
SOURCE = ROOT / "scripts" / "simv4_graph.py"
VISION = "yolo-gpu-retry-aim"


def validate(checkpoint):
    from src.benchmark_sources import matches_source
    from src.simv4_manifest import digest

    row = json.loads(VERIFIED.read_bytes())
    if (
        not __debug__
        or checkpoint != "key4"
        or not row["passed"]
        or row["max_rad"] != 0.0
        or row["exact"] != len(row["trials"])
        or len(row["trials"]) < 72
        or digest(OUT / checkpoint / "best.safetensors") != row["sha"]
        or not matches_source(
            SOURCE.relative_to(ROOT).as_posix(), digest(SOURCE), row["script_sha"]
        )
    ):
        raise ValueError("Нет соответствующей проверки CUDA Graph для выбранной политики")
    return row["sha"]


class GraphClient(Client):
    """Тот же интерфейс Client. Новый процесс нужен для отделения Kit от PyTorch."""

    def __init__(self, checkpoint, folder):
        target = validate(checkpoint)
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
                    "SIMV4_PIPE",
                    "SIMV4_NONCE",
                )
            )
        }
        env["PATH"] = os.pathsep.join(
            s
            for s in env["PATH"].split(os.pathsep)
            if ".cache/isaac" not in s.lower().replace(chr(92), "/")
        )
        env.update(
            PYTHONPATH=os.pathsep.join(
                str(ROOT / p) for p in (".cache/simv4-extra", "scripts", ".")
            ),
            PYTHONUTF8="1",
            PXR_WORK_THREAD_LIMIT="2",
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            NVIDIA_TF32_OVERRIDE="0",
            SIMV4_VISION=VISION,
            SIMV4_RTX_WHITE="0",
        )
        exe = ROOT / ".cache/policy-env/Scripts/python.exe"
        self.log = (folder / "policy.log").open("xb")
        try:
            self.proc = subprocess.Popen(
                [str(exe), "-X", "utf8", "-B", "-u", str(Path(__file__).resolve()), "--serve"],
                cwd=ROOT,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self.log,
                env=env,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            hello = self.receive()
            assert hello["ready"] and hello["digest"] == target
            self.sha = hello["digest"]
        except BaseException:
            if hasattr(self, "proc"):
                self.close()
            else:
                self.log.close()
            raise
        print("CLIENT_READY", self.sha, "CUDA_GRAPH", flush=True)


def serve():
    from simv4_graph import TwoViewGraph
    from simv4_predict import make_policy, send

    sha = validate("key4")
    policy = make_policy(SimpleNamespace(checkpoint="key4", vision=VISION, budget=2410))
    assert sha == policy.sha
    engine = None
    reference = policy.batch

    def accelerated(images, q, features):
        nonlocal engine
        if engine is None:
            engine = TwoViewGraph(policy, images, q, features)
            a = reference(images, q, features)
            b = engine(images, q, features)
            np.testing.assert_array_equal(a, b)
            print("CAPTURE_OK", float(np.abs(a - b).max()), file=sys.stderr, flush=True)
            return b
        return engine(images, q, features)

    policy.batch = accelerated
    send(dict(ready=True, digest=sha))
    while line := sys.stdin.buffer.readline():
        msg = json.loads(line)
        if msg.get("end"):
            return
        states = np.asarray(msg["q_rad"], dtype=np.float64)
        n = len(states)
        assert states.shape == (n, 6) and n in (3, 6, 9) and np.isfinite(states).all()
        raw = sys.stdin.buffer.read(n * 640 * 480 * 3)
        frames = np.frombuffer(raw, np.uint8).reshape(n, 480, 640, 3)
        before = engine is None
        try:
            pred = policy.predict(list(zip(states, frames, strict=True)))
        except ValueError as error:
            pred = dict(error=str(error))
        send(
            dict(
                **pred,
                rgb_sha256=hashlib.sha256(raw).hexdigest(),
                captured=bool(before and engine is not None),
                engine="graph4b",
            )
        )


if __name__ == "__main__":
    if sys.argv[1:] != ["--serve"]:
        raise SystemExit("Запускается через simv4_online_run.py --graph")
    serve()
