"""Обмен только RGB и q с изолированным процессом политики. Никаких координат сброса."""

import hashlib
import json
import os
import subprocess
import numpy as np
from simv4_budget import ROOT


def connect(checkpoint, folder):
    if "SIMV4_PIPE" in os.environ:
        return SharedClient(checkpoint)
    return Client(checkpoint, folder)


class SharedClient:
    """Один экземпляр модели у нескольких независимых CPU-сцен на локальной машине."""

    def __init__(self, checkpoint):
        from multiprocessing.connection import Client as Pipe

        pipe = os.environ["SIMV4_PIPE"]
        assert os.name == "nt" and pipe.startswith(r"\\.\pipe\smolv4-")
        self.pipe = Pipe(pipe, family="AF_PIPE", authkey=bytes.fromhex(os.environ["SIMV4_NONCE"]))
        reply = json.loads(self.pipe.recv_bytes(2048))
        self.sha = reply["sha"]
        assert checkpoint == reply["checkpoint"]

    def predict(self, frames):
        q = np.asarray([v[0] for v in frames], dtype="<f8")
        images = np.stack([v[1] for v in frames])
        assert q.shape == (9, 6) and images.dtype == np.uint8 and images.shape == (9, 480, 640, 3)
        self.pipe.send_bytes(q.tobytes())
        data = images.tobytes()
        self.pipe.send_bytes(data)
        result = json.loads(self.pipe.recv_bytes(65536))
        assert result["rgb_sha256"] == hashlib.sha256(data).hexdigest()
        return result

    def close(self):
        self.pipe.close()


class Client:
    def __init__(self, checkpoint, folder):
        env = {
            k: v
            for k, v in os.environ.items()
            if not k.upper().startswith(
                ("PYTHON", "CARB_", "ISAAC", "OMNI_", "PXR_", "USD_", "CUDA_VISIBLE_DEVICES")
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
            PXR_WORK_THREAD_LIMIT="2",
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
        )
        if env.get("SIMV4_VISION", "").startswith("yolo-gpu"):
            env["NVIDIA_TF32_OVERRIDE"] = "0"
        py = ROOT / ".cache/policy-env/Scripts/python.exe"
        self.log = (folder / "policy.log").open("wb")
        self.proc = subprocess.Popen(
            [
                str(py),
                "-X",
                "utf8",
                "-B",
                "-u",
                "scripts/simv4_predict.py",
                "--checkpoint",
                checkpoint,
            ],
            cwd=ROOT,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.log,
            env=env,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        hello = self.receive()
        assert hello["ready"]
        self.sha = hello["digest"]
        print("CLIENT_READY", self.sha, flush=True)

    def receive(self):
        while line := self.proc.stdout.readline():
            if line.startswith(b"SIMV4_REPLY "):
                return json.loads(line[12:])
            self.log.write(line)
            self.log.flush()
        raise RuntimeError(f"Inference process stopped: {self.proc.poll()}, see {self.log.name}")

    def predict(self, frames, seed=None):
        q = np.stack([x[0] for x in frames])
        imgs = np.stack([x[1] for x in frames])
        assert (
            q.shape == (len(frames), 6)
            and imgs.shape == (len(frames), 480, 640, 3)
            and imgs.dtype == np.uint8
        )
        data = imgs.tobytes()
        self.proc.stdin.write(
            json.dumps(dict(q_rad=q.tolist(), seed=seed), allow_nan=False).encode() + b"\n"
        )
        self.proc.stdin.write(data)
        self.proc.stdin.flush()
        result = self.receive()
        if result["rgb_sha256"] != hashlib.sha256(data).hexdigest():
            raise RuntimeError("RGB stream corrupted")
        return result

    def close(self):
        if self.proc.poll() is None:
            self.proc.stdin.close()
            try:
                self.proc.wait(25)
            except subprocess.TimeoutExpired:
                self.proc.terminate()
                self.proc.wait(10)
        self.log.close()
