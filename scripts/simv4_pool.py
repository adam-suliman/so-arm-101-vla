"""Несколько независимых CPU-физик и один процесс SmolVLA, синхронные кадры без подмены сцен."""

import os
import sys
import json
import subprocess
import threading
from multiprocessing.connection import Listener
import time
import argparse
import re
from simv4_budget import check, free, OUT, ROOT


class Broker:
    def __init__(self, model, checkpoint):
        self.model = model
        self.name = checkpoint
        self.auth = os.urandom(32)
        self.path = r"\\.\pipe\smolv4-" + os.urandom(20).hex()
        self.listener = Listener(self.path, family="AF_PIPE", backlog=10, authkey=self.auth)
        self.lock = threading.Lock()
        self.errors = []
        self.calls = 0
        self.closing = False
        threading.Thread(target=self._listen, daemon=True).start()

    def env(self):
        return dict(os.environ, SIMV4_PIPE=self.path, SIMV4_NONCE=self.auth.hex())

    def _listen(self):
        while not self.closing:
            try:
                pipe = self.listener.accept()
            except OSError as err:
                if not self.closing:
                    self.errors.append(str(err))
                break
            threading.Thread(target=self._respond, args=(pipe,), daemon=True).start()

    def _respond(self, pipe):
        import numpy as np

        try:
            pipe.send_bytes(json.dumps(dict(sha=self.model.sha, checkpoint=self.name)).encode())
            while True:
                try:
                    states = pipe.recv_bytes(9 * 6 * 8)
                except EOFError:
                    break
                q = np.frombuffer(states, dtype="<f8").reshape(9, 6)
                rgb = np.frombuffer(pipe.recv_bytes(9 * 640 * 480 * 3), np.uint8).reshape(
                    9, 480, 640, 3
                )
                with self.lock:
                    result = self.model.predict(list(zip(q, rgb)))
                    self.calls += 1
                pipe.send_bytes(json.dumps(result, allow_nan=False).encode())
        except Exception as err:
            self.errors.append(str(err))
            print("BROKER_ERROR", repr(err), flush=True)
        finally:
            pipe.close()

    def close(self):
        self.closing = True
        self.listener.close()


def main():
    os.environ["SIMV4_RTX_WHITE"] = (
        "0"  # Локальный растеризатор, отдельный профиль яркости для RTX.
    )
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--mode", default="learned", choices=["learned", "feedback"])
    p.add_argument("--slip", action="store_true")
    from simv4_budget import VISION

    p.add_argument("--vision", choices=VISION, default="wrist")
    p.add_argument("--workers", default=3, type=int, choices=range(1, 7))
    p.add_argument("--snapshots", default=2, type=int)
    p.add_argument(
        "--job",
        nargs=4,
        metavar=("NAME", "SPLIT", "BEGIN", "COUNT"),
        action="append",
        required=True,
    )
    a = p.parse_args()
    if a.slip and a.mode != "feedback":
        p.error("Проверка потери захвата доступна в feedback")
    os.environ["SIMV4_VISION"] = a.vision
    assert os.name == "nt"
    valid = re.compile(r"^[a-zA-Z0-9_-]+$")
    assert valid.fullmatch(a.run) and valid.fullmatch(a.checkpoint)
    assert len({j[0] for j in a.job}) == len(a.job)
    check(5850, 3820, 1400, commit=5680)
    from simv4_client import Client
    from src.simv4_cases import save, cases

    d = OUT / a.run
    d.mkdir(exist_ok=False)
    seeds = set()
    for name, split, start, n in a.job:
        assert valid.fullmatch(name) and not (OUT / name).exists(), name
        ids = {x["seed"] for x in cases(split, int(n), int(start))}
        assert not ids & seeds
        seeds.update(ids)
    t = time.perf_counter()
    model = Client(a.checkpoint, d)
    server = Broker(model, a.checkpoint)
    running = {}
    try:
        # Типичный CPU-Kit использует 380 MiB private commit после загрузки, на старте больше.
        # Не запускаем новую сцену при сужении запаса. Чужие процессы никак не изменяем.
        pending = list(a.job)
        finished = {}
        snapshots = []
        last_launch = -100.0
        started = time.perf_counter()
        max_kits = 0
        last_mem = -100.0
        idle_since = started
        while pending or running:
            now = time.perf_counter()
            for name, (process, file) in list(running.items()):
                if process.poll() is None:
                    continue
                file.close()
                del running[name]
                if not running:
                    idle_since = now
                # Память воркера уже освобождена, снимок до выхода устарел.
                last_mem = -100.0
                if process.returncode != 0 or not (OUT / name / "result.json").exists():
                    raise ValueError((name, process.returncode, "see individual log"))
                finished[name] = json.loads((OUT / name / "result.json").read_bytes())
                print("DONE", name, finished[name], flush=True)
            if server.errors:
                raise RuntimeError(server.errors)
            if now - last_mem >= 2:
                before = free()
                last_mem = now
                snapshots.append(dict(active=len(running), seconds=round(now - t, 2), **before))
            if pending and len(running) < a.workers and now - last_launch >= 5.0:
                # Учитываем потенциальный скачок памяти рендерера при первой реплике.
                if (
                    before["ram"] > 3100
                    and before["vram"] > 1200
                    and before.get("commit", 9999) > 1860
                ):
                    name, split, start, n = pending.pop(0)
                    script = [
                        sys.executable,
                        "-u",
                        "-B",
                        "-X",
                        "utf8",
                        str(ROOT / "scripts/simv4_physx.py"),
                        "--mode",
                        a.mode,
                        "--run",
                        name,
                        "--checkpoint",
                        a.checkpoint,
                        "--split",
                        split,
                        "--count",
                        n,
                        "--begin",
                        start,
                        "--snapshots",
                        str(a.snapshots),
                        "--save-tracks",
                        "--vision",
                        a.vision,
                    ]
                    if a.slip:
                        script.append("--slip")
                    print("RUN", name, len(running) + 1, before, flush=True)
                    log = (OUT / (name + ".log")).open("xb")
                    process = subprocess.Popen(
                        script,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        env=server.env(),
                        cwd=ROOT,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    )
                    running[name] = process, log
                    last_launch = now
                    max_kits = max(max_kits, len(running))
                elif not running and now - idle_since > 55:
                    raise RuntimeError(("No resource headroom", before))
            if running or pending:
                time.sleep(0.25)
        unstarted = sum(r["outcomes"].get("reset_unstable", 0) for r in finished.values())
        retried = sum(r.get("retried", 0) for r in finished.values())
        assert server.calls + unstarted == len(seeds) + retried
        elapsed = time.perf_counter()
        result = dict(
            jobs=finished,
            cmd=sys.argv[1:],
            total_s=elapsed - t,
            with_model_s=elapsed - started,
            peak_workers=max_kits,
            inferences=server.calls,
            sha256=model.sha,
            memory=snapshots,
        )
        save(d / "result.json", result)
        print("POOL", server.calls, round(elapsed - started, 2), max_kits, flush=True)
    finally:
        # Прочие сцены завершают уже начатые эпизоды независимо.
        for _, (process, file) in running.items():
            try:
                process.wait(timeout=300)
            finally:
                file.close()
        server.close()
        model.close()


if __name__ == "__main__":
    main()
