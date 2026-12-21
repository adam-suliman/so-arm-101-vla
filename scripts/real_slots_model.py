"""Интерфейс slots-4. Все прогнозы в радианах, без записи в моторы."""

from hashlib import sha256
import json
import os
import subprocess
import cv2
import numpy as np
import real_ik_area as a
from src.simv4_horizon import HORIZON, STRIDE as STRIDE, STEPS as STEPS, ENDS as ENDS
from src.simv4_wrist import stations as stations
from src.rabbit_sim import MotionPlan as MotionPlan
from src.slots_rtc import validate_prefix

SHA = "9b7ca20ebf3ffd753e610902e834a9476ea79c822d52f183ff947d98fc6a00ce"


class Model:
    """Изолирует CUDA-процесс от цикла управления и проверяет ответ для каждого кадра."""

    def __init__(self, stack, root, *, rtc=False):
        self.rtc = rtc
        self.root = root
        log = stack.enter_context((root / "model.log").open("xb"))
        env = dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        self.proc = subprocess.Popen(
            [
                a.ROOT / ".cache/policy-env/Scripts/python.exe",
                "-B",
                "-X",
                "utf8",
                "-u",
                a.ROOT / "scripts/real_slots_worker.py",
                *(["--rtc"] if rtc else []),
            ],
            cwd=a.ROOT,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=log,
            creationflags=subprocess.CREATE_NO_WINDOW,
            env=env,
        )
        stack.callback(self.close)
        a.insist(self.reply() == dict(ready="slots-4", sha256=SHA, rtc=rtc), "Не загружен slots-4")
        print("READY slots-4", "RTC" if rtc else "SYNC", SHA, flush=True)

    def reply(self):
        for line in self.proc.stdout:
            if line.startswith(b"VLA_REPLY "):
                return json.loads(line[10:])
        log = self.root / "model.log"
        lines = log.read_text("utf8", errors="replace").strip().splitlines()
        reason = lines[-1] if lines else "нет ответа от процесса"
        raise RuntimeError(f"slots-4 · {reason} · {log}")

    def close(self):
        # На Windows python.exe из venv может быть процессом-посредником.
        # EOF даёт дочернему процессу освободить CUDA и model.log до выхода.
        try:
            self.proc.stdin.close()
        except BrokenPipeError:
            pass
        try:
            self.proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            self.proc.terminate()
            self.proc.wait(timeout=3)
        self.proc.stdout.close()

    def query(self, bgr, q, tick, loc=None, *, prefix=None, delay=0):
        validate_prefix(prefix, delay)
        a.insist(not delay or (self.rtc and tick > 0), "RTC недоступен для данного запроса")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).tobytes()
        a.insist(
            len(rgb) == 640 * 480 * 3 and q.shape == (6,) and np.isfinite(q).all(),
            "Некорректный вход",
        )
        data = dict(q=q.tolist(), tick=int(tick))
        if loc is not None:
            data.update(loc=loc)
        if delay:
            data.update(prefix=np.asarray(prefix).tolist(), delay=delay)
        self.proc.stdin.write(json.dumps(data, allow_nan=False).encode() + b"\n" + rgb)
        self.proc.stdin.flush()
        out = self.reply()
        v = np.asarray(out["actions"])
        a.insist(
            out["tick"] == tick
            and out["rgb_sha256"] == sha256(rgb).hexdigest()
            and v.shape == (HORIZON, 6)
            and np.isfinite(v).all(),
            "Ошибка прогноза slots-4",
        )
        a.insist(out["rtc_delay"] == delay, "Нарушен порядок RTC")
        if delay:
            a.insist(
                np.allclose(v[:delay], np.asarray(prefix)[:delay], atol=2e-6, rtol=0.0),
                "RTC изменил уже запланированные команды",
            )
        return out
