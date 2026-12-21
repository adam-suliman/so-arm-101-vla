"""Проверка реального изображения в отдельном окружении YOLO. Управления приводами здесь нет."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter as monotonic, sleep

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.rabbit_search import Search, Detection
from src.real_rabbit_pose import white_rabbit
from src.rabbit_sim import action_for_sim

CFG = json.loads((ROOT / "configs/rabbit_search.json").read_bytes())


def detect(proc, bgr):
    data = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).tobytes()
    proc.stdin.write(b"{}\n" + data)
    proc.stdin.flush()
    result = reply(proc)
    if result["rgb_sha256"] != hashlib.sha256(data).hexdigest():
        raise RuntimeError("Ошибка синхронизации детектора")
    return result


def reply(proc):
    for line in proc.stdout:
        if line.startswith(b"VLA_REPLY "):
            return json.loads(line[10:])
    raise RuntimeError("YOLO завершилась досрочно")


def locate(model, cam, arm, goal, profile, table, root):
    cmd = [
        ROOT / ".cache/yolo-env/Scripts/python.exe",
        "-B",
        "-X",
        "utf8",
        "-u",
        ROOT / "scripts/sim_rabbit_worker.py",
        "yolo",
    ]
    with (
        (root / "yolo.log").open("xb") as err,
        subprocess.Popen(
            cmd,
            cwd=ROOT,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=err,
            creationflags=subprocess.CREATE_NO_WINDOW,
        ) as proc,
    ):
        intro = reply(proc)
        expected = json.loads((ROOT / CFG["detector"]["inference_profile"]).read_bytes())
        if intro != {"ready": "yolo", "sha256": expected["sha256"]}:
            raise RuntimeError("Неизвестная YOLO")
        for _ in range(2):
            detect(proc, cam.sample[2])
        start = monotonic()
        search = Search(CFG, [0], start * 1000)
        search.settled(0, start * 1000)
        i = cam.sample[0]
        history = []
        while search.tick(monotonic() * 1000) == "VERIFY":
            j, t, img = cam.sample
            if j == i:
                sleep(0.001)
                continue
            i = j
            x = arm.get()
            tx = monotonic()
            det = detect(proc, img)
            now = monotonic()
            candidates = [
                Detection(search.label, b[4], tuple(b[:4])) for b in det["boxes"] if b[5] == 0
            ]
            status = search.observe(
                now * 1000,
                t * 1000,
                tx * 1000,
                candidates,
                image_size=img.shape[:2][::-1],
                pose_ok=bool(max(abs(goal - x)) < 4),
            )
            item = dict(
                index=i, cam=t, state_time=tx, time=now, state=x.tolist(), status=status, **det
            )
            history.append(item)
            print(
                "YOLO",
                i,
                status,
                np.round(det["boxes"], 2).tolist(),
                round((now - t) * 1000, 1),
                "ms",
                flush=True,
            )
        proc.stdin.close()
        (root / "detections.json").write_text(
            json.dumps(
                dict(model=intro, history=history, reason=search.reason), allow_nan=False, indent=2
            ),
            encoding="utf8",
        )
        if history:
            cv2.imwrite(str(root / "detected.png"), img)
        if search.phase != "HANDOFF" or len(det["boxes"]) != 1:
            raise ValueError("YOLO не подтверждена в ROI " + search.reason)
        q = action_for_sim(x, profile)
        box = det["boxes"][0]
        obs = white_rabbit(model, q, profile["wrist"], img[:, :, ::-1], box, table)
        return dict(**obs, box=box, sha256=intro["sha256"], observed_at=t)
