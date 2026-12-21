"""Loopback-only client for the optional NVlabs/Grana service. No motor interface."""

from collections import deque
from http.client import HTTPConnection
import json
import math
import os
from pathlib import Path
import sys
from threading import Event, Thread
from time import perf_counter
from types import SimpleNamespace

GRANA = Path(
    os.environ.get("ASPIRE_GRANA_ROOT", Path(__file__).resolve().parents[1] / ".cache/Grana")
).resolve()
REVISION = "4cdd66a850070fa691aa3b263b0b0dbc4a83296d"
STAGES = [
    "Locate rabbit and target square",
    "Approach the rabbit",
    "Grasp the rabbit",
    "Lift the rabbit clear of the mat",
    "Carry the rabbit above the square",
    "Place and release the rabbit",
    "Withdraw with the rabbit resting on the square",
]


def client():
    if not (GRANA / "grana/inference/client.py").is_file():
        raise RuntimeError("Missing NVlabs/Grana client. See aspire/README.md.")
    if str(GRANA) not in sys.path:
        sys.path.insert(0, str(GRANA))
    from grana.inference import client

    return client


def request(window, task):
    if len(window) != 8 or any(b[0] <= a[0] for a, b in zip(window, window[1:], strict=False)):
        raise ValueError("Grana needs eight increasing camera indices")
    views = list(window[0][1])
    if any(list(frames) != views for _, frames in window):
        raise ValueError("Grana camera set changed")
    return SimpleNamespace(
        images={name: [frames[name][:, :, ::-1] for _, frames in window] for name in views},
        task=task,
        compressed_task_prompt=None,
        stage_prompts=STAGES,
        focus_stage=None,
        frame_indices=[idx for idx, _ in window],
        prediction_frame="last",
    )


class Grana:
    def __init__(self, port, task, folder, overhead=False):
        if not 1 <= port <= 65535:
            raise ValueError("Invalid Grana port")
        self.api = client()
        self.server = f"http://127.0.0.1:{port}"
        self.task = task
        self.folder = folder
        self.overhead = overhead
        conn = HTTPConnection("127.0.0.1", port, timeout=3)
        try:
            conn.request("GET", "/healthz")
            resp = conn.getresponse()
            health = json.loads(resp.read(65536))
            views = ["wrist", "overhead"] if overhead else ["wrist"]
            if (
                resp.status != 200
                or health["schema"] != self.api.SCHEMA
                or health["ready"] is not True
                or health["prediction_frames"].get("last") != 7
                or (health.get("view_policy") != "request" and health["views"] != views)
            ):
                raise ValueError("Grana: incompatible server or camera order")
        except Exception as exc:
            raise RuntimeError(f"Grana {self.server}/healthz: {exc}") from exc
        finally:
            conn.close()
        (folder / "grana-server.json").write_text(json.dumps(health, indent=2), encoding="utf8")
        self.history = deque(maxlen=8)
        self.pending = deque(maxlen=1)
        self.done = Event()
        self.latest = None
        self.last_sent = -math.inf
        self.worker = Thread(target=self._serve, name="grana-client", daemon=True)
        self.worker.start()

    def feed(self, idx, stamp, image, top):
        if self.overhead and top is None:
            return
        if self.history and stamp - self.history[-1][0] > 1:
            self.history.clear()
        views = dict(wrist=image)
        if self.overhead:
            views["overhead"] = top
        self.history.append((stamp, idx, views))
        if len(self.history) == 8 and stamp - self.last_sent >= 0.5:
            self.pending.append((stamp, [(i, v) for _, i, v in self.history]))
            self.last_sent = stamp

    def _serve(self):
        while not self.done.wait(0.025):
            if not self.pending:
                continue
            stamp, window = self.pending.pop()
            idx = window[-1][0]
            try:
                result = self.api.predict(self.server, request(window, self.task), timeout=4)[
                    "result"
                ]
                pred = result["selected_prediction"]
                score = pred["progress"]["D"]
                if (
                    pred["slot"] != 7
                    or pred["frame_index"] != idx
                    or not math.isfinite(score)
                    or not 0 <= score <= 1
                    or type(pred["stage_id"]) is not int
                    or not 0 <= pred["stage_id"] < len(STAGES)
                ):
                    raise ValueError("Grana returned inconsistent slot, frame, stage or progress")
                data = dict(stage=STAGES[pred["stage_id"]], progress_D=score, source="grana")
            except Exception as exc:
                data = dict(error=str(exc)[:220])
            row = dict(data, frame=idx, captured=stamp, received=perf_counter())
            with (self.folder / "grana.jsonl").open("a", encoding="utf8") as out:
                out.write(json.dumps(row, allow_nan=False) + "\n")
            self.latest = row

    def close(self):
        self.done.set()
        self.worker.join(timeout=5)
