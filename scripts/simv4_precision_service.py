"""The precision branch accepts only little endian q6 and wrist RGB, exactly like horizon.Client."""

from __future__ import annotations

import hashlib
import json
import traceback

import numpy as np
import simv4_horizon_run as h

MISSES = frozenset(
    (
        "rabbit_missing",
        "rabbit_contour_missing",
        "rabbit_contour_clipped",
        "rabbit_pose_uncertain",
        "target_missing",
        "yolo_missing",
        "yolo_unmatched",
    )
)


class Session:
    """One connection, ephemeral search memory, no access to a scene or trial index."""

    def __init__(self, network, robot, localize):
        self.network = network
        self.robot = robot
        self.localize = localize
        self.features = None
        self.tick = 0

    def answer(self, q, rgb):
        size = len(q)
        if (
            size not in (9, 1)
            or q.shape != (size, 6)
            or q.dtype != np.dtype("<f8")
            or not np.isfinite(q).all()
            or rgb.dtype != np.uint8
            or rgb.shape != (size, 480, 640, 3)
            or not rgb.flags.c_contiguous
        ):
            raise ValueError("Only a scan or one measured state plus RGB")
        if size == 9:
            self.features, self.tick = None, 0
            try:
                obs = self.localize(self.robot, list(zip(q, rgb, strict=True)), h.SETUP["wrist"])
            except ValueError as exc:
                if str(exc) not in MISSES:
                    raise
                response = dict(error=str(exc))
            else:
                self.features = h.observed_features(obs)
                assert self.features.shape == (2, 3) and np.isfinite(self.features).all()
                response = dict(estimate=obs, features=self.features.tolist())
        else:
            if self.features is None or self.tick >= h.STEPS:
                raise ValueError("No confirmed scan or horizon exceeded")
            response = self.network.act(q[0], rgb[0].copy(), self.features, self.tick)
            response["tick"] = self.tick
            self.tick += h.STRIDE
        response["rgb_sha256"] = hashlib.sha256(rgb).hexdigest()
        return response


class PrecisionStream(h.Stream):
    """Preserve the broker and transport. No arbitrary pickled payloads cross the pipe."""

    def _respond(self, pipe):
        try:
            import cv2
            from so101_kinematics import SO101Kinematics
            from simv4_precision_local import estimate

            cv2.setNumThreads(1)
            assert self.model.use_six
            session = Session(self.model, SO101Kinematics(), estimate)
            pipe.send_bytes(json.dumps(dict(sha=self.model.sha, checkpoint=self.name)).encode())
            while True:
                try:
                    states = pipe.recv_bytes(9 * 6 * 8)
                except EOFError:
                    break
                q = np.frombuffer(states, dtype="<f8").reshape(-1, 6)
                assert len(q) in (9, 1)
                rgb = np.frombuffer(pipe.recv_bytes(len(q) * 640 * 480 * 3), np.uint8).reshape(
                    len(q), 480, 640, 3
                )
                with self.lock:
                    response = session.answer(q, rgb)
                    self.calls += 1
                pipe.send_bytes(json.dumps(response, allow_nan=False).encode())
        except Exception as exc:
            self.errors.append(repr(exc))
            traceback.print_exc()
        finally:
            pipe.close()
