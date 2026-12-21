"""Translate the calibrated camera to mat coordinates for RGB6 and restore the base frame for SmolVLA."""

from __future__ import annotations

import hashlib
import json
import traceback

from simv4_clearance_physics import LAYOUTS
import numpy as np
import simv4_horizon_run as control
from src.simv4_features import observed_features
from src.simv4_horizon import STEPS, STRIDE
from src.simv4_intent import prepare_observation


class MatFrame:
    """The same calibrated camera referred to the known origin of the 300 x 420 mm rectangular mat."""

    def __init__(self, robot, layout):
        self.robot = robot
        self.offset = np.asarray(LAYOUTS[layout])

    def forward(self, q):
        wrist = self.robot.forward(q)["gripper"].copy()
        wrist[:2, 3] -= self.offset
        return {"gripper": wrist}

    def world(self, estimate):
        location = dict(estimate)
        for key in ("xy", "goal"):
            location[key] = (np.asarray(estimate[key]) + self.offset).tolist()
        return prepare_observation(location, inner=True, compensate=True)

    def localize(self, views):
        from src.simv4_rgb6 import estimate

        return self.world(estimate(self, views, control.SETUP["wrist"]))


class Stream(control.Stream):
    """Unchanged wire format: 9 or 1 measured q plus RGB. No pose, mask, collision or scene ID."""

    def __init__(self, network, checkpoint, layout):
        assert network.use_six and layout in LAYOUTS
        self.layout = layout
        super().__init__(network, checkpoint)

    def _respond(self, pipe):
        if self.layout == "original":
            return super()._respond(pipe)
        try:
            from so101_kinematics import SO101Kinematics
            import cv2

            cv2.setNumThreads(1)
            calibration = MatFrame(SO101Kinematics(), self.layout)
            pipe.send_bytes(json.dumps(dict(sha=self.model.sha, checkpoint=self.name)).encode())
            features = None
            while True:
                try:
                    states = pipe.recv_bytes(9 * 6 * 8)
                except EOFError:
                    break
                q = np.frombuffer(states, dtype="<f8").reshape(-1, 6)
                size = len(q)
                assert size in (1, 9) and np.isfinite(q).all()
                rgb = np.frombuffer(pipe.recv_bytes(9 * 640 * 480 * 3), np.uint8).reshape(
                    size, 480, 640, 3
                )
                with self.lock:
                    if size == 9:
                        features = None
                        tick = 0
                        try:
                            loc = calibration.localize(list(zip(q, rgb, strict=True)))
                            features = observed_features(loc)
                            reply = dict(estimate=loc, features=features.tolist())
                        except (ValueError, RuntimeError) as err:
                            reply = dict(error=str(err))
                    else:
                        assert features is not None and tick < STEPS
                        reply = self.model.act(q[0], rgb[0].copy(), features, tick)
                        reply["tick"] = tick
                        tick += STRIDE
                    self.calls += 1
                reply["rgb_sha256"] = hashlib.sha256(rgb).hexdigest()
                pipe.send_bytes(json.dumps(reply, allow_nan=False).encode())
        except Exception as err:
            traceback.print_exc()
            self.errors.append(repr(err))
        finally:
            pipe.close()


def verify_estimate(robot, layout, frames, saved):
    """Recompute association, RGB6, the square and feature encoding using the saved YOLO detection."""
    from src.simv4_rgb6 import refine
    from src.simv4_yolo import associate

    calibration = MatFrame(robot, layout)
    wrist = control.SETUP["wrist"]
    assert saved["yolo_threshold"] == 0.25 and 0.25 < saved["yolo_conf"] <= 1.0
    assert saved["pose_model"] == "rgb6-1" and len(saved["yolo_bbox"]) == 4
    i = saved["yolo_frame"]
    assert 0 <= i < len(frames)
    box = dict(score=saved["yolo_conf"], xyxy=saved["yolo_bbox"])
    confirmed = associate(calibration, frames, wrist, [(i, [box])], confidence=0.25)
    recomputed = calibration.world(refine(calibration, frames, wrist, confirmed))
    for k in ("frame", "goal_frame", "side", "approach_mode", "yolo_frame"):
        assert saved[k] == recomputed[k], k
    for k in ("xy", "angle", "goal", "aim_features", "predicted_drift_mm"):
        np.testing.assert_allclose(saved[k], recomputed[k], atol=1.0e-8, rtol=0.0, err_msg=k)
