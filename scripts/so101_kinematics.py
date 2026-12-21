"""SO-101 kinematics read from the pinned USD joint frames; all angles are radians."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
ROOT = Path(__file__).resolve().parents[1]


def transform(position, quaternion):
    value = np.eye(4)
    value[:3, 3] = position
    value[:3, :3] = Rotation.from_quat(
        [*quaternion.GetImaginary(), quaternion.GetReal()]
    ).as_matrix()
    return value


class SO101Kinematics:
    def __init__(self, scene=None):
        from pxr import Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.Open(str(scene or ROOT / "sim/so101_pick_place.usda"))
        self.base = np.array(
            UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath("/World/Robot/base"))
        ).T
        self.links = []
        self.limits = []
        for name in JOINTS:
            prim = stage.GetPrimAtPath(f"/World/Robot/joints/{name}")
            joint = UsdPhysics.RevoluteJoint(prim)
            self.links.append(
                (
                    str(joint.GetBody0Rel().GetTargets()[0]).split("/")[-1],
                    str(joint.GetBody1Rel().GetTargets()[0]).split("/")[-1],
                    transform(joint.GetLocalPos0Attr().Get(), joint.GetLocalRot0Attr().Get()),
                    np.linalg.inv(
                        transform(joint.GetLocalPos1Attr().Get(), joint.GetLocalRot1Attr().Get())
                    ),
                    np.eye(3)["XYZ".index(joint.GetAxisAttr().Get())],
                )
            )
            self.limits.append(
                np.deg2rad([joint.GetLowerLimitAttr().Get(), joint.GetUpperLimitAttr().Get()])
            )
        self.limits = np.asarray(self.limits)
        # Upstream LeIsaac's jaw-tip site; at the closed limit it meets the fixed finger.
        jaw_tip = np.array([-0.021, -0.070, 0.020, 1.0])
        q_closed = np.zeros(6)
        q_closed[-1] = self.limits[-1, 0]
        closed = self.forward(q_closed)
        self.fixed_tip = np.linalg.inv(closed["gripper"]) @ closed["jaw"] @ jaw_tip
        self.jaw_tip = jaw_tip

    def forward(self, joints):
        frames = {"base": self.base}
        for value, (parent, child, before, after, axis) in zip(joints, self.links):
            rotation = np.eye(4)
            rotation[:3, :3] = Rotation.from_rotvec(axis * value).as_matrix()
            frames[child] = frames[parent] @ before @ rotation @ after
        return frames

    def tcp(self, joints):
        frames = self.forward(joints)
        fixed = frames["gripper"] @ self.fixed_tip
        moving = frames["jaw"] @ self.jaw_tip
        return (fixed[:3] + moving[:3]) / 2

    def solve(self, target, seed, grip=0.6, downward=True, grip_axis=None):
        target = np.asarray(target)
        seed = np.asarray(seed, dtype=float)

        def error(arm):
            q = np.r_[arm, grip]
            frames = self.forward(q)
            # Local -Z points from the wrist along the fingers toward their tips.
            approach = frames["gripper"][:3, :3] @ np.array([0, 0, -1])
            alignment = []
            if grip_axis is not None:
                gap = (frames["jaw"] @ self.jaw_tip - frames["gripper"] @ self.fixed_tip)[:2]
                gap /= max(np.linalg.norm(gap), 1e-9)
                alignment = [0.05 * (gap[0] * grip_axis[1] - gap[1] * grip_axis[0])]
            return np.r_[
                self.tcp(q) - target,
                0.10 * (approach - [0, 0, -1]) if downward else [],
                alignment,
                0.0001 * (arm - seed[:5]),
            ]

        best = None
        for start in (seed[:5], np.deg2rad([0, -40, 60, 50, 0]), np.deg2rad([0, 40, -60, -50, 0])):
            result = least_squares(
                error,
                np.clip(start, self.limits[:5, 0] + 1e-4, self.limits[:5, 1] - 1e-4),
                bounds=(self.limits[:5, 0] + 1e-5, self.limits[:5, 1] - 1e-5),
                max_nfev=400,
            )
            if best is None or np.linalg.norm(result.fun) < np.linalg.norm(best.fun):
                best = result
        q = np.r_[best.x, grip]
        distance = np.linalg.norm(self.tcp(q) - target)
        if distance > 0.006:
            raise ValueError(f"Unreachable TCP target {target.tolist()}: residual {distance:.4f} m")
        return q


if __name__ == "__main__":
    robot = SO101Kinematics()
    print(
        json.dumps(
            {
                "joints": JOINTS,
                "limits_deg": np.rad2deg(robot.limits).tolist(),
                "zero_tcp_m": robot.tcp(np.zeros(6)).tolist(),
                "zero_frames_m": {
                    k: v[:3, 3].tolist() for k, v in robot.forward(np.zeros(6)).items()
                },
                "fixed_tip_in_gripper_m": robot.fixed_tip.tolist(),
            },
            indent=2,
        )
    )
    for target in ([0.22, -0.08, 0.81], [0.22, -0.08, 0.75], [0.23, 0.10, 0.81]):
        q = robot.solve(target, np.zeros(6))
        print("IK", target, np.round(np.rad2deg(q), 2), "tcp", robot.tcp(q))
