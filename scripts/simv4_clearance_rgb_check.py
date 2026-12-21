"""Static CPU sightline diagnostic. No controls, benchmark cases, YOLO inference, PhysX or test fitting."""

from __future__ import annotations

from collections import Counter
import hashlib
import os
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

from simv4_clearance_wide_plan import (
    ROOT,
    DOC,
    CORNERS,
    PROFILES,
    CENTER,
    HALF,
    GOAL,
    LAYOUTS,
    routine,
    edge_sign,
    digest,
    seal,
    read,
)
from simv4_clearance_physics import SETUP, mat_points, labels, reset_pose
from simv4_clearance_vision import MatFrame
from simv4_clearance_angles import ApproximateFK
from so101_kinematics import SO101Kinematics
from src.simv4_cases import TABLE, vertices
from src.benchmark_sources import matches_kinematics
from src import simv4_multiface as multi, simv4_rgb6 as rgb6
from src.simv4_render import Renderer
import simv4_clearance_visibility as vis
import cv2
import numpy as np

CAL = ROOT / "outputs/rabbit-sim-v4-rgb/joints.json"
ANGLES = tuple(range(0, 360, 30))
FIELDS = ("xy_mm", "axis_deg", "goal_mm")


def robot():
    """Identical joint transforms to SO101Kinematics from the private checked calibration."""
    data = read(CAL)
    stamp = [
        digest(ROOT / "scripts/so101_kinematics.py"),
        digest(ROOT / "sim/so101_pick_place.usda"),
    ]
    assert matches_kinematics(stamp, data["sha256"])
    rig = SO101Kinematics.__new__(SO101Kinematics)
    rig.base = np.asarray(data["base"])
    rig.links = [(a, b, np.array(c), np.array(d), np.array(e)) for a, b, c, d, e in data["links"]]
    assert len(rig.links) == 6
    return rig


def routes(rig):
    """No contact or tracking model: transfer measured offsets from an unobstructed sweep."""
    approx = ApproximateFK(vis)
    joints = {p: routine(p)[0] + approx.offset for p in PROFILES}
    np.testing.assert_allclose(joints["original"], approx.recorded, atol=1.0e-14)
    frames = np.array([rig.forward(q)["gripper"] for q in joints["angles"]])
    errors = frames - approx.all(joints["angles"])
    position = np.linalg.norm(errors[:, :3, 3], axis=1)
    assert position.max() < 1.0e-6 and abs(errors[:, :3, :3]).max() < 1.0e-5
    observed = vis.cameras()
    views = [vis._camera(rig, q, SETUP["wrist"]) for q in joints["original"]]
    assert max(np.linalg.norm(a[0] - b[0]) for a, b in zip(views, observed, strict=True)) < 0.001
    return joints, dict(
        fk_mm=float(position.max() * 1000.0),
        rotation_entry=float(abs(errors[:, :3, :3]).max()),
        q_deg={key: np.rad2deg(value).tolist() for key, value in joints.items()},
    )


def camera(rig):
    """Reuse a single small CPU renderer, no cached backgrounds. Only the four visual mat points move."""
    render = Renderer(rig, SETUP, cache_views=0, fast=True)
    [points] = [v for a, n, v, *_ in render._meshes if (a, n) == ("world", "mat")]
    original = mat_points("original")
    order = [int(np.argmin(np.linalg.norm(original - p, axis=1))) for p in points[:, :3]]
    assert sorted(order) == list(range(4))
    np.testing.assert_array_equal(points[:, :3], original[order])
    [wrist] = [v for a, n, v, *_ in render._wrist_meshes if (a, n) == ("world", "mat")]
    assert np.shares_memory(points, wrist)

    def layout(key):
        assert not render._backgrounds
        points[:, :3] = mat_points(key)[order]
        np.testing.assert_array_equal(wrist[:, :3], mat_points(key)[order])
        return render

    return layout


def fixture(layout, corner, degrees):
    """Tangent to both borders. Target tangent to the opposite borders. Perfectly static."""
    sign = np.array([edge_sign(corner, k) for k in "xy"])
    center = CENTER + LAYOUTS[layout]
    yaw = np.deg2rad(degrees)
    zero = vertices(reset_pose(dict(start=[0.0, 0.0], yaw=yaw)))[0]
    start = center + (HALF - 0.5 * np.ptp(zero[:, :2], axis=0)) * sign
    goal = center - (HALF - GOAL) * sign
    pose = reset_pose(dict(start=start, yaw=yaw))
    pose[2] -= 0.001
    pts = vertices(pose)[0]
    np.testing.assert_allclose(
        np.max((pts[:, :2] - center) * sign, axis=0), HALF, rtol=0.0, atol=1.0e-10
    )
    assert abs(pts[:, 2].min() - TABLE) < 1.0e-10
    return pose, goal


def one(render, model, q, layout, corner, angle):
    pose, goal = fixture(layout, corner, angle)
    views = [(joints, render.wrist(joints, pose, goal)) for joints in q]
    sha = hashlib.sha256()
    for _, pixels in views:
        sha.update(pixels)
    row = dict(corner=corner, deg=angle, sha256=sha.hexdigest())
    try:
        # Direct RGB6 and square localization, without pretending that YOLO ran.
        pred = multi.estimate(model, views, SETUP["wrist"], weights=rgb6.DEFAULT)
    except ValueError as err:
        if str(err) not in {"rabbit_missing", "target_missing"}:
            raise
        return dict(row, error=str(err))
    xy, axis = labels(pose)
    obj = pred["xy"] + model.offset
    target = pred["goal"] + model.offset
    da = (pred["angle"] - axis[0] + np.pi / 2) % np.pi - np.pi / 2
    return dict(
        row,
        xy_mm=float(np.linalg.norm(xy[0] - obj) * 1000.0),
        axis_deg=float(abs(np.rad2deg(da))),
        goal_mm=float(np.linalg.norm(goal - target) * 1000.0),
        station=pred["frame"] + 1,
        goal_station=pred["goal_frame"] + 1,
        views=pred["views"],
        side=pred["side"],
    )


def stats(rows):
    ok = [r for r in rows if "error" not in r]
    out = dict(
        n=len(rows),
        localized=len(ok),
        errors=dict(Counter(r["error"] for r in rows if "error" in r)),
        xy_above_3mm=sum(r["xy_mm"] > 3.0 for r in ok),
        axis_above_4deg=sum(r["axis_deg"] > 4.0 for r in ok),
    )
    for key in FIELDS:
        if ok:
            q = np.percentile([r[key] for r in ok], [50.0, 95.0, 100.0])
            out[key] = dict(median=float(q[0]), p95=float(q[1]), maximum=float(q[2]))
    return out


def report():
    cv2.setNumThreads(1)
    assert os.environ.get("SIMV4_RTX_WHITE", "0") != "1"
    rig = robot()
    joints, calibration = routes(rig)
    weights = rgb6.validate()
    layout = camera(rig)
    result = {}
    for key, place in PROFILES.items():
        model, render = MatFrame(rig, place), layout(place)
        rows = [
            one(render, model, joints[key], place, corner, a) for corner in CORNERS for a in ANGLES
        ]
        group = {c: stats([r for r in rows if r["corner"] == c]) for c in CORNERS}
        result[key] = dict(overall=stats(rows), corners=group, rows=rows)
        print(key, result[key]["overall"], flush=True)
    paths = [
        Path(__file__).resolve(),
        CAL,
        vis.FREE,
        vis.SUMMARY,
        vis.DEFAULT,
        rgb6.DEFAULT,
        ROOT / ".cache/simv4-render/scene.npz",
        ROOT / ".cache/simv4-render/raster_fast.dll",
        ROOT / "configs/sim_rabbit_vla_smooth.json",
        ROOT / "configs/sim_workcell.json",
        ROOT / "experiments/rabbit-sim-v4/hull.json",
        ROOT / "scripts/so101_kinematics.py",
        ROOT / "sim/so101_pick_place.usda",
    ]
    paths += [
        ROOT / "src" / ("simv4_" + name + ".py")
        for name in ("cases", "rgb6", "multiface", "rgb", "wrist", "render")
    ]
    paths += [
        ROOT / "scripts" / ("simv4_clearance_" + name + ".py")
        for name in ("visibility", "angles", "wide_plan", "plan", "vision", "physics")
    ]
    return dict(
        schema="clearance-static-rgb6-1",
        static=True,
        has_physics=False,
        has_yolo=False,
        fixture="Four rabbit corners, 30 degree yaw grid, target in opposite corner",
        sha256_weights=weights,
        files={p.relative_to(ROOT).as_posix(): digest(p) for p in paths},
        calibration=calibration,
        profiles=result,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Проверки обязательны")
    path = DOC / "rgb-geometry.json"
    seal(path, report())
    print("STATIC_RGB", path, digest(path))
