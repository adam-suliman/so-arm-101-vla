"""Free-space FOV analysis with the logged camera poses. No neural inference or controller changes."""

from __future__ import annotations

from pathlib import Path
import os

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

from simv4_clearance_plan import DOC, ROOT, CENTER, HALF, GOAL, LAYOUTS, read, seal, digest
from src.simv4_cases import TABLE, SETUP, vertices, reset_pose
from src.simv4_rgb import DEFAULT, load
from src.simv4_wrist import _camera, _project, _target, _PRINCIPAL
from scipy.spatial.transform import Rotation
import cv2
import numpy as np

HERE = Path(__file__).resolve()
SUMMARY = DOC / "pilot" / "summary.json"
FREE = DOC / "pilot" / "test_flush-535001.npz"
YAW = np.arange(0.0, 360.0, 0.5)
CORNERS = {"x-y-": (-1, -1), "x-y+": (-1, 1), "x+y-": (1, -1), "x+y+": (1, 1)}
HEIGHTS = (0.6, 15.0, 30.0)


class Grip:
    """Replay measured global link xyz + xyzw, without loading the USD stage."""

    def forward(self, pose):
        matrix = np.eye(4)
        matrix[:3, 3] = pose[:3]
        matrix[:3, :3] = Rotation.from_quat(pose[3:]).as_matrix()
        return {"gripper": matrix}


def cameras():
    report = read(SUMMARY)
    (row,) = [r for r in report["rows"] if r["id"] == FREE.stem]
    assert digest(FREE) == row["output_sha"] and row["scan_exact"]
    assert all("/Robot/" not in k for k in row["links"])
    ix = np.asarray(report["ends"]) - 1
    with np.load(FREE, allow_pickle=False) as data:
        p = data["links"][ix, report["links"].index("gripper")]
    assert p.shape == (9, 7)
    return [_camera(Grip(), pose, SETUP["wrist"]) for pose in p]


def planes(views, clear, shift):
    """Count available sightlines on the 1 mm mosaic, including both extreme edges."""
    y, x = np.mgrid[-210:211, 60:361]
    grid_x, grid_y = x + shift[0], y + shift[1]
    result = {}
    for z in HEIGHTS:
        counts = np.zeros_like(x, dtype=np.uint8)
        for pos, rot, focal in views:
            intrinsics = np.array(
                [[focal, 0.0, _PRINCIPAL[0]], [0.0, focal, _PRINCIPAL[1]], [0.0, 0.0, 1.0]]
            )
            plane = np.array(
                [
                    [1.0, 0.0, 60.0 + shift[0] - pos[0]],
                    [0.0, 1.0, -210.0 + shift[1] - pos[1]],
                    [0.0, 0.0, z - pos[2]],
                ]
            )
            mask = cv2.warpPerspective(
                clear,
                intrinsics @ rot.T @ plane,
                (301, 421),
                flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
            )
            depth = (
                (grid_x - pos[0]) * rot[0, 2]
                + (grid_y - pos[1]) * rot[1, 2]
                + (z - pos[2]) * rot[2, 2]
            )
            counts += mask * (depth > 0.0)
        n = np.bincount(counts.ravel(), minlength=len(views) + 1)
        out = dict(
            samples=counts.size,
            by_visible_views=n.tolist(),
            fraction_not_seen=float(n[0] / counts.size),
        )
        if z == HEIGHTS[0]:
            mask = np.uint8(counts > 0)
            mask[:3] = mask[-3:] = mask[:, :3] = mask[:, -3:] = 0
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            pixels = cv2.boxFilter(mask, cv2.CV_32F, (81, 81), normalize=False)[40:-40, 40:-40]
            jy, jx = np.unravel_index(pixels.argmin(), pixels.shape)
            out.update(
                min_white_samples=int(pixels[jy, jx]),
                worst_white_center_mm=(np.array([100 + jx, -170 + jy]) + shift).tolist(),
            )
        result[str(z)] = out
    return result


def target(cameras, clear, shift, center):
    """Inverse ray intersection avoids projecting points from behind the camera."""
    virtual = []
    for pos, rot, focal in cameras:
        x = (np.arange(640)[None, :] - _PRINCIPAL[0]) / focal
        mask = np.zeros_like(clear)
        for a in range(0, 480, 60):
            sl = slice(a, a + 60)
            y = (np.arange(a, a + 60)[:, None] - _PRINCIPAL[1]) / focal
            dz = x * rot[2, 0] + y * rot[2, 1] + rot[2, 2]
            depth = np.divide(0.6 - pos[2], dz, out=np.zeros_like(dz), where=dz < -1.0e-7)
            good = (depth > 0.0) & (clear[sl] > 0)
            for j in (0, 1):
                point = pos[j] + depth * (x * rot[j, 0] + y * rot[j, 1] + rot[j, 2])
                good &= np.abs(point - center[j]) <= GOAL[j] * 1000.0
            mask[sl] = good
        virtual.append((mask, (pos - np.r_[shift, 0.0], rot, focal)))
    middle, index, score = _target(virtual)
    return dict(
        center_mm=center.tolist(),
        error_mm=float(np.linalg.norm(middle + shift - center)),
        best_camera=index + 1,
        mask_score=score,
    )


def silhouette(points, views, clear):
    """Best coverage of a projected collision hull, a proxy for cropping in an RGB frame."""
    best = area = camera = 0
    for i, view in enumerate(views, start=1):
        pos, rot, focal = view
        # All vertices are below the camera. Points with positive depth within the FOV
        # must be at least (min height difference / maximum ray length) ahead.
        d = (points - pos) @ rot[:, 2]
        bound = (pos[2] - points[:, 2].max()) / np.sqrt(1.0 + (400.0 / focal) ** 2)
        if d.max() < bound:
            continue
        assert d.min() > 0.0
        poly = cv2.convexHull(np.rint(_project(points, view)).astype(np.int32))
        x, y, w, h = cv2.boundingRect(poly)
        left, top, right, bottom = max(x, 0), max(y, 0), min(x + w, 640), min(y + h, 480)
        if right <= left or bottom <= top:
            continue
        assert 0 < w * h < 1_000_000
        whole = cv2.fillConvexPoly(np.zeros((h, w), np.uint8), poly - np.int32([x, y]), 1)
        crop = whole[top - y : bottom - y, left - x : right - x]
        visible = cv2.countNonZero(crop & clear[top:bottom, left:right])
        fraction = visible / cv2.countNonZero(whole)
        area = max(area, visible)
        if fraction > best:
            best, camera = fraction, i
    return best, area, camera


def hulls():
    poses = np.asarray(
        [reset_pose(dict(start=[0.0, 0.0], yaw=float(phi))) for phi in np.deg2rad(YAW)]
    )
    shape = vertices(poses) * 1000.0
    shape[:, :, 2] -= TABLE * 1000.0 + 1.0
    np.testing.assert_allclose(shape[:, :, 2].min(axis=1), 0.0, atol=1.0e-8)
    return shape


def evaluate(views, clear, shape, shift):
    reference = CENTER * 1000.0 + shift
    limits = HALF * 1000.0 - np.ptp(shape[:, :, :2], axis=1) / 2.0
    corners = {}
    for name, sign in CORNERS.items():
        loc = shape.copy()
        loc[:, :, :2] += (reference + limits * sign)[:, None, :]
        np.testing.assert_allclose(
            np.max(np.abs(loc[:, :, :2] - reference), axis=1),
            np.broadcast_to(HALF * 1000.0, (len(YAW), 2)),
            atol=1.0e-8,
            rtol=0.0,
        )
        coverage, pixels, stations = np.asarray([silhouette(p, views, clear) for p in loc]).T
        i = int(coverage.argmin())
        goal = reference + (HALF - GOAL) * 1000.0 * np.asarray(sign)
        corners[name] = dict(
            min_fraction=float(coverage[i]),
            p10_fraction=float(np.percentile(coverage, 10)),
            median_fraction=float(np.median(coverage)),
            max_fraction=float(coverage.max()),
            below_half=int(np.count_nonzero(coverage < 0.5)),
            min_best_pixels=int(pixels.min()),
            worst_yaw_deg=float(YAW[i]),
            best_station_at_worst_yaw=int(stations[i]),
            ideal_goal=target(views, clear, shift, goal),
        )
    return dict(shift_mm=shift.tolist(), planes=planes(views, clear, shift), corners=corners)


def report():
    cv2.setNumThreads(1)
    views, clear, shape = cameras(), np.uint8(load()["clearance"] > 1), hulls()
    paths = [
        HERE,
        SUMMARY,
        FREE,
        DEFAULT,
        ROOT / "configs/sim_rabbit_vla_smooth.json",
        ROOT / "configs/sim_workcell.json",
        ROOT / "experiments/rabbit-sim-v4/hull.json",
        ROOT / "src/simv4_cases.py",
        ROOT / "src/simv4_wrist.py",
        ROOT / "src/simv4_rgb.py",
        ROOT / "scripts/simv4_clearance_physics.py",
        ROOT / "scripts/simv4_clearance_plan.py",
    ]
    return dict(
        schema="clearance-fov-1",
        no_policy=True,
        reference=FREE.stem,
        yaw_step_deg=float(YAW[1]),
        samples_per_corner=len(YAW),
        camera_centers_mm=[camera[0].tolist() for camera in views],
        files={p.relative_to(ROOT).as_posix(): digest(p) for p in paths},
        layouts={
            name: evaluate(views, clear, shape, np.array(delta) * 1000.0)
            for name, delta in LAYOUTS.items()
        },
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Проверки обязательны")
    path = DOC / "visibility.json"
    seal(path, report())
    print("FOV", path, digest(path))
