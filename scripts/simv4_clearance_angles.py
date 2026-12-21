"""Geometry candidate only. Retime-free scan, with the first and last poses and all exposure ticks fixed."""

from __future__ import annotations

from itertools import product
from pathlib import Path

from simv4_clearance_plan import DOC, ROOT, LAYOUTS, read, seal, digest
from src.simv4_action import scan_motion
from src.simv4_wrist import stations
import numpy as np

HERE = Path(__file__).resolve()
CHANGES = {3: {0: 20.4, 2: 20.8}, 7: {0: -24.3, 2: 23.9}, 8: {0: -50.9, 2: 23.1, 4: -5.9}}
PRIMARY = {"x-y-": 1, "x-y+": 8, "x+y-": 3, "x+y+": 8}


def proposal():
    """Nine commanded poses in the same order. No information from the task or target."""
    baseline = stations()
    poses = baseline.copy()
    for station, replacements in CHANGES.items():
        for joint, angle in replacements.items():
            poses[station - 1, joint] = np.deg2rad(angle)
    np.testing.assert_array_equal(poses[[0, -1]], baseline[[0, -1]])
    np.testing.assert_array_equal(scan_motion(poses)[1], scan_motion(baseline)[1])
    return poses


class ApproximateFK:
    """Reconstruct revolute links from the 201 free-sweep measurements without loading a stage.

    For an ideal hinge A R(q) B every matrix entry is a linear combination of 1, cos(q)
    and sin(q). The fit is used only to compare fields of view. Control uses true measured q.
    """

    def __init__(self, visibility):
        from scipy.spatial.transform import Rotation

        with np.load(visibility.FREE, allow_pickle=False) as z:
            q, links = z["scan"][:, :6].astype(float), z["links"].astype(float)
        assert q.shape == (201, 6) and links.shape == (201, 7, 7)
        frames = np.broadcast_to(np.eye(4), (len(q), 7, 4, 4)).copy()
        frames[:, :, :3, :3] = (
            Rotation.from_quat(links[:, :, 3:].reshape(-1, 4)).as_matrix().reshape(len(q), 7, 3, 3)
        )
        frames[:, :, :3, 3] = links[:, :, :3]
        matrices = np.linalg.inv(frames[:, :5]) @ frames[:, 1:6]
        self.base = frames[0, 0]
        self.coeffs = np.stack(
            [
                np.linalg.lstsq(
                    self.basis(q[:, j]), matrices[:, j].reshape(len(q), 16), rcond=None
                )[0]
                for j in range(5)
            ]
        )
        residual = self.all(q) - frames[:, 5]
        self.max_position_mm = float(np.linalg.norm(residual[:, :3, 3], axis=1).max() * 1000.0)
        self.max_rotation_entry = float(np.max(abs(residual[:, :3, :3])))
        assert self.max_position_mm < 0.001 and self.max_rotation_entry < 1.0e-5
        self.recorded = q[np.asarray(read(visibility.SUMMARY)["ends"]) - 1]
        self.offset = self.recorded - stations()

    @staticmethod
    def basis(q):
        return np.stack((np.ones_like(q), np.cos(q), np.sin(q)), axis=-1)

    def all(self, q):
        data = np.atleast_2d(q)[:, :5]
        local = np.einsum("kja,jal->kjl", self.basis(data), self.coeffs).reshape(len(data), 5, 4, 4)
        result = self.base
        for j in range(5):
            result = result @ local[:, j]
        return result

    def forward(self, q):
        return {"gripper": self.all(q)[0]}


def robustness(visibility, model, q, raw, shape, shift):
    """Check all 32 sign combinations at two error magnitudes, 180 yaws each."""
    v = visibility
    limits = v.HALF * 1000.0 - np.ptp(shape[:, :, :2], axis=1) / 2.0
    center = v.CENTER * 1000.0 + shift
    result = {}
    for name, station in PRIMARY.items():
        p = shape.copy()
        p[:, :, :2] += (center + limits * v.CORNERS[name])[:, None, :]
        each = {}
        for magnitude in (0.0, 0.5, 1.0):
            variants = product((-1, 1), repeat=5) if magnitude else [(0.0,) * 5]
            pts = (p[::4] if magnitude else p).reshape(-1, 3)
            worst = np.inf
            worst_fraction = 1.0
            for signs in variants:
                joints = q[station - 1] + np.deg2rad(np.r_[signs, 0.0] * magnitude)
                view = v._camera(model, joints, v.SETUP["wrist"])
                assert np.all((pts - view[0]) @ view[1][:, 2] > 0.0)
                u, w = np.rint(v._project(pts, view)).astype(np.int32).T
                margin = np.minimum.reduce((u, 639 - u, w, 479 - w))
                ok = margin >= 0
                margin[ok] = np.minimum(margin[ok], raw[w[ok], u[ok]])
                worst = min(int(margin.min()), worst)
                fraction = (margin > 1).reshape(-1, p.shape[1]).mean(axis=1)
                worst_fraction = min(float(fraction.min()), worst_fraction)
            each[str(magnitude)] = dict(
                yaws=len(pts) // p.shape[1],
                signs=32 if magnitude else 1,
                min_pixel_margin=worst,
                min_visible_vertices=worst_fraction,
            )
        result[name] = dict(station=station, by_additional_joint_error_deg=each)
    return result


def report():
    import simv4_clearance_visibility as v

    v.cv2.setNumThreads(1)
    raw = v.load()["clearance"]
    clear = np.uint8(raw > 1)
    observed = v.cameras()
    model = ApproximateFK(v)
    pose = proposal()
    predicted = pose + model.offset
    shift = np.asarray(LAYOUTS["shifted"]) * 1000.0
    views = [v._camera(model, joints, v.SETUP["wrist"]) for joints in predicted]
    for i in range(len(views)):
        if i + 1 not in CHANGES:
            assert np.max(abs(views[i][0] - observed[i][0])) < 0.001
    shape = v.hulls()
    visible = v.evaluate(views, clear, shape, shift)
    unknown = {}
    for z in (0.0, 0.6, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 33.6, 36.0, 38.0, 40.0):
        y, x = np.mgrid[-210:211, 60:361]
        pts = np.column_stack((x.ravel() + shift[0], y.ravel() + shift[1], np.full(x.size, z)))
        for cam in views:
            if not len(pts):
                break
            front = (pts - cam[0]) @ cam[1][:, 2] > 0.0
            uv = v._project(pts[front], cam)
            u, w = np.rint(uv.clip(-1.0, 640.0)).astype(np.int32).T
            good = (u >= 0) & (w >= 0) & (u < 640) & (w < 480)
            good[good] &= clear[w[good], u[good]] > 0
            seen = front.copy()
            seen[front] = good
            pts = pts[~seen]
        unknown[str(z)] = len(pts)
    assert all(info["by_visible_views"][0] == unknown[z] for z, info in visible["planes"].items())
    dependency = read(DOC / "visibility.json")
    from src.benchmark_sources import matches_source

    for name, sha in dependency["files"].items():
        assert matches_source(name, digest(ROOT / name), sha), name
    paths = [HERE, DOC / "visibility.json", ROOT / "src/simv4_action.py"]
    return dict(
        schema="clearance-angles-1",
        status="geometry_only",
        layout="shifted",
        source="free physical sweep with measured gripper poses, no scene labels used",
        files={p.relative_to(ROOT).as_posix(): digest(p) for p in paths},
        poses_deg=np.rad2deg(pose).round(5).tolist(),
        ends=scan_motion(pose)[1].tolist(),
        fit=dict(
            max_position_mm=model.max_position_mm,
            max_rotation_entry=model.max_rotation_entry,
            station_error_assumed_deg=np.rad2deg(model.offset).round(4).tolist(),
        ),
        unseen_samples_by_height_mm=unknown,
        visible=visible,
        perturbations=robustness(v, model, predicted, raw, shape, shift),
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Проверки обязательны")
    path = DOC / "angles.json"
    seal(path, report())
    print("ANGLES", path, digest(path))
