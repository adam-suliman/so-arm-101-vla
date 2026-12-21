"""Проекция исходной USD-геометрии для отладки VLA на CPU. Эта модель не меняет физику сцены."""

from __future__ import annotations
from collections import OrderedDict
from pathlib import Path
import ctypes as ct
import json
import math

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache/simv4-render"
# Метки служат только для проверки камеры. Метод wrist возвращает исключительно RGB.
LABELS = dict(table=1, mat=2, goal=3, rabbit=4, link=5, motor=6)


def rotation_wxyz(q):
    """Гамильтонова конвенция USD/Isaac, активное вращение столбца вектора."""
    q = np.asarray(q, dtype=np.float64)
    d = float(np.dot(q, q))
    if not 1.0e-8 < d < 1.0e8:
        raise ValueError("Expected a nonzero finite quaternion")
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z) / d, 2 * (x * y - z * w) / d, 2 * (x * z + y * w) / d],
            [2 * (x * y + z * w) / d, 1 - 2 * (x * x + z * z) / d, 2 * (y * z - x * w) / d],
            [2 * (x * z - y * w) / d, 2 * (y * z + x * w) / d, 1 - 2 * (x * x + y * y) / d],
        ]
    )


def _frame(rotation, translation):
    p = np.eye(4)
    p[:3, :3] = rotation
    p[:3, 3] = translation
    return p


def _camera(eye, at):
    z = np.subtract(at, eye, dtype=np.float64)
    z /= np.linalg.norm(z)
    up = [0.0, 0.0, 1.0] if np.linalg.norm(z[:2]) > 1.0e-9 else [0.0, 1.0, 0.0]
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    return _frame(np.stack([x, np.cross(z, x), z], axis=1), eye)


def _intrinsics(width, height, fov):
    return int(width), int(height), 0.5 * width / math.tan(math.radians(fov) * 0.5)


def _six(q):
    q = np.asarray(q, dtype=np.float64)
    if q.shape != (6,) or not np.isfinite(q).all():
        raise ValueError("q_rad must be a finite six-vector")
    return q


def _texture(texture):
    return (
        (0, 0, 0) if texture is None else (texture.ctypes.data, texture.shape[1], texture.shape[0])
    )


def _open_rasterizer(path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run scripts/simv4_render_build.py")
    dll = ct.CDLL(str(path))
    fn = dll.render
    p, i, f = ct.c_void_p, ct.c_int, ct.c_float
    fn.argtypes = (p, p, p, i, i, f, f, p, p, p, i, p, i, p, i, i, i, p, p, p)
    fn.restype = None
    return fn


class Renderer:
    """Use one instance per CPU thread. Each call returns a new RGB array.

    Input is the measured joint vector in USD radians and the root-body pose
    [x,y,z,w,x,y,z] in metres. No planning logic, object fitting or simulator calls.
    """

    def __init__(self, model, setup, *, cache=CACHE, cache_views=12, fast=False):
        self.model = model
        cache = Path(cache)
        self._fast = bool(fast)
        self._fixed_gripper = None
        if self._fast:
            # NumPy 2.x or NumPy 1.26 in the Isaac Python runtime.
            try:
                from numpy._core._multiarray_umath import __cpu_features__ as features
            except ImportError:
                from numpy.core._multiarray_umath import __cpu_features__ as features
            if not (features.get("AVX2") and features.get("FMA3")):
                raise RuntimeError("fast=True requires an x64 CPU with AVX2 and FMA3")
        self._draw = _open_rasterizer(cache / ("raster_fast.dll" if self._fast else "raster.dll"))
        with np.load(cache / "scene.npz", allow_pickle=False) as z:
            self.hull = z["hull"]
            self._textures = {
                k: np.ascontiguousarray(z["tex_" + k], dtype=np.uint8)
                for k in ("mat", "table", "rabbit")
            }
            self._meshes = []
            capacity = 0
            for i, (owner, name) in enumerate(z["names"].tolist()):
                vertices = np.ascontiguousarray(z[f"v{i}"], dtype=np.float32)
                faces = np.ascontiguousarray(z[f"f{i}"], dtype=np.int32)
                if (
                    vertices.ndim != 2
                    or vertices.shape[1] != 8
                    or not np.isfinite(vertices).all()
                    or faces.ndim != 2
                    or faces.shape[1] != 3
                    or faces.min() < 0
                    or faces.max() >= len(vertices)
                ):
                    raise ValueError(f"Corrupted geometry {owner}/{name}")
                self._meshes.append(
                    (owner, name, vertices, faces, _texture(self._textures.get(name)))
                )
                capacity = max(capacity, len(vertices))
        self._bounds = {}
        from itertools import product

        for owner in ("object", "goal", "base"):
            xyz = np.concatenate([m[2][:, :3] for m in self._meshes if m[0] == owner], axis=0)
            self._bounds[owner] = np.array(list(product(*zip(xyz.min(0), xyz.max(0)))), np.float32)
        self._mesh_scratch = np.empty((2, capacity, 6), np.float32)
        self._scratch = tuple(s.ctypes.data for s in self._mesh_scratch)
        # Render near surfaces first to reject hidden pixels before texture lookup.
        self._meshes.sort(key=lambda mesh: -LABELS[mesh[1]])
        self._wrist_meshes = [
            m for m in self._meshes if m[0] in ("gripper", "jaw", "world", "goal", "object", "base")
        ]
        self._materials = {
            name: np.asarray(values, np.float32)
            for name, values in {
                "table": (0, 0, 0, 0.66),
                "mat": (0, 0, 0, 0.452),
                "goal": (151, 151, 151, 1.0),
                "link": (155, 155, 155, 1.0),
                "motor": (34, 34, 34, 1.0),
                "rabbit": (0, 0, 0, 0.525),
            }.items()
        }
        # Each entry is ~2.35 MiB, keyed by *exact* encoder values, with no
        # quantization. The goal and rabbit are always rasterized from scratch.
        self._backgrounds = OrderedDict()
        self._cache_views = int(cache_views)
        if not 0 <= self._cache_views <= 128:
            raise ValueError("cache_views must be between 0 and 128")
        self._zero = np.zeros(3, np.float32)
        self._light = np.array([0.017, 0.012, 0.102])
        wrist = setup["wrist"]
        self._offset = _frame(
            rotation_wxyz(wrist["rotation_opengl_wxyz"]) @ np.diag([1.0, -1.0, -1.0]),
            wrist["position"],
        )
        self._wrist = _intrinsics(640, 480, wrist["horizontal_fov_deg"])
        eye = setup["overview"]
        self._side_pose = _camera(eye["camera_eye_xyz_m"], eye["camera_look_at_xyz_m"])
        self._side = _intrinsics(*eye["camera_resolution"], eye["camera_horizontal_fov_deg"])
        cell = json.loads((ROOT / "configs/sim_workcell.json").read_bytes())
        self._table_z = cell["table_surface_z_m"]
        self._top_pose = _camera(cell["camera_eye_xyz_m"], cell["camera_look_at_xyz_m"])
        self._top = _intrinsics(512, 512, cell["camera_horizontal_fov_deg"])

    def wrist(self, q_rad, pose_wxyz, goal_xy):
        return self._frame("wrist", q_rad, pose_wxyz, goal_xy)[0]

    def side(self, q_rad, pose_wxyz, goal_xy):
        return self._frame("side", q_rad, pose_wxyz, goal_xy)[0]

    def top(self, q_rad, pose_wxyz, goal_xy):
        return self._frame("top", q_rad, pose_wxyz, goal_xy)[0]

    def preview(self, q_rad, pose_wxyz, goal_xy, view="side"):
        """Observer image with soft contact shadows, depth normals and antialiasing.

        Intended for human-readable video, separate from the RGB interface used
        by the policy. Shadows are an approximation computed in screen space.
        """
        from PIL import Image, ImageFilter

        if view not in ("side", "top"):
            raise ValueError("preview supports the stationary side and top cameras")
        rgb, labels, depth = self._frame(view, q_rad, pose_wxyz, goal_xy)
        camera, (w, h, focal) = (
            (self._side_pose, self._side) if view == "side" else (self._top_pose, self._top)
        )
        cx, cy = 0.5 * w - 0.5, 0.5 * h - 0.5
        key = np.array([0.15, -0.48, 1.0], np.float32)
        key /= np.linalg.norm(key)
        lamp = (camera[:3, :3].T @ key).astype(np.float32)
        y, x = np.nonzero(labels >= LABELS["rabbit"])
        if not len(y):
            return rgb
        px, py = x.astype(np.float32) - cx, y.astype(np.float32) - cy
        inv = depth[y, x]
        pad = np.pad(depth, 6, mode="edge")

        def diff(dx, dy):
            return pad[y + (6 + dy), x + (6 + dx)] - inv

        def slope(dx, dy):
            a, b = diff(dx, dy), -diff(-dx, -dy)
            return np.where(np.abs(a) < np.abs(b), a, b)

        dx, dy = slope(1, 0), slope(0, 1)
        nx, ny, nz = -focal * dx, -focal * dy, px * dx + py * dy - inv
        invnorm = 1.0 / np.sqrt(np.maximum(nx * nx + ny * ny + nz * nz, 1.0e-8))
        nx *= invnorm
        ny *= invnorm
        nz *= invnorm
        diffuse = np.maximum(nx * lamp[0] + ny * lamp[1] + nz * lamp[2], 0.0)
        occluded = np.zeros_like(inv)
        for ux, uy in ((-3, 0), (3, 0), (0, 3), (0, -3), (5, 5), (-5, 5), (5, -5), (-5, -5)):
            jump = diff(ux, uy) - dx * ux - dy * uy
            occluded += (jump > 0.0018 * inv * inv) & (jump < 0.065 * inv * inv)
        solid = labels[y, x] >= LABELS["link"]
        motor = labels[y, x] == LABELS["motor"]
        gloss = np.maximum(0.0, -2.0 * nz * diffuse + lamp[2]) ** 16
        shade = np.where(
            motor,
            28.0 + 14.0 * diffuse + 21.0 * gloss - 0.9 * occluded,
            141.0 + 25.0 * diffuse + 5.0 * gloss - 2.2 * occluded,
        )
        rgb[y[solid], x[solid]] = shade[solid, None].clip(0, 255).astype(np.uint8)
        # Project only the visible foreground onto the authored table plane.
        # This adds soft contact cues to the video, not to the observation.
        z = 1.0 / inv
        hgt = (
            z * (camera[2, 0] * px / focal + camera[2, 1] * py / focal + camera[2, 2])
            + camera[2, 3]
            - self._table_z
        )
        t = np.maximum(hgt, 0.0) / key[2]
        zproj = np.maximum(0.01, z - t * lamp[2])
        sx = np.rint(cx + (px * z - focal * t * lamp[0]) / zproj).astype(np.int32)
        sy = np.rint(cy + (py * z - focal * t * lamp[1]) / zproj).astype(np.int32)
        valid = (sx >= 0) & (sy >= 0) & (sx < w) & (sy < h) & (hgt > -0.003)
        cast = np.zeros((h, w), dtype=np.uint8)
        np.maximum.at(
            cast, (sy[valid], sx[valid]), (80.0 / (1.0 + 14.0 * t[valid])).astype(np.uint8)
        )
        shadow = (
            Image.fromarray(cast).filter(ImageFilter.BoxBlur(2.0)).filter(ImageFilter.BoxBlur(3.0))
        )
        shadow = np.array(shadow)
        yy, xx = np.nonzero((shadow > 0) & (labels > 0) & (labels < LABELS["rabbit"]))
        rgb[yy, xx] = (rgb[yy, xx].astype(np.uint16) * (255 - shadow[yy, xx, None]) // 255).astype(
            np.uint8
        )
        return np.array(Image.fromarray(rgb).filter(ImageFilter.GaussianBlur(0.58)))

    def debug(self, q_rad, pose_wxyz, goal_xy, view="wrist"):
        """Return (RGB, labels, inverse_z) for offline checking of projections."""
        return self._frame(view, q_rad, pose_wxyz, goal_xy)

    def _frame(self, view, q_rad, pose_wxyz, goal_xy):
        q, pose, goal = (
            _six(q_rad),
            np.asarray(pose_wxyz, dtype=float),
            np.asarray(goal_xy, dtype=float),
        )
        if (
            pose.shape != (7,)
            or goal.shape != (2,)
            or not (np.isfinite(pose).all() and np.isfinite(goal).all())
        ):
            raise ValueError("Expected xyz+wxyz pose and goal xy")
        frames = dict(self.model.forward(q))
        orientation = rotation_wxyz(pose[3:])
        frames["object"] = _frame(orientation, pose[:3])
        frames["goal"] = np.eye(4)
        frames["goal"][:2, 3] = goal
        frames["world"] = np.eye(4)
        if view == "wrist":
            ext, intr, meshes = frames["gripper"] @ self._offset, self._wrist, self._wrist_meshes
        elif view == "side":
            ext, intr, meshes = self._side_pose, self._side, self._meshes
        elif view == "top":
            ext, intr, meshes = self._top_pose, self._top, self._meshes
        else:
            raise ValueError(view)
        w, h, focal = intr
        view_matrix = np.empty((3, 4))
        view_matrix[:, :3] = ext[:3, :3].T
        view_matrix[:, 3] = -view_matrix[:, :3] @ ext[:3, 3]
        # None of these matrices contains scene labels or inferred parameters.
        # Images, labels and depth in the cache are never returned by reference.
        cache_key = q.tobytes() if view == "wrist" and self._cache_views else None
        background = self._backgrounds.get(cache_key)
        cached_gripper = self._fixed_gripper if self._fast and view == "wrist" else None
        if background is None and cached_gripper is None:
            rgb = np.full((h, w, 3), 237, dtype=np.uint8)
            labels = np.zeros((h, w), dtype=np.uint8)
            depth = np.zeros((h, w), dtype=np.float32)
        else:
            rgb, labels, depth = (x.copy() for x in (background or cached_gripper))
            if background is not None:
                self._backgrounds.move_to_end(cache_key)
        args = (rgb.ctypes.data, depth.ctypes.data, labels.ctypes.data, w, h, focal, 0.01)
        light = (self._light @ orientation).astype(np.float32)

        def render_part(dynamic, fixed=False):
            for owner, name, vertices, faces, texture in meshes:
                if (self._fast and view == "wrist" and owner == "gripper") != fixed:
                    continue
                if (owner in ("object", "goal")) != dynamic:
                    continue
                local = (view_matrix @ frames[owner]).astype(np.float32)
                if owner in ("object", "goal", "base"):
                    b = self._bounds[owner]
                    p = b @ local[:, :3].T + local[:, 3]
                    z = p[:, 2]
                    if np.max(z) < 0.01:
                        continue
                    x = p[:, 0] * focal
                    y = p[:, 1] * focal
                    if (
                        np.all(x < -0.5 * w * z)
                        or np.all(x > 0.5 * w * z)
                        or np.all(y < -0.5 * h * z)
                        or np.all(y > 0.5 * h * z)
                    ):
                        continue
                lights = light if name == "rabbit" else self._zero
                self._draw(
                    *args,
                    local.ctypes.data,
                    lights.ctypes.data,
                    vertices.ctypes.data,
                    len(vertices),
                    faces.ctypes.data,
                    len(faces),
                    *texture,
                    LABELS[name],
                    self._materials[name].ctypes.data,
                    *self._scratch,
                )

        if background is None:
            if self._fast and view == "wrist" and cached_gripper is None:
                render_part(False, fixed=True)
                self._fixed_gripper = (rgb.copy(), labels.copy(), depth.copy())
            render_part(False)
            if cache_key is not None:
                if len(self._backgrounds) >= self._cache_views:
                    self._backgrounds.popitem(last=False)
                self._backgrounds[cache_key] = (rgb.copy(), labels.copy(), depth.copy())
        render_part(True)
        return rgb, labels, depth
