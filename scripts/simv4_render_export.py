"""Достаёт геометрию и UV из того же USD, что используется в LeIsaac. Однократно, без Kit."""

from __future__ import annotations
from pathlib import Path
import json
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache/simv4-render"
EXTRA = ROOT / ".cache/simv4-extra"
if EXTRA.is_dir():
    sys.path.append(str(EXTRA))
os.environ.setdefault("PXR_WORK_THREAD_LIMIT", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
from PIL import Image
from pxr import Usd, UsdGeom


def digest(path):
    with path.open("rb") as f:
        return __import__("hashlib").file_digest(f, "sha256").hexdigest()


def export():
    CACHE.mkdir(parents=True, exist_ok=True)
    os.chdir(ROOT)
    stage = Usd.Stage.Open("sim/so101_pick_place.usda")
    if not stage:
        raise ValueError("Missing composed SO-101 stage")
    xf = UsdGeom.XformCache()
    layers = [Path(layer.realPath) for layer in stage.GetUsedLayers() if layer.realPath]
    robot = "/World/Robot/"
    world = "/World/Workcell/"
    cube = world + "cube/cube"
    rabbit = cube + "/Figure/mesh"
    target = world + "TargetZone"
    names = []
    arrays = {}
    files = set(layers)
    tex = {}
    for k, stem in (
        ("rabbit", cube + "/Figure/Looks/RabbitMaterial/Albedo"),
        ("mat", world + "ProjectLooks/BlackMatPhoto/Photo"),
        ("table", world + "ProjectLooks/TablePhoto/Photo"),
    ):
        path = Path(stage.GetPrimAtPath(stem).GetAttribute("inputs:file").Get().resolvedPath)
        files.add(path)
        with Image.open(path) as img:
            tex[k] = np.array(img.convert("RGB"))
    for prim in Usd.PrimRange(stage.GetDefaultPrim(), Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        p = str(prim.GetPath())
        mesh = UsdGeom.Mesh(prim)
        if p.startswith(robot) and "/visuals/" in p:
            owner = p[len(robot) :].split("/")[0]
            name = "motor" if "sts3215" in p else "link"
            frame = robot + owner
        elif p == rabbit:
            owner, name, frame = "object", "rabbit", cube
        elif p == cube + "/Figure/collisions/convexHull":
            owner, name, frame = "object", "hull", cube
        elif p == world + "BlackMat":
            owner, name, frame = "world", "mat", None
        elif p == world + "counter_right_main_group/geometry_0":
            owner, name, frame = "world", "table", None
        else:
            continue
        matrix = np.array(xf.GetLocalToWorldTransform(prim))
        if frame is not None:
            matrix = matrix @ np.linalg.inv(
                np.array(xf.GetLocalToWorldTransform(stage.GetPrimAtPath(frame)))
            )
        pos = np.asarray(mesh.GetPointsAttr().Get()) @ matrix[:3, :3] + matrix[3, :3]
        if name == "hull":
            arrays["hull"] = pos
            continue
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
        flat = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), np.int32)
        if np.all(counts == 3):
            faces = flat.reshape(-1, 3)
        elif len(counts) == 1 and counts[0] == 4:
            faces = flat[[[0, 1, 2], [2, 3, 0]]]
        else:
            raise ValueError(f"Unexpected non-triangular mesh {p}")
        if name in tex:
            uv = np.asarray(prim.GetAttribute("primvars:st").Get(), np.float32)
            if uv.shape != (len(pos), 2):
                raise ValueError(f"Mismatched UVs {p}")
            normals = np.zeros_like(pos)
            if name == "rabbit":
                n = np.asarray(mesh.GetNormalsAttr().Get())
                normals = n @ np.linalg.inv(matrix[:3, :3]).T
                normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1.0e-8)
                arr = tex[name]
                iy = ((1 - uv[:, 1]) * len(arr)).astype(int).clip(0, len(arr) - 1)
                ix = (uv[:, 0] * arr.shape[1]).astype(int).clip(0, arr.shape[1] - 1)
                np.savez(
                    CACHE / "rabbit.npz", xyz=pos.astype("f"), idx=faces, rgb=arr[iy, ix], uv=uv
                )
            verts = np.c_[pos, uv, normals]
        else:
            # У печатных деталей USD каждая грань хранит свои вершины. Сварка
            # идентичных xyz сокращает число преобразований без изменения формы.
            pos, inv = np.unique(pos.astype("f"), axis=0, return_inverse=True)
            faces = inv.ravel()[faces]
            verts = np.c_[pos, np.zeros((len(pos), 5))]
        i = len(names)
        names.append((owner, name))
        arrays[f"v{i}"] = verts.astype(np.float32)
        arrays[f"f{i}"] = faces.astype(np.int32)
    goal = stage.GetPrimAtPath(target)
    mat = np.array(xf.GetLocalToWorldTransform(goal))
    half = float(UsdGeom.Cube(goal).GetSizeAttr().Get()) * 0.5
    p = np.array(
        [
            [x, y, z]
            for z in (-half, half)
            for x, y in ((-half, -half), (half, -half), (half, half), (-half, half))
        ]
    )
    pos = p @ mat[:3, :3] + [0.0, 0.0, mat[3, 2]]
    f = np.array(
        [
            [0, 1, 2],
            [2, 3, 0],
            [4, 5, 6],
            [6, 7, 4],
            [0, 1, 5],
            [0, 5, 4],
            [1, 2, 6],
            [1, 6, 5],
            [2, 3, 7],
            [2, 7, 6],
            [3, 0, 4],
            [3, 4, 7],
        ],
        np.int32,
    )
    idx = len(names)
    arrays[f"v{idx}"] = np.c_[pos, np.zeros((len(pos), 5))].astype("f")
    arrays[f"f{idx}"] = f
    names.append(("goal", "goal"))
    arrays["names"] = np.asarray(names)
    if len(arrays.get("hull", ())) != 46 or len(names) != 21:
        raise ValueError((names, arrays.get("hull", np.empty(0)).shape))
    for name, array in tex.items():
        # Mip level 2 for 640 x 480 matches the projected size of the rabbit.
        if name == "rabbit":
            array = np.array(Image.fromarray(array).resize((1024, 1024), Image.Resampling.LANCZOS))
        arrays[f"tex_{name}"] = array
    np.savez(CACHE / "scene.npz", **arrays)
    manifest = dict(
        schema=1,
        units="m",
        pose_order="xyz_wxyz",
        names=names,
        source={p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(files)},
        scene_sha256=digest(CACHE / "scene.npz"),
        meshes=[
            dict(owner=o, name=n, nverts=len(arrays[f"v{i}"]), ntris=len(arrays[f"f{i}"]))
            for i, (o, n) in enumerate(names)
        ],
    )
    (CACHE / "scene.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf8"
    )
    print(
        f"Saved {len(names)} visual meshes and {len(arrays['hull'])} collision points to {CACHE.relative_to(ROOT)}"
    )


if __name__ == "__main__":
    export()
