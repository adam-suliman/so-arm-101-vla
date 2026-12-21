"""Строит компактный шаблон лежащей Flora Rabbit по визуальной и коллизионной оболочкам USD."""

from hashlib import sha256
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.append(str(ROOT / ".cache/simv4-extra"))
os.environ.setdefault("PXR_WORK_THREAD_LIMIT", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import ConvexHull
from pxr import Usd, UsdGeom
from src.simv4_cases import REST_WXYZ


def extract():
    stage = Usd.Stage.Open(str(ROOT / "sim/workcell.usda"))
    xf = UsdGeom.XformCache()
    body = "/world/cube/cube"
    transform = np.linalg.inv(np.asarray(xf.GetLocalToWorldTransform(stage.GetPrimAtPath(body))).T)
    rest = Rotation.from_quat(np.roll(REST_WXYZ, -1))

    def mesh(path):
        prim = stage.GetPrimAtPath(body + "/Figure/" + path)
        vertices = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get())
        matrix = transform @ np.asarray(xf.GetLocalToWorldTransform(prim)).T
        return rest.apply(vertices @ matrix[:3, :3].T + matrix[:3, 3]) * 1000.0

    corners = mesh("collisions/convexHull")
    visual = mesh("mesh")
    visual[:, 2] -= corners[:, 2].min()
    corners[:, 2] -= corners[:, 2].min()
    # Вершины, на которых достигается максимум опорной функции. Нижняя часть
    # фигуры видна лишь сбоку, поэтому основное разрешение отдаём верхней.
    surface = visual[ConvexHull(visual).vertices]
    t = np.arange(300)
    azimuth = t * 2.3999632
    z = (t + 0.5) * 1.5 / len(t) - 0.5
    radius = np.sqrt(1.0 - z**2)
    directions = np.column_stack((radius * np.cos(azimuth), radius * np.sin(azimuth), z))
    hull = surface[np.unique(np.argmax(surface @ directions.T, axis=0))]
    assert corners.shape == (46, 3)
    assert 120 <= len(hull) < len(t)
    asset = ROOT / "sim/vendor/flora_rabbit/source/flora_rabbit_family.usd"
    return dict(
        asset_sha256=sha256(asset.read_bytes()).hexdigest(),
        rest_wxyz=REST_WXYZ,
        collision_mm=corners.round(5).tolist(),
        visual_mm=hull.round(5).tolist(),
    )


if __name__ == "__main__":
    path = ROOT / "experiments/rabbit-sim-v4-wrist/shape.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    data = extract()
    path.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n", "utf8")
    print(path, len(data["visual_mm"]))
