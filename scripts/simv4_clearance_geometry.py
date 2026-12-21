"""Read-only geometry, archived motion and nominal reach diagnostics. No PhysX service or policy."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys

from simv4_budget import ROOT

HERE = Path(__file__).resolve()
EXP = ROOT / "experiments/rabbit-sim-v4-clearance"
sys.path.insert(0, str(ROOT))
sys.path.append(str(ROOT / ".cache/simv4-extra"))
os.environ["PXR_WORK_THREAD_LIMIT"] = "1"
os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def mesh():
    # StagePopulationMask avoids materializing the whole scene or the texture assets.
    from pxr import Usd, UsdGeom
    import numpy as np

    path = "/World/Robot/shoulder"
    mask = Usd.StagePopulationMask()
    mask.Add(path)
    mask.Add("/World/Robot/joints/shoulder_pan")
    scene = Usd.Stage.OpenMasked(str(ROOT / "sim/so101_pick_place.usda"), mask)
    cache = UsdGeom.XformCache()
    chain = np.array(cache.GetLocalToWorldTransform(scene.GetPrimAtPath(path)))
    origin = chain[3, :3] * 1000
    assert chain[2, 2] < -0.99999
    origin[2] -= 720.0
    root = scene.GetPrimAtPath(path + "/collisions")
    bands = {}
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if prim.GetTypeName() != "Mesh":
            continue
        m = np.array(cache.GetLocalToWorldTransform(prim))
        points = np.asarray(prim.GetAttribute("points").Get())
        world = (points @ m[:3, :3] + m[3, :3]) * 1000
        world[:, 2] -= 720.0
        xy = world[:, :2] - origin[:2]
        r = np.linalg.norm(xy, axis=1)
        low = world[:, 2] < 40.0
        record = dict(
            vertices=len(points),
            low_z_mm=float(world[:, 2].min()),
            high_z_mm=float(world[:, 2].max()),
            radius_mm=float(r.max()),
        )
        if low.any():
            xy = xy[low]
            record["radius_below_40_mm"] = float(r[low].max())
            record["radial_x_limit_mm"] = origin[0] + float(r.max())
            pan = np.arange(-110.0, 110.001, 0.25)
            # With the world -Z pan axis, x' = cx + dx*cos(pan) + dy*sin(pan).
            xmax = np.array(
                [
                    origin[0] + np.max(xy[:, 0] * math.cos(a) + xy[:, 1] * math.sin(a))
                    for a in np.deg2rad(pan)
                ]
            )
            inside = pan[xmax > 60.0]
            record["near_overlap_pan_deg"] = (
                [float(inside.min()), float(inside.max())] if inside.size else []
            )
            record["x_by_pan_mm"] = {
                str(a): float(np.interp(a, pan, xmax))
                for a in (63.9, 46.5, 36.4, 19.6, 16.3, -4.4, -5.7, -31.1, -43.8)
            }
        bands[prim.GetParent().GetName()] = record
        del xy, points, world, r
    assert len(bands) == 3
    return dict(
        pivot_above_table_mm=origin.tolist(),
        approximation=root.GetAttribute("physics:approximation").Get(),
        parts=bands,
        asset=digest(ROOT / "sim/vendor/leisaac/assets/robots/so101_follower.usd"),
    )


def radial_distance(vertices, center):
    import numpy as np
    from scipy.spatial import ConvexHull

    xy = vertices[:, :2] - center
    poly = xy[ConvexHull(xy).vertices]
    d = np.roll(poly, -1, axis=0) - poly
    u = np.clip(-(poly * d).sum(axis=1) / (d * d).sum(axis=1), 0.0, 1.0)
    return float(np.linalg.norm(poly + d * u[:, None], axis=1).min())


def archives():
    import numpy as np
    import simv4_clearance_hits as h
    from src.simv4_cases import labels, vertices
    from src.simv4_features import PIVOT

    lookup = h.sources()
    scan, _ = h.scan_motion(h.stations())
    ref_key = next(
        k for k, v in lookup.items() if k.startswith("extreme_train") and v[0]["start"][0] > 0.25
    )
    _, template = h.archived(lookup[ref_key], scan)
    cases = []
    for key, source in lookup.items():
        initial, track = h.archived(source, scan)
        centers = labels(np.vstack((initial[6:13], track[:, 6:13])))[0]
        delta = np.linalg.norm(centers[1:] - centers[:1], axis=1) * 1000.0
        start = vertices(initial[6:13])[0]
        d = radial_distance(start, PIVOT) * 1000.0
        pan = np.abs(np.rad2deg(track[:, 0] - template[:, 0]))
        cases.append(
            dict(
                id=key,
                xy_mm=(centers[0] * 1000.0).tolist(),
                peak_mm=float(delta.max()),
                end_mm=float(delta[-1]),
                min_radius_mm=d,
                first_mm=int(np.argmax(delta > 1.0)) if np.any(delta > 1.0) else None,
                max_pan_error_deg=float(pan.max()),
                peak_jaw_N=float(track[:, 19:].max()),
            )
        )

    def stats(group):
        affected = [r for r in group if r["end_mm"] > 1.0]
        warning = [r for r in group if r["max_pan_error_deg"] > 0.01]
        return dict(
            total=len(group),
            end_gt1=len(affected),
            peak_gt1=sum(r["peak_mm"] > 1.0 for r in group),
            max_end_mm=max(r["end_mm"] for r in group),
            max_radius_affected_mm=max(r["min_radius_mm"] for r in affected),
            pan_warning=len(warning),
            warned_moved=sum(r["end_mm"] > 1.0 for r in warning),
            peak_jaw_affected_N=max(r["peak_jaw_N"] for r in affected),
        )

    groups = {
        "edge": [r for r in cases if r["id"].startswith("test_flush")],
        "extreme": [r for r in cases if r["id"].startswith("extreme_")],
    }
    assert len(groups["edge"]) == 96 and len(groups["extreme"]) == 1632
    return dict(
        template=ref_key,
        summary={k: stats(v) for k, v in groups.items()},
        moved=sorted([r for r in cases if r["end_mm"] > 1.0], key=lambda r: -r["end_mm"]),
        reference=digest(h.TEACHER / (ref_key + ".npz")),
    )


def reach():
    import numpy as np
    from scipy.spatial.transform import Rotation
    from src.simv4_cases import vertices, labels, REST_WXYZ
    from src.simv4_features import PIVOT, spatial
    from src.simv4_support import poses
    from simv4_teacher import anchors

    source = ROOT / "experiments/rabbit-sim-v4/local7.json"
    profile = dict(json.loads(source.read_bytes()), scale=0.0)
    modes = {"rest": np.asarray(REST_WXYZ), **{f"side{i}": v for i, v in enumerate(poses())}}
    phis = np.deg2rad(np.arange(0, 360.0, 0.5))
    supports = {}
    for key, mode in modes.items():
        attitude = Rotation.from_euler("z", phis) * Rotation.from_quat(np.roll(mode, -1))
        p = np.column_stack((np.zeros((len(phis), 3)), np.roll(attitude.as_quat(), 1, axis=1)))
        supports[key] = (np.ptp(vertices(p)[:, :, :2], axis=1) * 0.5, labels(p)[1])
    result = []
    for dx, dy in (
        (0.0, 0.0),
        (16.0, 0.0),
        (18.0, 0.0),
        (20.0, 0.0),
        (16.0, 20.7909),
        (18.0, 20.7909),
        (20.0, 20.7909),
    ):
        for sign in (-1, 1):
            outer = np.array([0.36, 0.21 * sign]) + np.array([dx, dy]) * 0.001
            square = outer - [0.04, sign * 0.04]
            unit = np.broadcast_to([0.21, 0.0], (len(phis), 2))
            goal = np.broadcast_to(square, (len(phis), 2))
            _, placement = anchors(spatial(unit, np.zeros_like(phis), goal), **profile)
            bodies = {}
            for key, (half, theta) in supports.items():
                xy = outer - half * [1.0, sign]
                features = spatial(xy, theta, unit)
                _, ok = anchors(features, **profile)
                distance = features[:, 0, 0] * 1000.0
                bodies[key] = dict(
                    trials=len(ok),
                    valid=int(ok.sum()),
                    max_mm=float(distance.max()),
                    min_mm=float(distance.min()),
                )
            result.append(
                dict(
                    dx_mm=dx,
                    dy_mm=dy,
                    sign=sign,
                    corner_mm=float(np.linalg.norm(outer - PIVOT) * 1000),
                    goal_mm=float(np.linalg.norm(square - PIVOT) * 1000),
                    nominal_placement=bool(placement.all()),
                    bodies=bodies,
                )
            )
    return dict(
        profile=digest(source), gravity_compensation=False, yaw_step_deg=0.5, corners=result
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("mesh", "archives", "reach"))
    args = parser.parse_args()
    if not __debug__:
        parser.error("Проверки обязательны")
    target = EXP / (args.method + ".json")
    data = {"mesh": mesh, "archives": archives, "reach": reach}[args.method]()
    data["source"] = digest(HERE)
    with target.open("x", encoding="utf8") as output:
        json.dump(data, output, indent=2, allow_nan=False)
    print(args.method, digest(target), data.get("summary", "ok"), flush=True)


if __name__ == "__main__":
    main()
