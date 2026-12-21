"""Passive robot/rabbit impulses in PhysX and one noncolliding mat mesh shared with RGB."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import sys

from simv4_budget import ROOT, OUT, check, kit

sys.path.insert(0, str(ROOT))
if "--kit" not in sys.argv:
    sys.path.append(str(ROOT / ".cache/simv4-extra"))

import numpy as np
from src.simv4_cases import CELL, HZ, SETUP, TABLE, labels, reset_pose
from src.simv4_manifest import digest

HERE = Path(__file__).resolve()
OBJECT = "/World/Workcell/cube/cube"
ROBOT = "/World/Robot/"
MAT = "/World/Workcell/BlackMat"
LINKS = ("base", "shoulder", "upper_arm", "lower_arm", "wrist", "gripper", "jaw")
LAYOUTS = {"original": (0.0, 0.0), "shifted": (0.020, 0.0207909)}
COLUMNS = (
    "substep",
    "link",
    "points",
    "active",
    "sum_norm_Ns",
    "peak_Ns",
    "min_separation_m",
    "peak_x_m",
    "peak_y_m",
    "peak_z_m",
)
EPS = 1.0e-7
RESET = HZ * 4


def cell_for(layout):
    return dict(
        CELL, mat_center_xy_m=(np.asarray(CELL["mat_center_xy_m"]) + LAYOUTS[layout]).tolist()
    )


def mat_points(layout):
    x, y = CELL["mat_center_xy_m"]
    u, v = np.array(CELL["mat_size_xy_m"]) / 2
    points = np.array([[x - u, y - v], [x + u, y - v], [x + u, y + v], [x - u, y + v]], np.float32)
    xy = (points.astype(np.float64) + LAYOUTS[layout]).astype(np.float32)
    return np.column_stack((xy, np.full(4, TABLE + 0.0002, np.float32)))


def apply_layout(sim, layout):
    """Change the four visual vertices only in the USD session layer, before the first reset."""
    from pxr import Gf, UsdPhysics

    assert sim.scene.GetEditTarget().GetLayer() == sim.scene.GetSessionLayer()
    prim = sim.scene.GetPrimAtPath(MAT)
    assert prim.GetTypeName() == "Mesh" and not prim.HasAPI(UsdPhysics.CollisionAPI)
    attr = prim.GetAttribute("points")
    np.testing.assert_array_equal(np.asarray(attr.Get()), mat_points("original"))
    if layout != "original":
        attr.Set([Gf.Vec3f(*map(float, point)) for point in mat_points(layout)])
    np.testing.assert_array_equal(np.asarray(attr.Get()), mat_points(layout))
    return np.asarray(attr.Get()).copy()


def renderer(layout):
    """A private renderer with the same vertices as the USD session. Camera stays in robot space."""
    from so101_kinematics import SO101Kinematics
    from src.simv4_render import Renderer

    cam = Renderer(SO101Kinematics(), SETUP, cache_views=0, fast=True)
    [mat] = [v for owner, name, v, *_ in cam._meshes if (owner, name) == ("world", "mat")]
    initial = mat_points("original")
    order = [int(np.argmin(np.linalg.norm(initial - v, axis=1))) for v in mat[:, :3]]
    assert sorted(order) == list(range(4)) and not cam._backgrounds
    np.testing.assert_array_equal(mat[:, :3], initial[order])
    mat[:, :3] = mat_points(layout)[order]
    [wrist] = [v for owner, name, v, *_ in cam._wrist_meshes if (owner, name) == ("world", "mat")]
    np.testing.assert_array_equal(wrist[:, :3], mat_points(layout)[order])
    return cam


class Contacts:
    """Read-only contact listener. Time zero is the first 120 Hz substep after reset."""

    def __init__(self, sim):
        from pxr import PhysicsSchemaTools

        self.sim = sim
        self.path = PhysicsSchemaTools.intToSdfPath
        self.origin = None
        self.error = None
        self.samples = []
        self.sub = sim.sim.subscribe_contact_report_events(self._receive)

    def begin(self):
        assert self.origin is None
        self.samples.clear()
        self.origin = self.sim.time + RESET / 120.0

    def _receive(self, headers, data):
        if self.origin is None or self.error:
            return
        try:
            for h in headers:
                if not h.num_contact_data:
                    continue
                a, b = str(self.path(h.actor0)), str(self.path(h.actor1))
                if a != OBJECT and b != OBJECT:
                    continue
                other = a if b == OBJECT else b
                if not other.startswith(ROBOT):
                    continue
                link = LINKS.index(other[len(ROBOT) :])
                k = round((self.sim.time - self.origin) * 120.0)
                total, peak, minimum, active = 0.0, -1.0, math.inf, 0
                for j in range(h.contact_data_offset, h.contact_data_offset + h.num_contact_data):
                    hit = data[j]
                    v = hit.impulse
                    norm = math.sqrt(float(v[0]) ** 2 + float(v[1]) ** 2 + float(v[2]) ** 2)
                    active += int(norm > EPS)
                    total += norm
                    minimum = min(minimum, float(hit.separation))
                    if norm > peak:
                        peak = norm
                        p = tuple(float(hit.position[i]) for i in range(3))
                self.samples.append(
                    (k, link, int(h.num_contact_data), active, total, peak, minimum, *p)
                )
        except Exception as err:
            self.error = repr(err)

    def end(self, ticks):
        if self.error:
            raise RuntimeError(self.error)
        assert round((self.sim.time - self.origin) * 120.0) == ticks * 4
        self.origin = None
        array = np.asarray(self.samples, np.float64).reshape(-1, len(COLUMNS))
        assert np.isfinite(array).all()
        assert ((array[:, 0] >= -RESET) & (array[:, 0] < 4 * ticks)).all()
        return array

    def close(self):
        self.origin = None
        self.sub = None


def contact_info(data, begin, end):
    part = data[(data[:, 0] >= 4 * begin) & (data[:, 0] < 4 * end)]
    active = part[part[:, 3] > 0]
    table = {}
    for i, name in enumerate(LINKS):
        x = active[active[:, 1] == i]
        if len(x):
            table[name] = dict(
                first_tick=int(x[:, 0].min() // 4),
                last_tick=int(x[:, 0].max() // 4),
                active_substeps=int(len(np.unique(x[:, 0]))),
                peak_Ns=float(x[:, 5].max()),
                sum_norm_Ns=float(x[:, 4].sum()),
            )
    return dict(points=int(part[:, 2].sum()), active=int(part[:, 3].sum()), links=table)


def displacement(initial, track):
    pose = np.vstack((initial[6:13], track[:, 6:13]))
    xy, _ = labels(pose)
    distance = np.linalg.norm(xy[1:] - xy[:1], axis=1) * 1000.0
    return dict(
        start_xy=xy[0].tolist(),
        final_xy=xy[-1].tolist(),
        peak_mm=float(distance.max()),
        end_mm=float(distance[-1]),
        first_mm=int(np.argmax(distance > 1.0)) if np.any(distance > 1.0) else None,
    )


def probe(sim, folder, args):
    from simv4_clearance_hits import DEFAULT, archived, sources, stations, scan_motion

    lookup = sources()
    mesh = apply_layout(sim, args.layout)
    scan, _ = scan_motion(stations())
    log = Contacts(sim)
    rows = []
    try:
        for key in DEFAULT:
            item, _, _ = lookup[key]
            reset, ref = archived(lookup[key], scan)
            offset = LAYOUTS[args.layout]
            case = dict(
                item,
                start=(np.asarray(item["start"]) + offset).tolist(),
                goal=(np.asarray(item["goal"]) + offset).tolist(),
            )
            log.begin()
            initial = sim.reset(reset_pose(case), stations()[0], case["goal"])
            obs = sim.step(scan)
            hits = log.end(len(scan))
            row = dict(
                id=key,
                contact=contact_info(hits, 0, len(scan)),
                shift=displacement(initial, obs),
                exact=(initial.tobytes() == reset.tobytes() and obs.tobytes() == ref.tobytes())
                if args.layout == "original"
                else None,
            )
            print(
                "PROBE",
                key,
                row["exact"],
                round(row["shift"]["end_mm"], 3),
                row["contact"]["links"],
                flush=True,
            )
            rows.append(row)
    finally:
        log.close()
    data = dict(
        script=digest(HERE),
        debug=args.debug,
        layout=args.layout,
        mesh=mesh.tolist(),
        rows=rows,
        links=LINKS,
        columns=COLUMNS,
        eps_Ns=EPS,
    )
    with (folder / "report.json").open("x", encoding="utf8") as f:
        json.dump(data, f, indent=2, allow_nan=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kit", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--name", default="probe")
    parser.add_argument("--layout", choices=LAYOUTS, default="original")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    if not __debug__ or not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,32}", args.name):
        parser.error("Expected a short unique name with all checks enabled")
    folder = OUT / ("tempo-clearance-" + args.name)
    if folder.exists():
        raise FileExistsError(folder)
    if not args.kit:
        check(3250, 0, 180, commit=2770)
        code = kit(HERE, sys.argv[1:])
        if code or not (folder / "report.json").is_file():
            raise RuntimeError("Probe failed")
        return
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "-1"
    from simv4_physx import Sim, boot

    app = boot()
    try:
        sim = Sim(debug=args.debug)
        try:
            folder.mkdir()
            probe(sim, folder, args)
        finally:
            sim.close()
    finally:
        app.shutdown()


if __name__ == "__main__":
    main()
