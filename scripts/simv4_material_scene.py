"""Сессионные материалы только на физической оболочке фигурки. На диске USD не редактируются."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import hashlib
import json
import math
import os
import sys

from simv4_budget import ROOT

# Для CPU-проверки доступен отдельный USD. В Kit использовать только его собственный pxr.
if "--kit" not in sys.argv:
    sys.path.append(str(ROOT / ".cache/simv4-extra"))

BASE = ROOT / "experiments/rabbit-sim-v4-material"
PLAN = BASE / "protocol.json"
SCENE = ROOT / "sim/so101_pick_place.usda"
BODY = "/World/Workcell/cube/cube"
SHELL = BODY + "/Figure/collisions/convexHull"
TABLE = "/World/Workcell/counter_right_main_group/geometry_0"
SHARED = "/World/Workcell/ProjectLooks/Contact"
VARIANT = "/World/Workcell/ProjectLooks/StudyFigure"
PADS = [f"/World/Robot/{k}/collisions" for k in ("gripper", "jaw")]
SOURCE = {
    "sim/so101_pick_place.usda",
    "sim/workcell.usda",
    "sim/robot.usda",
    "sim/vendor/leisaac/assets/robots/so101_follower.usd",
    "sim/vendor/leisaac/assets/scenes/table_with_cube/scene.usd",
    "sim/vendor/leisaac/assets/scenes/table_with_cube/cube/cube.usd",
    "sim/vendor/flora_rabbit/source/flora_rabbit_family.usd",
}


def digest(file):
    with Path(file).open("rb") as stream:
        # Python 3.11+ обеих сред.
        return hashlib.file_digest(stream, "sha256").hexdigest()


def asset_hashes():
    return {k: digest(ROOT / k) for k in sorted(SOURCE)}


def plan():
    return json.loads(PLAN.read_bytes())


def target(profile):
    spec = plan()
    mass, mu = spec["profiles"][profile]
    ref = spec["nominal"]
    return dict(
        mass_kg=mass * ref["mass_kg"],
        inertia=[x * mass for x in ref["inertia_kg_m2"]],
        material=[mu * ref["static"], mu * ref["dynamic"], ref["restitution"]],
        binding=SHARED if mu == 1.0 else VARIANT,
    )


def near(a, b, *, rtol=1.0e-5, atol=1.0e-10):
    if not math.isclose(float(a), float(b), rel_tol=rtol, abs_tol=atol):
        raise AssertionError((a, b))


def vector(a, b, **tol):
    for x, y in zip(a, b, strict=True):
        near(x, y, **tol)


def read_material(s, collider):
    """Разрешённая привязка с назначением physics. Числа из графического шейдера не используются."""
    from pxr import UsdPhysics, UsdShade

    shape = s.GetPrimAtPath(collider)
    assert shape and shape.HasAPI(UsdPhysics.CollisionAPI)
    assert shape.GetAttribute("physics:collisionEnabled").Get()
    mat, rel = UsdShade.MaterialBindingAPI(shape).ComputeBoundMaterial("physics")
    out = dict(
        path=collider,
        approximation=shape.GetAttribute("physics:approximation").Get(),
        material=None,
        properties=None,
    )
    if mat and mat.GetPrim().HasAPI(UsdPhysics.MaterialAPI):
        material = mat.GetPrim()
        out.update(
            material=str(mat.GetPath()),
            binding=str(rel.GetPath()),
            properties=[
                float(material.GetAttribute("physics:" + name).Get())
                for name in ("staticFriction", "dynamicFriction", "restitution")
            ],
        )
        mode = material.GetAttribute("physxMaterial:frictionCombineMode")
        if mode and mode.HasAuthoredValueOpinion():
            out.update(combine=str(mode.Get()))
    return out


def describe(s):
    from pxr import Usd, UsdPhysics, UsdGeom

    body = s.GetPrimAtPath(BODY)
    assert body and body.HasAPI(UsdPhysics.RigidBodyAPI) and body.HasAPI(UsdPhysics.MassAPI)
    assert UsdGeom.GetStageMetersPerUnit(s) == UsdPhysics.GetStageKilogramsPerUnit(s) == 1.0
    assert s.GetEditTarget().GetLayer() == s.GetSessionLayer() and s.GetSessionLayer().anonymous
    # Если в проекте появятся другие физические части, это должен быть новый протокол.
    colliders = [str(p.GetPath()) for p in Usd.PrimRange(body) if p.HasAPI(UsdPhysics.CollisionAPI)]
    assert colliders == [SHELL], colliders
    for k in ("BlackMat", "TargetZone"):
        prim = s.GetPrimAtPath("/World/Workcell/" + k)
        assert prim and not prim.HasAPI(UsdPhysics.CollisionAPI)
    layers = []
    for layer in s.GetUsedLayers():
        if layer.anonymous:
            continue
        path = Path(layer.realPath).resolve()
        if (ROOT / "sim").resolve() in path.parents:
            assert not layer.dirty, str(path)
            layers.append(path.relative_to(ROOT).as_posix())
    assert set(layers) == SOURCE, layers
    p = body.GetAttribute("physics:principalAxes").Get()
    return dict(
        layers=sorted(layers),
        kg_per_unit=1.0,
        m_per_unit=1.0,
        mass_kg=float(body.GetAttribute("physics:mass").Get()),
        inherited_density=float(body.GetAttribute("physics:density").Get()),
        inertia=list(body.GetAttribute("physics:diagonalInertia").Get()),
        com=list(body.GetAttribute("physics:centerOfMass").Get()),
        principal_wxyz=[p.GetReal(), *p.GetImaginary()],
        shell=read_material(s, SHELL),
        table=read_material(s, TABLE),
        hands=[read_material(s, path) for path in PADS],
    )


def check_description(d, profile):
    ref = target("baseline")
    expected = target(profile)
    near(d["mass_kg"], expected["mass_kg"])
    vector(d["inertia"], expected["inertia"])
    vector(d["com"], [0.0] * 3)
    vector(d["principal_wxyz"], [1.0, 0.0, 0.0, 0.0])
    for item, expect in ((d["table"], ref), (d["shell"], expected)):
        assert item["approximation"] == "convexHull" and item["material"] == expect["binding"], item
        assert item["binding"] == item["path"] + ".material:binding:physics"
        assert item.get("combine", "average") == "average"
        vector(item["properties"], expect["material"])
    for pad in d["hands"]:
        assert pad["approximation"] == "convexDecomposition" and pad["material"] is None, pad
    assert (
        [p["path"] for p in d["hands"]] == PADS
        and d["shell"]["path"] == SHELL
        and d["table"]["path"] == TABLE
    )


def required(ok):
    if not ok:
        raise RuntimeError("Не удалось создать переопределение USD в session layer")


def apply(s, profile):
    """При baseline ни одно USD-значение не переопределяется."""
    from pxr import Gf, UsdPhysics, UsdShade

    assert s.GetSessionLayer().anonymous and s.GetEditTarget().GetLayer() == s.GetSessionLayer()
    before = describe(s)
    check_description(before, "baseline")
    spec = target(profile)
    body = s.GetPrimAtPath(BODY)
    if plan()["profiles"][profile][0] != 1.0:
        required(body.GetAttribute("physics:mass").Set(spec["mass_kg"]))
        required(body.GetAttribute("physics:diagonalInertia").Set(Gf.Vec3f(*spec["inertia"])))
    if spec["binding"] != SHARED:
        assert not s.GetPrimAtPath(VARIANT)
        material = UsdShade.Material.Define(s, VARIANT)
        api = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        ms, md, rest = spec["material"]
        required(api.CreateStaticFrictionAttr().Set(ms))
        required(api.CreateDynamicFrictionAttr().Set(md))
        required(api.CreateRestitutionAttr().Set(rest))
        rel = s.GetPrimAtPath(SHELL).GetRelationship("material:binding:physics")
        required(rel and rel.SetTargets([material.GetPath()]))
    after = describe(s)
    check_description(after, profile)
    for key in ("table", "hands", "com", "principal_wxyz", "layers", "inherited_density"):
        assert before[key] == after[key]
    assert s.GetSessionLayer().empty == (profile == "baseline")
    return after


@contextmanager
def in_memory(profile):
    """Подготовить до attach_stage. Sim открывает точно этот объект по прежнему пути."""
    from pxr import Usd

    if not __debug__:
        raise RuntimeError("Проверки должны быть включены")
    source = asset_hashes()
    with Usd.StageCacheContext(Usd.BlockStageCaches):
        stage = Usd.Stage.Open(str(SCENE))
        stage.SetEditTarget(stage.GetSessionLayer())
        assert stage.GetSessionLayer().empty
        record = apply(stage, profile)
        cache = Usd.StageCache()
        cache.Insert(stage)
        with Usd.StageCacheContext(cache):
            assert Usd.Stage.Open(str(SCENE)) == stage
            try:
                yield stage, record
            finally:
                assert not stage.GetRootLayer().dirty and asset_hashes() == source
                assert describe(stage) == record


def snapshot(sim):
    """Считать *из решателя* параметры объекта и всех коллизионных форм руки после attach."""
    import numpy as np

    body = sim.obj
    assert body.count == 1 and body.max_shapes == 1
    out = dict(
        mass_kg=float(body.get_masses()[0, 0]),
        inverse_kg=float(body.get_inv_masses()[0, 0]),
        inertia_3x3=body.get_inertias()[0].reshape(3, 3).tolist(),
        com_xyzw=body.get_coms()[0].tolist(),
        material=body.get_material_properties()[0, 0].tolist(),
        contact_offset_m=float(body.get_contact_offsets()[0, 0]),
        rest_offset_m=float(body.get_rest_offsets()[0, 0]),
        arm_materials=sim.arm.get_material_properties()[0].tolist(),
        arm_shape_count=int(sim.arm.max_shapes),
        arm_links=list(sim.arm.shared_metatype.link_names),
        sensor_count=int(sim.contact.sensor_count),
        filter_count=int(sim.contact.filter_count),
    )
    assert np.isfinite(out["arm_materials"]).all()
    return out


def check_snapshot(data, profile):
    expected = target(profile)
    near(data["mass_kg"], expected["mass_kg"])
    near(data["inverse_kg"], 1.0 / expected["mass_kg"])
    for i, row in enumerate(data["inertia_3x3"]):
        vector(row, [v if i == j else 0.0 for j, v in enumerate(expected["inertia"])], atol=5.0e-10)
    assert len(data["inertia_3x3"]) == 3
    vector(data["material"], expected["material"])
    vector(data["com_xyzw"][:6], [0.0] * 6, atol=5.0e-6)
    near(abs(data["com_xyzw"][6]), 1.0)
    assert data["contact_offset_m"] > data["rest_offset_m"]
    assert data["sensor_count"] == 1 and data["filter_count"] == 2
    assert {"jaw", "gripper"} <= set(data["arm_links"])
    assert data["arm_shape_count"] == len(data["arm_materials"]) > 1
    assert all(
        len(p) == 3 and all(math.isfinite(f) and f >= 0.0 for f in p) for p in data["arm_materials"]
    )


def witness(sim):
    """Мини-пробы только после эпизодов или в --probe. Одно тело, никаких запросов модели."""
    import numpy as np
    from src.simv4_cases import reset_pose
    from src.simv4_wrist import stations

    pose = reset_pose(dict(start=[0.200, 0.000], yaw=0.0))
    home = stations()[0]

    def measure(n):
        records = []
        for _ in range(n):
            sim.sim.simulate(1 / 120.0, sim.time)
            sim.sim.fetch_results()
            sim.time += 1 / 120.0
            records.append(np.r_[sim.obj.get_transforms()[0], sim.obj.get_velocities()[0]])
        return np.stack(records)

    sim.reset(pose, home, [0.29, 0.1])
    free = pose.copy()
    free[2] += 0.070
    sim.obj.set_transforms(np.asarray([free[[0, 1, 2, 4, 5, 6, 3]]], np.float32), sim.idx)
    sim.obj.set_velocities(np.zeros((1, 6), np.float32), sim.idx)
    force = np.array([[0.48, 0.0, 0.0]], np.float32)
    sim.obj.apply_forces(force, sim.idx, True)
    response = measure(1)
    sim.reset(pose, home, [0.29, 0.1])
    # Одинаковая стартовая скорость вдоль основания при контакте с поверхностью.
    origin = sim.obj.get_transforms()[0].copy()
    sim.obj.set_velocities(np.array([[0.40, 0.0, 0.0, 0.0, 0.0, 0.0]], np.float32), sim.idx)
    slide = measure(45)
    return dict(free=response, slide_origin=origin, slide=slide)


def witness_summary(data, profile):
    import numpy as np

    free, origin, slide = (data[k] for k in ("free", "slide_origin", "slide"))
    assert free.shape == (1, 13) and origin.shape == (7,) and slide.shape == (45, 13)
    assert all(np.isfinite(v).all() for v in (free, origin, slide))
    # В воздухе F·dt/m, допуск на затухание и одиночную точность.
    expected = 0.48 / 120.0 / target(profile)["mass_kg"]
    vx = float(free[0, 7])
    near(vx, expected, rtol=0.015)
    near(free[0, 9], -9.81 / 120.0, rtol=0.015)
    return dict(
        free_vx_m_s=vx,
        ideal_vx_m_s=expected,
        slide_vx_1_m_s=float(slide[0, 7]),
        slide_mm=float((slide[-1, 0] - origin[0]) * 1000.0),
        slide_max_mm=float((slide[:, 0].max() - origin[0]) * 1000.0),
    )


def inspect():
    """Проверка слоёв через usd-core без PhysX, Kit, GPU, модели или соединения."""
    from pxr import Usd

    source = asset_hashes()
    initial = Usd.Stage.Open(str(SCENE))
    initial.SetEditTarget(initial.GetSessionLayer())
    baseline = describe(initial)
    check_description(baseline, "baseline")
    summary = {}
    for group in plan()["profiles"]:
        with in_memory(group) as (s, record):
            assert s != initial and describe(initial) == baseline
            summary[group] = dict(
                mass_kg=record["mass_kg"],
                inertia=record["inertia"],
                shell=record["shell"]["properties"],
                table=record["table"]["properties"],
                session_empty=s.GetSessionLayer().empty,
            )
    assert describe(initial) == baseline and asset_hashes() == source
    return dict(
        usd_version=list(Usd.GetVersion()), assets=source, nominal=baseline, profiles=summary
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Включите assert")
    os.environ.update(PXR_WORK_THREAD_LIMIT="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    print(json.dumps(inspect(), indent=2, allow_nan=False))
