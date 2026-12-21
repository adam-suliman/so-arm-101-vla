"""Compose the project USD layers from the pinned LeIsaac assets."""

import json
import math
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, Vt


ROOT = Path(__file__).resolve().parents[1]
SIM = ROOT / "sim"
TABLE_ASSET = "./vendor/leisaac/assets/scenes/table_with_cube/scene.usd"
ROBOT_ASSET = "./vendor/leisaac/assets/robots/so101_follower.usd"
TABLE = "/world/counter_right_main_group"
TOY_BODY = "/world/cube/cube"
ROBOT = "/so101_new_calib"
LOOKS = "/world/ProjectLooks"
MAT_PHOTO = "./textures/black_mat_reference.jpg"
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")


def create_stage(name, default_path, reference=None):
    stage = Usd.Stage.CreateNew(str(SIM / name))
    root = UsdGeom.Xform.Define(stage, default_path).GetPrim()
    if reference:
        root.GetReferences().AddReference(reference)
    stage.SetDefaultPrim(root)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    return stage


def preview_material(stage, path, color, roughness):
    material = UsdShade.Material.Define(stage, path)
    surface = UsdShade.Shader.Define(stage, f"{path}/Surface")
    surface.CreateIdAttr("UsdPreviewSurface")
    surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    surface.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    surface.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
    return material, surface


def apply_table_photo(stage, mesh):
    points = mesh.GetPointsAttr().Get()
    x_min, x_max = min(p[0] for p in points), max(p[0] for p in points)
    y_min, y_max = min(p[1] for p in points), max(p[1] for p in points)
    # Use the central region of photo 2 by mapping UVs, preserving the source JPEG.
    uvs = [
        Gf.Vec2f(
            0.12 + 0.76 * (p[0] - x_min) / (x_max - x_min),
            0.22 + 0.56 * (p[1] - y_min) / (y_max - y_min),
        )
        for p in points
    ]
    st = UsdGeom.PrimvarsAPI(mesh).GetPrimvar("st")
    st.Set(Vt.Vec2fArray(uvs))
    bind_photo(stage, mesh, "TablePhoto", "./textures/table_reference.jpg", 0.65)


def bind_photo(stage, mesh, name, asset_path, roughness):
    path = f"{LOOKS}/{name}"
    material, surface = preview_material(stage, path, (0.5, 0.5, 0.5), roughness)
    reader = UsdShade.Shader.Define(stage, f"{path}/UV")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.String).Set("st")
    reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
    texture = UsdShade.Shader.Define(stage, f"{path}/Photo")
    texture.CreateIdAttr("UsdUVTexture")
    texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(asset_path))
    texture.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
        reader.ConnectableAPI(), "result"
    )
    texture.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    surface.GetInput("diffuseColor").ConnectToSource(texture.ConnectableAPI(), "rgb")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)


def build_mat(stage, config):
    """Draw the fabric above the existing tabletop contact surface."""
    cx, cy = config["mat_center_xy_m"]
    half_x, half_y = (length / 2 for length in config["mat_size_xy_m"])
    z = config["table_surface_z_m"] + 0.0002
    mat = UsdGeom.Mesh.Define(stage, "/world/BlackMat")
    mat.CreatePointsAttr(
        [
            (cx - half_x, cy - half_y, z),
            (cx + half_x, cy - half_y, z),
            (cx + half_x, cy + half_y, z),
            (cx - half_x, cy + half_y, z),
        ]
    )
    mat.CreateFaceVertexCountsAttr([4])
    mat.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    mat.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    # Use the clean upper part of the reference photo, outside the white paper square.
    uv = UsdGeom.PrimvarsAPI(mat).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex")
    corners = ((0.1, 0.557), (0.1, 0.985), (0.9, 0.985), (0.9, 0.557))
    uv.Set(Vt.Vec2fArray([Gf.Vec2f(*corner) for corner in corners]))
    bind_photo(stage, mat, "BlackMatPhoto", MAT_PHOTO, 0.95)


def box(stage, path, position, size, material):
    shape = UsdGeom.Cube.Define(stage, path)
    shape.CreateSizeAttr(1.0)
    shape.AddTranslateOp().Set(Gf.Vec3d(*position))
    shape.AddScaleOp().Set(Gf.Vec3f(*size))
    UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(material)
    return shape.GetPrim()


def build_workcell(config):
    stage = create_stage("workcell.usda", "/world", TABLE_ASSET)
    table = stage.GetPrimAtPath(TABLE)
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath(f"{TABLE}/geometry_0"))
    original = (
        UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default"])
        .ComputeWorldBound(table)
        .ComputeAlignedRange()
    )
    size = config["table_size_xyz_m"]
    scale = Gf.Vec3f(*(new / old for new, old in zip(size, original.GetSize())))
    center = Gf.Vec3d(*config["table_center_xy_m"], config["table_surface_z_m"] - size[2] / 2)
    offset = center - Gf.CompMult(Gf.Vec3d(scale), original.GetMidpoint())
    table.GetAttribute("xformOp:translate").Set(offset)
    table.GetAttribute("xformOp:scale").Set(scale)
    apply_table_photo(stage, mesh)
    build_mat(stage, config)

    # Preserve the LeIsaac rigid-body path while replacing its 30 mm cube shape.
    stage.GetPrimAtPath("/world/cube").GetAttribute("xformOp:translate").Set(
        Gf.Vec3d(*config["figure_center_xyz_m"])
    )
    for name in ("Collisions", "Visuals", "Sites"):
        stage.OverridePrim(f"{TOY_BODY}/{name}").SetActive(False)
    figure_size = config["figure_size_xyz_m"]
    if config.get("figure_asset"):
        asset_path = SIM / config["figure_asset"]
        asset_stage = Usd.Stage.Open(str(asset_path))
        source_root = asset_stage.GetDefaultPrim()
        bounds = (
            UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
            .ComputeWorldBound(source_root)
            .ComputeAlignedRange()
        )
        factor = config["figure_height_m"] / bounds.GetSize()[2]
        figure = UsdGeom.Xform.Define(stage, f"{TOY_BODY}/Figure")
        figure.GetPrim().GetReferences().AddReference("./" + config["figure_asset"])
        # The LeIsaac parent owns the rigid body. Avoid a nested rigid body from the supplied prop.
        figure.GetPrim().RemoveAPI(UsdPhysics.RigidBodyAPI)
        figure.GetPrim().RemoveAPI(UsdPhysics.MassAPI)
        figure.AddTranslateOp().Set(-bounds.GetMidpoint() * factor)
        figure.AddScaleOp().Set(Gf.Vec3f(factor))
        figure_size = tuple(bounds.GetSize() * factor)
        toy = stage.GetPrimAtPath(f"{TOY_BODY}/Figure/collisions/convexHull")
        if not toy or not toy.HasAPI(UsdPhysics.CollisionAPI):
            raise ValueError("Rabbit asset must provide its convex-hull collision mesh.")
    else:
        toy_color, _ = preview_material(stage, f"{LOOKS}/Figure", (0.8, 0.04, 0.03), 0.55)
        toy = box(stage, f"{TOY_BODY}/Figure", (0, 0, 0), figure_size, toy_color)
        UsdPhysics.CollisionAPI.Apply(toy)

    mass = config["figure_mass_kg"]
    body_mass = UsdPhysics.MassAPI(stage.GetPrimAtPath(TOY_BODY))
    body_mass.CreateMassAttr(mass)
    body_mass.CreateCenterOfMassAttr(Gf.Vec3f(0))
    x, y, z = figure_size
    body_mass.CreateDiagonalInertiaAttr(
        Gf.Vec3f(*(mass * moment / 12 for moment in (y * y + z * z, x * x + z * z, x * x + y * y)))
    )
    body_mass.CreatePrincipalAxesAttr(Gf.Quatf(1))

    contact = UsdShade.Material.Define(stage, f"{LOOKS}/Contact")
    physics = UsdPhysics.MaterialAPI.Apply(contact.GetPrim())
    physics.CreateStaticFrictionAttr(1.2)
    physics.CreateDynamicFrictionAttr(1.0)
    for prim in (mesh.GetPrim(), toy):
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(contact, materialPurpose="physics")

    target_color, _ = preview_material(stage, f"{LOOKS}/Target", (0.9, 0.9, 0.9), 0.9)
    box(
        stage,
        "/world/TargetZone",
        (*config["goal_center_xy_m"], config["table_surface_z_m"] + 0.00045),
        (*config["goal_size_xy_m"], 0.0003),
        target_color,
    )
    stage.GetRootLayer().Save()


def build_robot():
    stage = create_stage("robot.usda", ROBOT, ROBOT_ASSET)
    plastic = UsdShade.Shader(stage.GetPrimAtPath(f"{ROBOT}/Looks/material_a_3d_printed/Shader"))
    plastic.GetInput("diffuse_color_constant").Set(Gf.Vec3f(1))
    stage.GetRootLayer().Save()


def build_standalone(config):
    stage = create_stage("so101_pick_place.usda", "/World")
    scene = UsdGeom.Xform.Define(stage, "/World/Workcell")
    scene.GetPrim().GetReferences().AddReference("./workcell.usda")
    robot = UsdGeom.Xform.Define(stage, "/World/Robot")
    robot.GetPrim().GetReferences().AddReference("./robot.usda")
    half_yaw = math.radians(config["robot_yaw_deg"]) / 2
    robot.GetPrim().GetAttribute("xformOp:translate").Set(Gf.Vec3d(*config["robot_base_xyz_m"]))
    robot.GetPrim().GetAttribute("xformOp:orient").Set(
        Gf.Quatd(math.cos(half_yaw), 0, 0, math.sin(half_yaw))
    )

    base = stage.GetPrimAtPath("/World/Robot/base")
    frame = UsdGeom.XformCache().GetLocalToWorldTransform(base)
    fix = UsdPhysics.FixedJoint.Define(stage, "/World/Robot/base/WorldFixedJoint")
    fix.CreateBody1Rel().SetTargets([base.GetPath()])
    fix.CreateLocalPos0Attr(Gf.Vec3f(frame.ExtractTranslation()))
    fix.CreateLocalRot0Attr(Gf.Quatf(frame.ExtractRotationQuat()))
    fix.CreateLocalPos1Attr(Gf.Vec3f(0))
    fix.CreateLocalRot1Attr(Gf.Quatf(1))
    physics = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    physics.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    physics.CreateGravityMagnitudeAttr(9.81)
    physics.GetPrim().SetMetadata("apiSchemas", Sdf.TokenListOp.CreateExplicit(["PhysxSceneAPI"]))
    physics.GetPrim().CreateAttribute("physxScene:timeStepsPerSecond", Sdf.ValueTypeNames.UInt).Set(
        config["physics_hz"]
    )
    light = UsdLux.DomeLight.Define(stage, "/World/Light")
    light.CreateIntensityAttr(1000.0)

    camera = UsdGeom.Camera.Define(stage, "/World/TopCamera")
    eye, target = (Gf.Vec3d(*config[key]) for key in ("camera_eye_xyz_m", "camera_look_at_xyz_m"))
    direction = target - eye
    if direction.GetLength() < 1e-9:
        raise ValueError("Camera eye and look-at must differ.")
    up = Gf.Vec3d(0, 0, 1) if math.hypot(direction[0], direction[1]) > 1e-9 else Gf.Vec3d(0, 1, 0)
    camera.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(eye, target, up).GetInverse())
    width, height = config["camera_resolution"]
    aperture = 20.955
    camera.CreateHorizontalApertureAttr(aperture)
    camera.CreateVerticalApertureAttr(aperture * height / width)
    camera.CreateFocalLengthAttr(
        aperture / (2 * math.tan(math.radians(config["camera_horizontal_fov_deg"]) / 2))
    )
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.01, 10.0))
    stage.GetRootLayer().customLayerData = {
        "cameraSettings": {"boundCamera": "/World/TopCamera"},
        "taskInstruction": config["task_instruction"],
    }
    stage.SetTimeCodesPerSecond(config["control_hz"])
    stage.GetRootLayer().Save()
    return stage


def main():
    for path in (
        SIM / TABLE_ASSET,
        SIM / ROBOT_ASSET,
        SIM / "textures/table_reference.jpg",
        SIM / MAT_PHOTO,
    ):
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {path}. Run scripts/fetch_leisaac_assets.py for upstream files."
            )
    config = json.loads((ROOT / "configs/sim_workcell.json").read_text(encoding="utf-8"))
    build_workcell(config)
    build_robot()
    stage = build_standalone(config)
    joint_names = tuple(
        p.GetName()
        for p in stage.GetPrimAtPath("/World/Robot/joints").GetChildren()
        if p.IsA(UsdPhysics.RevoluteJoint)
    )
    if joint_names != JOINTS:
        raise ValueError(f"Unexpected SO-101 articulation: {joint_names}")
    print(f"Composed {stage.GetRootLayer().realPath} with six SO-101 joints")


if __name__ == "__main__":
    main()
