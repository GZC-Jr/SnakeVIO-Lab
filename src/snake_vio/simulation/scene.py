"""Local procedural USD geometry; all imports happen after SimulationApp startup."""
import numpy as np


def add_room(stage, config):
    from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade
    def material(name, color):
        mat = UsdShade.Material.Define(stage, f"/World/Looks/{name}")
        shader = UsdShade.Shader.Define(stage, f"/World/Looks/{name}/Shader")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.8)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        return mat
    def box(name, position, scale, mat):
        cube = UsdGeom.Cube.Define(stage, f"/World/Room/{name}")
        cube.CreateSizeAttr(1.)
        cube.AddTranslateOp().Set(Gf.Vec3d(*position))
        cube.AddScaleOp().Set(Gf.Vec3f(*scale))
        UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(mat)
    dark = material("dark", [.035, .05, .065])
    light = material("light", [.82, .76, .6])
    floor = material("floor", [.25, .3, .35])
    box("Floor", [0., 0., -.05], config["floor_size_m"], floor)
    tile = config["checker_tile_m"]
    ny = round(config["checker_y_extent_m"] / tile)
    nz = round(config["checker_z_extent_m"] / tile)
    for iy in range(ny):
        for iz in range(nz):
            box(f"Tile_{iy}_{iz}", [config["wall_x_m"], (iy-ny/2+.5)*tile, (iz+.5)*tile],
                [.02, tile, tile], dark if (iy+iz) % 2 else light)
    for i, obj in enumerate(config["cubes"]):
        box(f"Object_{i}", obj["position"], obj["scale"], material(f"color_{i}", obj["color"]))
    dome = UsdLux.DomeLight.Define(stage, "/World/Dome")
    dome.CreateIntensityAttr(float(config["dome_intensity"]))


def load_robot(stage, config):
    from pxr import Gf, UsdGeom, UsdPhysics
    from snake_vio.common.io import CODE
    path = config["prim_path"]
    robot = UsdGeom.Xform.Define(stage, path)
    robot.GetPrim().GetReferences().AddReference(str(CODE / config["asset"]))
    robot.AddTranslateOp(opSuffix="placement").Set(Gf.Vec3d(*config["world_translation_m"]))
    base = stage.GetPrimAtPath(path + "/" + config["base_relative"])
    head = stage.GetPrimAtPath(path + "/" + config["head_relative"])
    if not head.HasAPI(UsdPhysics.RigidBodyAPI) or not base.HasAPI(UsdPhysics.RigidBodyAPI):
        raise ValueError("Audited head/base is not a runtime rigid body")
    for relative, values in config["mass_override"].items():
        mass = UsdPhysics.MassAPI.Apply(stage.GetPrimAtPath(path + "/" + relative))
        mass.CreateMassAttr(float(values["mass_kg"]))
        mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*values["diagonal_inertia_kg_m2"]))
    anchor = UsdPhysics.FixedJoint.Define(stage, "/World/BaseAnchor")
    anchor.CreateBody1Rel().SetTargets([base.GetPath()])
    transform = UsdGeom.Xformable(base).ComputeLocalToWorldTransform(0)
    anchor.CreateLocalPos0Attr(Gf.Vec3f(*transform.ExtractTranslation()))
    anchor.CreateLocalRot0Attr(Gf.Quatf(transform.ExtractRotationQuat()))
    anchor.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
    anchor.CreateLocalRot1Attr(Gf.Quatf(1, 0, 0, 0))
    names = []
    body_paths = []
    limits = {}
    for prim in stage.Traverse():
        if not str(prim.GetPath()).startswith(path + "/"):
            continue
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            body_paths.append(str(prim.GetPath()))
        if prim.IsA(UsdPhysics.RevoluteJoint):
            names.append(prim.GetName())
            joint = UsdPhysics.RevoluteJoint(prim)
            limits[prim.GetName()] = np.deg2rad([joint.GetLowerLimitAttr().Get(), joint.GetUpperLimitAttr().Get()]).tolist()
            drive = UsdPhysics.DriveAPI.Apply(prim, "angular")
            drive.CreateStiffnessAttr(float(config["drive"]["stiffness"]))
            drive.CreateDampingAttr(float(config["drive"]["damping"]))
            drive.CreateMaxForceAttr(float(config["drive"]["max_force_nm"]))
            drive.CreateTargetPositionAttr(0.)
    if set(names) != set(config["expected_usd_revolute_names"]):
        raise ValueError(f"USD joint mapping changed: {names}")
    return {"authored_body_paths": body_paths, "usd_joint_names": names, "limits_rad": limits,
            "head_path": str(head.GetPath()), "base_path": str(base.GetPath()),
            "mass_overrides": config["mass_override"]}


def prim_matrix(stage, path):
    from pxr import Usd, UsdGeom
    return np.asarray(UsdGeom.Xformable(stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(Usd.TimeCode.Default()), dtype=float).T
