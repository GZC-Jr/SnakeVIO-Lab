"""Inspect original URDF and USD without modifying either resource."""
from collections import Counter
import hashlib
from pathlib import Path
import struct
import xml.etree.ElementTree as ET
import numpy as np


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def numbers(value, default="0 0 0"):
    return [float(x) for x in (value or default).split()]


def origin_matrix(element):
    origin = element.find("origin")
    xyz = numbers(origin.get("xyz")) if origin is not None else [0., 0., 0.]
    r, p, y = numbers(origin.get("rpy")) if origin is not None else [0., 0., 0.]
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    result = np.eye(4)
    result[:3, :3] = [[cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr],
                      [sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr], [-sp, cp*sr, cp*cr]]
    result[:3, 3] = xyz
    return result


def stl_bounds(path):
    raw = Path(path).read_bytes()
    count = struct.unpack_from("<I", raw, 80)[0] if len(raw) >= 84 else 0
    if len(raw) != 84 + count * 50:
        raise ValueError(f"Expected binary STL: {path}")
    dtype = np.dtype([("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")])
    vertices = np.frombuffer(raw, dtype, count=count, offset=84)["vertices"].reshape(-1, 3)
    if not np.isfinite(vertices).all():
        raise ValueError(f"Nonfinite STL vertices: {path}")
    return vertices.min(axis=0).astype(float), vertices.max(axis=0).astype(float), count


def audit_urdf(asset_root):
    asset_root = Path(asset_root).resolve()
    path = asset_root / "urdf/snake_robot.urdf"
    tree = ET.parse(path).getroot()
    joints, issues, links, meshes = [], [], {}, {}
    for link in tree.findall("link"):
        name = link.get("name")
        inertial = link.find("inertial")
        entry = {"mass_kg": None}
        if inertial is not None:
            mass = float(inertial.find("mass").get("value"))
            inertia = {k: float(v) for k, v in inertial.find("inertia").attrib.items()}
            matrix = np.array([[inertia['ixx'], inertia['ixy'], inertia['ixz']],
                               [inertia['ixy'], inertia['iyy'], inertia['iyz']],
                               [inertia['ixz'], inertia['iyz'], inertia['izz']]])
            eigen = np.linalg.eigvalsh(matrix)
            entry.update(mass_kg=mass, inertia_eigenvalues_kg_m2=eigen.tolist())
            if mass < 1e-6 or eigen.min() < 1e-12:
                issues.append(f"{name}: tiny mass/inertia; not hardware identification")
            if mass <= 0 or eigen.min() <= 0 or eigen.max() > eigen.sum() - eigen.max() + 1e-12:
                issues.append(f"{name}: invalid physical inertia/mass")
        links[name] = entry
    for joint in tree.findall("joint"):
        limit = joint.find("limit")
        axis = joint.find("axis")
        entry = {"name": joint.get("name"), "type": joint.get("type"),
                 "parent": joint.find("parent").get("link"), "child": joint.find("child").get("link"),
                 "axis": numbers(axis.get("xyz")) if axis is not None else [1., 0., 0.],
                 "T_parent_child_zero": origin_matrix(joint).tolist(),
                 "limit": {k: float(v) for k, v in limit.attrib.items()} if limit is not None else None}
        if entry["type"] == "revolute" and (not entry["limit"] or np.linalg.norm(entry["axis"]) < .99):
            issues.append(f"{entry['name']}: missing limit or invalid axis")
        joints.append(entry)
    roots = sorted(set(links) - {joint["child"] for joint in joints})
    transforms = {name: np.eye(4) for name in roots}
    remaining = list(joints)
    while remaining:
        progress = [joint for joint in remaining if joint["parent"] in transforms]
        if not progress:
            raise ValueError("URDF joint graph is cyclic or disconnected")
        for joint in progress:
            transforms[joint["child"]] = transforms[joint["parent"]] @ np.asarray(joint["T_parent_child_zero"])
            remaining.remove(joint)
    for link in tree.findall("link"):
        name = link.get("name")
        links[name]["T_root_link_zero"] = transforms[name].tolist()
        for visual in list(link.findall("visual")) + list(link.findall("collision")):
            mesh = visual.find("geometry/mesh")
            if mesh is None:
                continue
            uri = mesh.get("filename")
            if not uri.startswith("package://snake_robot/"):
                raise ValueError(f"Unrecognized mesh URI: {uri}")
            mesh_path = (asset_root / uri.removeprefix("package://snake_robot/")).resolve()
            if not mesh_path.is_relative_to(asset_root) or not mesh_path.is_file():
                raise FileNotFoundError(mesh_path)
            if uri not in meshes:
                low, high, count = stl_bounds(mesh_path)
                meshes[uri] = {"relative_path": str(mesh_path.relative_to(asset_root)), "sha256": sha256(mesh_path),
                               "triangles": count, "bounds_mesh": [low.tolist(), high.tolist()]}
        links[name]["head_frame_candidate"] = name.startswith("head_")
    return {"urdf_sha256": sha256(path), "roots": roots, "link_count": len(links),
            "joint_counts": dict(Counter(joint["type"] for joint in joints)), "links": links,
            "joints": joints, "meshes": meshes, "issues": issues,
            "independent_hardware_actuators": "not established by URDF revolute count"}


def audit_usd(path):
    from pxr import Usd, UsdGeom, UsdPhysics, UsdUtils
    stage = Usd.Stage.Open(str(path))
    if stage is None:
        raise ValueError(f"USD cannot be opened: {path}")
    layers, assets, unresolved = UsdUtils.ComputeAllDependencies(str(path))
    bodies, joints, articulations, heads, collisions = [], [], [], [], []
    for prim in stage.Traverse():
        name = str(prim.GetPath())
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            mass = UsdPhysics.MassAPI(prim)
            bodies.append({"path": name, "mass": mass.GetMassAttr().Get(),
                           "diagonal_inertia": list(mass.GetDiagonalInertiaAttr().Get() or []),
                           "T_world_body_usd_row_vector": [list(row) for row in UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())]})
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            articulations.append(name)
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            collisions.append({"path": name, "type": prim.GetTypeName(),
                               "enabled": UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get(),
                               "approximation": UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get()})
        if prim.IsA(UsdPhysics.Joint):
            joint = UsdPhysics.Joint(prim)
            record = {"path": name, "name": prim.GetName(), "type": prim.GetTypeName(),
                      "body0": [str(p) for p in joint.GetBody0Rel().GetTargets()],
                      "body1": [str(p) for p in joint.GetBody1Rel().GetTargets()]}
            if prim.IsA(UsdPhysics.RevoluteJoint):
                rev = UsdPhysics.RevoluteJoint(prim)
                record.update(axis=rev.GetAxisAttr().Get(), lower_deg=rev.GetLowerLimitAttr().Get(), upper_deg=rev.GetUpperLimitAttr().Get())
            joints.append(record)
        if "head" in prim.GetName().lower():
            rigid = prim
            while rigid and not rigid.HasAPI(UsdPhysics.RigidBodyAPI):
                rigid = rigid.GetParent()
            heads.append({"path": name, "rigid_ancestor": str(rigid.GetPath()) if rigid else None,
                          "type": prim.GetTypeName()})
    bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]).ComputeWorldBound(stage.GetDefaultPrim()).ComputeAlignedRange()
    return {"usd_sha256": sha256(path), "default_prim": str(stage.GetDefaultPrim().GetPath()),
            "meters_per_unit": UsdGeom.GetStageMetersPerUnit(stage), "up_axis": UsdGeom.GetStageUpAxis(stage),
            "layers": [layer.identifier for layer in layers], "external_assets": [str(a) for a in assets],
            "unresolved": [str(a) for a in unresolved], "articulation_roots": articulations,
            "bodies": bodies, "joints": joints, "head_prims": heads, "collisions": collisions,
            "world_bounds_stage_units": [list(bbox.GetMin()), list(bbox.GetMax())],
            "runtime_dof_order": "unverified until PhysX articulation initialization"}


def compare_models(urdf, usd, controller_names):
    by_name = {joint["name"]: joint for joint in urdf["joints"]}
    differences = []
    for joint in usd["joints"]:
        original = by_name[joint["name"]]
        usd_type = {"PhysicsRevoluteJoint": "revolute", "PhysicsFixedJoint": "fixed"}.get(joint["type"], joint["type"])
        if usd_type != original["type"]:
            differences.append({"joint": joint["name"], "field": "type", "urdf": original["type"], "usd": usd_type})
        if joint["body0"] and Path(joint["body0"][0]).name != original["parent"]:
            differences.append({"joint": joint["name"], "field": "parent", "urdf": original["parent"], "usd": joint["body0"]})
        if original["limit"] and "lower_deg" in joint:
            limits = [original["limit"].get("lower"), original["limit"].get("upper")]
            actual = np.deg2rad([joint["lower_deg"], joint["upper_deg"]]).tolist()
            if not np.allclose(limits, actual, atol=1e-5):
                differences.append({"joint": joint["name"], "field": "limits_rad", "urdf": limits, "usd": actual})
    for body in usd["bodies"]:
        name = Path(body["path"]).name
        mass = urdf["links"][name]["mass_kg"]
        if mass is not None and body["mass"] is not None and not np.isclose(mass, body["mass"], rtol=1e-5, atol=1e-12):
            differences.append({"body": name, "field": "mass_kg", "urdf": mass, "usd": body["mass"]})
    invalid = [name for name in controller_names if not name or name not in by_name or by_name[name]["type"] == "fixed"]
    return {"differences": differences, "invalid_handover_controller_entries": invalid,
            "policy": "Existing USD is the simulation source; no claim that USD DOFs equal independent hardware actuators"}
