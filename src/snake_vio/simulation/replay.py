#!/usr/bin/env python3
"""Render recorded snake poses into a synchronized 2x2 video.

Top: two GT-rendered third-person cameras. Bottom: native captured cam0 / cam1.
Native RGB keeps its original simulation timestamps, pixels and frame order;
missing or repeated sample identities are rejected, never filled or resampled.
Historical motion-only rollouts require explicit --stereo-source offline-gt.
No physics is stepped. Third-person poses use linear XYZ and quaternion SLERP
at the exact native RGB timestamps (or an explicit offline GT video clock).

Run scripts/render_rollout.py --rollout /absolute/path/to/rollout.
Outputs: four_views.mp4, four individual videos, preview.png, timestamps,
camera poses, input hashes and verification.json. Source files are read-only.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from snake_vio.common.io import WORKSPACE, inside, rollout_path
from snake_vio.recording.schedule import Schedule
from snake_vio.recording.capture_contract import has_terrain_evidence
from snake_vio.simulation.newton_scene import room_boxes


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def read_poses(path, body_paths):
    """Require every timestamp to contain exactly the same complete body set."""
    if not body_paths or len(set(body_paths)) != len(body_paths):
        raise ValueError("Recorded body paths must be nonempty and unique")
    lookup = {name: i for i, name in enumerate(body_paths)}
    frames, timestamps, seen = [], [], set()
    current, pose = None, None
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            timestamp = int(row["timestamp_ns"])
            if timestamp != current:
                if current is not None:
                    if len(seen) != len(body_paths):
                        raise ValueError(f"Incomplete body frame at {current}")
                    frames.append(pose)
                    timestamps.append(current)
                current = timestamp
                pose = np.empty((len(body_paths), 7), dtype=np.float64)
                seen = set()
            if row["body"] not in lookup:
                raise ValueError(f"Unknown recorded body {row['body']}")
            body = lookup[row["body"]]
            if body in seen:
                raise ValueError(f"Duplicate body at {timestamp}")
            seen.add(body)
            pose[body] = [float(row[key]) for key in ("px", "py", "pz", "qx", "qy", "qz", "qw")]
    if current is None or len(seen) != len(body_paths):
        raise ValueError("Empty or incomplete final body frame")
    timestamps.append(current)
    frames.append(pose)
    stamps = np.asarray(timestamps, dtype=np.int64)
    poses = np.asarray(frames)
    if len(stamps) < 2:
        raise ValueError("At least two recorded pose frames are required")
    if np.any(np.diff(stamps) <= 0) or not np.isfinite(poses).all():
        raise ValueError("Nonmonotonic timestamps or nonfinite recorded pose")
    if np.max(np.abs(np.linalg.norm(poses[..., 3:], axis=-1) - 1)) > 1e-3:
        raise ValueError("Invalid recorded quaternion norm")
    return stamps, poses


def sample_poses(stamps, poses, requested):
    if len(stamps) < 2 or np.any(np.diff(stamps) <= 0):
        raise ValueError("Interpolation requires at least two increasing timestamps")
    if not len(requested) or np.any(requested < stamps[0]) or np.any(requested > stamps[-1]):
        raise ValueError("Video timestamps fall outside recorded body poses")
    right = np.searchsorted(stamps, requested, side="left").clip(1, len(stamps) - 1)
    left = right - 1
    alpha = (requested - stamps[left]) / (stamps[right] - stamps[left])
    result = np.empty((len(requested), poses.shape[1], 7))
    result[..., :3] = ((1 - alpha[:, None, None]) * poses[left, :, :3]
                       + alpha[:, None, None] * poses[right, :, :3])
    origin = stamps[0]
    for body in range(poses.shape[1]):
        slerp = Slerp((stamps - origin) * 1e-9, Rotation.from_quat(poses[:, body, 3:]))
        result[:, body, 3:] = slerp((requested - origin) * 1e-9).as_quat()
    return result, left, right, alpha


def capture_clock(rollout, config):
    """Use the archived effective solver step, including float32 quantization."""
    import yaml
    standard, legacy = rollout / "metadata.yaml", rollout / "gait_metadata.json"
    path = standard if standard.is_file() else legacy
    if not path.is_file():
        raise ValueError("Native RGB requires archived capture clock metadata")
    metadata = yaml.safe_load(path.read_text()) if path.suffix == ".yaml" else json.loads(path.read_text())
    dt = metadata.get("actual_physics_dt_s", metadata.get("actual_dt_s"))
    origin = metadata.get("simulation_origin_s", metadata.get("origin_s"))
    origin_step = metadata.get("simulation_origin_physics_step", metadata.get("origin_step"))
    if dt is None or origin is None or origin_step is None:
        raise ValueError("Native RGB metadata lacks the actual simulation step and origin")
    dt, origin = float(dt), float(origin)
    if not math.isfinite(dt) or dt <= 0 or not math.isfinite(origin) or origin < 0:
        raise ValueError("Invalid archived capture clock")
    if int(origin_step) != origin_step or origin_step < 0 or abs(origin - origin_step * dt) > 1e-8:
        raise ValueError("Archived simulation clock origin and step disagree")
    if metadata.get("record_sensors") is False or config.get("record_sensors") is False:
        raise ValueError("Source explicitly declares that native sensors were not recorded")
    if metadata.get("capture_completed") is False:
        raise ValueError("Source native capture is incomplete")
    schedule = Schedule(config["simulation"]["physics_hz"],
        {"camera": config["sensors"]["camera_hz"], "gt": config["simulation"]["gt_hz"]},
        config["duration_s"], physics_dt_s=dt, phases=metadata.get("sample_phase_steps"))
    return schedule, metadata, path, origin, int(origin_step)


def read_native_rgb(entry, resolution):
    """Read original RGB without resizing, recoloring or substituting a frame."""
    from PIL import Image
    path = Path(entry["path"])
    with Image.open(path) as source:
        if source.mode != "RGB" or source.size != tuple(resolution):
            raise ValueError(f"Native RGB mode/resolution differs from capture configuration: {path}")
        rgb = np.array(source)
    if rgb.dtype != np.uint8 or rgb.shape != (resolution[1], resolution[0], 3):
        raise ValueError(f"Invalid native RGB array: {path}")
    digest = hashlib.sha256(rgb.tobytes()).hexdigest()
    if "rgb_sha256" in entry and digest != entry["rgb_sha256"]:
        raise ValueError(f"Native RGB changed during replay: {path}")
    return rgb, digest


def read_native_stereo(rollout, config, body_timestamps):
    """Validate the complete native capture before selecting a video interval.

    Equal pixel content is a diagnostic, not proof of a duplicated acquisition:
    a stationary camera can legitimately produce identical quantized pixels.
    Sample timestamps, paths, SDK counters and renderer traces must be unique.
    """
    schedule, metadata, metadata_path, origin, origin_step = capture_clock(rollout, config)
    camera_steps = np.asarray(list(schedule.sample_steps("camera")), dtype=np.int64)
    expected = np.asarray([schedule.timestamp_ns(step) for step in camera_steps], dtype=np.int64)
    expected_gt = np.asarray([schedule.timestamp_ns(step) for step in schedule.sample_steps("gt")], dtype=np.int64)
    if not np.array_equal(body_timestamps, expected_gt):
        raise ValueError("Body GT timestamps are missing, repeated or inconsistent with the source simulation clock")
    cameras, files, pixel_repeats = [], {"capture_metadata": metadata_path}, {}
    all_image_identities = set()
    for eye in range(2):
        name = f"cam{eye}"
        index_path = rollout / name / "data.csv"
        if not index_path.is_file():
            raise ValueError(f"Missing native RGB index: {index_path}; offline GT must be explicitly requested")
        files[f"{name}_index"] = index_path
        entries, used_paths, used_pixels = [], set(), set()
        repeats = 0
        with index_path.open(newline="") as stream:
            reader = csv.DictReader(stream)
            if not {"timestamp_ns", "filename", "rendering_frame", "rendering_time_s"}.issubset(reader.fieldnames or []):
                raise ValueError(f"Native RGB index lacks capture identity fields: {index_path}")
            for row in reader:
                timestamp, sdk_frame = int(row["timestamp_ns"]), int(row["rendering_frame"])
                rendering_time = float(row["rendering_time_s"])
                relative = Path(row["filename"])
                if relative.is_absolute() or ".." in relative.parts:
                    raise ValueError(f"Native image must have a safe relative filename: {relative}")
                camera_root = inside(rollout / name, rollout)
                path = inside(camera_root / relative, camera_root)
                if not path.is_file():
                    raise ValueError(f"Missing native RGB image: {path}")
                identity = (path.stat().st_dev, path.stat().st_ino)
                if identity in used_paths or identity in all_image_identities:
                    raise ValueError(f"Repeated native image file: {path}")
                used_paths.add(identity)
                all_image_identities.add(identity)
                if (timestamp <= 0 or sdk_frame <= 0 or not math.isfinite(rendering_time)
                    or (entries and (timestamp <= entries[-1]["timestamp_ns"]
                        or sdk_frame != entries[-1]["rendering_frame"] + 1
                        or rendering_time <= entries[-1]["rendering_time_s"]))):
                    raise ValueError(f"Repeated, missing or nonmonotonic native sample identity: {index_path}")
                if abs(rendering_time - origin - timestamp * 1e-9) > 1e-8:
                    raise ValueError(f"Native image simulation time disagrees with timestamp: {index_path}")
                entry = {"timestamp_ns": timestamp, "rendering_frame": sdk_frame,
                    "rendering_time_s": rendering_time, "path": str(path),
                    "relative_path": path.relative_to(rollout).as_posix(), "sha256": sha256(path)}
                _, pixel_hash = read_native_rgb(entry, config["sensors"]["resolution"])
                entry["rgb_sha256"] = pixel_hash
                repeats += pixel_hash in used_pixels
                used_pixels.add(pixel_hash)
                entries.append(entry)
        if not np.array_equal(np.asarray([row["timestamp_ns"] for row in entries], dtype=np.int64), expected):
            raise ValueError(f"Native {name} timestamps/count do not match the complete source simulation schedule")
        cameras.append(entries)
        pixel_repeats[name] = repeats
    for left, right in zip(*cameras):
        if (left["timestamp_ns"] != right["timestamp_ns"] or left["rendering_frame"] != right["rendering_frame"]
            or abs(left["rendering_time_s"] - right["rendering_time_s"]) > 1e-10):
            raise ValueError("Native left/right sample identities disagree")
        if Path(left["path"]).samefile(right["path"]):
            raise ValueError("Native left/right images refer to the same file")
    pose_path = rollout / "groundtruth/image_poses.csv"
    if not pose_path.is_file():
        raise ValueError("Native RGB requires actual image camera GT in groundtruth/image_poses.csv")
    files["native_image_poses"] = pose_path
    image_poses = np.empty((len(expected), 2, 4, 4), dtype=float)
    with pose_path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != len(expected) * 2:
        raise ValueError("Native image camera GT has missing or duplicate rows")
    for i, (left, right) in enumerate(zip(rows[::2], rows[1::2])):
        for eye, row in enumerate((left, right)):
            if (row["camera"] != f"cam{eye}" or int(row["timestamp_ns"]) != expected[i]
                or int(row["rendering_frame"]) != cameras[eye][i]["rendering_frame"]):
                raise ValueError("Native image camera GT does not match RGB sample identity")
            pose = np.asarray([float(row[key]) for key in ("px", "py", "pz", "qx", "qy", "qz", "qw")])
            if not np.isfinite(pose).all() or abs(np.linalg.norm(pose[3:]) - 1) > 1e-3:
                raise ValueError("Native image camera GT has an invalid pose")
            image_poses[i, eye] = np.eye(4)
            image_poses[i, eye, :3, :3] = Rotation.from_quat(pose[3:]).as_matrix()
            image_poses[i, eye, :3, 3] = pose[:3]
    trace_path = rollout / "sampling/camera_trace.csv"
    trace_verified = False
    if trace_path.is_file():
        files["native_renderer_trace"] = trace_path
        with trace_path.open(newline="") as stream:
            traces = list(csv.DictReader(stream))
        if len(traces) != 2 * len(expected):
            raise ValueError("Native renderer trace has missing or duplicate rows")
        call_ids, previous_solver = [], -math.inf
        for i in range(len(expected)):
            solver_times = []
            for eye in range(2):
                row = traces[2 * i + eye]
                if (row["camera"] != f"cam{eye}" or int(row["timestamp_ns"]) != expected[i]
                    or int(row["sdk_frame"]) != cameras[eye][i]["rendering_frame"]
                    or int(row["physics_step"]) != origin_step + camera_steps[i]):
                    raise ValueError("Native renderer trace does not match RGB sample identity")
                call_ids.append(int(row["render_call_id"]))
                solver_times.append(float(row["solver_time_s"]))
            if (not all(math.isfinite(value) for value in solver_times)
                or solver_times[0] != solver_times[1] or solver_times[0] <= previous_solver):
                raise ValueError("Native renderer trace has inconsistent left/right solver clocks")
            previous_solver = solver_times[0]
        if call_ids[0] <= 0 or np.any(np.diff(call_ids) != 1):
            raise ValueError("Native renderer trace repeats or skips an actual renderer call")
        trace_verified = True
    elif metadata_path.name == "metadata.yaml":
        raise ValueError("Native capture metadata requires sampling/camera_trace.csv")
    diagnostics = {"frames_per_eye": len(expected), "renderer_trace_verified": trace_verified,
        "renderer_trace_note": "actual render calls match image identities" if trace_verified else
            "legacy gait archive has SDK identities and image GT but no per-call renderer trace",
        "repeated_pixel_content_per_eye": pixel_repeats,
        "identical_stereo_pixel_pairs": sum(a["rgb_sha256"] == b["rgb_sha256"] for a, b in zip(*cameras)),
        "duplicate_sample_identities": 0, "missing_samples": 0,
        "actual_physics_dt_s": float(schedule.clock_dt), "simulation_origin_s": origin,
        "first_source_timestamp_ns": int(expected[0]), "last_source_timestamp_ns": int(expected[-1]),
        "source_simulation_duration_s": float(schedule.steps * schedule.clock_dt),
        "nominal_capture_duration_s": config["duration_s"]}
    return {"timestamps": expected, "nominal_times_s": camera_steps / schedule.hz,
        "cameras": cameras, "camera_poses": image_poses, "files": files, "diagnostics": diagnostics}


def native_frame_indices(native, fps, camera_hz, start_s=0., end_s=None):
    if fps != camera_hz:
        raise ValueError("Native RGB FPS must equal capture camera_hz; frame resampling is prohibited")
    nominal = native["nominal_times_s"]
    end = nominal[-1] if end_s is None else end_s
    if start_s < 0 or end > nominal[-1] + 1e-9 or end <= start_s:
        raise ValueError("Requested native interval is outside the complete capture")
    indices = np.flatnonzero((nominal > start_s + 1e-9) & (nominal <= end + 1e-9))
    if not len(indices):
        raise ValueError("No native RGB frames in requested interval")
    return indices


def validate_replay_stereo_source(config, stereo_source):
    """Formal terrain videos retain the captured stereo acquisition itself."""
    if (has_terrain_evidence(config) and config.get('capture_stage') in ('formal', 'repeat')
            and stereo_source != 'native'):
        raise ValueError('Formal terrain replay requires same-capture native stereo RGB')


def camera_quat(position, target):
    """MuJoCo camera: local +X right, +Y up, -Z forward; quaternion wxyz."""
    forward = np.asarray(target) - np.asarray(position)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0., 0., 1.])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    return Rotation.from_matrix(np.column_stack((right, up, -forward))).as_quat()[[3, 0, 1, 2]]


def import_visuals(spec, usd_path, body_paths):
    stage = Usd.Stage.Open(str(usd_path))
    if not stage:
        raise ValueError(f"Cannot open USD: {usd_path}")
    root = stage.GetDefaultPrim().GetPath()
    cache = UsdGeom.XformCache()
    body_names = [Path(path).name for path in body_paths]
    if len(set(body_names)) != len(body_names):
        raise ValueError("Ambiguous archived body names")
    meshes, bounds = [], []
    for index, name in enumerate(body_names):
        prim = stage.GetPrimAtPath(str(root) + "/" + name)
        if not prim:
            raise ValueError(f"USD does not contain recorded body {name}")
        body = spec.worldbody.add_body(name=name, mocap=True)
        inverse_body = cache.GetLocalToWorldTransform(prim).GetInverse()
        body_vertices = []
        for child in Usd.PrimRange(prim):
            if not child.IsA(UsdGeom.Mesh):
                continue
            mesh = UsdGeom.Mesh(child)
            if child.HasAPI(UsdPhysics.CollisionAPI) or mesh.GetPurposeAttr().Get() == "guide":
                continue
            points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
            # USD uses row vectors: mesh-local -> stage -> recorded body-local.
            transform = np.asarray(cache.GetLocalToWorldTransform(child) * inverse_body)
            vertices = points @ transform[:3, :3] + transform[3, :3]
            counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
            indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=int)
            if not np.all(counts == 3):
                raise ValueError(f"Expected triangulated archived visual mesh: {child.GetPath()}")
            faces = indices.reshape(-1, 3).copy()
            reverse = (mesh.GetOrientationAttr().Get() == "leftHanded") ^ (np.linalg.det(transform[:3, :3]) < 0)
            if reverse:
                faces = faces[:, ::-1]
            rgba = [0.75, 0.75, 0.75, 1.0]
            material, _ = UsdShade.MaterialBindingAPI(child).ComputeBoundMaterial()
            if material:
                for shader_prim in material.GetPrim().GetChildren():
                    shader = UsdShade.Shader(shader_prim)
                    color = shader.GetInput("diffuseColor").Get()
                    if color is not None:
                        rgba[:3] = [float(x) for x in color]
                        break
            mesh_name = f"visual_{index}_{len(body_vertices)}"
            spec.add_mesh(name=mesh_name, uservert=vertices.ravel().tolist(), userface=faces.ravel().tolist(),
                          smoothnormal=True)
            body.add_geom(name=mesh_name, type=mujoco.mjtGeom.mjGEOM_MESH,
                          meshname=mesh_name, rgba=rgba, contype=0, conaffinity=0)
            body_vertices.append(vertices)
            meshes.append({"body": name, "prim": str(child.GetPath()), "vertices": len(vertices),
                           "triangles": len(faces), "rgba": rgba})
        if not body_vertices:
            raise ValueError(f"No visual mesh for recorded body {name}")
        local = np.concatenate(body_vertices)
        low, high = local.min(axis=0), local.max(axis=0)
        bounds.append(np.asarray([[x, y, z] for x in (low[0], high[0])
                                  for y in (low[1], high[1]) for z in (low[2], high[2])]))
    return meshes, np.asarray(bounds)


def build_room(spec, room):
    spec.add_texture(name="background", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT, width=128, height=768,
                     rgb1=[.18, .20, .23], rgb2=[.30, .32, .34])
    def box(name, position, size, color):
        spec.worldbody.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, pos=position,
                               size=(np.asarray(size) / 2).tolist(), rgba=[*color, 1],
                               contype=0, conaffinity=0)
    resolved = room_boxes(room)
    for item in resolved:
        box(item['name'], item['position'], item['size'], item['color'])
    # Local OpenGL illumination; scene geometry/colors reproduce the saved room.
    spec.worldbody.add_light(name="key", pos=[-1, -1, 2], dir=[1., .3, -1],
                             type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, castshadow=True, diffuse=[.6, .6, .6],
                             ambient=[.3, .3, .3], specular=[.05, .05, .05])
    spec.worldbody.add_light(name="fill", pos=[1, 1, 1], dir=[-1, -1, -1],
                             type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, castshadow=False, diffuse=[.25, .25, .25])
    return resolved


def build_terrain(spec, rollout, config):
    """Render the capture's exact archived visual triangles, UVs and textures."""
    from snake_vio.datasets.terrain_archive import load_archived_terrain, validate_terrain_rendering
    manifest, root = load_archived_terrain(rollout, config)
    errors, native_evidence = validate_terrain_rendering(rollout, config)
    if errors:
        raise ValueError('Cannot replay unverified actual terrain materials: '+str(errors))
    spec.add_texture(name='terrain_sky', type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT, width=128, height=768,
                     rgb1=[.28, .24, .21], rgb2=[.53, .42, .31])
    records = []
    for index, visual in enumerate(manifest['visual_meshes']):
        with np.load(root/visual['geometry'], allow_pickle=False) as archive:
            vertices = archive['vertices_m'].copy()
            triangles = archive['triangles'].copy()
            uv = archive['uv'].copy()
        name = 'terrain_visual_'+str(index)
        texture, material = name+'_texture', name+'_material'
        spec.add_mesh(name=name, uservert=vertices.ravel().tolist(), userface=triangles.ravel().tolist(),
            usertexcoord=uv.ravel().tolist(), userfacetexcoord=triangles.ravel().tolist(), smoothnormal=True)
        source_material = visual['material']
        origin = source_material.get('texture_origin', 'lower_left')
        if origin not in ('lower_left', 'upper_left'):
            raise ValueError('Unsupported archived terrain texture coordinate origin')
        # PNG row zero is top. OpenGL's first texture row corresponds to v=0.
        spec.add_texture(name=texture, type=mujoco.mjtTexture.mjTEXTURE_2D,
            file=str(root/visual['texture']), vflip=origin == 'lower_left')
        mat = spec.add_material(name=material, rgba=[*source_material['base_color'], 1.],
            roughness=source_material['roughness'], specular=0., shininess=0., texrepeat=[1., 1.], texuniform=False)
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = texture
        spec.worldbody.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name,
            material=material, contype=0, conaffinity=0)
        records.append({'id': visual['id'], 'renderer_mesh': name, 'geometry': visual['geometry'],
            'geometry_sha256': sha256(root/visual['geometry']), 'texture': visual['texture'],
            'texture_sha256': sha256(root/visual['texture']), 'material': source_material,
            'source_prim': visual['source_prim'], 'vertices': len(vertices), 'triangles': len(triangles),
            'source_instance': visual.get('source_instance'), 'prim_path': visual.get('prim_path'),
            'uv_preserved': True, 'texture_image_vertical_flip_on_upload': origin == 'lower_left',
            'visual_geometry_transform': 'identity; archived world metres'})
    spec.worldbody.add_light(name='terrain_key', pos=[-1., -1., 3.], dir=[.3, .2, -1.],
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, castshadow=True, diffuse=[.65, .65, .65],
        ambient=[.25, .25, .25], specular=[0., 0., 0.])
    spec.worldbody.add_light(name='terrain_fill', pos=[1., 1., 2.], dir=[-1., -1., -1.],
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, castshadow=False, diffuse=[.2, .2, .2])
    return {'asset_id': manifest['asset_id'], 'archive_manifest_sha256': sha256(root/'terrain_manifest.json'),
            'source_asset_sha256': manifest['source']['sha256'], 'visual_meshes': records,
            'native_material_evidence': native_evidence,
            'collision_representation': manifest['collision']['representation'],
            'source_static_obstacle_count': len(manifest['collision'].get('obstacles', [])),
            'physics_enabled': False, 'hidden_support_or_room_geometry_added': False,
            'material_approximation': 'Same archived diffuse texture, per-vertex UV and base color; MuJoCo OpenGL illumination, no native PBR/MDL shading',
            'input_files': [str(root/'terrain_manifest.json'), str(Path(rollout)/'terrain_rendering.json'),
                            *[str(root/entry['path']) for entry in manifest['dependencies']]]}


def archive_replay_sources(output):
    """Preserve every loaded project dependency, including shared room parsing."""
    sources = {}
    for name, module in sorted(sys.modules.items()):
        filename = getattr(module, '__file__', None)
        if not name.startswith('snake_vio.') or filename is None or not filename.endswith('.py'):
            continue
        source = Path(filename).resolve()
        relative = Path('source').joinpath(*name.split('.')).with_suffix('.py')
        if source.name == '__init__.py':
            relative = Path('source').joinpath(*name.split('.')) / '__init__.py'
        target = output / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        sources[name] = {'path': str(relative), 'sha256': sha256(target)}
    return sources


def fixed_cameras(spec, poses, local_bounds, width, height, *, reference_heading_rad=0., observer_side='right'):
    if not math.isfinite(reference_heading_rad) or observer_side not in ('left', 'right'):
        raise ValueError('Observer heading must be finite and side must be left or right')
    observer_rotation = Rotation.from_euler('z', reference_heading_rad)
    side_sign = 1. if observer_side == 'left' else -1.
    rotations = Rotation.from_quat(poses[..., 3:].reshape(-1, 4)).as_matrix().reshape(poses.shape[:2] + (3, 3))
    world = np.einsum("nbij,bkj->nbki", rotations, local_bounds) + poses[..., None, :3]
    points = world.reshape(-1, 3)
    low, high = points.min(axis=0), points.max(axis=0)
    target = (low + high) / 2
    fovy = 42.
    tangent_y = math.tan(math.radians(fovy / 2))
    tangent_x = tangent_y * width / height
    cameras = []
    for name, direction in [("third_oblique", [.25, side_sign*.65, .9]), ("third_side", [0, side_sign, .18])]:
        backward = observer_rotation.apply(np.asarray(direction, dtype=float))
        backward /= np.linalg.norm(backward)
        quat = camera_quat(target + backward, target)
        rotation = Rotation.from_quat(quat[[1, 2, 3, 0]]).as_matrix()
        local = (points - target) @ rotation
        distance = max(float(np.max(local[:, 2] + np.abs(local[:, 0]) / tangent_x)),
                       float(np.max(local[:, 2] + np.abs(local[:, 1]) / tangent_y))) * 1.18
        position = target + backward * max(distance, .35)
        spec.worldbody.add_camera(name=name, pos=position, quat=quat, fovy=fovy)
        cameras.append({"name": name, "position_world_m": position.tolist(),
                        "quaternion_world_camera_wxyz": quat.tolist(), "fovy_deg": fovy,
                        "reference_heading_rad": reference_heading_rad, "observer_side": observer_side})
    return cameras, {"minimum_m": low.tolist(), "maximum_m": high.tolist()}


class Encoder:
    def __init__(self, output, size, fps):
        self.path = output
        self.log = output.with_suffix(".ffmpeg.log").open("wb")
        self.process = subprocess.Popen([
            "ffmpeg", "-nostdin", "-v", "error", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{size[0]}x{size[1]}", "-r", str(fps), "-i", "pipe:0", "-an",
            "-c:v", "libx264", "-threads", "2", "-preset", "fast", "-crf", "18",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output)],
            stdin=subprocess.PIPE, stderr=self.log)

    def write(self, array):
        self.process.stdin.write(np.asarray(array, dtype=np.uint8).tobytes())

    def close(self, abort=False):
        try:
            if abort:
                if self.process.poll() is None:
                    self.process.kill()
                self.process.wait(timeout=30)
            else:
                self.process.stdin.close()
                if self.process.wait(timeout=60):
                    raise RuntimeError(f"ffmpeg failed for {self.path}")
        finally:
            self.log.close()


def verify_video(path, width, height, fps, frames):
    probe = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate,nb_read_frames,duration,codec_name:frame=best_effort_timestamp_time",
        "-of", "json", str(path)], text=True))
    write_json(path.with_suffix(".ffprobe.json"), probe)
    result = probe["streams"][0]
    pts = np.asarray([float(frame["best_effort_timestamp_time"]) for frame in probe.get("frames", [])])
    numerator, denominator = map(int, result["r_frame_rate"].split("/"))
    result["presentation_timestamps_match_frame_clock"] = bool(len(pts) == frames and
        np.allclose(pts, np.arange(frames) / fps, rtol=0., atol=1e-6))
    result["ffprobe_report"] = path.with_suffix(".ffprobe.json").name
    result["passed"] = (result["width"] == width and result["height"] == height
                        and abs(numerator / denominator - fps) < 1e-6
                        and int(result["nb_read_frames"]) == frames
                        and abs(float(result["duration"]) - frames / fps) < 1e-3
                        and result["presentation_timestamps_match_frame_clock"])
    if not result["passed"]:
        raise RuntimeError(f"Video verification failed: {path}: {result}")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rollout", type=Path, required=True, help="Live or archived Newton rollout")
    parser.add_argument("--output", type=Path, help="New directory under workspace/outputs/reports")
    parser.add_argument("--task-root", type=Path, help="Runtime caches under workspace/scratch; unique by default")
    parser.add_argument("--stereo-source", choices=("native", "offline-gt"), default="native",
                        help="Default: original native RGB; historical GT rerendering must be explicit")
    parser.add_argument("--fps", type=int, help="Default: saved camera_hz; native RGB forbids FPS changes")
    parser.add_argument("--start-s", type=float, default=0., help="Exclude samples at/before this nominal capture time")
    parser.add_argument("--end-s", type=float, help="Include samples through this nominal capture time; default: complete capture")
    parser.add_argument("--max-frames", type=int, help="Limit output for a rendering check")
    parser.add_argument("--egl-device", type=int, default=int(os.environ.get("MUJOCO_EGL_DEVICE_ID", "0")))
    parser.add_argument("--composite-only", action="store_true", help="Skip the four separate camera videos")
    args = parser.parse_args(argv)
    run_id = "replay_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + os.urandom(3).hex()
    rollout = rollout_path(args.rollout.expanduser())
    if not rollout.is_dir():
        raise FileNotFoundError(rollout)
    output = inside((args.output or WORKSPACE / "outputs/reports" / run_id).expanduser(),
                    WORKSPACE / "outputs/reports")
    if output.exists():
        raise FileExistsError(output)
    cache = inside((args.task_root or WORKSPACE / "scratch" / run_id).expanduser(), WORKSPACE / "scratch")
    if cache == (WORKSPACE / "scratch").resolve():
        raise ValueError("Use a task directory below scratch")
    for suffix in ("tmp", "cache", "config", "share", "cache/cuda"):
        (cache / suffix).mkdir(parents=True, exist_ok=True)
    for key, suffix in {"TMPDIR": "tmp", "TMP": "tmp", "TEMP": "tmp", "XDG_CACHE_HOME": "cache",
                        "XDG_CONFIG_HOME": "config", "XDG_DATA_HOME": "share", "CUDA_CACHE_PATH": "cache/cuda"}.items():
        os.environ[key] = str(cache / suffix)
    os.environ.update(MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl", MUJOCO_EGL_DEVICE_ID=str(args.egl_device),
                      OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    sys.dont_write_bytecode = True
    from PIL import Image, ImageDraw, ImageFont
    import yaml
    for executable in ("ffmpeg", "ffprobe"):
        if not shutil.which(executable):
            raise FileNotFoundError(executable)
    config_path, model_path, poses_path, usd_path = [rollout / name for name in (
        "capture_config.yaml", "newton_model.json", "groundtruth/body_poses.csv", "model/robot_newton.usda")]
    config = yaml.safe_load(config_path.read_text())
    validate_replay_stereo_source(config, args.stereo_source)
    metadata = json.loads(model_path.read_text())
    sensors = config["sensors"]
    fps = args.fps if args.fps is not None else int(sensors["camera_hz"])
    width, height = map(int, sensors["resolution"])
    if fps <= 0 or min(width, height) <= 0 or width % 2 or height % 2 or not math.isfinite(args.start_s) or args.start_s < 0:
        raise ValueError("Require positive FPS, even sensor dimensions and nonnegative start")
    if args.end_s is not None and not math.isfinite(args.end_s):
        raise ValueError("end-s must be finite")
    if args.max_frames is not None and args.max_frames <= 0:
        raise ValueError("max-frames must be positive")
    body_paths = metadata["body_paths"]
    stamps, recorded = read_poses(poses_path, body_paths)
    native = None
    if args.stereo_source == "native":
        native = read_native_stereo(rollout, config, stamps)
        selected = native_frame_indices(native, fps, sensors["camera_hz"], args.start_s, args.end_s)
        requested = native["timestamps"][selected]
        end = float(native["nominal_times_s"][selected[-1]])
        count = len(requested)
    else:
        end = min(args.end_s if args.end_s is not None else stamps[-1] * 1e-9, stamps[-1] * 1e-9)
        count = math.floor((end - args.start_s) * fps + 1e-6)
        if count <= 0:
            raise ValueError("No video frames in requested interval")
        requested = np.rint((args.start_s + np.arange(1, count + 1) / fps) * 1e9).astype(np.int64)
    if requested[0] < stamps[0] or requested[-1] > stamps[-1]:
        raise ValueError("Video timestamps fall outside recorded body poses")
    # Camera bounds cover the complete selected interval, including preview runs.
    poses, left, right, alpha = sample_poses(stamps, recorded, requested)
    total_count = count
    if args.max_frames is not None:
        count = min(count, args.max_frames)
    if output == rollout or output.is_relative_to(rollout) or rollout.is_relative_to(output):
        raise ValueError("Output must be separate from source rollout")
    output.mkdir(parents=True, exist_ok=False)
    global mujoco, Usd, UsdGeom, UsdShade, UsdPhysics
    import mujoco
    from pxr import Usd, UsdGeom, UsdShade, UsdPhysics
    spec = mujoco.MjSpec()
    spec.modelname = "recorded_snake_four_views"
    spec.visual.global_.offwidth = width
    spec.visual.global_.offheight = height
    spec.visual.map.znear = .001
    spec.visual.map.zfar = 5.
    spec.visual.quality.shadowsize = 2048
    spec.visual.headlight.active = 0
    spec.option.disableflags = int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    terrain = has_terrain_evidence(config)
    print("Importing archived robot and captured scene geometry...", flush=True)
    mesh_info, local_bounds = import_visuals(spec, usd_path, body_paths)
    terrain_scene = build_terrain(spec, rollout, config) if terrain else None
    resolved_room = None if terrain else build_room(spec, config["scene"])
    native_room_path = rollout / 'scene_visuals.json'
    if native_room_path.is_file() and not terrain:
        native_room = json.loads(native_room_path.read_text())
        native_boxes = [{key: value for key, value in item.items() if key != 'actual_materials'}
                        for item in native_room['boxes']]
        if native_boxes != resolved_room:
            raise ValueError('Replay room geometry/colors differ from archived native scene evidence')
    route_observer = config.get('motion', {}).get('terrain_route', {})
    observers, bounds = fixed_cameras(spec, poses, local_bounds, width, height,
        reference_heading_rad=route_observer.get('reference_heading_rad', 0.),
        observer_side=route_observer.get('bypass_side', 'right'))
    head_path = config["robot"]["prim_path"] + "/" + config["robot"]["head_relative"]
    head_id = body_paths.index(head_path)
    # Optical axes (+X right,+Y down,+Z forward) -> OpenGL (+X right,+Y up,-Z forward).
    optical_rotation = np.asarray(sensors["R_head_optical"], dtype=float)
    opengl_rotation = optical_rotation @ np.diag([1., -1., -1.])
    camera_rotation = Rotation.from_matrix(opengl_rotation).as_quat()[[3, 0, 1, 2]]
    fovy = math.degrees(2 * math.atan(sensors["vertical_aperture_mm"] / (2 * sensors["focal_length_mm"])))
    fx = width * sensors["focal_length_mm"] / sensors["horizontal_aperture_mm"]
    fy = height * sensors["focal_length_mm"] / sensors["vertical_aperture_mm"]
    if native is None and not np.isclose(fx, fy):
        raise ValueError("This renderer requires square pixels; saved calibration has unequal fx/fy")
    for eye in range(2):
        spec.body(Path(head_path).name).add_camera(name=f"cam{eye}",
            pos=sensors[f"cam{eye}_translation_head_m"], quat=camera_rotation, fovy=fovy)
    model = spec.compile()
    # Interpret clipping ranges in metres independently of MuJoCo's scene extent.
    model.vis.map.znear = sensors["clipping_range_m"][0] / model.stat.extent
    model.vis.map.zfar = sensors["clipping_range_m"][1] / model.stat.extent
    data = mujoco.MjData(model)
    mocap_ids = np.asarray([model.body(name).mocapid[0] for name in map(lambda p: Path(p).name, body_paths)])
    if len(set(mocap_ids.tolist())) != len(body_paths) or np.any(mocap_ids < 0):
        raise ValueError("Recorded bodies do not map one-to-one to rendering bodies")
    names = ["third_oblique", "third_side", "cam0", "cam1"]
    stereo_label = "NATIVE RGB" if native is not None else "OFFLINE GT"
    titles = ["GT / OBLIQUE", "GT / SIDE", f"{stereo_label} / LEFT (cam0)", f"{stereo_label} / RIGHT (cam1)"]
    route_title = {'summit_straight': 'SUMMIT', 'crater_entry': 'CRATER ENTRY',
                   'rock_bypass': 'ROCK BYPASS'}.get(route_observer.get('kind'))
    if route_title:
        titles[0] = route_title+' / GT OBLIQUE'
    band = 32
    video_size = (2 * width, 2 * (height + band))
    source_files = {name: {"path": str(path), "sha256": sha256(path)} for name, path in (
        ("body_poses", poses_path), ("config", config_path), ("body_mapping", model_path), ("visual_usd", usd_path))}
    if native is not None:
        source_files.update({name: {"path": str(path), "sha256": sha256(path)}
                             for name, path in native["files"].items()})
        for eye, entries in enumerate(native["cameras"]):
            source_files.update({f"cam{eye}_image_{i}": {key: entry[key] for key in ("path", "sha256", "rgb_sha256")}
                                 for i, entry in enumerate(entries)})
    if terrain_scene is not None:
        for file in terrain_scene['input_files']:
            path = Path(file)
            source_files[str(path.relative_to(rollout))] = {'path': file, 'sha256': sha256(path)}
    for relative in ("gait_states.npz", "calibration/stereo.yaml", "metadata.yaml", "gait_metadata.json", "scene_visuals.json",
                     "groundtruth/camera_pose.csv", "groundtruth/camera1_pose.csv"):
        path = rollout / relative
        if path.is_file():
            source_files[relative] = {"path": str(path), "sha256": sha256(path)}
    source_validations = {}
    for name in ("gait_validation.json", "validation.json"):
        path = rollout / name
        if path.is_file():
            result = json.loads(path.read_text())
            source_validations[name] = {"file": name, "passed": result.get("passed"), "errors": result.get("errors", [])}
            source_files[f"source_{name}"] = {"path": str(path), "sha256": sha256(path)}
    source_validation = source_validations.get("validation.json", source_validations.get("gait_validation.json"))
    replay_sources = archive_replay_sources(output)
    import PIL
    import scipy
    manifest = {"completed": False, "source_rollout": str(rollout), "inputs": source_files,
        "source_validation": source_validation, "source_validations": source_validations,
        "script_sha256": sha256(Path(__file__)), "renderer": "MuJoCo OpenGL EGL; archived USD visual geometry",
        "versions": {"python": sys.version, "mujoco": mujoco.__version__, "numpy": np.__version__,
            "scipy": scipy.__version__, "pillow": PIL.__version__, "usd": list(Usd.GetVersion()),
            **{name: subprocess.run([name, '-version'], check=True, text=True, capture_output=True).stdout.splitlines()[0]
               for name in ('ffmpeg', 'ffprobe')}},
        "project_sources": replay_sources,
        "source_rgb_recorded": config.get("record_sensors", True), "stereo_source": args.stereo_source,
        "panel_sources": {name: ("original native captured RGB" if native is not None and name.startswith("cam")
            else "offline rendering of recorded body GT") for name in names},
        "native_rgb_validation": native["diagnostics"] if native is not None else None,
        "native_rgb_pixel_transform": "none before lossy H.264 encoding" if native is not None else None,
        "native_frame_duplication_or_interpolation": False if native is not None else None,
        "camera_pose_source": "actual native image camera GT" if native is not None else "body GT and configured synthetic mount",
        "scene": config["scene"],
        "resolved_room_geometry_and_colors": resolved_room,
        "native_room_material_readback_verified": native_room_path.is_file() and not terrain,
        "terrain_scene": terrain_scene,
        "lighting": "GT panels use OpenGL key/fill; native RGB keeps the original capture lighting",
        "stereo_shadows": "original capture" if native is not None else False,
        "meshes": mesh_info, "body_order": body_paths, "robot_world_bounds": bounds,
        "third_person_cameras": observers, "stereo_calibration": sensors,
        "stereo_calibration_note": "configured synthetic calibration; any archived native calibration snapshot is hashed in inputs",
        "stereo_intrinsic_matrix": [[fx, 0., width / 2], [0., fy, height / 2], [0., 0., 1.]],
        "layout": [["third_oblique", "third_side"], ["cam0", "cam1"]],
        "panel_titles": titles,
        "fps": fps, "frames": count, "video_size": video_size, "sensor_resolution": [width, height],
        "duration_s": count / fps, "start_s": args.start_s, "end_s": end,
        "first_source_timestamp_ns": int(requested[0]), "last_source_timestamp_ns": int(requested[count - 1]),
        "limited_preview": count < total_count, "recorded_pose_frames": len(stamps),
        "frame_sampling": ("original native sample identities and timestamps; GT XYZ/SLERP evaluated at those timestamps"
            if native is not None else "explicit offline GT clock; linear XYZ and quaternion SLERP"),
        "maximum_source_bracket_s": float(np.max(stamps[right] - stamps[left]) * 1e-9),
        "simulation_steps": 0, "egl_device": args.egl_device}
    write_json(output / "manifest.json", manifest)
    shutil.copyfile(Path(__file__), output / "replay.py")
    with (output / "frame_timestamps.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        header = ["frame", "video_pts_s", "source_timestamp_ns", "gt_left_ns", "gt_right_ns", "interpolation_alpha", "stereo_source"]
        if native is not None:
            header += ["native_source_index"] + [f"cam{eye}_{key}" for eye in range(2) for key in
                ("relative_path", "timestamp_ns", "rendering_frame", "rendering_time_s", "sha256", "rgb_sha256")]
        writer.writerow(header)
        for i in range(count):
            row = [i, f"{i / fps:.9f}", int(requested[i]), int(stamps[left[i]]), int(stamps[right[i]]),
                   f"{alpha[i]:.12f}", args.stereo_source]
            if native is not None:
                row += [int(selected[i])] + [native["cameras"][eye][selected[i]][key] for eye in range(2) for key in
                    ("relative_path", "timestamp_ns", "rendering_frame", "rendering_time_s", "sha256", "rgb_sha256")]
            writer.writerow(row)
    camera_poses = (native["camera_poses"][selected[:count]].copy() if native is not None
                    else np.empty((count, 2, 4, 4)))
    baseline_errors, mount_errors, body_errors, image_ranges = [], [], [], []
    render_body_ids = np.asarray([model.body(Path(path).name).id for path in body_paths])
    previous_rgb, changing_frames = {}, {name: 0 for name in names}
    stereo_differences = []
    font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    font = ImageFont.truetype(font_path, 16) if Path(font_path).exists() else ImageFont.load_default()
    encoders = {}
    completed = False
    started = time.monotonic()
    options = mujoco.MjvOption()
    options.flags[mujoco.mjtVisFlag.mjVIS_CONVEXHULL] = False
    try:
        with mujoco.Renderer(model, height=height, width=width) as renderer:
            from OpenGL.GL import glGetString, GL_RENDERER
            manifest["gl_renderer"] = glGetString(GL_RENDERER).decode()
            encoders["four_views"] = Encoder(output / "four_views.mp4", video_size, fps)
            if not args.composite_only:
                for name in names:
                    encoders[name] = Encoder(output / f"{name}.mp4", (width, height), fps)
            for i in range(count):
                pose = poses[i]
                data.mocap_pos[mocap_ids] = pose[:, :3]
                data.mocap_quat[mocap_ids] = pose[:, [6, 3, 4, 5]]
                # Kinematics and camera transforms only; never mj_step / dynamics.
                mujoco.mj_kinematics(model, data)
                mujoco.mj_camlight(model, data)
                body_errors.append(float(np.max(np.abs(data.xpos[render_body_ids] - pose[:, :3]))))
                head_rotation = Rotation.from_quat(pose[head_id, 3:]).as_matrix()
                for eye in range(2):
                    camera_id = model.camera(f"cam{eye}").id
                    actual_position = data.cam_xpos[camera_id]
                    expected_position = pose[head_id, :3] + head_rotation @ sensors[f"cam{eye}_translation_head_m"]
                    expected_rotation = head_rotation @ opengl_rotation
                    mount_errors.append(max(float(np.max(np.abs(actual_position - expected_position))),
                                            float(np.max(np.abs(data.cam_xmat[camera_id].reshape(3, 3) - expected_rotation)))))
                    if native is None:
                        camera_poses[i, eye] = np.eye(4)
                        camera_poses[i, eye, :3, :3] = head_rotation @ optical_rotation
                        camera_poses[i, eye, :3, 3] = actual_position
                baseline = np.linalg.norm(camera_poses[i, 0, :3, 3] - camera_poses[i, 1, :3, 3])
                baseline_errors.append(abs(baseline - sensors["baseline_m"]))
                canvas = Image.new("RGB", video_size, (18, 24, 32))
                draw = ImageDraw.Draw(canvas)
                ranges = []
                stereo_pair = []
                for panel, (name, title) in enumerate(zip(names, titles)):
                    if panel >= 2 and native is not None:
                        rgb, _ = read_native_rgb(native["cameras"][panel - 2][selected[i]], (width, height))
                    else:
                        renderer.update_scene(data, camera=name, scene_option=options)
                        # Adjacent saved wall tiles cause shadow-map self-shadowing.
                        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = panel < 2
                        rgb = renderer.render()
                    if name in previous_rgb and np.any(previous_rgb[name] != rgb):
                        changing_frames[name] += 1
                    previous_rgb[name] = rgb.copy()
                    if panel >= 2:
                        stereo_pair.append(rgb.copy())
                    ranges.append(float(np.std(rgb)))
                    x, y = (panel % 2) * width, (panel // 2) * (height + band)
                    canvas.paste(Image.fromarray(rgb), (x, y + band))
                    draw.text((x + 10, y + 6), title, font=font, fill=(228, 236, 244))
                    draw.text((x + width - 146, y + 6), f"t = {requested[i] / 1e9:6.3f} s", font=font, fill=(152, 213, 228))
                    if name in encoders:
                        encoders[name].write(rgb)
                stereo_differences.append(float(np.mean(np.abs(
                    stereo_pair[0].astype(np.int16) - stereo_pair[1].astype(np.int16)))))
                image_ranges.append(ranges)
                encoders["four_views"].write(canvas)
                if i == 0:
                    canvas.save(output / "preview.png")
                if i == min(count - 1, count // 2):
                    canvas.save(output / "midpoint.png")
                if i == count - 1:
                    canvas.save(output / "last_frame.png")
                if i % fps == 0 or i == count - 1:
                    print(f"Frame {i + 1}/{count}, source t={requested[i] / 1e9:.3f}s, wall={time.monotonic() - started:.1f}s", flush=True)
        completed = True
    finally:
        for encoder in encoders.values():
            encoder.close(abort=not completed)
    np.savez_compressed(output / "camera_poses.npz", timestamp_ns=requested[:count],
                        T_world_cam_optical=camera_poses)
    probes = {name: verify_video(encoder.path, *(video_size if name == "four_views" else (width, height)),
                                fps, count) for name, encoder in encoders.items()}
    current_hashes = {key: sha256(Path(value["path"])) for key, value in source_files.items()}
    verification = {"passed": False, "scope": "video_replay_only", "source_validation": source_validation,
        "source_validations": source_validations, "videos": probes,
        "stereo_source": args.stereo_source,
        "native_rgb_validation": native["diagnostics"] if native is not None else None,
        "native_panels_match_source_pixels_before_encoding": True if native is not None else None,
        "native_source_indices_are_unique": len(set(selected[:count])) == count if native is not None else None,
        "native_frames_inserted_or_repeated": 0 if native is not None else None,
        "all_views_share_frame_timestamps": True, "simulation_steps": 0,
        "maximum_stereo_baseline_error_m": max(baseline_errors),
        "maximum_camera_mount_error": max(mount_errors),
        "maximum_body_position_replay_error_m": max(body_errors),
        "changed_frames_per_view": changing_frames,
        "minimum_stereo_mean_absolute_pixel_difference": min(stereo_differences),
        "minimum_frame_pixel_std_per_view": np.min(image_ranges, axis=0).tolist(),
        "source_files_unchanged": all(current_hashes[key] == value["sha256"] for key, value in source_files.items())}
    verification["passed"] = (all(p["passed"] for p in probes.values())
        and verification["source_files_unchanged"] and max(baseline_errors) < (1e-5 if native is not None else 1e-8)
        and max(mount_errors) < 1e-8 and max(body_errors) < 1e-8
        and (native is not None or (min(verification["minimum_frame_pixel_std_per_view"]) > 1.
            and (count == 1 or min(changing_frames.values()) > 0) and min(stereo_differences) > 0.)))
    write_json(output / "verification.json", verification)
    if not verification["passed"]:
        raise RuntimeError(f"Verification failed: {verification}")
    manifest.update(completed=True, wall_seconds=time.monotonic() - started,
                    videos=[encoder.path.name for encoder in encoders.values()])
    write_json(output / "manifest.json", manifest)
    print(json.dumps({"output": str(output), "frames": count, "fps": fps,
                      "duration_s": count / fps, "verification_passed": True}, ensure_ascii=False))


if __name__ == "__main__":
    main()
