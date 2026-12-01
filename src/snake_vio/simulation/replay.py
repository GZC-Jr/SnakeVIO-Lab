#!/usr/bin/env python3
"""Render recorded snake poses into a synchronized 2x2 video.

Top: two fixed third-person cameras. Bottom: head-mounted cam0 / cam1.
Uses archived USD visual meshes and the rollout's room/camera configuration.
Stereo is rendered offline from GT, independently of any recorded RGB stream.
No physics is stepped. Positions are linearly interpolated and orientations
SLERPed from the recorded 200 Hz body poses to the common video clock.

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
    box("floor", [0, 0, -.025], room["floor_size_m"], [.3, .3, .3])
    tile = room["checker_tile_m"]
    ny, nz = [round(room[key] / tile) for key in ("checker_y_extent_m", "checker_z_extent_m")]
    for iy in range(ny):
        for iz in range(nz):
            color = [.8, .75, .6] if (iy + iz) % 2 else [.035, .05, .065]
            box(f"wall_{iy}_{iz}", [room["wall_x_m"], (iy - ny / 2 + .5) * tile, (iz + .5) * tile],
                [.02, tile, tile], color)
    for index, obj in enumerate(room["cubes"]):
        box(f"object_{index}", obj["position"], obj["scale"], obj["color"])
    # Local OpenGL illumination; scene geometry/colors reproduce the saved room.
    spec.worldbody.add_light(name="key", pos=[-1, -1, 2], dir=[1., .3, -1],
                             type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, castshadow=True, diffuse=[.6, .6, .6],
                             ambient=[.3, .3, .3], specular=[.05, .05, .05])
    spec.worldbody.add_light(name="fill", pos=[1, 1, 1], dir=[-1, -1, -1],
                             type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, castshadow=False, diffuse=[.25, .25, .25])


def fixed_cameras(spec, poses, local_bounds, width, height):
    rotations = Rotation.from_quat(poses[..., 3:].reshape(-1, 4)).as_matrix().reshape(poses.shape[:2] + (3, 3))
    world = np.einsum("nbij,bkj->nbki", rotations, local_bounds) + poses[..., None, :3]
    points = world.reshape(-1, 3)
    low, high = points.min(axis=0), points.max(axis=0)
    target = (low + high) / 2
    fovy = 42.
    tangent_y = math.tan(math.radians(fovy / 2))
    tangent_x = tangent_y * width / height
    cameras = []
    for name, direction in [("third_oblique", [.25, -.65, .9]), ("third_side", [0, -1, .18])]:
        backward = np.asarray(direction, dtype=float)
        backward /= np.linalg.norm(backward)
        quat = camera_quat(target + backward, target)
        rotation = Rotation.from_quat(quat[[1, 2, 3, 0]]).as_matrix()
        local = (points - target) @ rotation
        distance = max(float(np.max(local[:, 2] + np.abs(local[:, 0]) / tangent_x)),
                       float(np.max(local[:, 2] + np.abs(local[:, 1]) / tangent_y))) * 1.18
        position = target + backward * max(distance, .35)
        spec.worldbody.add_camera(name=name, pos=position, quat=quat, fovy=fovy)
        cameras.append({"name": name, "position_world_m": position.tolist(),
                        "quaternion_world_camera_wxyz": quat.tolist(), "fovy_deg": fovy})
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
    result = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate,nb_read_frames,duration,codec_name",
        "-of", "json", str(path)], text=True))["streams"][0]
    numerator, denominator = map(int, result["r_frame_rate"].split("/"))
    result["passed"] = (result["width"] == width and result["height"] == height
                        and abs(numerator / denominator - fps) < 1e-6
                        and int(result["nb_read_frames"]) == frames
                        and abs(float(result["duration"]) - frames / fps) < 1e-3)
    if not result["passed"]:
        raise RuntimeError(f"Video verification failed: {path}: {result}")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rollout", type=Path, required=True, help="Live or archived Newton rollout")
    parser.add_argument("--output", type=Path, help="New directory under workspace/outputs/reports")
    parser.add_argument("--task-root", type=Path, help="Runtime caches under workspace/scratch; unique by default")
    parser.add_argument("--fps", type=int, help="Default: saved camera_hz (30 for supplied rollout)")
    parser.add_argument("--start-s", type=float, default=0., help="Video clock origin; first frame is start+1/fps")
    parser.add_argument("--end-s", type=float, help="Default: last recorded body timestamp")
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
    global mujoco, Usd, UsdGeom, UsdShade, UsdPhysics
    import mujoco
    from pxr import Usd, UsdGeom, UsdShade, UsdPhysics
    from PIL import Image, ImageDraw, ImageFont
    import yaml
    for executable in ("ffmpeg", "ffprobe"):
        if not shutil.which(executable):
            raise FileNotFoundError(executable)
    config_path, model_path, poses_path, usd_path = [rollout / name for name in (
        "capture_config.yaml", "newton_model.json", "groundtruth/body_poses.csv", "model/robot_newton.usda")]
    config = yaml.safe_load(config_path.read_text())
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
    spec = mujoco.MjSpec()
    spec.modelname = "recorded_snake_four_views"
    spec.visual.global_.offwidth = width
    spec.visual.global_.offheight = height
    spec.visual.map.znear = .001
    spec.visual.map.zfar = 5.
    spec.visual.quality.shadowsize = 2048
    spec.visual.headlight.active = 0
    spec.option.disableflags = int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    print("Importing archived visual meshes and saved room...", flush=True)
    mesh_info, local_bounds = import_visuals(spec, usd_path, body_paths)
    build_room(spec, config["scene"])
    observers, bounds = fixed_cameras(spec, poses, local_bounds, width, height)
    head_path = config["robot"]["prim_path"] + "/" + config["robot"]["head_relative"]
    head_id = body_paths.index(head_path)
    # Optical axes (+X right,+Y down,+Z forward) -> OpenGL (+X right,+Y up,-Z forward).
    optical_rotation = np.asarray(sensors["R_head_optical"], dtype=float)
    opengl_rotation = optical_rotation @ np.diag([1., -1., -1.])
    camera_rotation = Rotation.from_matrix(opengl_rotation).as_quat()[[3, 0, 1, 2]]
    fovy = math.degrees(2 * math.atan(sensors["vertical_aperture_mm"] / (2 * sensors["focal_length_mm"])))
    fx = width * sensors["focal_length_mm"] / sensors["horizontal_aperture_mm"]
    fy = height * sensors["focal_length_mm"] / sensors["vertical_aperture_mm"]
    if not np.isclose(fx, fy):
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
    titles = ["THIRD PERSON / OBLIQUE", "THIRD PERSON / SIDE", "STEREO / LEFT (cam0)", "STEREO / RIGHT (cam1)"]
    band = 32
    video_size = (2 * width, 2 * (height + band))
    source_files = {name: {"path": str(path), "sha256": sha256(path)} for name, path in (
        ("body_poses", poses_path), ("config", config_path), ("body_mapping", model_path), ("visual_usd", usd_path))}
    source_validation = None
    for name in ("gait_validation.json", "validation.json"):
        path = rollout / name
        if path.is_file():
            result = json.loads(path.read_text())
            source_validation = {"file": name, "passed": result.get("passed"), "errors": result.get("errors", [])}
            source_files["source_validation"] = {"path": str(path), "sha256": sha256(path)}
            break
    manifest = {"completed": False, "source_rollout": str(rollout), "inputs": source_files,
        "source_validation": source_validation,
        "script_sha256": sha256(Path(__file__)), "renderer": "MuJoCo OpenGL EGL; archived USD visual geometry",
        "versions": {"mujoco": mujoco.__version__, "numpy": np.__version__},
        "source_rgb_recorded": config.get("record_sensors", True),
        "stereo_source": "offline rendering of saved GT and configured synthetic camera calibration",
        "scene": config["scene"],
        "lighting": "OpenGL key/fill and neutral gradient background; original dome lighting is not reproduced",
        "stereo_shadows": False,
        "meshes": mesh_info, "body_order": body_paths, "robot_world_bounds": bounds,
        "third_person_cameras": observers, "stereo_calibration": sensors,
        "stereo_intrinsic_matrix": [[fx, 0., width / 2], [0., fy, height / 2], [0., 0., 1.]],
        "layout": [["third_oblique", "third_side"], ["cam0", "cam1"]],
        "fps": fps, "frames": count, "video_size": video_size, "sensor_resolution": [width, height],
        "duration_s": count / fps, "start_s": args.start_s, "end_s": end,
        "limited_preview": count < total_count, "recorded_pose_frames": len(stamps),
        "frame_sampling": "one shared clock; linear XYZ + quaternion SLERP between measured GT samples",
        "maximum_source_bracket_s": float(np.max(stamps[right] - stamps[left]) * 1e-9),
        "simulation_steps": 0, "egl_device": args.egl_device}
    write_json(output / "manifest.json", manifest)
    shutil.copyfile(Path(__file__), output / "replay.py")
    with (output / "frame_timestamps.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["frame", "video_pts_s", "source_timestamp_ns", "gt_left_ns", "gt_right_ns", "interpolation_alpha"])
        writer.writerows((i, f"{i / fps:.9f}", int(requested[i]), int(stamps[left[i]]),
                          int(stamps[right[i]]), f"{alpha[i]:.12f}") for i in range(count))
    camera_poses = np.empty((count, 2, 4, 4))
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
                    renderer.update_scene(data, camera=name, scene_option=options)
                    # Adjacent saved wall tiles cause shadow-map self-shadowing.
                    # Keep observer ground shadows, but render clean stereo images.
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
    verification = {"passed": False, "scope": "video_replay_only", "source_validation": source_validation, "videos": probes,
        "all_views_share_frame_timestamps": True, "simulation_steps": 0,
        "maximum_stereo_baseline_error_m": max(baseline_errors),
        "maximum_camera_mount_error": max(mount_errors),
        "maximum_body_position_replay_error_m": max(body_errors),
        "changed_frames_per_view": changing_frames,
        "minimum_stereo_mean_absolute_pixel_difference": min(stereo_differences),
        "minimum_frame_pixel_std_per_view": np.min(image_ranges, axis=0).tolist(),
        "source_files_unchanged": all(current_hashes[key] == value["sha256"] for key, value in source_files.items())}
    verification["passed"] = (all(p["passed"] for p in probes.values())
        and verification["source_files_unchanged"] and max(baseline_errors) < 1e-8
        and max(mount_errors) < 1e-8 and max(body_errors) < 1e-8
        and min(verification["minimum_frame_pixel_std_per_view"]) > 1.
        and (count == 1 or min(changing_frames.values()) > 0) and min(stereo_differences) > 0.)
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
