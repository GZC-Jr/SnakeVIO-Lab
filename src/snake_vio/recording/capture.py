"""Real physics-only stepping, separately triggered rendering and actual state recording."""
import importlib.metadata
import numpy as np
from snake_vio.common.geometry import pose_matrix, matrix_pose
from snake_vio.common.io import CODE, write_json, write_yaml
from snake_vio.motion.targets import targets
from snake_vio.recording.schedule import Schedule
from snake_vio.recording.writer import Recorder
from snake_vio.simulation.app import make_world
from snake_vio.simulation.model_audit import audit_urdf, audit_usd
from snake_vio.simulation.scene import add_room, load_robot, prim_matrix
from snake_vio.sensors.rig import make_rig, StereoReader, read_imu, camera_optical_matrix


def collect(config, output):
    import omni.usd
    from isaacsim.core.prims import SingleArticulation
    from isaacsim.core.utils.types import ArticulationAction
    from pxr import UsdPhysics, PhysxSchema
    sim, sensors = config["simulation"], config["sensors"]
    np.random.seed(sim["seed"])
    rates = {"camera": sensors["camera_hz"], "imu": sensors["imu_hz"], "joint": sim["joint_hz"], "gt": sim["gt_hz"]}
    schedule = Schedule(sim["physics_hz"], rates, config["duration_s"])
    if sim["render_hz"] != sensors["camera_hz"]:
        raise ValueError("First pipeline requires rendering rate equal to camera capture rate")
    world = make_world(sim)
    configured_dt = float(world.get_physics_dt())
    actual_dt = configured_dt  # Replaced by the actual physics callback dt during warmup.
    latency = sensors["imu_delivery_latency_steps"]
    if latency != 1:
        raise ValueError("Pinned 4.5 IMU delivery timing must be explicitly reverified before changing latency")
    schedule = Schedule(sim["physics_hz"], rates, config["duration_s"], physics_dt_s=actual_dt, phases={"gt": -latency})
    stage = omni.usd.get_context().get_stage()
    add_room(stage, config["scene"])
    model = load_robot(stage, config["robot"])
    native_articulation = PhysxSchema.PhysxArticulationAPI.Apply(stage.GetPrimAtPath(model["base_path"]))
    native_articulation.CreateSolverPositionIterationCountAttr(config["robot"]["solver"]["position_iterations"])
    native_articulation.CreateSolverVelocityIterationCountAttr(config["robot"]["solver"]["velocity_iterations"])
    cameras, imu, imu_interface, configured_mounts = make_rig(stage, model["head_path"], sensors)
    articulation = world.scene.add(SingleArticulation(prim_path=model["base_path"], name="snake"))
    world.reset()
    names = list(articulation.dof_names)
    if len(names) != len(set(names)) or set(names) != set(model["usd_joint_names"]):
        raise RuntimeError(f"Actual simulation DOFs differ from audited USD joints: {names}")
    # SingleArticulation exposes DOF names but body names live on its 4.5 view.
    actual_body_names = list(articulation._articulation_view.body_names)
    physics_view = articulation._articulation_view._physics_view
    raw_paths = physics_view.link_paths
    body_paths = list(raw_paths[0]) if len(raw_paths) == 1 and isinstance(raw_paths[0], (list, tuple)) else list(raw_paths)
    if [path.rsplit('/', 1)[-1] for path in body_paths] != actual_body_names:
        raise RuntimeError("Native articulation link paths/order differ from body metadata")
    if any(not stage.GetPrimAtPath(path).HasAPI(UsdPhysics.RigidBodyAPI) for path in body_paths):
        raise RuntimeError("PhysX body names do not map to audited body Prims")
    if set(body_paths) != {config["robot"]["prim_path"] + "/" + name for name in actual_body_names}:
        raise RuntimeError("Actual rigid body view is incomplete")
    write_json(output / "runtime_model.json", {"dof_names": names, "body_paths": body_paths,
               "body_query": "native PhysX articulation get_link_transforms; quaternion xyzw",
               "authored_body_paths": model["authored_body_paths"], "limits_rad": model["limits_rad"]})
    for camera in cameras:
        camera.initialize()
    imu.initialize()
    articulation.set_joint_positions(np.zeros(len(names)))
    articulation.set_joint_velocities(np.zeros(len(names)))
    controller = articulation.get_articulation_controller()
    controller.set_gains(kps=np.full(len(names), config["robot"]["drive"]["stiffness"]),
                         kds=np.full(len(names), config["robot"]["drive"]["damping"]))
    actual_kp, actual_kd = controller.get_gains()
    actual_limits = np.asarray(articulation._articulation_view.get_dof_limits())[0]
    if not np.allclose(actual_limits, [model["limits_rad"][name] for name in names], atol=1e-6):
        raise RuntimeError("Actual PhysX DOF limits differ from audited USD limits")
    write_json(output / "runtime_model.json", {"dof_names": names, "body_paths": body_paths,
               "body_query": "native PhysX articulation get_link_transforms; quaternion xyzw",
               "authored_body_paths": model["authored_body_paths"], "limits_rad": actual_limits.tolist(),
               "actual_controller_kp": np.asarray(actual_kp).tolist(), "actual_controller_kd": np.asarray(actual_kd).tolist()})
    clock = {"dt": None, "count": 0}
    def observe_clock(step_dt):
        value = float(step_dt)
        if clock["dt"] is None:
            clock["dt"] = value
        elif value != clock["dt"]:
            raise RuntimeError("Actual physics callback timestep changed")
        clock["count"] += 1
    world.add_physics_callback("capture_clock", observe_clock)
    held_target = targets(config["motion"], names, 0., model["limits_rad"])
    controller.apply_action(ArticulationAction(joint_positions=held_target))
    reader = StereoReader(cameras, dict(sensors, min_image_std=config["validation"]["min_image_std"]),
                          config["validation"]["sensor_time_tolerance_s"])
    warmup_steps = int(sim["warmup_s"] * sim["physics_hz"])
    if warmup_steps / sim["physics_hz"] != sim["warmup_s"]:
        raise ValueError("Warmup must contain integral physics steps")
    for step in range(1, warmup_steps + 1):
        world.step(render=False)
        if step % schedule.periods["camera"] == 0:
            world.render()
    reader.read(world, sim["max_render_flushes"])
    actual_dt = clock["dt"]
    if actual_dt is None or clock["count"] != warmup_steps:
        raise RuntimeError("Warmup physics step count differs from requested count")
    schedule = Schedule(sim["physics_hz"], rates, config["duration_s"], physics_dt_s=actual_dt, phases={"gt": -latency})
    initial_clock_count = clock["count"]
    origin_s = float(world.current_time)
    read_imu(imu_interface, imu.prim_path, origin_s-latency*actual_dt, config["validation"]["sensor_time_tolerance_s"])
    T_world_head = prim_matrix(stage, model["head_path"])
    actual_mounts = {f"T_head_cam{i}_optical": (np.linalg.inv(T_world_head) @ camera_optical_matrix(camera)).tolist()
                     for i, camera in enumerate(cameras)}
    actual_mounts["T_head_imu0"] = (np.linalg.inv(T_world_head) @ prim_matrix(stage, imu.prim_path)).tolist()
    for name, mount in actual_mounts.items():
        if not np.allclose(mount, configured_mounts[name], atol=1e-7):
            raise RuntimeError(f"Actual sensor mount differs from configured mount: {name}")
    K = [camera.get_intrinsics_matrix().tolist() for camera in cameras]
    expected_focal_pixels = sensors["resolution"][0] * sensors["focal_length_mm"] / sensors["horizontal_aperture_mm"]
    if not all(abs(np.asarray(k)[0, 0] - expected_focal_pixels) < 1e-4 for k in K):
        raise RuntimeError("Scene camera intrinsics differ from configuration")
    calibration = output / "calibration"
    calibration.mkdir()
    T_cam0_cam1 = np.linalg.inv(actual_mounts["T_head_cam0_optical"]) @ np.array(actual_mounts["T_head_cam1_optical"])
    write_yaml(calibration / "stereo.yaml", {"synthetic": True, "name": sensors["name"],
               "resolution": sensors["resolution"], "K_cam0": K[0], "K_cam1": K[1],
               "distortion_model": "pinhole", "distortion_coefficients": [], "mounts": actual_mounts,
               "T_cam0_cam1": T_cam0_cam1.tolist(), "baseline_m": float(np.linalg.norm(T_cam0_cam1[:3, 3])),
               "usd_camera_attributes": [{name: camera.prim.GetAttribute(name).Get() for name in
                                           ("focalLength", "horizontalAperture", "verticalAperture")} for camera in cameras],
               "lens_convention": "NVIDIA 4.5 lens attribute values; API setters scale by ten; pinhole projection checked in render smoke"})
    write_yaml(calibration / "imu.yaml", {"synthetic": True, "T_head_imu0": actual_mounts["T_head_imu0"],
               "api": "isaacsim.sensors.physics._sensor.get_sensor_reading", "read_gravity": True,
               "use_latest_data": True, "output": "specific_force", "conversion": "identity; no second gravity adjustment",
               "delivery_latency_physics_steps": latency, "timestamp_representation": "float32",
               "noise": sensors["imu_noise"], "filters": sensors["imu_filter_sizes"]})
    write_yaml(output / "capture_config.yaml", config)
    audit = {"urdf": audit_urdf(CODE / "assets/robots/snake_robot"),
             "usd": audit_usd(CODE / config["robot"]["asset"])}
    write_json(output / "model_audit.json", audit)
    metadata = {"schema_version": 1, "real_simulation": True, "synthetic_calibration": True,
                "sequence_id": config["sequence_id"], "simulation_origin_s": origin_s,
                "duration_s": config["duration_s"], "physics_hz": schedule.hz, "requested_hz": rates,
                "actual_physics_dt_s": actual_dt, "clock_quantization": "API float timestep; timestamps use integer step times exact rationalized API dt",
                "configured_physics_dt_s": configured_dt, "clock_dt_source": "actual physics callback argument",
                "actual_solver_type": world.get_physics_context().get_solver_type(),
                "sample_phase_steps": {"camera": 0, "joint": 0, "gt": -latency, "imu": -latency},
                "imu_delivery_latency_steps": latency, "imu_timestamp_representation": "float32",
                "expected_counts": {name: schedule.count(name) for name in rates},
                "dof_names": names, "body_paths": body_paths, "authored_body_paths": model["authored_body_paths"],
                "urdf_link_names": list(audit["urdf"]["links"]),
                "body_list_difference": "Actual articulation body names are recorded; no fixed-joint merging is assumed",
                "base_constraint": config["robot"]["base_constraint"], "mass_overrides": model["mass_overrides"],
                "actual_controller_kp": np.asarray(actual_kp).tolist(), "actual_controller_kd": np.asarray(actual_kd).tolist(),
                "actual_dof_limits_rad": actual_limits.tolist(),
                "hardware_independent_actuators": None,
                "omitted_urdf_links": sorted(set(audit["urdf"]["links"]) - {path.rsplit('/', 1)[-1] for path in body_paths}),
                "usd_sha256": audit["usd"]["usd_sha256"], "urdf_sha256": audit["urdf"]["urdf_sha256"],
                "seed": sim["seed"], "versions": {name: importlib.metadata.version(name) for name in ("isaacsim", "omniverse-kit", "numpy", "torch")},
                "requested_gpu_index": sim["gpu_index"], "render_device_evidence": "kit.log GPU table",
                "frames": "world Z-up; camera optical RDF; IMU configured axes", "quaternion_order": "xyzw",
                "timestamp_unit": "ns", "timestamp_origin": "after warmup; simulation_origin_s", "capture_completed": False}
    if config.get("capture_stage") is not None:
        metadata["capture_stage"] = config["capture_stage"]
    write_yaml(output / "metadata.yaml", metadata)
    stage.Flatten().Export(str(output / "derived_scene.usda"))
    writer = Recorder(output, names, png_compression_level=sim["png_compression_level"])
    head_index = body_paths.index(model["head_path"])
    write_json(output / "status.json", {"state": "collecting", "origin_s": origin_s})

    def state_matrices():
        # Standalone rigid body views exclude articulation links in PhysX 4.5.
        # Native articulation tensors contain actual link poses in xyz + xyzw.
        transforms = np.asarray(physics_view.get_link_transforms())[0]
        if transforms.shape != (len(body_paths), 7):
            raise RuntimeError("Native articulation transform count differs from actual body list")
        matrices = [pose_matrix(row[:3], row[3:7]) for row in transforms]
        camera_matrices = [camera_optical_matrix(camera) for camera in cameras]
        imu_matrix = prim_matrix(stage, imu.prim_path)
        for key, matrix in list(zip(("T_head_cam0_optical", "T_head_cam1_optical"), camera_matrices)) + [("T_head_imu0", imu_matrix)]:
            expected = matrices[head_index] @ np.array(actual_mounts[key])
            if not np.allclose(expected, matrix, atol=2e-5):
                raise RuntimeError(f"USD sensor pose differs from actual PhysX parent: {key}")
        return matrices, camera_matrices, imu_matrix

    try:
        for step in range(1, schedule.steps + 1):
            current_target = targets(config["motion"], names, step * actual_dt, model["limits_rad"])
            # Rewriting identical drive targets wakes sleeping articulations in PhysX.
            # A static position drive keeps its target without further writes.
            if not np.array_equal(current_target, held_target):
                controller.apply_action(ArticulationAction(joint_positions=current_target))
                held_target = current_target.copy()
            world.step(render=False)
            expected_time = origin_s + step * actual_dt
            if clock["count"] - initial_clock_count != step or abs(float(world.current_time) - expected_time) > 1e-7:
                raise RuntimeError(f"Physics counter/clock diverged: step={step}, actual={world.current_time}, expected={expected_time}, dt={actual_dt}")
            timestamp = schedule.timestamp_ns(step)
            if schedule.due("camera", step):
                frames = reader.read(world, sim["max_render_flushes"])
                _, camera_matrices, _ = state_matrices()
                for i, (frame, matrix) in enumerate(zip(frames, camera_matrices)):
                    writer.image(f"cam{i}", timestamp, frame)
                    writer.pose("images", timestamp, matrix, prefix=(f"cam{i}", frame["rendering_frame"]))
            if schedule.due("imu", step):
                source_step = step-latency
                source_timestamp = schedule.timestamp_ns(source_step)
                sensor_time, omega, force, raw_orientation = read_imu(imu_interface, imu.prim_path,
                    origin_s + source_step*actual_dt, config["validation"]["sensor_time_tolerance_s"])
                writer.row("imu", [source_timestamp, *omega, *force])
                writer.row("imu_raw", [source_timestamp, sensor_time, *omega, *force, *raw_orientation])
            if schedule.due("joint", step):
                positions, velocities = np.asarray(articulation.get_joint_positions()), np.asarray(articulation.get_joint_velocities())
                if positions.shape != (len(names),) or not np.isfinite(np.r_[positions, velocities]).all():
                    raise RuntimeError("Invalid actual joint state")
                writer.row("joint", [timestamp, *np.column_stack((positions, velocities)).ravel()])
                writer.row("target", [timestamp, *current_target])
            if schedule.due("gt", step):
                body_matrices, camera_matrices, imu_matrix = state_matrices()
                writer.pose("gt_camera", timestamp, camera_matrices[0])
                writer.pose("gt_camera1", timestamp, camera_matrices[1])
                writer.pose("gt_imu", timestamp, imu_matrix)
                for body_path, matrix in zip(body_paths, body_matrices):
                    writer.pose("bodies", timestamp, matrix, prefix=(body_path,))
            if step % schedule.hz == 0:
                print(f"Collected {step // schedule.hz}/{config['duration_s']} simulation seconds", flush=True)
    finally:
        writer.close()
    metadata.update(capture_completed=True, actual_simulation_duration_s=float(world.current_time) - origin_s)
    write_yaml(output / "metadata.yaml", metadata)
    world.stop()
    return {"simulation_seconds": metadata["actual_simulation_duration_s"], "expected_counts": metadata["expected_counts"]}


def main(argv=None):
    """Internal Isaac Sim worker, launched by the unified supervisor."""
    import argparse
    from pathlib import Path
    import traceback
    from snake_vio.common.io import inside, load_sequence
    from snake_vio.recording.capture_contract import apply_capture_options
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=["render-smoke", "collect"], required=True)
    parser.add_argument("--sequence", type=Path, default=CODE / "configs/sequences/S01_formal.yaml")
    parser.add_argument("--capture-stage", choices=["smoke", "formal", "repeat"])
    parser.add_argument("--duration-s", type=float)
    parser.add_argument("--gpu", type=int)
    args = parser.parse_args(argv)
    output = inside(args.output)
    config = load_sequence(args.sequence)
    try:
        apply_capture_options(config, mode=args.mode, capture_stage=args.capture_stage, duration_s=args.duration_s)
    except ValueError as error:
        parser.error(str(error))
    if args.gpu is not None:
        config["simulation"]["gpu_index"] = args.gpu
    write_yaml(output / "capture_config.yaml", config)
    app = None
    try:
        from snake_vio.simulation.app import start_app, render_smoke
        app = start_app(config["simulation"], output)
        write_json(output / "status.json", {"state": "app_started", "mode": args.mode})
        if args.mode == "render-smoke":
            result = render_smoke(config, output)
            state = "render_verified"
        else:
            result = collect(config, output)
            state = "captured"
        write_json(output / "status.json", {"state": state, "mode": args.mode, "result": result})
    except BaseException as exc:
        write_json(output / "status.json", {"state": "failed", "mode": args.mode, "error": repr(exc), "traceback": traceback.format_exc()})
        raise
    finally:
        if app is not None:
            from snake_vio.sensors.rig import release_cameras
            from isaacsim.core.api import World
            import gc
            release_cameras()
            World.clear_instance()
            gc.collect()
            app.close()


if __name__ == "__main__":
    main()
