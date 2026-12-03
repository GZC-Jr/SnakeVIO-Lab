"""Offline validation. Missing/failed captures can never pass or be archived."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image
from snake_vio.common.geometry import pose_matrix, static_specific_force
from snake_vio.common.io import load_yaml
from snake_vio.recording.schedule import Schedule
from snake_vio.recording.capture_contract import (
    has_ground_capture_evidence, is_ground_capture, is_profiled_ground_capture, is_low_texture_capture,
    has_terrain_evidence, required_ground_repeats, is_terrain_capture,
    validate_ground_diagnostic_contract, is_terrain_native_route_capture,
)


def csv_rows(path):
    with Path(path).open(newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        rows = list(reader)
    if not fields or len(fields) != len(set(fields)) or any(None in row or None in row.values() for row in rows):
        raise ValueError(f"Malformed CSV: {path}")
    return fields, rows


def matrix(row):
    return pose_matrix([float(row[k]) for k in ("px", "py", "pz")],
                       [float(row[k]) for k in ("qx", "qy", "qz", "qw")])


def validate_sequence(path, *, diagnostic=False):
    path = Path(path).resolve()
    result = {"schema_version": 1, "passed": False, "errors": [], "channels": {}, "statistics": {}}
    result["validator_source_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    errors = result["errors"]
    def require(condition, message):
        if not condition:
            errors.append(message)
    try:
        for file in path.rglob("*"):
            require(not file.is_symlink(), f"Symlink is not independently readable: {file.relative_to(path)}")
        meta = load_yaml(path / "metadata.yaml")
        payload_file=path/'payload_manifest.json'
        require(not meta.get('payload_checksums_required',False) or payload_file.is_file(),'Missing raw payload checksums')
        if payload_file.is_file():
            payload=json.loads(payload_file.read_text())
            files={str(f.relative_to(path)) for f in path.rglob('*') if f.is_file() and f.name not in ('payload_manifest.json','validation.json')}
            require(files==set(payload['sha256']),'Raw payload file list differs from sealed manifest')
            for relative,digest in payload['sha256'].items():
                file=(path/relative).resolve()
                require(file.is_relative_to(path) and hashlib.sha256(file.read_bytes()).hexdigest()==digest,
                        f'Raw payload SHA-256 mismatch: {relative}')
        newton = meta.get("backend") == "isaaclab3_newton"
        result["schema_version"] = meta["schema_version"]
        config = load_yaml(path / "capture_config.yaml")
        if diagnostic:
            validate_ground_diagnostic_contract(config)
            result.update(acceptance_scope='native ground diagnostic evidence only', freeze_eligible=False)
        elif has_ground_capture_evidence(config) and not is_ground_capture(config):
            require(False, 'Native ground diagnostics cannot pass formal sequence validation; use diagnostic mode')
        require(meta['sequence_id']==config['sequence_id'], 'Sequence ID differs from capture configuration')
        stereo = load_yaml(path / "calibration/stereo.yaml")
        imu_cal = load_yaml(path / "calibration/imu.yaml")
        result["duration_s"] = float(meta["duration_s"])
        require(meta.get("real_simulation") is True, "Not marked as real simulation")
        require(meta.get("capture_completed") is True, "Capture did not complete")
        require(meta["timestamp_unit"] == "ns" and meta["quaternion_order"] == "xyzw", "Unsupported time/quaternion convention")
        require(stereo.get("synthetic") is True and imu_cal.get("synthetic") is True and meta.get("synthetic_calibration") is True,
                "Synthetic calibration declaration is inconsistent")
        sim, sensor, thresholds = config["simulation"], config["sensors"], config["validation"]
        rates = {"camera": sensor["camera_hz"], "imu": sensor["imu_hz"], "joint": sim["joint_hz"], "gt": sim["gt_hz"]}
        require(meta["requested_hz"] == rates and meta["physics_hz"] == sim["physics_hz"], "Requested sampling metadata differs from configuration")
        require(meta["duration_s"] == config["duration_s"], "Duration differs from actual configuration")
        schedule = Schedule(sim["physics_hz"], rates, config["duration_s"], physics_dt_s=meta["actual_physics_dt_s"], phases=meta["sample_phase_steps"])
        require(abs(meta["actual_simulation_duration_s"] - schedule.steps * meta["actual_physics_dt_s"]) < 1e-7,
                "Actual duration differs from actual API timestep times integer step count")
        result["actual_simulation_duration_s"] = meta["actual_simulation_duration_s"]
        result["nominal_duration_error_s"] = meta["actual_simulation_duration_s"] - config["duration_s"]
        source = json.loads((path / "provenance/source_manifest.json").read_text())
        require(len(source["git_commit"]) == 40, "Missing actual Git commit")
        for relative, expected_hash in source["source_sha256"].items():
            file = path / "provenance/source" / relative
            require(file.resolve().is_relative_to(path), "Source snapshot path escapes sequence")
            require(hashlib.sha256(file.read_bytes()).hexdigest() == expected_hash, f"Source snapshot mismatch: {relative}")
        names = meta["dof_names"]
        require(len(names) == len(set(names)) and set(names) == set(config["robot"]["expected_usd_revolute_names"]), "Actual DOF mapping is inconsistent")
        require(meta["body_paths"] and len(meta["body_paths"]) == len(set(meta["body_paths"])), "Empty/duplicate actual body mapping")
        require(set(meta["body_paths"]).issubset(set(meta["authored_body_paths"])), "Actual bodies not contained in original authored USD")
        channels = {}

        def channel(name, relative, rate_key, expected_fields=None):
            fields, rows = csv_rows(path / relative)
            if expected_fields is not None:
                require(fields == expected_fields, f"{name}: fields/order differ from declared mapping")
            numeric_exceptions = {"filename", "body", "camera"}
            for row in rows:
                for key, value in row.items():
                    if key not in numeric_exceptions:
                        require(np.isfinite(float(value)), f"{name}: nonfinite {key}")
            times = np.array([int(row["timestamp_ns"]) for row in rows], dtype=np.int64)
            expected = np.array([schedule.timestamp_ns(step) for step in schedule.sample_steps(rate_key)])
            require(len(times) == len(expected), f"{name}: expected {len(expected)} samples, got {len(times)}")
            require(np.all(np.diff(times) > 0), f"{name}: non-monotonic/duplicate timestamp")
            require(len(times) == len(expected) and np.all(np.abs(times-expected) <= thresholds["timestamp_tolerance_ns"]), f"{name}: off-grid/missing timestamps")
            info = {"count": len(times), "requested_hz": rates[rate_key], "expected_count": len(expected)}
            if len(times) > 1:
                intervals = np.diff(times)
                info.update(measured_hz=float((len(times)-1)*1e9/(times[-1]-times[0])),
                            interval_min_ns=int(intervals.min()), interval_max_ns=int(intervals.max()),
                            interval_mean_ns=float(intervals.mean()), missing_samples=max(0, len(expected)-len(times)))
            result["channels"][name] = info
            channels[name] = rows
            return rows, times

        pose_fields = ["timestamp_ns", "px", "py", "pz", "qx", "qy", "qz", "qw"]
        cam_rows = []
        source_image_inodes = set()
        for index in range(2):
            name = f"cam{index}"
            rows, times = channel(name, f"{name}/data.csv", "camera", ["timestamp_ns", "filename", "rendering_frame", "rendering_time_s"])
            frame_ids = np.array([int(row["rendering_frame"]) for row in rows])
            require(np.all(np.diff(frame_ids) > 0), f"{name}: stale render frame ID")
            if has_terrain_evidence(config):
                require(len(frame_ids) > 0 and frame_ids[0] > 0 and np.all(np.diff(frame_ids) == 1),
                        f'{name}: missing native terrain renderer frame identity')
            indexed_files = [(path/name/row['filename']).resolve() for row in rows]
            actual_files = {file.resolve() for file in (path/name/'data').glob('*.png')}
            require(len(indexed_files) == len(set(indexed_files)), f'{name}: duplicate image filename/reference')
            require(set(indexed_files) == actual_files, f'{name}: indexed/actual PNG file sets differ')
            hashes, contrasts, exposures = set(), [], []
            for row in rows:
                file = path / name / row["filename"]
                require(file.resolve().is_relative_to(path / name / "data"), f"{name}: image escapes data directory")
                if is_profiled_ground_capture(config) or diagnostic or has_terrain_evidence(config):
                    stat = file.stat()
                    identity = (stat.st_dev, stat.st_ino)
                    require(identity not in source_image_inodes, f'{name}: reused source image inode')
                    source_image_inodes.add(identity)
                with Image.open(file) as image:
                    require(image.format == "PNG" and image.mode == "RGB", f"{name}: expected RGB PNG")
                    require(list(image.size) == sensor["resolution"], f"{name}: invalid resolution")
                    pixels = np.array(image)
                contrast = float(pixels.astype(float).std(axis=(0, 1)).mean())
                contrasts.append(contrast)
                require(contrast >= thresholds["min_image_std"], f"{name}: empty/insufficient spatial contrast")
                if is_low_texture_capture(config) or has_terrain_evidence(config):
                    from snake_vio.evaluation.texture import image_exposure
                    exposure = image_exposure(pixels)
                    require(exposure['passed'], f'{name}: invalid native image exposure')
                    if has_terrain_evidence(config):
                        exposures.append(exposure)
                hashes.add(hashlib.sha256(file.read_bytes()).hexdigest())
                expected_time = meta["simulation_origin_s"] + int(row["timestamp_ns"]) / 1e9
                require(abs(float(row["rendering_time_s"]) - expected_time) <= thresholds["sensor_time_tolerance_s"], f"{name}: cached image timestamp does not match physics time")
            require(len(list((path / name / "data").glob("*.png"))) == len(rows), f"{name}: unindexed/missing images")
            result["channels"][name].update(unique_pixel_hashes=len(hashes), min_spatial_contrast=min(contrasts, default=0.))
            if exposures:
                result['channels'][name]['all_frame_exposure'] = {
                    'count': len(exposures), 'invalid_frame_count': sum(not item['passed'] for item in exposures),
                    **{key+'_range': [min(item[key] for item in exposures), max(item[key] for item in exposures)]
                       for key in ('luminance_mean', 'luminance_std', 'dark_fraction', 'bright_fraction')}}
            cam_rows.append(rows)
        require([(r['timestamp_ns'], r['rendering_frame'], r['rendering_time_s']) for r in cam_rows[0]] ==
                [(r['timestamp_ns'], r['rendering_frame'], r['rendering_time_s']) for r in cam_rows[1]], "Left/right frames are not synchronous")
        imu_rows, imu_times = channel("imu", "imu0/data.csv", "imu", ["timestamp_ns", "wx", "wy", "wz", "fx", "fy", "fz"])
        if newton:
            from snake_vio.sensors.newton_rig import RAW_FIELDS
            raw_fields = RAW_FIELDS
        else:
            raw_fields = ["timestamp_ns", "sensor_time_s", "wx", "wy", "wz", "ax", "ay", "az", "qx", "qy", "qz", "qw"]
        raw_rows, raw_times = channel("imu_raw", "imu0/raw.csv", "imu", raw_fields)
        for actual, raw in zip(imu_rows, raw_rows):
            require(actual["timestamp_ns"] == raw["timestamp_ns"], "Raw/output IMU timestamps differ")
            native_time = float(raw["sensor_time_s"])
            precision_bound = 0. if newton else abs(float(np.spacing(np.float32(native_time)))) / 2.
            require(abs(native_time - meta["simulation_origin_s"] - int(raw["timestamp_ns"])/1e9) <= thresholds["sensor_time_tolerance_s"] + precision_bound, "Raw IMU sensor time is stale")
            require(np.allclose([float(actual[k]) for k in ('wx','wy','wz','fx','fy','fz')],
                                [float(raw[k]) for k in ('wx','wy','wz','ax','ay','az')], atol=1e-10, rtol=0), "IMU output violates declared identity conversion")
            if not newton:
                q = np.array([float(raw[k]) for k in ('qx','qy','qz','qw')])
                require(abs(np.linalg.norm(q)-1) <= thresholds["quaternion_norm_tolerance"], "Raw IMU orientation is invalid")
        require(imu_cal["read_gravity"] is True and imu_cal["output"] == "specific_force", "Unsupported IMU gravity convention")
        joint_fields = ["timestamp_ns"] + [f"{n}:{suffix}" for n in names for suffix in ("position_rad", "velocity_rad_s")]
        joints, joint_times = channel("joint", "encoder/data.csv", "joint", joint_fields)
        desired, desired_times = channel("target", "encoder/target.csv", "joint", ["timestamp_ns"] + [f"{n}:target_rad" for n in names])
        joint_error = []
        for actual, target in zip(joints, desired):
            require(actual["timestamp_ns"] == target["timestamp_ns"], "Joint target/actual timestamp mismatch")
            joint_error.extend(abs(float(actual[f"{name}:position_rad"])-float(target[f"{name}:target_rad"])) for name in names)
        result["statistics"]["joint_tracking_max_error_rad"] = max(joint_error, default=0.)
        if "max_joint_tracking_error_rad" in thresholds and not is_terrain_native_route_capture(config):
            require(max(joint_error, default=0.) <= thresholds["max_joint_tracking_error_rad"], "Motion tracking error exceeds configured tolerance")
        pose_rows = {}
        for key, filename in (("camera", "camera"), ("camera1", "camera1"), ("imu_pose", "imu")):
            rows, _ = channel(key, f"groundtruth/{filename}_pose.csv", "gt", pose_fields)
            pose_rows[key] = {row["timestamp_ns"]: row for row in rows}
            for row in rows:
                q = np.array([float(row[k]) for k in ("qx", "qy", "qz", "qw")])
                require(abs(np.linalg.norm(q)-1.) <= thresholds["quaternion_norm_tolerance"], f"{key}: quaternion is not unit")
                matrix(row)
        _, body_rows = csv_rows(path / "groundtruth/body_poses.csv")
        grouped = {name: [] for name in meta["body_paths"]}
        for row in body_rows:
            require(row["body"] in grouped, f"Unexpected body: {row['body']}")
            matrix(row)
            require(abs(np.linalg.norm([float(row[k]) for k in ('qx','qy','qz','qw')])-1)<=thresholds['quaternion_norm_tolerance'],
                    'Body GT quaternion is not unit')
            if row["body"] in grouped:
                grouped[row["body"]].append(row)
        expected_gt = [schedule.timestamp_ns(step) for step in schedule.sample_steps('gt')]
        for name, rows in grouped.items():
            require([int(row["timestamp_ns"]) for row in rows] == expected_gt, f"Incomplete/non-monotonic GT body: {name}")
        result["channels"]["body_poses"] = {"count": len(body_rows), "body_count": len(grouped), "per_body_hz": rates["gt"]}
        head = config["robot"]["prim_path"] + "/" + config["robot"]["head_relative"]
        head_rows = {row["timestamp_ns"]: row for row in grouped[head]}
        transforms = {"camera": stereo["mounts"]["T_head_cam0_optical"], "camera1": stereo["mounts"]["T_head_cam1_optical"], "imu_pose": imu_cal["T_head_imu0"]}
        max_translation, max_angle = 0., 0.
        def compare(T_expected, T_actual, label):
            nonlocal max_translation, max_angle
            relative = np.linalg.inv(T_expected) @ T_actual
            translation = float(np.linalg.norm(relative[:3, 3]))
            angle = float(np.arccos(np.clip((np.trace(relative[:3, :3])-1)/2, -1, 1)))
            max_translation, max_angle = max(max_translation, translation), max(max_angle, angle)
            require(translation <= thresholds["extrinsic_tolerance_m"] and angle <= thresholds["extrinsic_rotation_tolerance_rad"], f"{label}: pose/extrinsic composition mismatch")
        for key, rows in pose_rows.items():
            for timestamp, row in rows.items():
                compare(matrix(head_rows[timestamp]) @ transforms[key], matrix(row), key)
        _, image_rows = csv_rows(path / "groundtruth/image_poses.csv")
        image_group = {name: [] for name in ("cam0", "cam1")}
        for row in image_rows:
            require(row["camera"] in image_group, "Unknown camera in image GT")
            matrix(row)
            require(abs(np.linalg.norm([float(row[k]) for k in ('qx','qy','qz','qw')])-1)<=thresholds['quaternion_norm_tolerance'],
                    'Image GT quaternion is not unit')
            image_group[row["camera"]].append(row)
        for i, name in enumerate(("cam0", "cam1")):
            require([(r['timestamp_ns'], r['rendering_frame']) for r in image_group[name]] ==
                    [(r['timestamp_ns'], r['rendering_frame']) for r in cam_rows[i]], f"{name}: image GT is incomplete/misaligned")
            for row in image_group[name]:
                if row["timestamp_ns"] in pose_rows["camera" if i == 0 else "camera1"]:
                    compare(matrix(pose_rows["camera" if i == 0 else "camera1"][row["timestamp_ns"]]), matrix(row), "Image/periodic GT")
        for left, right in zip(image_group["cam0"], image_group["cam1"]):
            compare(matrix(left) @ stereo["T_cam0_cam1"], matrix(right), "Image stereo baseline")
        result["channels"]["image_poses"] = {"count": len(image_rows)}
        require(abs(stereo["baseline_m"] - sensor["baseline_m"]) <= thresholds["extrinsic_tolerance_m"], "Actual baseline differs from configuration")
        require(np.allclose(np.asarray(stereo["T_cam0_cam1"])[:3, 3], [sensor["baseline_m"], 0, 0], atol=1e-5), "Stereo optical baseline sign/axis incorrect")
        for k in ("K_cam0", "K_cam1"):
            K = np.asarray(stereo[k], dtype=float)
            require(K.shape == (3, 3) and np.isfinite(K).all() and K[0, 0] > 0 and K[1, 1] > 0, "Invalid intrinsic matrix")
        result["statistics"].update(extrinsic_max_translation_error_m=max_translation, extrinsic_max_rotation_error_rad=max_angle)
        if "max_gyro_fd_rmse_rad_s" in thresholds:
            from scipy.spatial.transform import Rotation
            orientations = np.array([[float(row[k]) for k in ('qx','qy','qz','qw')] for row in channels['imu_pose']])
            pose_times = np.array([int(row['timestamp_ns']) for row in channels['imu_pose']]) / 1e9
            rotation = Rotation.from_quat(orientations)
            gyro = np.array([[float(row[k]) for k in ('wx','wy','wz')] for row in imu_rows])
            finite_difference = (rotation[:-1].inv()*rotation[1:]).as_rotvec()/np.diff(pose_times)[:,None]
            residual = finite_difference-(gyro[:-1]+gyro[1:])/2
            rmse = float(np.sqrt(np.mean(residual**2)))
            result['statistics'].update(gyro_fd_rmse_rad_s=rmse)
            if is_terrain_native_route_capture(config):
                result['statistics']['gyro_fd_acceptance_role'] = 'descriptive pose differentiation; native gyro/state identity required'
            else:
                require(rmse <= thresholds['max_gyro_fd_rmse_rad_s'], 'Dynamic gyro differs from actual IMU pose finite differences')
            if not newton:
                raw_orientations = np.array([[float(row[k]) for k in ('qx','qy','qz','qw')] for row in raw_rows])
                orientation_error = float((rotation.inv()*Rotation.from_quat(raw_orientations)).magnitude().max())
                result['statistics']['raw_imu_orientation_max_error_rad'] = orientation_error
                require(orientation_error <= thresholds['extrinsic_rotation_tolerance_rad'], 'Raw IMU orientation/source-time GT mismatch')
        if config["motion"]["mode"] == "position_drive":
            omega = np.array([[float(row[k]) for k in ("wx", "wy", "wz")] for row in imu_rows])
            force_errors = []
            for row in imu_rows:
                gt = pose_rows["imu_pose"][row["timestamp_ns"]]
                expected = static_specific_force([float(gt[k]) for k in ("qx", "qy", "qz", "qw")], sim["gravity_world_m_s2"])
                force_errors.append(np.linalg.norm(np.array([float(row[k]) for k in ("fx", "fy", "fz")]) - expected))
            max_gyro = float(np.linalg.norm(omega, axis=1).max())
            max_force = float(max(force_errors))
            result["statistics"].update(max_static_gyro_rad_s=max_gyro, max_static_specific_force_error_m_s2=max_force)
            require(max_gyro <= thresholds["max_static_gyro_rad_s"], "Static angular velocity exceeds configured tolerance")
            require(max_force <= thresholds["max_static_specific_force_error_m_s2"], "Static force does not match installed gravity projection")
            require(max(joint_error, default=0.) <= thresholds["max_joint_hold_error_rad"], "Actual joint hold error exceeds configured tolerance")
            for name, rows in list(pose_rows.items()) + [(name, {r['timestamp_ns']: r for r in rows}) for name, rows in grouped.items()]:
                values = list(rows.values())
                positions = np.array([[float(row[k]) for k in ('px','py','pz')] for row in values])
                quats = np.array([[float(row[k]) for k in ('qx','qy','qz','qw')] for row in values])
                drift = float(np.linalg.norm(positions-positions[0], axis=1).max())
                rotation = float((2*np.arccos(np.clip(np.abs(quats @ quats[0]), 0, 1))).max())
                result["statistics"][name + "_static_drift"] = {"translation_m": drift, "rotation_rad": rotation}
                require(drift <= thresholds["max_static_translation_drift_m"] and rotation <= thresholds["max_static_rotation_drift_rad"], f"{name}: static GT drift exceeds configured tolerance")
        if newton:
            expected_schema = 4 if is_ground_capture(config) or diagnostic else 2
            require(meta['schema_version'] == expected_schema,
                    f'Newton capture contract requires explicit format version {expected_schema}')
            from snake_vio.datasets.newton_validation import validate_newton_evidence
            extra_errors, extra_stats = (validate_newton_evidence(path, meta, config, diagnostic=True) if diagnostic
                                         else validate_newton_evidence(path, meta, config))
            errors.extend(extra_errors)
            result["statistics"].update(extra_stats)
        # Read every regular file to catch incomplete/unreadable artifacts without Kit.
        for file in path.rglob("*"):
            if file.is_file():
                with file.open("rb") as stream:
                    for _ in iter(lambda: stream.read(1024 * 1024), b""):
                        pass
    except Exception as exc:
        errors.append(f"{type(exc).__name__}: {exc}")
    result["passed"] = not errors
    return result


def validate_dataset(path, *, require_independent_read=True):
    path = Path(path).resolve()
    result = {"passed": False, "errors": [], "sequences": {}}
    try:
        manifest = load_yaml(path / "dataset_manifest.yaml")
        if manifest.get("frozen") is not True or manifest.get("real_simulation") is not True:
            result["errors"].append("Dataset is not a frozen real capture")
        for relative, expected in manifest["sha256"].items():
            file = path / relative
            if file.is_symlink() or not file.resolve().is_relative_to(path) or not file.is_file():
                result["errors"].append(f"Missing/escaping manifest file: {relative}")
                continue
            digest = hashlib.sha256()
            with file.open('rb') as stream:
                for chunk in iter(lambda: stream.read(1024*1024), b''):
                    digest.update(chunk)
            if digest.hexdigest() != expected:
                result["errors"].append(f"SHA-256 mismatch: {relative}")
        actual_files = {str(file.relative_to(path)) for file in path.rglob('*') if file.is_file() and file.name != 'dataset_manifest.yaml'}
        if actual_files != set(manifest['sha256']):
            result['errors'].append('Dataset file list differs from manifest')
        for sequence in manifest["sequences"]:
            if not isinstance(sequence, str) or '/' in sequence or sequence in ('.','..'):
                raise ValueError('Invalid sequence ID')
            check = validate_sequence(path / 'sequences' / sequence)
            if load_yaml(path/'sequences'/sequence/'metadata.yaml')['sequence_id']!=sequence:
                result['errors'].append(f'Sequence directory/metadata mismatch: {sequence}')
            result["sequences"][sequence] = check
            if not check['passed']:
                result['errors'].append(f'Sequence {sequence} failed validation')
            sequence_config = load_yaml(path/'sequences'/sequence/'capture_config.yaml')
            if is_ground_capture(sequence_config):
                native_route = is_terrain_native_route_capture(sequence_config)
                if native_route:
                    if (sequence_config.get('capture_stage') != 'formal'
                            or sequence_config.get('duration_s') != sequence_config.get('route_capture_duration_s')
                            or manifest.get('acceptance_scope') != 'single_run_native_stereo_imu_and_route'
                            or manifest.get('independent_repeats_required') != 0
                            or manifest.get('cross_run_comparison_required') is not False
                            or manifest.get('cross_run_difference_records_generated') is not False):
                        result['errors'].append('Native terrain dataset requires a complete single-run formal acquisition')
                    if (any(key.startswith('repeat_') for key in manifest)
                            or any(file.name.startswith('repeat_') or file.parts[0] == 'repeat'
                                   for file in (Path(relative) for relative in manifest['sha256']))):
                        result['errors'].append('Native terrain dataset cannot contain cross-run comparison records')
                elif sequence not in manifest.get('repeat_sequences', {}):
                    result['errors'].append('USD v2 frozen dataset lacks its complete independent repeat')
                if require_independent_read:
                    receipt=json.loads((path/'independent_read.json').read_text())
                    if (manifest.get('independent_read_required') is not True or receipt.get('passed') is not True
                            or receipt.get('all_project_modules_from_frozen_archive') is not True
                            or receipt.get('sdk_modules_loaded') != []):
                        result['errors'].append('USD v2 archive lacks a successful independent archived-source read')
                    if is_terrain_capture(sequence_config) and (
                            receipt.get('external_project_or_data_reads') != [] or not receipt.get('scene_payload_reads')):
                        result['errors'].append('Terrain archive independent read did not prove self-contained scene access')
                if is_terrain_capture(sequence_config):
                    expected_scene = {'manifest': f'sequences/{sequence}/scene/terrain_manifest.json',
                        'manifest_sha256': sequence_config['scene']['terrain']['asset_manifest_sha256'],
                        'self_contained': True, 'external_source_path_used_for_reading': False}
                    if manifest.get('scene_archives', {}).get(sequence) != expected_scene:
                        result['errors'].append('Terrain dataset scene dependency archive identity differs')
        if 'S03' in manifest['sequences'] and 'S03' not in manifest.get('repeat_sequences',{}):
            result['errors'].append('S03 frozen dataset lacks full independent repeat evidence')
        for sequence,relative in manifest.get('repeat_sequences',{}).items():
            if sequence not in manifest['sequences']:
                raise ValueError('Invalid independent repeat sequence')
            formal=path/'sequences'/sequence
            config=load_yaml(formal/'capture_config.yaml')
            ground = is_ground_capture(config)
            profiled = ground and required_ground_repeats(config) == 2
            if profiled:
                if not isinstance(relative,list) or len(relative)!=2 or len(set(relative))!=2:
                    raise ValueError('Profiled USD v2 frozen dataset requires two distinct complete repeats')
                relatives=relative
            else:
                if not isinstance(relative,str):
                    raise ValueError('Existing dataset contracts require one independent repeat path')
                relatives=[relative]
            repeat_paths,checks=[],[]
            for entry in relatives:
                repeat_path=(path/entry).resolve()
                if not repeat_path.is_relative_to(path/'repeat'):
                    raise ValueError('Invalid independent repeat path')
                repeat_paths.append(repeat_path)
                check=validate_sequence(repeat_path)
                checks.append(check)
                if load_yaml(repeat_path/'metadata.yaml')['sequence_id']!=sequence:
                    result['errors'].append('Independent repeat metadata/sequence mismatch')
                if not check['passed']:
                    result['errors'].append(f'Independent repeat {sequence} failed validation')
                if sequence=='S03' or ground:
                    if config['capture_stage']!='formal' or load_yaml(repeat_path/'capture_config.yaml')['capture_stage']!='repeat':
                        result['errors'].append(('USD v2' if ground else 'S03')+' archive formal/repeat stage mismatch')
            result.setdefault('repeat_sequences',{})[sequence]=checks if profiled else checks[0]
            if profiled:
                from snake_vio.datasets.ground_validation import compare_ground_restart_set
                comparison=compare_ground_restart_set(formal,repeat_paths,
                    sequence_checks=[result['sequences'][sequence],*checks])
                if manifest.get('repeat_rollout_ids') != [entry.name for entry in repeat_paths]:
                    result['errors'].append('Profiled USD v2 manifest repeat identities differ')
            elif ground:
                from snake_vio.datasets.ground_validation import compare_ground_restarts
                comparison=compare_ground_restarts(formal,repeat_paths[0],
                    sequence_checks=[result['sequences'][sequence],checks[0]])
            elif sequence=='S03':
                from snake_vio.datasets.s03_validation import compare_restarts
                comparison=compare_restarts(formal,repeat_paths[0])
            else:
                comparison=None
            if comparison is not None:
                result['repeat_comparison']=comparison
                result['errors'].extend(comparison['errors'])
    except Exception as exc:
        result["errors"].append(f'{type(exc).__name__}: {exc}')
    result['passed'] = not result['errors']
    return result


def main(argv=None):
    """One maintenance CLI; scripts/ is reserved for capture and dataset production."""
    import argparse
    import subprocess
    import sys
    from snake_vio.common.io import CODE, WORKSPACE, inside, write_json
    parser=argparse.ArgumentParser(description='Validate recorded data without starting simulation')
    modes=parser.add_subparsers(dest='mode',required=True)
    for mode in ('rollout','diagnostic','dataset','archive'):
        sub=modes.add_parser(mode)
        sub.add_argument('path',type=Path)
        sub.add_argument('--report',type=Path,required=mode=='archive')
    repeat=modes.add_parser('repeat',help='Compare independent restarts under their explicit capture contract')
    repeat.add_argument('left',type=Path);repeat.add_argument('right',type=Path)
    repeat.add_argument('--report',type=Path,required=True)
    repeat.add_argument('--require-identical',action='store_true')
    args=parser.parse_args(argv)
    if args.mode=='archive':
        # Fresh process plus empty checkout path: validation imports come from the frozen package.
        import os
        command=[sys.executable,'-B',str(CODE/'src/snake_vio/datasets/archive_reader.py'),str(args.path),'--report',str(args.report)]
        return subprocess.run(command,env=dict(os.environ,PYTHONPATH='',CUDA_VISIBLE_DEVICES='-1')).returncode
    if args.mode=='repeat':
        ground = is_ground_capture(load_yaml(inside(args.left)/'capture_config.yaml'))
        if ground:
            from snake_vio.datasets.ground_validation import compare_ground_restarts
            if args.require_identical:
                parser.error('USD v2 native sensor mode has a tolerance repeat contract; byte identity is not an acceptance claim')
            result=compare_ground_restarts(inside(args.left),inside(args.right))
        else:
            from snake_vio.datasets.s03_validation import compare_restarts, verify_restart_identity
            result=compare_restarts(inside(args.left),inside(args.right))
        if args.require_identical and not ground:
            result['whole_record_identity']=verify_restart_identity(args.left,args.right)
            if not result['whole_record_identity']['passed']:
                result['passed']=False
                result['errors'].append('Whole-record byte identity failed')
    else:
        result=(validate_sequence(inside(args.path), diagnostic=True) if args.mode=='diagnostic'
                else (validate_sequence if args.mode=='rollout' else validate_dataset)(inside(args.path)))
    if args.report:
        report=inside(args.report)
        if report.is_relative_to(WORKSPACE/'data/datasets'):
            parser.error('Formal datasets are immutable; write reports to outputs or scratch')
        write_json(report,result)
    print(json.dumps(result,indent=2,ensure_ascii=False))
    return 0 if result['passed'] else 1


if __name__=='__main__':
    import sys
    sys.exit(main())
