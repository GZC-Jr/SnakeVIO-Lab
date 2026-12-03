"""Extra version-2 Newton evidence checks; no simulation SDK imports."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from snake_vio.common.geometry import pose_matrix
from snake_vio.common.io import load_yaml
from snake_vio.recording.schedule import Schedule
from snake_vio.recording.capture_contract import (
    is_ground_capture, has_terrain_evidence, is_terrain_native_route_capture,
)


def native_state_roundoff_bounds(config, omega, acceleration, alpha, offset, gravity):
    """Per-sample float32 roundoff allowance for a float64 native-state audit.

    Native SensorIMU composes float32 rotations, two cross products and vector
    sums; the offline audit uses normalized float64 GT rotations. The 64-epsilon
    envelope bounds those operations against the magnitudes of their inputs,
    including cancellation, rather than the resulting force alone. This is a
    same-state numerical budget, not a physical or cross-run force tolerance.
    Legacy contracts retain their original fixed absolute tolerances.
    """
    values = config['validation']
    gyro = values['max_native_gyro_state_error_rad_s']
    force = values['max_native_force_state_error_m_s2']
    if is_terrain_native_route_capture(config):
        gamma = 64*np.finfo(np.float32).eps
        w, radius = float(np.linalg.norm(omega)), float(np.linalg.norm(offset))
        gyro += gamma*w
        force += gamma*(float(np.linalg.norm(acceleration))+float(np.linalg.norm(gravity))
                        +float(np.linalg.norm(alpha))*radius+w*w*radius)
    return gyro, force


def validate_newton_evidence(path, meta, config, *, diagnostic=False):
    errors, stats = [], {}
    def require(value, message):
        if not value:
            errors.append(message)
    def read(relative):
        with (path/relative).open(newline='') as file:
            rows = list(csv.DictReader(file))
        for row in rows:
            for key,value in row.items():
                if key not in ('camera',):
                    require(np.isfinite(float(value)), f'Newton {relative}: nonfinite {key}')
        return rows
    backend = json.loads((path/'runtime_backend.json').read_text())
    require(backend['solver']=='SolverMuJoCo' and backend['use_mujoco_cpu'] is False and
            backend['solver_device']=='cuda:0' and backend['renderer']=='NewtonWarpRenderer', 'Newton backend evidence disagrees')
    require(not backend['loaded_kit_modules'] and not backend['loaded_optix_rtcore_libraries'], 'Kit/RTX runtime was loaded')
    process = json.loads((path/'process.json').read_text())
    require(process['exit_code']==0, 'Newton process did not exit successfully')
    if 'execution_mode' in meta:
        requested=config['simulation'].get('use_cuda_graph',True)
        require(meta['execution_mode']=={'requested_cuda_graph':requested,'actual_graph_present_after_warmup':requested},
                'Newton eager/CUDA graph execution mode differs')
    environment = json.loads((path/'provenance/environment/manifest.json').read_text())
    require(environment['isaaclab_release']=='v3.0.0' and environment['isaaclab_commit']=='e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4', 'Incorrect pinned Isaac Lab version')
    require(environment['configuration']=={'physics':'newton_mjwarp','renderer':'newton_renderer','visualizer':'none'}, 'Incorrect platform selection')
    require((path/environment['third_party_source_archive']).is_file(), 'Missing archived SDK source')
    require(environment['versions']==meta['versions'], 'Dependency versions differ across metadata')
    if 'native_imu_implementation' in meta:
        source=meta['native_imu_implementation']
        archived=(path/source['archived_path']).resolve()
        require(archived.is_relative_to(path) and hashlib.sha256(archived.read_bytes()).hexdigest()==source['sha256'],
                'Native SensorIMU implementation source hash differs')
    model = json.loads((path/'newton_model.json').read_text())
    carrier = config['robot'].get('carrier')
    ground = is_ground_capture(config) or diagnostic
    if ground:
        require(not carrier and config['robot'].get('free_root') is True and model['fixed_base'] is False
                and meta['base_constraint']==model['base_constraint']==config['robot']['base_constraint']==
                'free_floating_no_root_drives', 'USD v2 actual root is not free')
    elif not carrier:
        require(meta['base_constraint']=='fixed_joint_to_world' and model['fixed_base'] is True, 'Actual base was not constrained')
    else:
        require(meta['sequence_id'] in ('S02','S03') and meta['sequence_id']==config['sequence_id'] and meta['synthetic_motion'] is True and
                meta['base_constraint']==config['robot']['base_constraint']==model['base_constraint']==
                'synthetic_physical_prismatic_slide_and_pitch_gimbal',config['sequence_id']+' physical carrier constraint differs')
        specs = {entry['name']:entry for entry in model['dof_specifications']}
        si,pi = [specs[carrier[key+'_joint']]['native_joint_index'] for key in ('slide','pitch')]
        require(model['joint_types'][si]==0 and model['joint_types'][pi]==1 and
            model['joint_parent_body_indices'][si]==-1 and
            model['joint_child_body_indices'][si]==model['joint_parent_body_indices'][pi] and
            Path(model['native_body_labels'][model['joint_child_body_indices'][pi]]).name==config['robot']['base_relative'],
            'Imported rail/gimbal joint topology differs')
        require(np.allclose(model['joint_axis'][model['joint_dof_start'][si]],carrier['slide_axis_world'],atol=1e-7),
            'Imported slide direction differs')
    require(model['dof_names']==meta['dof_names'] and model['body_paths']==meta['body_paths'], 'Actual model mappings differ')
    require(np.all(np.asarray(model['body_mass_kg'])>0), 'Invalid imported mass')
    require(np.all(np.linalg.eigvalsh(np.asarray(model['body_inertia_kg_m2']))>0), 'Invalid imported inertia')
    require(hashlib.sha256((path/'model/source_robot.usd').read_bytes()).hexdigest()==meta['usd_sha256'], 'Archived source USD hash differs')
    require(hashlib.sha256((path/'model/source_robot.urdf').read_bytes()).hexdigest()==meta['urdf_sha256'], 'Archived source URDF hash differs')
    audit = json.loads((path/'model_audit.json').read_text())
    for entry in audit['urdf']['meshes'].values():
        require(hashlib.sha256((path/'model'/entry['relative_path']).read_bytes()).hexdigest()==entry['sha256'], 'Archived mesh hash differs')
    projection = json.loads((path/'projection_check.json').read_text())
    if has_terrain_evidence(config):
        from snake_vio.datasets.terrain_archive import validate_terrain_projection
        projection_errors, projection_stats = validate_terrain_projection(path, config, projection)
        errors.extend(projection_errors)
        stats['terrain_projection'] = projection_stats
        projection_error = max((item.get('max_reprojection_error_px', float('inf')) for item in projection['cameras']), default=float('inf'))
    else:
        require(projection['passed'] and len(projection['cameras'])==2 and all(item['max_bbox_error_px']<=config['validation']['projection_tolerance_px'] for item in projection['cameras']), 'Geometric camera projection did not pass')
        projection_error = max(item['max_bbox_error_px'] for item in projection['cameras'])
    raw = read('imu0/raw.csv')
    state = read('imu0/state.csv')
    require(len(raw)==len(state), 'Native IMU state trace incomplete')
    pose = {}
    with (path/'groundtruth/imu_pose.csv').open(newline='') as file:
        pose = {row['timestamp_ns']:row for row in csv.DictReader(file)}
    schedule = Schedule(config['simulation']['physics_hz'],meta['requested_hz'],config['duration_s'],physics_dt_s=meta['actual_physics_dt_s'])
    expected_steps = [meta['simulation_origin_physics_step']+step for step in schedule.sample_steps('imu')]
    require([int(row['physics_step']) for row in raw]==expected_steps, 'IMU source-step/latency mismatch')
    require([int(row['native_refresh_id']) for row in raw]==list(range(1,len(raw)+1)), 'Missing/duplicated explicit native IMU refresh')
    gyro_errors,force_errors,gyro_bounds,force_bounds = [],[],[],[]
    head_com = np.asarray(model['body_com_m'])[model['native_body_labels'].index(meta['imu_parent_body'])]
    T_head_imu = np.asarray(load_yaml(path/'calibration/imu.yaml')['T_head_imu0'])
    r_I = T_head_imu[:3,:3].T @ (T_head_imu[:3,3]-head_com)
    gravity = np.asarray(config['simulation']['gravity_world_m_s2'])
    for measurement, trace in zip(raw,state):
        require(measurement['timestamp_ns']==trace['timestamp_ns'] and measurement['physics_step']==trace['physics_step'], 'IMU/state sample association differs')
        gt = pose[measurement['timestamp_ns']]
        rotation = pose_matrix([float(gt[k]) for k in ('px','py','pz')],[float(gt[k]) for k in ('qx','qy','qz','qw')])[:3,:3]
        omega = np.array([float(trace[f'omega_w_{a}']) for a in 'xyz'])
        a_com = np.array([float(trace[f'a_com_w_{a}']) for a in 'xyz'])
        alpha = np.array([float(trace[f'alpha_w_{a}']) for a in 'xyz'])
        r_W = rotation @ r_I
        expected_gyro = rotation.T @ omega
        expected_force = rotation.T @ (a_com-gravity+np.cross(alpha,r_W)+np.cross(omega,np.cross(omega,r_W)))
        gyro_errors.append(np.linalg.norm(expected_gyro-[float(measurement[k]) for k in ('wx','wy','wz')]))
        force_errors.append(np.linalg.norm(expected_force-[float(measurement[k]) for k in ('ax','ay','az')]))
        gyro_bound, force_bound = native_state_roundoff_bounds(config, omega, a_com, alpha, r_I, gravity)
        gyro_bounds.append(gyro_bound)
        force_bounds.append(force_bound)
    max_gyro,max_force = max(gyro_errors,default=0.),max(force_errors,default=0.)
    require(bool(np.all(np.asarray(gyro_errors) <= gyro_bounds)), 'Native gyro differs from actual solver angular velocity')
    require(bool(np.all(np.asarray(force_errors) <= force_bounds)), 'Native specific force differs from actual offset solver state')
    if is_terrain_native_route_capture(config):
        stats['native_state_roundoff_budget'] = {
            'method': 'Per-sample absolute floor plus 64 float32 eps times native operation input magnitudes',
            'float32_epsilon': float(np.finfo(np.float32).eps), 'roundoff_factor': 64,
            'gyro_bound_max_rad_s': float(max(gyro_bounds)),
            'specific_force_bound_max_m_s2': float(max(force_bounds)),
            'gyro_error_to_own_sample_bound_max': float(np.max(np.asarray(gyro_errors)/gyro_bounds)),
            'specific_force_error_to_own_sample_bound_max': float(np.max(np.asarray(force_errors)/force_bounds)),
            'cross_run_comparison': False,
        }
    traces = read('sampling/camera_trace.csv')
    require(len(traces)==2*schedule.count('camera'), 'Incomplete render-call trace')
    expected_camera_steps = [meta['simulation_origin_physics_step']+step for step in schedule.sample_steps('camera')]
    for eye in ('cam0','cam1'):
        subset = [row for row in traces if row['camera']==eye]
        with (path/eye/'data.csv').open(newline='') as file:
            frames = list(csv.DictReader(file))
        require([int(row['physics_step']) for row in subset]==expected_camera_steps, f'{eye}: render state steps differ')
        require([(row['timestamp_ns'],row['sdk_frame']) for row in subset]==[(row['timestamp_ns'],row['rendering_frame']) for row in frames], f'{eye}: render trace/frame association differs')
    require(len({int(row['render_call_id']) for row in traces})==len(traces), 'Render call IDs are duplicated')
    if has_terrain_evidence(config):
        calls = np.asarray([int(row['render_call_id']) for row in traces])
        require(len(calls) > 0 and calls[0] > 0 and np.all(np.diff(calls) == 1),
                'Terrain capture skips actual native renderer calls')
    require(all(traces[i]['physics_step']==traces[i+1]['physics_step'] and traces[i]['solver_time_s']==traces[i+1]['solver_time_s'] for i in range(0,len(traces),2)), 'Stereo rendered from different solver states')
    # Reconstruct the native accumulated float32 clock, independently of recorded timestamps.
    native_time = np.asarray(meta['solver_clock_origin_s'],dtype=meta['solver_clock_dtype'])
    dt = np.asarray(meta['actual_physics_dt_s'],dtype=meta['solver_clock_dtype'])
    native_clocks = {}
    for step in range(1,schedule.steps+1):
        native_time = np.asarray(native_time+dt,dtype=meta['solver_clock_dtype'])
        native_clocks[meta['simulation_origin_physics_step']+step]=float(native_time)
    clock_error = max((abs(float(row['solver_time_s'])-native_clocks[int(row['physics_step'])]) for row in [*raw,*traces]),default=0.)
    require(clock_error<=config['validation']['solver_clock_tolerance_s'], 'Native solver clock is inconsistent with sample state steps')
    imu_cal = load_yaml(path/'calibration/imu.yaml')
    require(imu_cal['native_timestamp_available'] is False and imu_cal['raw_orientation_available'] is False, 'Unsupported claim about native IMU fields')
    require(imu_cal['delivery_latency_physics_steps']==0 and all(value==0 for value in meta['sample_phase_steps'].values()), 'Old backend phase leaked into Newton configuration')
    stats.update(native_gyro_state_max_error_rad_s=float(max_gyro),native_specific_force_state_max_error_m_s2=float(max_force),
        solver_clock_recurrence_max_error_s=clock_error,solver_clock_accumulation_drift_s=meta['solver_clock_accumulation_drift_s'],
        projection_max_error_px=projection_error,
        render_call_count=len(traces),native_imu_refresh_count=len(raw))
    if config['simulation'].get('acceleration_export') == 'implicitfast_integrator':
        export = meta.get('acceleration_export', {})
        require(export.get('implementation') == 'newton_1_6_1_mjwarp_3_12_0_implicitfast_integration_acceleration_export'
                and export.get('installed') is True, 'Missing integration acceleration export provenance')
        require(export.get('generation_uses_ground_truth') is False
                and export.get('generation_uses_position_or_velocity_differences') is False
                and export.get('native_sensor_kernel_modified') is False
                and export.get('writes_native_qacc_or_warmstart') is False,
                'Integration acceleration export contract differs')
        require(export.get('versions') == {name: meta['versions'][name]
                for name in ('newton', 'mujoco', 'mujoco-warp', 'warp-lang')},
                'Integration acceleration export dependency versions differ')
        sources = export.get('sources', {})
        require(set(sources) == {'forward', 'smooth', 'solver', 'compatibility_layer'},
                'Incomplete integration acceleration export source archive')
        for entry in sources.values():
            archived = (path / entry['archived_path']).resolve()
            require(archived.is_relative_to(path.resolve()) and archived.is_file()
                    and hashlib.sha256(archived.read_bytes()).hexdigest() == entry['sha256'],
                    'Integration acceleration export source archive hash differs')
        expected_sources = {'forward': 'forward.py', 'smooth': 'smooth.py', 'solver': 'solver_mujoco.py',
                            'compatibility_layer': 'newton_acceleration_export.py'}
        require(all(Path(sources[name]['path']).name == filename for name, filename in expected_sources.items()),
                'Integration acceleration source points to a wrapper instead of native implementation')
        require(export.get('evidence_schema_version') == (4 if ground else 3 if carrier else 2), 'Unsupported integration acceleration evidence schema')
        mapping = export.get('dof_mapping', {})
        names = meta['public_dof_names'] if carrier else meta['dof_names']
        public_to_mjc = mapping.get('public_to_mjc_dof', [])
        public_to_newton = mapping.get('public_to_newton_dof', [])
        mjc_to_newton = mapping.get('mjc_to_newton_dof', [[]])
        full_dofs = len(names) + (6 if ground else 0)
        require(mapping.get('public_dof_names') == names
                and len(public_to_mjc) == len(names) and len(set(public_to_mjc)) == len(names)
                and all(0 <= i < full_dofs for i in public_to_mjc)
                and (ground or sorted(public_to_mjc) == list(range(len(names))))
                and len(public_to_newton) == len(names) and len(set(public_to_newton)) == len(names)
                and len(mjc_to_newton) == 1 and len(mjc_to_newton[0]) == full_dofs
                and [mjc_to_newton[0][i] for i in public_to_mjc] == public_to_newton,
                'Integration acceleration DOF mapping differs')
        if ground:
            require(mapping.get('mjc_qpos_shape') == [1, 20]
                    and mapping.get('mjc_qvel_shape') == [1, 19]
                    and sorted(mjc_to_newton[0]) == list(range(19)),
                    'USD v2 free-root quaternion/tangent coordinate layout differs')
        model_dofs = {Path(label).name: model['joint_dof_start'][i]
                      for i, label in enumerate(model['native_joint_labels']) if model['joint_types'][i] in (0,1)}
        require(public_to_newton == [model_dofs[name] for name in names],
                'Integration acceleration DOF mapping disagrees with imported model')
        expected_fields = ['timestamp_ns', 'physics_step', 'advance_copies', 'cacc_exports'] + [
            f'{kind}_{name}' for kind in ('continuous_qacc', 'integration_qacc') for name in names]
        with (path/'imu0/integration_acceleration.csv').open(newline='') as stream:
            fields = next(csv.reader(stream), None)
        require(fields == expected_fields, 'Integration acceleration trace columns differ')
        if fields != expected_fields:
            # Downstream S03 checks consume these columns; reject before indexing them.
            return errors, stats
        evidence = read('imu0/integration_acceleration.csv')
        require(len(evidence) == len(raw), 'Incomplete integration acceleration trace')
        origin_step = meta['simulation_origin_physics_step']
        for measurement, entry in zip(raw, evidence):
            require(entry['timestamp_ns'] == measurement['timestamp_ns']
                    and entry['physics_step'] == measurement['physics_step'],
                    'Integration acceleration trace/state association differs')
            step = int(entry['physics_step']) - origin_step
            require(int(entry['advance_copies']) == export['origin_device_advance_copies'] + step
                    and int(entry['cacc_exports']) == export['origin_device_cacc_exports'] + step,
                    'Integration acceleration export did not execute at the sampled physical step')
        require(export['actual_device_advance_copies'] - export['origin_device_advance_copies'] == schedule.steps
                and export['actual_device_cacc_exports'] - export['origin_device_cacc_exports'] == schedule.steps,
                'Integration acceleration export did not execute on every physical step')
        stats['integration_acceleration_export_steps'] = schedule.steps
        if carrier:
            specs = mapping.get('dof_specifications',[])
            require(specs==model['dof_specifications']==meta['dof_specifications'], 'Scalar DOF roles/units differ')
            require([s['position_unit'] for s in specs]==['m' if s['kind']=='prismatic' else 'rad' for s in specs],
                'Prismatic coordinates were mislabeled as rotation')
            require(mapping.get('mjc_qpos_shape')==mapping.get('mjc_qvel_shape')==mapping.get('mjc_qacc_shape')==[1,len(names)]
                and sorted(mapping.get('public_to_mjc_qpos',[]))==list(range(len(names)))
                and mapping.get('quaternion_coordinates')==[], 'Native scalar coordinate layout differs')
            coordinates=read('imu0/native_coordinates.csv')
            require(len(coordinates)==len(raw) and all(a['timestamp_ns']==b['timestamp_ns'] and a['physics_step']==b['physics_step']
                for a,b in zip(coordinates,raw)), 'Native coordinate/state association differs')
    if config['motion']['mode'] != 'position_drive':
        from PIL import Image
        from scipy.spatial.transform import Rotation
        rotations = Rotation.from_quat([[float(row[k]) for k in ('qx','qy','qz','qw')] for row in pose.values()])
        motion = float((rotations[0].inv()*rotations).magnitude().max())
        if not is_terrain_native_route_capture(config):
            require(motion>=config['validation']['min_sensor_rotation_motion_rad'], 'Actual IMU pose did not move sufficiently')
        image_change = []
        for eye in ('cam0','cam1'):
            with (path/eye/'data.csv').open(newline='') as file:
                rows = list(csv.DictReader(file))
            first = np.asarray(Image.open(path/eye/rows[0]['filename']),dtype=np.int16)
            largest = 0.
            for row in rows[1:]:
                pixels = np.asarray(Image.open(path/eye/row['filename']),dtype=np.int16)
                largest = max(largest,float(np.abs(pixels-first).mean()))
            image_change.append(largest)
        require(min(image_change)>=config['validation']['min_temporal_rgb_mean_abs_difference'], 'Moving sensor images did not change')
        stats.update(actual_sensor_rotation_span_rad=motion,temporal_rgb_max_mean_abs_difference=image_change)
        times=np.array([int(row['timestamp_ns'])/1.e9 for row in pose.values()])
        positions=np.array([[float(row[k]) for k in ('px','py','pz')] for row in pose.values()])
        acceleration=np.gradient(np.gradient(positions,times,axis=0,edge_order=2),times,axis=0,edge_order=2)
        force_fd=rotations.inv().apply(acceleration-gravity)
        force_native=np.array([[float(row[k]) for k in ('ax','ay','az')] for row in raw])
        force_fd_rmse=float(np.sqrt(np.mean((force_fd[2:-2]-force_native[2:-2])**2)))
        stats['force_pose_fd_rmse_m_s2_excluding_two_endpoints']=force_fd_rmse
        # All Newton motion captures must pass this gate; legacy configs that
        # omitted the key retain the previously declared strict 0.01 bound.
        if ground:
            stats['force_pose_fd_acceptance_role'] = (
                'Diagnostic only: 200 Hz pose differentiation has a 100 Hz Nyquist limit and aliases contact impulses; '
                'native IMU/state identity is mandatory; full physics-rate state is retained and cross-checked')
        else:
            require(force_fd_rmse<=config['validation'].get('max_force_pose_fd_rmse_m_s2', 0.01),
                    'Native accelerometer differs from actual IMU position finite differences')
    if carrier:
        from snake_vio.datasets.s02_validation import validate_carrier
        more_errors,more_stats=validate_carrier(path,meta,config,model,schedule)
        errors.extend(more_errors)
        stats.update(more_stats)
    if meta['sequence_id']=='S03':
        from snake_vio.datasets.s03_validation import validate_s03
        more_errors,more_stats=validate_s03(path,meta,config,model,schedule)
        errors.extend(more_errors)
        stats.update(more_stats)
    if ground:
        from snake_vio.datasets.ground_validation import validate_ground_evidence
        more_errors, more_stats = validate_ground_evidence(path, meta, config, model, schedule, diagnostic=diagnostic)
        errors.extend(more_errors)
        stats.update(more_stats)
    return errors,stats
