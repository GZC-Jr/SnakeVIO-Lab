"""Offline acceptance of the explicit USD v2 native-sensor ground contract.

The independent restart is compared over its complete 60 seconds. Contact
physics with native sensors has a tolerance contract, never a byte-identity
claim. No simulation SDK is imported to read an archive.
"""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from snake_vio.common.io import load_yaml
from snake_vio.recording.capture_contract import (
    GROUND_DIAGNOSTIC_EVIDENCE, contract_sha256, is_profiled_ground_capture, has_terrain_evidence,
    validate_ground_contract, validate_ground_diagnostic_contract, is_terrain_native_route_capture,
)


def _rows(path):
    from snake_vio.datasets.validation import csv_rows
    return csv_rows(path)[1]


def _values(rows, keys):
    return np.asarray([[float(row[key]) for key in keys] for row in rows])


def _same_poses(left, right):
    left, right = np.asarray(left), np.asarray(right)
    if left.shape != right.shape or left.shape[-1] != 7:
        return False
    angles = (Rotation.from_quat(left[..., 3:].reshape(-1, 4)).inv()
              * Rotation.from_quat(right[..., 3:].reshape(-1, 4))).magnitude()
    return np.allclose(left[..., :3], right[..., :3], atol=1e-7, rtol=0) and bool(np.max(angles) <= 1e-6)


def validate_fast_baseline(path, config):
    """Recompute the declared baseline without following its historical path."""
    from snake_vio.recording.capture_contract import FAST_BASELINE_ARCHIVED_PATH
    reference = config['task_motion_validation']['baseline_reference']
    file = Path(path)/FAST_BASELINE_ARCHIVED_PATH
    if hashlib.sha256(file.read_bytes()).hexdigest() != reference['gait_states_sha256']:
        return ['USD v2 archived fast-motion baseline SHA-256 differs'], {}
    with np.load(file, allow_pickle=False) as archive:
        time_s, com = archive['time_s'], archive['com_world_m']
    errors, stats = [], {'source_rollout_id': reference['source_rollout_id'],
                        'direction_world_xy': [1., 0.], 'external_source_path_used': False}
    if (time_s.ndim != 1 or com.shape != (len(time_s), 3) or not np.isfinite(time_s).all()
            or not np.isfinite(com).all() or not np.all(np.diff(time_s) > 0)
            or time_s[0] > .02 or time_s[-1] < 60):
        return ['USD v2 fast-motion baseline is not a complete finite 60-second measured trace'], stats
    for label in ('common', 'screen'):
        start, end = config['task_motion_validation'][label+'_window_s']
        speed = float((np.interp(end, time_s, com[:, 0])-np.interp(start, time_s, com[:, 0]))/(end-start))
        stats[label+'_speed_m_s'] = speed
        if abs(speed-reference[label+'_speed_m_s']) > 1e-9:
            errors.append('USD v2 archived fast-motion baseline '+label+' speed differs')
    stats['passed'] = not errors
    return errors, stats


def validate_physics_acceleration(path, meta, config, schedule):
    """Check actual COM/world-omega increments at the full solver frequency.

    The right endpoint exported acceleration is paired with its completed
    velocity increment. Newton's exporter combines pre-step kinematic Jacobians
    with post-step tangent velocity, so this world-body comparison has an
    explicit tolerance; it is not a strict integration identity. This never
    generates or repairs an IMU sample from a finite difference.
"""
    errors, stats = [], {}
    rows = _rows(Path(path)/'imu0/physics_state.csv')
    expected = list(range(schedule.steps+1))
    origin = meta['simulation_origin_physics_step']
    if ([int(row['timestamp_ns']) for row in rows] != [schedule.timestamp_ns(step) for step in expected]
            or [int(row['physics_step']) for row in rows] != [origin+step for step in expected]):
        return ['USD v2 physics-rate IMU state trace has missing/off-grid samples'], stats
    for velocity, acceleration, label, threshold in (
            ('v_com_w', 'a_com_w', 'linear', 'max_physics_linear_velocity_increment_error_m_s'),
            ('omega_w', 'alpha_w', 'angular', 'max_physics_angular_velocity_increment_error_rad_s')):
        speed = _values(rows, [f'{velocity}_{axis}' for axis in 'xyz'])
        accel = _values(rows, [f'{acceleration}_{axis}' for axis in 'xyz'])
        if not np.isfinite(speed).all() or not np.isfinite(accel).all():
            errors.append('USD v2 nonfinite full-rate physical state')
            continue
        residual = np.diff(speed, axis=0)-accel[1:]*meta['actual_physics_dt_s']
        maximum = float(np.linalg.norm(residual, axis=1).max())
        stats[label] = {'max_increment_error': maximum,
                        'increment_rmse': float(np.sqrt(np.mean(residual**2))),
                        'cumulative_endpoint_error': np.sum(residual, axis=0).tolist(),
                        'threshold': config['validation'].get(threshold)}
        if not is_terrain_native_route_capture(config) and maximum > config['validation'][threshold]:
            errors.append(f'USD v2 full physics-rate {label} acceleration/velocity increment differs')
    sampled = _rows(Path(path)/'imu0/state.csv')
    fields = [f'{kind}_{axis}' for kind in ('v_com_w', 'omega_w', 'a_com_w', 'alpha_w') for axis in 'xyz']
    for row in sampled:
        index = int(row['physics_step'])-origin
        if (index < 1 or index >= len(rows) or row['timestamp_ns'] != rows[index]['timestamp_ns']
                or not np.array_equal(_values([row], fields), _values([rows[index]], fields))):
            errors.append('USD v2 sampled IMU source state differs from the full-rate physical trace')
            break
    stats.update(count=len(rows), expected_count=schedule.steps+1,
                 method='Right endpoint native body_qdd times actual solver dt versus native body_qd increment',
                 kinematic_phase_note='Pre-step cdof/cdof_dot with post-step tangent velocity; world-body integration comparison is tolerance based',
                 imu_generation_uses_this_check=False)
    if is_terrain_native_route_capture(config):
        stats['acceptance_role'] = ('Descriptive integration residual; native sample/state identity, '
                                    'complete physical timestamps and finite values remain required')
    return errors, {'physics_acceleration_crosscheck': stats}


def validate_ground_evidence(path, meta, config, model, schedule, *, diagnostic=False):
    """Require source topology, complete sensor timing, and measured contacts."""
    from snake_vio.motion.kinematics import UrdfKinematics
    from snake_vio.simulation.newton_gait import gait_statistics

    path = Path(path)
    errors, stats = [], {}
    def require(value, message):
        if not value:
            errors.append(message)
    (validate_ground_diagnostic_contract if diagnostic else validate_ground_contract)(config)
    terrain = has_terrain_evidence(config)
    native_route = is_terrain_native_route_capture(config)
    profiled = (is_profiled_ground_capture(config) or (diagnostic and bool(config.get('capture_profile')))) and not terrain
    expected_contract = GROUND_DIAGNOSTIC_EVIDENCE if diagnostic else config['capture_contract_id']
    require(meta.get('capture_contract_id') == expected_contract,
            'USD v2 metadata lacks the explicit model/motion capture contract')
    if diagnostic:
        require(meta.get('freeze_eligible') is False and meta.get('evidence_role') == 'native sensor diagnostic only',
                'USD v2 diagnostic metadata cannot claim formal freeze eligibility')
        stats['diagnostic_evidence'] = {'acceptance_scope': 'native timing/sensors/GT and declared motion; not formal capture',
                                      'freeze_eligible': False}
    if profiled:
        require(meta.get('capture_profile') == config['capture_profile']
                and meta.get('task_motion_validation') == config['task_motion_validation'],
                'USD v2 model/motion/scene profile or task acceptance differs from acquisition metadata')
        if config['capture_profile']['motion'] == 'fast_forward':
            baseline_errors, baseline_stats = validate_fast_baseline(path, config)
            errors.extend(baseline_errors)
            stats['fast_baseline'] = baseline_stats
    if terrain:
        from snake_vio.datasets.terrain_archive import validate_terrain_archive, validate_terrain_rendering, validate_terrain_physics
        terrain_errors, terrain_stats = validate_terrain_archive(path, config)
        errors.extend(terrain_errors)
        stats['terrain_archive'] = terrain_stats
        render_errors, render_stats = validate_terrain_rendering(path, config)
        errors.extend(render_errors)
        stats['terrain_rendering'] = render_stats
        physics_errors, physics_stats = validate_terrain_physics(path, config, model)
        errors.extend(physics_errors)
        stats['terrain_physics'] = physics_stats
        require(meta.get('capture_profile') == config['capture_profile']
                and meta.get('terrain_validation') == config['terrain_validation'],
                'Terrain profile or predeclared acceptance differs from acquisition metadata')
    elif is_profiled_ground_capture(config) or diagnostic:
        from snake_vio.datasets.visual_validation import validate_profile_visuals
        visual_errors, visual_stats = validate_profile_visuals(path, config, diagnostic=diagnostic)
        errors.extend(visual_errors)
        stats.update(visual_stats)
    require(meta.get('capture_stage') == config['capture_stage'], 'USD v2 capture stage metadata differs')
    require(meta.get('deterministic_mode') == 'not_guaranteed'
            and meta.get('repeatability_claim') == ('not_evaluated_single_run' if native_route
                                                    else 'tolerance_based_independent_restart'),
            'USD v2 sensor mode/repeatability declaration differs from its explicit capture contract')
    if native_route:
        require(meta.get('acceptance_scope') == 'single_run_native_stereo_imu_and_route'
                and meta.get('independent_repeats_required') == 0
                and meta.get('cross_run_comparison_required') is False
                and meta.get('cross_run_difference_records_generated') is False
                and meta.get('route_capture_duration_s') == config['route_capture_duration_s']
                and meta.get('terrain_route') == config['motion']['terrain_route']
                and meta.get('route_validation') == config['route_validation'],
                'Native terrain route metadata must match the explicit single-run acquisition contract')
    require(meta.get('payload_checksums_required') is True, 'USD v2 native evidence must be sealed')
    require(bool(meta.get('native_imu_implementation')), 'USD v2 native IMU implementation provenance is missing')
    require(json.loads((path/'status.json').read_text()).get('state') == ('gait_checked' if diagnostic else 'captured'),
            'USD v2 record did not complete its declared sensor capture/diagnostic stage')
    runtime_file = path/'runtime_inputs_validation.json'
    runtime_check = json.loads(runtime_file.read_text()) if runtime_file.is_file() else {}
    require(runtime_check.get('passed') is True
            and all(runtime_check.get(key, {}).get('passed') is True
                    and runtime_check[key].get('changed_files') == {} for key in ('before_launch', 'after_child_exit')),
            'USD v2 runtime source/assets changed relative to the archived execution contract')
    require(meta.get('schema_version', 0) >= 4, 'USD v2 capture requires evidence schema 4')
    require(len(model['body_paths']) == 14 and len(model['dof_names']) == 13
            and not model.get('carrier_body_paths') and set(model['body_paths']) == set(meta['authored_body_paths']),
            'USD v2 capture requires every authored rigid body and all 13 joints')
    require(set(model['dof_names']) == {f'joint_{i}' for i in range(1, 14)}
            and model['dof_names'] == model['public_dof_names'], 'USD v2 public joint mapping differs')
    root = config['robot']['prim_path']+'/base_link'
    roots = [index for index, kind in enumerate(model['joint_types']) if kind == 4]
    require(len(roots) == 1 and model['joint_parent_body_indices'][roots[0]] == -1
            and model['native_body_labels'][model['joint_child_body_indices'][roots[0]]] == root,
            'USD v2 imported free-root joint does not connect the world to base_link')
    require(meta['imu_parent_body'] == root and config['robot']['head_relative'] == 'base_link',
            'USD v2 native IMU/camera parent is not the verified base_link head')
    warmup_steps = round(config['simulation']['warmup_s']*schedule.hz)
    require(abs(meta['actual_physics_dt_s']-1/schedule.hz) <= 1e-9
            and abs(meta['configured_physics_dt_s']-1/schedule.hz) <= 1e-12
            and meta.get('actual_num_substeps') == 1,
            'USD v2 actual/configured solver timestep or substep count differs from the sampling contract')
    boundary = {'configured_steps': warmup_steps, 'completed_steps': warmup_steps,
                'recording_origin_step': meta['simulation_origin_physics_step'],
                'excluded_from_recording': True}
    require(meta.get('warmup_boundary') == boundary and meta['simulation_origin_physics_step'] == warmup_steps,
            'USD v2 warmup/recording boundary differs from the complete excluded warmup')
    require(abs(meta['simulation_origin_s']-warmup_steps*meta['actual_physics_dt_s']) < 1e-9
            and meta.get('final_physics_step') == warmup_steps+schedule.steps,
            'USD v2 recording origin/final physics step differs')
    require(all(value == 0 for value in meta['sample_phase_steps'].values()), 'USD v2 phase offsets are not allowed')
    expected_counts = {key: schedule.count(key) for key in ('camera', 'imu', 'joint', 'gt')}
    require(meta.get('expected_counts') == expected_counts, 'USD v2 expected sample counts differ')
    require(meta.get('preconditions') == config.get('preconditions')
            and (diagnostic or config.get('preconditions', {}).get('capture_contract_sha256') == contract_sha256(config)),
            'USD v2 predecessor/runtime content contract differs')
    if 'configuration_override' in config:
        override = config['configuration_override']
        override_path = (path/override['archived_path']).resolve()
        require(override_path.is_relative_to(path.resolve())
                and hashlib.sha256(override_path.read_bytes()).hexdigest() == override['sha256']
                and load_yaml(override_path) == override['content'], 'USD v2 runtime override archive/hash differs')

    inputs = config.get('runtime_inputs_sha256', {})
    source = json.loads((path/'provenance/source_manifest.json').read_text())['source_sha256']
    require(bool(inputs), 'USD v2 missing runtime source/asset content contract')
    for relative, digest in inputs.items():
        if relative.startswith('assets/'):
            archived = (path/'provenance/runtime_assets'/relative).resolve()
            require(archived.is_relative_to(path.resolve()) and archived.is_file()
                    and hashlib.sha256(archived.read_bytes()).hexdigest() == digest,
                    f'USD v2 archived runtime asset hash differs: {relative}')
        elif relative.startswith(('src/', 'scripts/', 'environments/')):
            require(source.get(relative) == digest, f'USD v2 runtime source hash differs: {relative}')
        else:
            require(False, f'USD v2 unsupported runtime contract path: {relative}')
    adaptation = json.loads((path/'model_adaptation.json').read_text())
    marker = config['robot']['gait_model_adapter']
    require(adaptation['id'] == marker['id'] and adaptation['source_sha256'] == marker['source_sha256'] == meta['usd_sha256']
            and inputs.get(config['robot']['asset']) == meta['usd_sha256'], 'USD v2 source/adaptation hashes differ')
    require(adaptation['effective_recipe_id'] == config['motion']['recipe_id'], 'USD v2 adapted motion recipe differs')
    tree = UrdfKinematics.from_newton_model(model, root)
    chain = tree.audit_chain('base_link', 'tail_1')
    original = adaptation['source_chain']
    for key in ('serial_joint_names', 'serial_body_names', 'direction_sign'):
        require(chain[key] == original[key], f'USD v2 imported/source topology differs: {key}')
    for name, coordinate in chain['body_coordinate_m'].items():
        require(abs(coordinate-original['body_coordinate_m'][name]) <= 1e-6
                and abs(coordinate-config['motion']['gait']['body_coordinate_m'][name]) <= 1e-6
                and chain['direction_sign'][name] == config['motion']['gait']['direction_sign'][name],
                'USD v2 actual joint coordinate/axis differs from the verified adapter')
    audit = json.loads((path/'gait_kinematics.json').read_text())
    require(audit['reference_sha256'] == meta['usd_sha256']
            and audit['source_usd_comparison']['trunk_matches'] is True
            and audit['initial_trunk_pose_check']['matches_zero_fk'] is True,
            'USD v2 kinematics/reference evidence failed')

    gait_meta = json.loads((path/'gait_metadata.json').read_text())
    require(gait_meta.get('real_simulation') is True and gait_meta.get('record_sensors') is True
            and gait_meta.get('root_pose_writes_during_run') == 0
            and gait_meta.get('root_velocity_writes_during_run') == 0,
            'USD v2 motion uses root writes or lacks native sensor evidence')
    require(gait_meta.get('origin_step') == meta['simulation_origin_physics_step']
            and gait_meta.get('actual_dt_s') == meta['actual_physics_dt_s']
            and gait_meta.get('deterministic_mode') == meta['deterministic_mode'],
            'USD v2 gait and sensor time/mode evidence differs')
    with np.load(path/'gait_states.npz', allow_pickle=False) as archive:
        states = {key: archive[key] for key in archive.files}
    expected_joint_times = np.asarray([step*meta['actual_physics_dt_s'] for step in schedule.sample_steps('joint')])
    require(states['time_s'].shape == expected_joint_times.shape
            and np.allclose(states['time_s'], expected_joint_times, atol=1e-10, rtol=0),
            'USD v2 movement states have missing/off-grid samples')
    require(all(np.isfinite(value).all() for value in states.values()), 'USD v2 nonfinite motion evidence')
    names = model['public_dof_names']
    for filename, key, suffix in (('encoder/data.csv', 'joint_position_rad', 'position_rad'),
                                  ('encoder/data.csv', 'joint_velocity_rad_s', 'velocity_rad_s'),
                                  ('encoder/target.csv', 'joint_target_rad', 'target_rad')):
        measured = _values(_rows(path/filename), [name+':'+suffix for name in names])
        # csv.writer retains NumPy float32's shortest round-tripping decimal;
        # restore that archived dtype before comparing it to the NPZ buffer.
        require(states[key].shape == measured.shape and np.array_equal(states[key], measured.astype(states[key].dtype)),
                f'USD v2 movement state differs from recorded {key}')
    body_rows = _rows(path/'groundtruth/body_poses.csv')
    by_body = {name: {} for name in model['body_paths']}
    for row in body_rows:
        by_body[row['body']][int(row['timestamp_ns'])] = [float(row[k]) for k in ('px', 'py', 'pz', 'qx', 'qy', 'qz', 'qw')]
    times = [schedule.timestamp_ns(step) for step in schedule.sample_steps('joint')]
    measured = np.asarray([[by_body[name][stamp] for name in model['body_paths']] for stamp in times])
    require(_same_poses(states['body_pose_xyzw'], measured),
            'USD v2 gait states differ from full body ground truth')
    if is_profiled_ground_capture(config) or diagnostic or terrain:
        from snake_vio.datasets.ground_kinematics import dynamic_camera_fk, read_camera_poses
        fk_errors, fk_stats = dynamic_camera_fk(config, model, original, states['joint_position_rad'],
                                               measured, read_camera_poses(path, times))
        errors.extend(fk_errors)
        stats['dynamic_camera_fk'] = fk_stats
    head_index = model['body_paths'].index(root)
    for key in ('base_pose_xyzw', 'head_pose_xyzw'):
        require(_same_poses(states[key], measured[:, head_index]),
                'USD v2 head/base state differs from actual base_link')
    ids = model['body_indices']
    mass = np.asarray(model['body_mass_kg'])[ids]
    local_com = np.asarray(model['body_com_m'])[ids]
    centers = measured[:, :, :3]+Rotation.from_quat(measured[:, :, 3:].reshape(-1, 4)).apply(
        np.broadcast_to(local_com, measured[:, :, :3].shape).reshape(-1, 3)).reshape(measured[:, :, :3].shape)
    com = np.average(centers, weights=mass, axis=1)
    require(np.allclose(states['com_world_m'], com, atol=1e-7, rtol=0), 'USD v2 COM differs from actual mass-weighted body poses')
    contacts = _rows(path/'contact/data.csv')
    require([int(row['timestamp_ns']) for row in contacts] == times
            and [int(row['physics_step']) for row in contacts] == [warmup_steps+step for step in schedule.sample_steps('joint')],
            'USD v2 contact trace missing or associated with the wrong physics state')
    for field, key in (('ground_contact_count', 'ground_contact_count'), ('ground_normal_force_n', 'ground_normal_force_n'),
                       ('max_penetration_m', 'max_penetration_m'), ('external_applied_force_max', 'external_applied_force_max'),
                       ('solver_overflow', 'solver_overflow')):
        require(np.allclose(_values(contacts, [field]).ravel(), states[key], atol=1e-10, rtol=0),
                f'USD v2 contact and movement evidence disagree: {field}')
    detailed = json.loads((path/'contact/forces.json').read_text())['samples']
    require(len(detailed) == len(contacts), 'USD v2 incomplete individual contact evidence')
    from snake_vio.datasets.contact_material_validation import validate_native_contact_material_evidence
    native_materials = validate_native_contact_material_evidence(path, config, model, detailed)
    if native_materials['enabled']:
        errors.extend(native_materials['errors'])
        stats['native_contact_materials'] = native_materials
    external_contacts = None
    if config['simulation'].get('solver', {}).get('use_mujoco_contacts', True) is False:
        from snake_vio.evaluation.terrain import validate_external_contact_evidence
        external_contacts = validate_external_contact_evidence(path, config, model, detailed)
        errors.extend(external_contacts['errors'])
        stats['external_contacts'] = external_contacts
    compiled = json.loads((path/'model/compiled_mapping.json').read_text())
    static = np.asarray(compiled['geom_bodyid']) == 0
    for row, sample in zip(contacts, detailed):
        require(sample['physics_step'] == int(row['physics_step']), 'USD v2 individual contact state step differs')
        pairs = np.asarray(sample['geom_pairs'], dtype=int).reshape(-1, 2)
        distance = np.asarray(sample['distance_m'])
        force = np.asarray(sample['force_torque_contact_frame'], dtype=np.float32).reshape(-1, 6)
        require(len(pairs) == len(distance) == len(force) and np.isfinite(distance).all() and np.isfinite(force).all(),
                'USD v2 malformed individual contacts')
        if not terrain:
            grounded = np.any(static[pairs], axis=1) & (distance <= 0)
            require(int(np.count_nonzero(grounded & (force[:, 0] > .001))) == int(row['ground_contact_count'])
                    and abs(float(np.maximum(force[grounded, 0], 0).sum())-float(row['ground_normal_force_n'])) <= 1e-7,
                    'USD v2 contact aggregates differ from individual native forces')
        penetration = max(0., -float(distance.min())) if len(distance) else 0.
        require(abs(penetration-float(row['max_penetration_m'])) <= 1e-9,
                'USD v2 penetration differs from individual native contacts')
    from snake_vio.datasets.heading_validation import validate_ground_controls
    control_errors, control_stats, reference_locks = validate_ground_controls(path, meta, config, model, schedule)
    errors.extend(control_errors)
    stats.update(control_stats)
    movement = gait_statistics(states, model, config, reference_locks=reference_locks)
    errors.extend('USD v2 motion: '+message for message in movement['errors'])
    stored = json.loads((path/'gait_validation.json').read_text())
    require(stored.get('passed') == movement['passed'], 'USD v2 archived/recomputed motion acceptance differs')
    if profiled:
        require(movement.get('task_motion', {}).get('passed') is True
                and stored.get('task_motion') == movement.get('task_motion'),
                'USD v2 task motion acceptance is absent or differs from complete recomputation')
    if terrain:
        from snake_vio.evaluation.terrain import validate_terrain_evidence
        terrain_contacts = validate_terrain_evidence(path, config, model, states,
            external_contact_result=external_contacts)
        errors.extend(message for message in terrain_contacts['errors'] if message not in errors)
        stats['terrain_contacts'] = terrain_contacts
    if native_route:
        from snake_vio.evaluation.terrain import validate_route_evidence
        route = validate_route_evidence(path, config)
        errors.extend(route['errors'])
        stats['terrain_route'] = route
        movement['acceptance_role'] = 'descriptive; single-run sensor, scene/contact identity and route evidence gate separately'
    stats['ground_motion'] = movement
    more_errors, more_stats = validate_physics_acceleration(path, meta, config, schedule)
    errors.extend(more_errors)
    stats.update(more_stats)
    return errors, stats


def compare_ground_restarts(source, repeat, *, sequence_checks=None):
    """Compare native channels and independently audit both complete records."""
    from PIL import Image
    from snake_vio.datasets.validation import validate_sequence

    a, b = Path(source).resolve(), Path(repeat).resolve()
    errors, stats = [], {}
    result = {'passed': False, 'errors': errors, 'statistics': stats,
              'repeatability_claim': 'tolerance_based_independent_restart', 'bitwise_determinism_claimed': False}
    try:
        ca, cb = [load_yaml(path/'capture_config.yaml') for path in (a, b)]
        if any(is_terrain_native_route_capture(config) for config in (ca, cb)):
            raise ValueError('Single-run native terrain routes do not evaluate cross-run differences')
        ma, mb = [load_yaml(path/'metadata.yaml') for path in (a, b)]
        for config in (ca, cb):
            validate_ground_contract(config)
        if a == b or ca['capture_stage'] != 'formal' or cb['capture_stage'] != 'repeat' or ca['duration_s'] != 60 or cb['duration_s'] != 60:
            errors.append('USD v2 requires a separate complete 60-second formal/repeat pair')
        if contract_sha256(ca) != contract_sha256(cb):
            errors.append('USD v2 independent restart content contracts differ')
        for key in ('versions', 'usd_sha256', 'urdf_sha256', 'public_dof_names', 'body_paths', 'dof_specifications', 'seed'):
            if ma[key] != mb[key]:
                errors.append('USD v2 independent restart provenance differs: '+key)
        pa, pb = [json.loads((path/'process.json').read_text()) for path in (a, b)]
        if (ma['capture_process_pid'] == mb['capture_process_pid'] or pa['started_utc'] == pb['started_utc']
                or pa['exit_code'] != 0 or pb['exit_code'] != 0):
            errors.append('USD v2 repeat lacks independent successful process evidence')
        checks = sequence_checks if sequence_checks is not None else [validate_sequence(path) for path in (a, b)]
        result['independent_sequence_validation'] = {
            key: {'passed': check['passed'], 'errors': check['errors'],
                  'ground_motion': check.get('statistics', {}).get('ground_motion'),
                  'heading_feedback': check.get('statistics', {}).get('heading_feedback')}
            for key, check in zip(('formal', 'repeat'), checks)}
        if len(checks) != 2 or any(not check['passed'] or not check.get('statistics', {}).get('ground_motion', {}).get('passed') for check in checks):
            errors.append('USD v2 formal/repeat native sensor and motion evidence must each independently pass')
        v = ca['validation']
        stats['comparison_interval'] = 'Entire 60-second records, including startup and shutdown; no prefix/cropping'
        terrain = has_terrain_evidence(ca)
        steady = None
        if terrain:
            steady = {'interval_s': ca['terrain_validation']['common_window_s'],
                      'scope': 'Additional steady-window comparison; full-record limits remain mandatory',
                      'channels': {}}
            stats['steady_window'] = steady
        for filename in ('encoder/data.csv', 'encoder/target.csv', 'imu0/data.csv', 'groundtruth/camera_pose.csv',
                         'groundtruth/camera1_pose.csv', 'groundtruth/imu_pose.csv', 'groundtruth/body_poses.csv'):
            ar, br = [_rows(path/filename) for path in (a, b)]
            identities = ('timestamp_ns', 'body') if filename.endswith('body_poses.csv') else ('timestamp_ns',)
            if not ar or [tuple(r[k] for k in identities) for r in ar] != [tuple(r[k] for k in identities) for r in br]:
                errors.append('USD v2 restart channel count/timestamps differ: '+filename)
                continue
            selected = None
            if terrain:
                start, end = steady['interval_s']
                selected = np.asarray([start <= int(row['timestamp_ns'])*1e-9 <= end for row in ar])
                if not np.any(selected):
                    raise ValueError('Terrain repeat steady window is empty: '+filename)
            if filename == 'encoder/target.csv':
                from snake_vio.datasets.heading_validation import compare_target_references
                target_errors, target_stats = compare_target_references(ar, br, ca, checks)
                errors.extend(target_errors)
                stats[filename] = target_stats
                if terrain:
                    subset_left = [row for row, include in zip(ar, selected) if include]
                    subset_right = [row for row, include in zip(br, selected) if include]
                    more_errors, steady['channels'][filename] = compare_target_references(subset_left, subset_right, ca, checks)
                    errors.extend(more_errors)
                continue
            if filename.startswith('groundtruth/'):
                position = np.linalg.norm(_values(ar, ('px', 'py', 'pz'))-_values(br, ('px', 'py', 'pz')), axis=1)
                angle = (Rotation.from_quat(_values(ar, ('qx', 'qy', 'qz', 'qw'))).inv()
                         * Rotation.from_quat(_values(br, ('qx', 'qy', 'qz', 'qw')))).magnitude()
                stats[filename] = {'count': len(ar), 'position_max_m': float(position.max()),
                                   'position_rmse_m': float(np.sqrt(np.mean(position**2))),
                                   'rotation_max_rad': float(angle.max()), 'rotation_rmse_rad': float(np.sqrt(np.mean(angle**2)))}
                if position.max() > v['max_repeat_position_error_m'] or angle.max() > v['max_repeat_rotation_error_rad']:
                    errors.append('USD v2 restart pose tolerance failed: '+filename)
                if terrain:
                    steady['channels'][filename] = {
                        'count': int(selected.sum()), 'position_max_m': float(position[selected].max()),
                        'position_rmse_m': float(np.sqrt(np.mean(position[selected]**2))),
                        'rotation_max_rad': float(angle[selected].max()),
                        'rotation_rmse_rad': float(np.sqrt(np.mean(angle[selected]**2)))}
            else:
                fields = [key for key in ar[0] if key != 'timestamp_ns']
                delta = _values(ar, fields)-_values(br, fields)
                maximum, rmse = np.abs(delta).max(axis=0), np.sqrt(np.mean(delta**2, axis=0))
                stats[filename] = {'count': len(ar), 'maximum_absolute_error': dict(zip(fields, maximum.tolist())),
                                   'rmse': dict(zip(fields, rmse.tolist()))}
                if terrain:
                    steady['channels'][filename] = {'count': int(selected.sum()),
                        'maximum_absolute_error': dict(zip(fields, np.abs(delta[selected]).max(axis=0).tolist())),
                        'rmse': dict(zip(fields, np.sqrt(np.mean(delta[selected]**2, axis=0)).tolist()))}
                for key, value in zip(fields, maximum):
                    limit = (v['max_repeat_gyro_error_rad_s'] if key in ('wx', 'wy', 'wz')
                             else v['max_repeat_force_error_m_s2'] if key in ('fx', 'fy', 'fz')
                             else v['max_repeat_joint_velocity_error_rad_s'] if key.endswith('velocity_rad_s')
                             else v['max_repeat_joint_error_rad'])
                    if value > limit:
                        errors.append('USD v2 restart channel tolerance failed: '+filename+':'+key)
        for eye in ('cam0', 'cam1'):
            ar, br = [_rows(path/eye/'data.csv') for path in (a, b)]
            if len(ar) != 1800 or [row['timestamp_ns'] for row in ar] != [row['timestamp_ns'] for row in br]:
                errors.append('USD v2 restart requires all 1800 synchronous frames per eye: '+eye)
                continue
            differences = []
            identical = 0
            for left, right in zip(ar, br):
                ap, bp = a/eye/left['filename'], b/eye/right['filename']
                identical += ap.read_bytes() == bp.read_bytes()
                with Image.open(ap) as ai, Image.open(bp) as bi:
                    differences.append(float(np.abs(np.asarray(ai, dtype=float)-np.asarray(bi, dtype=float)).mean()))
            stats[eye] = {'count': len(ar), 'byte_identical_pngs_observed': identical,
                          'max_mean_absolute_pixel_difference': max(differences),
                          'rms_mean_absolute_pixel_difference': float(np.sqrt(np.mean(np.square(differences))))}
            if max(differences) > v['max_repeat_rgb_mean_abs_difference']:
                errors.append('USD v2 restart RGB tolerance failed: '+eye)
            if terrain:
                start, end = steady['interval_s']
                selected = np.asarray([start <= int(row['timestamp_ns'])*1e-9 <= end for row in ar])
                values = np.asarray(differences)[selected]
                if not len(values):
                    raise ValueError('Terrain repeat steady RGB window is empty')
                steady['channels'][eye] = {'count': len(values),
                    'max_mean_absolute_pixel_difference': float(values.max()),
                    'rms_mean_absolute_pixel_difference': float(np.sqrt(np.mean(values**2)))}
        fractions = []
        for path in (a, b):
            contacts = _rows(path/'contact/data.csv')
            fractions.append(float(np.mean([float(row['ground_contact_count']) > 0 for row in contacts])))
        stats['ground_contact_fraction'] = {'formal': fractions[0], 'repeat': fractions[1], 'absolute_difference': abs(fractions[1]-fractions[0])}
        if abs(fractions[1]-fractions[0]) > v['max_repeat_contact_fraction_error']:
            errors.append('USD v2 restart ground-contact fraction tolerance failed')
        if terrain:
            terrain_errors, terrain_statistics = compare_terrain_restarts(a, b, ca)
            errors.extend(terrain_errors)
            stats['terrain'] = terrain_statistics
    except Exception as exc:
        errors.append(f'{type(exc).__name__}: {exc}')
    result['passed'] = not errors
    return result


def compare_terrain_restarts(source, repeat, config):
    """Compare physical support and progress over full and declared steady time."""
    from snake_vio.datasets.terrain_archive import validate_terrain_archive
    errors, scenes, states = [], [], []
    for path in (Path(source), Path(repeat)):
        scene_errors, scene = validate_terrain_archive(path, config)
        errors.extend(scene_errors)
        scenes.append(scene)
        with np.load(path/'gait_states.npz', allow_pickle=False) as archive:
            states.append({key: archive[key] for key in archive.files})
    if scenes[0] != scenes[1]:
        errors.append('Terrain repeat actual scene/geometry/material/collision archive differs')
    a, b = states
    if a['time_s'].shape != b['time_s'].shape or not np.array_equal(a['time_s'], b['time_s']):
        raise ValueError('Terrain repeat physical sample identities differ')
    statistics = {'scene_archives': scenes, 'windows': {},
                  'additional_contact_metrics': 'Descriptive differences; unchanged native and independent motion gates remain mandatory'}
    for label, interval in [('full', [0., 60.]), ('steady', config['terrain_validation']['common_window_s'])]:
        selected = (a['time_s'] >= interval[0]) & (a['time_s'] <= interval[1]+1e-5)
        if np.count_nonzero(selected) < 2:
            raise ValueError('Terrain repeat physical window is empty')
        summaries = []
        for state in states:
            force = np.asarray(state['body_support_normal_force_n'])[selected]
            slip = np.asarray(state['body_support_slip_m_s'])[selected]
            com = np.asarray(state['com_world_m'])[selected]
            direction = np.asarray(config['motion']['locomotion_goal']['direction_world_xy'], dtype=float)
            direction /= np.linalg.norm(direction)
            progress = float((com[-1, :2]-com[0, :2])@direction)
            summary = {'sample_count': len(com), 'route_progress_m': progress,
                'world_displacement_m': (com[-1]-com[0]).tolist(),
                'path_length_3d_m': float(np.linalg.norm(np.diff(com, axis=0), axis=1).sum()),
                'support_fraction': float(np.mean(np.asarray(state['terrain_support_contact_count'])[selected] > 0)),
                'support_force_mean_n': float(force.sum(axis=1).mean()),
                'support_force_max_n': float(force.sum(axis=1).max()),
                'load_weighted_slip_m_s': float(np.sum(force*slip)/np.sum(force)) if np.sum(force) else 0.,
                'mean_support_normal_world': np.asarray(state['support_normal_world'])[selected].mean(axis=0).tolist()}
            for kind in ('obstacle', 'self', 'diagnostic', 'unknown'):
                values = np.asarray(state['terrain_'+kind+'_contact_count'])[selected]
                summary[kind+'_contact_fraction'] = float(np.mean(values > 0))
                summary[kind+'_contact_count_max'] = int(values.max())
            summaries.append(summary)
        difference = {key: abs(float(summaries[1][key])-float(summaries[0][key]))
                      for key in summaries[0] if isinstance(summaries[0][key], (float, int))}
        if difference['support_fraction'] > config['validation']['max_repeat_contact_fraction_error']:
            errors.append('Terrain repeat support fraction tolerance failed: '+label)
        statistics['windows'][label] = {'interval_s': interval, 'formal': summaries[0], 'repeat': summaries[1],
                                        'absolute_difference': difference}
    return errors, statistics


def compare_ground_restart_set(source, repeats, *, sequence_checks=None):
    """The profiled contract requires two distinct complete process restarts."""
    from snake_vio.recording.capture_contract import required_ground_repeats
    from snake_vio.datasets.validation import validate_sequence
    source = Path(source).resolve()
    repeats = [Path(path).resolve() for path in repeats]
    config = load_yaml(source/'capture_config.yaml')
    errors, comparisons, process_evidence = [], {}, []
    paths = [source, *repeats]
    if len(repeats) != required_ground_repeats(config) or len(set(paths)) != len(paths):
        errors.append('USD v2 profiled freeze requires two distinct complete independent repeats')
    if len({path.name for path in repeats}) != len(repeats):
        errors.append('USD v2 independent repeat IDs are duplicated')
    checks = sequence_checks if sequence_checks is not None else [validate_sequence(path) for path in paths]
    if len(checks) != len(paths):
        errors.append('USD v2 restart validation count differs')
    else:
        for path, check in zip(repeats, checks[1:]):
            comparison = compare_ground_restarts(source, path, sequence_checks=[checks[0], check])
            comparisons[path.name] = comparison
            errors.extend(comparison['errors'])
    try:
        metadata = [load_yaml(path/'metadata.yaml') for path in paths]
        processes = [json.loads((path/'process.json').read_text()) for path in paths]
        from datetime import datetime
        process_evidence = [{
            'role': 'formal' if index == 0 else f'repeat{index}', 'rollout_id': path.name,
            'capture_python_pid': meta['capture_process_pid'], 'launcher_child_pid': process['child_pid'],
            'supervisor_pid': process['supervisor_pid'], 'command': process['command'],
            'started_utc': process['started_utc'], 'finished_utc': process['finished_utc'],
            'exit_code': process['exit_code'], 'returncode': process['returncode'],
            'timed_out': process['timed_out'],
            'launcher_note': 'Supervisor child is the bwrap launcher; native Python PID may differ',
        } for index, (path, meta, process) in enumerate(zip(paths, metadata, processes))]
        if (len({meta['capture_process_pid'] for meta in metadata}) != len(paths)
                or len({process['child_pid'] for process in processes}) != len(paths)
                or len({process['started_utc'] for process in processes}) != len(paths)
                or any(type(row[key]) is not int or row[key] <= 0 for row in process_evidence
                       for key in ('capture_python_pid', 'launcher_child_pid', 'supervisor_pid'))
                or any(not row['command'] or row['exit_code'] != 0 or row['returncode'] != 0
                       or row['timed_out'] is not False
                       or datetime.fromisoformat(row['finished_utc']) <= datetime.fromisoformat(row['started_utc'])
                       for row in process_evidence)):
            errors.append('USD v2 repeats do not identify three distinct successful capture processes')
    except (KeyError, TypeError, ValueError, OSError) as exc:
        errors.append('USD v2 restart process evidence is missing: '+str(exc))
    return {'passed': not errors, 'errors': errors, 'independent_repeat_count': len(repeats),
            'required_repeat_count': required_ground_repeats(config),
            'repeatability_claim': 'tolerance_based_independent_restart',
            'bitwise_determinism_claimed': False, 'comparisons': comparisons,
            'independent_process_evidence': process_evidence}
