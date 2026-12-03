"""SDK-free, causal replay of the declared GT heading controller.

This validates controller provenance and recorded actuator commands. It never
uses a fitted final trajectory, changes measured channels, or substitutes a
controller check for native-sensor/contact acceptance.
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


REPLAY_TOLERANCE = 1e-10
POSE_FIELDS = tuple('pose_'+key for key in ('px', 'py', 'pz', 'qx', 'qy', 'qz', 'qw'))


def _rows(path):
    from snake_vio.datasets.validation import csv_rows
    return csv_rows(path)[1]


def _numbers(rows, fields):
    return np.asarray([[float(row[key]) for key in fields] for row in rows])


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _same_record(actual, expected):
    """Compare complete replay state, keeping bool/None/string semantics exact."""
    if isinstance(expected, dict):
        return isinstance(actual, dict) and all(
            key in actual and _same_record(actual[key], value) for key, value in expected.items())
    if isinstance(expected, (list, tuple)):
        return isinstance(actual, (list, tuple)) and len(actual) == len(expected) and all(
            _same_record(a, b) for a, b in zip(actual, expected))
    if isinstance(expected, bool) or expected is None or isinstance(expected, str):
        return type(actual) is type(expected) and actual == expected
    return (not isinstance(actual, bool) and isinstance(actual, (int, float))
            and math.isfinite(actual) and math.isclose(actual, expected, abs_tol=REPLAY_TOLERANCE, rel_tol=0))


def _native_poses(path, meta, schedule):
    rows = _rows(path/'imu0/physics_state.csv')
    _require([int(row['timestamp_ns']) for row in rows] ==
             [schedule.timestamp_ns(step) for step in range(schedule.steps+1)]
             and [int(row['physics_step']) for row in rows] ==
             list(range(meta['simulation_origin_physics_step'], meta['simulation_origin_physics_step']+schedule.steps+1)),
             'Heading replay requires the origin and every physics-rate source pose')
    # The CSV contains NumPy float32's round-tripping decimal. Restore the
    # actual native precision before reproducing the runtime Rotation call.
    poses = _numbers(rows, POSE_FIELDS).astype(np.float32).astype(float)
    _require(poses.shape == (schedule.steps+1, 7) and np.isfinite(poses).all()
             and np.allclose(np.linalg.norm(poses[:, 3:], axis=1), 1., atol=1e-6, rtol=0),
             'Heading replay source poses are invalid')
    groundtruth = _rows(path/'groundtruth/base_pose.csv')
    gt_steps = list(schedule.sample_steps('gt'))
    _require([int(row['timestamp_ns']) for row in groundtruth] == [schedule.timestamp_ns(step) for step in gt_steps],
             'Heading source binding requires complete head/base ground truth')
    actual = _numbers(groundtruth, ('px', 'py', 'pz', 'qx', 'qy', 'qz', 'qw'))
    source = poses[gt_steps]
    _require(np.isfinite(actual).all() and np.allclose(source[:, :3], actual[:, :3], atol=1e-7, rtol=0)
             and np.max((Rotation.from_quat(source[:, 3:]).inv()*Rotation.from_quat(actual[:, 3:])).magnitude()) <= 1e-6,
             'Heading physics-rate head poses differ from independently recorded base ground truth')
    return poses


def _stage_locks(path, config, meta, schedule, poses):
    stages = [stage for stage in config['motion'].get('command_schedule', [])
              if stage['reference']['rule'] == 'stage_start_head_x']
    lock_file = path/'reference_locks.json'
    locks = json.loads(lock_file.read_text()) if lock_file.is_file() else {}
    _require(set(locks) == {stage['id'] for stage in stages}, 'Heading stage-start reference locks are missing or unexpected')
    dt, origin = meta['actual_physics_dt_s'], meta['simulation_origin_physics_step']
    ticks = np.arange(1, schedule.steps+1)*dt
    for stage in stages:
        # Runtime locks at the first command tick t >= start, before step(t).
        step = int(np.searchsorted(ticks, stage['start_s'], side='left'))+1
        _require(1 <= step <= schedule.steps, 'Heading reference lock lies outside the recording')
        pose = poses[step-1]
        axis = Rotation.from_quat(pose[3:]).apply([1., 0., 0.])[:2]
        _require(np.linalg.norm(axis) >= .2, 'Heading reference axis is too vertical')
        expected = {'time_s': (step-1)*dt, 'source_state_time_s': (step-1)*dt,
                    'physics_dt_s': dt, 'direction_world_xy': (axis/np.linalg.norm(axis)).tolist(),
                    'source': 'runtime_stage_start_head_x', 'locked_before_control': True,
                    'source_physics_step': origin+step-1}
        _require(_same_record(locks[stage['id']], expected)
                 and np.array_equal(np.asarray(locks[stage['id']]['head_pose_xyzw'], dtype=np.float32), pose.astype(np.float32)),
                 'Heading reference lock differs from its causal pre-command native head state')
    return locks


def validate_ground_controls(path, meta, config, model, schedule):
    """Return errors, controller statistics, and independently verified locks.

    Disabled feedback requires no new logs. Enabled feedback replays every
    physics tick, including warm-start, ramp-down and inactive-stage return.
    Stored observations precede their command by one actual physics step.
    Position/velocity command buffers are read back at the joint sample rate.
    """
    path = Path(path)
    errors, locks = [], {}
    enabled = config['motion'].get('heading_feedback', {}).get('enabled', False)
    stats = {'enabled': enabled, 'passed': False, 'errors': errors}
    try:
        stages = config['motion'].get('command_schedule', [])
        if not enabled and not stages:
            stats['passed'] = True
            return errors, {'heading_feedback': stats}, locks
        poses = _native_poses(path, meta, schedule)
        locks = _stage_locks(path, config, meta, schedule, poses)
        if not enabled:
            stats.update(passed=True, causal_stage_locks=len(locks))
            return errors, {'heading_feedback': stats}, locks

        from snake_vio.motion.gait import gait_from_config
        from snake_vio.motion.heading_control import GT_SOURCE, HeadingPI, heading_config, heading_reference
        from snake_vio.motion.terrain_route import TerrainRoute, TRACE_SCHEMA, terrain_route_config
        from snake_vio.motion.kinematics import audit_uniform_yaw
        from snake_vio.motion.targets import envelope_state

        motion, dt = config['motion'], meta['actual_physics_dt_s']
        cfg = heading_config(motion)
        _require(cfg is not None and config.get('gait_control', 'wave') == 'wave',
                 'Heading feedback requires an enabled declared wave controller')
        period = round(schedule.hz/cfg.update_hz)
        _require(period >= 1 and abs(period*cfg.update_hz-schedule.hz) <= 1e-9,
                 'Heading observations must divide the declared physics rate')
        gait = gait_from_config(motion)
        _require(gait.steering_indices.size > 0, 'Heading feedback requires the existing common-Yaw mapping')
        root = config['robot']['prim_path']+'/'+config['robot']['base_relative']
        audit = audit_uniform_yaw(model, root, gait.cfg.yaw_steering['joint_direction_sign'])
        names = model['public_dof_names']
        indices = gait.resolve_joint_indices(names)
        yaw_indices = np.asarray(indices)[gait.steering_indices]
        limits = np.asarray(model['actual_public_dof_limits'])
        gait_meta = json.loads((path/'gait_metadata.json').read_text())['heading_feedback']
        _require(gait_meta.get('enabled') is True and gait_meta.get('measurement_source') == GT_SOURCE
                 and gait_meta.get('measurement_is_imu_or_vio') is False
                 and gait_meta.get('parameters') == motion['heading_feedback']
                 and meta.get('control_mode') == motion['heading_feedback'],
                 'Heading control metadata differs from the declared GT-only policy')
        logged = json.loads((path/'control/heading_observations.json').read_text())
        _require(logged.get('source') == GT_SOURCE and logged.get('measurement_is_imu_or_vio') is False,
                 'Heading observations must explicitly declare simulation GT, not IMU/VIO')
        observations = logged['samples']
        _require(len(observations) == len(range(0, schedule.steps, period)),
                 'Heading observation count differs from the full declared recording')
        commands = _rows(path/'control/heading_commands.csv')
        joint_steps = list(schedule.sample_steps('joint'))
        _require([int(row['timestamp_ns']) for row in commands] == [schedule.timestamp_ns(step) for step in joint_steps]
                 and [int(row['physics_step']) for row in commands] ==
                 [meta['simulation_origin_physics_step']+step for step in joint_steps],
                 'Heading command trace has missing/off-grid samples')
        targets = _rows(path/'encoder/target.csv')
        _require([int(row['timestamp_ns']) for row in targets] == [schedule.timestamp_ns(step) for step in joint_steps],
                 'Heading target trace has missing/off-grid samples')
        target_values = _numbers(targets, [name+':target_rad' for name in names])
        position_readback = _numbers(commands, [name+':position_target_readback_rad' for name in names]).astype(np.float32)
        velocity_readback = _numbers(commands, [name+':velocity_target_readback_rad_s' for name in names]).astype(np.float32)
        command_values = _numbers(commands, ('common_yaw_correction_rad', 'rate_rad_s'))
        _require(all(np.isfinite(values).all() for values in
                     (target_values, position_readback, velocity_readback, command_values)),
                 'Heading recorded command/readback is nonfinite')
        controller = HeadingPI(cfg)
        route_cfg = terrain_route_config(motion)
        route = TerrainRoute(route_cfg) if route_cfg else None
        route_log = None
        if route:
            route_log = json.loads((path/'control/route_observations.json').read_text())
            _require(route_log.get('schema') == TRACE_SCHEMA and route_log.get('parameters') == route_cfg
                     and route_log.get('source') == GT_SOURCE
                     and route_log.get('measurement_is_imu_or_vio') is False
                     and route_log.get('visual_obstacle_perception') is False
                     and route_log.get('complete') is True
                     and route_log.get('completed_physics_steps') == schedule.steps
                     and route_log.get('expected_physics_steps') == schedule.steps
                     and len(route_log['samples']) == len(observations),
                     'Terrain route metadata or observation coverage differs from the declared causal policy')
        envelope = motion['envelope']
        origin = meta['simulation_origin_physics_step']
        observed, sampled = 0, 0
        max_angle, max_rate, max_target_error = 0., 0., 0.
        for step in range(1, schedule.steps+1):
            time_s = step*dt
            if (step-1) % period == 0:
                pose = poses[step-1]
                axis = Rotation.from_quat(pose[3:]).apply([1., 0., 0.])
                _require(np.linalg.norm(axis[:2]) >= .2, 'Heading observed forward axis is too vertical')
                heading = float(np.arctan2(axis[1], axis[0]))
                if route:
                    expected_route = route.observe(pose.tolist(), (step-1)*dt)
                    expected_route.update(source_physics_step=origin+step-1, command_time_s=time_s)
                    _require(_same_record(route_log['samples'][observed], expected_route),
                             f'Terrain route state differs from causal GT replay at physics step {origin+step-1}')
                    reference, active = expected_route['reference_heading_rad'], expected_route['active']
                    stage_id = 'terrain_route:'+expected_route['phase']
                else:
                    reference, active, stage_id = heading_reference(motion, time_s, locks)
                expected = controller.observe(heading, (step-1)*dt, reference=reference, active=active)
                sample = observations[observed]
                _require(_same_record(sample, dict(expected, physics_step=origin+step-1,
                         command_time_s=time_s, stage_id=stage_id))
                         and np.array_equal(np.asarray(sample['head_pose_xyzw'], dtype=np.float32), pose.astype(np.float32)),
                         f'Heading observation/replayed state differs at source physics step {origin+step-1}')
                observed += 1
            blend = envelope_state(time_s, config['duration_s'], envelope['rest_s'], envelope['ramp_s'])
            correction, rate = controller.advance(dt, envelope=blend[0])
            max_angle, max_rate = max(max_angle, abs(correction)), max(max_rate, abs(rate))
            _require(abs(correction) <= cfg.max_angle_rad+REPLAY_TOLERANCE
                     and abs(rate) <= cfg.max_rate_rad_s+REPLAY_TOLERANCE,
                     'Heading correction violates the declared amplitude/rate bound')
            q, velocity = np.zeros(len(names)), np.zeros(len(names))
            q[indices], velocity[indices], _ = gait.compute_state(time_s, envelope=blend)
            q[yaw_indices] += gait.steering_signs*correction
            velocity[yaw_indices] += gait.steering_signs*rate
            if not motion.get('velocity_feedforward', True):
                velocity[:] = 0.
            _require(np.all(q >= limits[:, 0]) and np.all(q <= limits[:, 1])
                     and np.all(q[yaw_indices] >= gait.limits[gait.steering_indices, 0])
                     and np.all(q[yaw_indices] <= gait.limits[gait.steering_indices, 1]),
                     'Heading combined command violates audited/imported joint limits')
            if schedule.due('joint', step):
                difference = float(np.max(np.abs(target_values[sampled]-q)))
                max_target_error = max(max_target_error, difference)
                _require(difference <= REPLAY_TOLERANCE,
                         'Heading recorded target differs from unchanged Pitch plus common-Yaw replay')
                _require(np.array_equal(position_readback[sampled], q.astype(np.float32))
                         and np.array_equal(velocity_readback[sampled], velocity.astype(np.float32)),
                         'Heading actual actuator position/velocity target readback differs from replay')
                _require(np.allclose(command_values[sampled], (correction, rate), atol=REPLAY_TOLERANCE, rtol=0),
                         'Heading sampled correction/rate differs from full-rate replay')
                sampled += 1
        _require(_same_record(logged['output'], controller.snapshot()), 'Heading final controller state differs from replay')
        if route:
            _require(_same_record(route_log['output'], route.snapshot()),
                     'Terrain route final state differs from causal GT replay')
            stats['terrain_route'] = route.snapshot()
        stats.update(measurement_source=GT_SOURCE, measurement_is_imu_or_vio=False,
                     observation_count=observed, physics_steps_replayed=schedule.steps,
                     actuator_readback_count=sampled, causal_stage_locks=len(locks),
                     position_target_max_error_rad=max_target_error,
                     max_correction_rad=max_angle, max_correction_rate_rad_s=max_rate,
                     yaw_direction_sign=audit['direction_sign'], numeric_replay_tolerance=REPLAY_TOLERANCE,
                     native_command_readback='Exact float32 position and velocity buffers at every joint sample',
                     pitch_reference='Original gait and envelope; feedback modifies only audited common Yaw',
                     reference_policy='Predeclared fixed direction or independently verified causal stage-start lock')
    except (KeyError, TypeError, ValueError, IndexError, OSError) as exc:
        errors.append(f'USD v2 heading control: {type(exc).__name__}: {exc}')
    stats['passed'] = not errors
    return errors, {'heading_feedback': stats}, locks


def compare_target_references(left, right, config, checks):
    """Keep exact base/Pitch references; feedback Yaw must replay independently."""
    fields = [key for key in left[0] if key != 'timestamp_ns']
    delta = _numbers(left, fields)-_numbers(right, fields)
    maximum, rmse = np.abs(delta).max(axis=0), np.sqrt(np.mean(delta**2, axis=0))
    stats = {'count': len(left), 'maximum_absolute_error': dict(zip(fields, maximum.tolist())),
             'rmse': dict(zip(fields, rmse.tolist()))}
    errors, yaw_fields, limit = [], set(), REPLAY_TOLERANCE
    if config['motion'].get('heading_feedback', {}).get('enabled', False):
        from snake_vio.motion.heading_control import heading_config
        cfg = heading_config(config['motion'])
        yaw_fields = {name+':target_rad' for name in config['motion']['gait']['yaw_steering']['joint_direction_sign']}
        limit = 2*cfg.max_angle_rad+REPLAY_TOLERANCE
        if len(checks) != 2 or any(check.get('statistics', {}).get('heading_feedback', {}).get('passed') is not True
                                   or check.get('statistics', {}).get('heading_feedback', {}).get('enabled') is not True
                                   for check in checks):
            errors.append('USD v2 feedback Yaw requires both complete independent controller replays to pass')
        stats.update(target_comparison='Exact unchanged base/Pitch; state-dependent Yaw independently replays against each native GT trace',
                     feedback_yaw_pair_bound_rad=limit, physical_state_repeat_tolerances_changed=False)
    for key, value in zip(fields, maximum):
        threshold = limit if key in yaw_fields else REPLAY_TOLERANCE
        if not math.isfinite(value) or value > threshold:
            errors.append('USD v2 restart channel tolerance failed: encoder/target.csv:'+key)
    return errors, stats
