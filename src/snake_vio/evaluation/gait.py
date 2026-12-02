"""Direction-aware locomotion metrics from measured free-body states.

Cycle boundaries exclude both startup and shutdown envelopes. The reference
direction is fixed before the experiment, never fitted to the resulting path.
"""
from copy import deepcopy

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def _cycle_boundaries(time, motion, duration_s, thresholds, analysis_window_s=None):
    """Use declared windows directly; only default windows discard envelopes."""
    frequency = float(motion['gait']['frequency_hz'])
    if not np.isfinite(frequency) or frequency <= 0:
        raise ValueError('Locomotion cycle metrics require positive frequency')
    if analysis_window_s is None:
        envelope = motion['envelope']
        start = envelope['rest_s'] + envelope['ramp_s']
        stop = duration_s - start
        start += thresholds.get('discard_initial_cycles', 0)/frequency
    else:
        window = np.asarray(analysis_window_s, dtype=float)
        if (window.shape != (2,) or not np.isfinite(window).all()
                or not 0 <= window[0] < window[1] <= duration_s):
            raise ValueError('analysis_window_s must be a finite interval inside the duration')
        start, stop = window
    count = max(0, int(np.floor((stop-start)*frequency + 1e-8)))
    boundaries = start + np.arange(count+1)/frequency
    covered = (count >= thresholds['min_complete_cycles'] and boundaries[0] >= time[0]
               and boundaries[-1] <= time[-1]+1e-8)
    return boundaries, covered


def contact_observations(geom_body, pairs, distances, forces, positions, centers, velocity):
    """Ground load and material-point slip; velocity is [v_COM, omega] in world.

    geom_body maps to the supplied body order, with -1 for the static world.
    The ground is stationary and horizontal in this diagnostic.
    """
    load = np.zeros(len(centers)); slip_load = np.zeros(len(centers))
    for pair, distance, force, point in zip(pairs, distances, forces, positions):
        bodies = np.asarray(geom_body)[pair]
        if np.count_nonzero(bodies == -1) != 1 or distance > 0 or force[0] <= .001:
            continue
        body = int(bodies[bodies != -1][0])
        contact_velocity = velocity[body, :3] + np.cross(velocity[body, 3:], point-centers[body])
        load[body] += force[0]
        slip_load[body] += force[0]*np.linalg.norm(contact_velocity[:2])
    slip = np.divide(slip_load, load, out=np.zeros_like(load), where=load > 0)
    return load, slip


def locomotion_metrics(states, motion, duration_s, thresholds, *, analysis_window_s=None):
    time = np.asarray(states['time_s'])
    com = np.asarray(states['com_world_m'])
    if len(time) < 2 or not np.all(np.diff(time) > 0):
        raise ValueError('Measured timestamps must strictly increase')
    direction = np.asarray(motion['locomotion_goal']['direction_world_xy'], dtype=float)
    if direction.shape != (2,) or not np.isfinite(direction).all() or np.linalg.norm(direction) == 0:
        raise ValueError('A finite nonzero fixed world XY direction is required')
    direction /= np.linalg.norm(direction)
    lateral = np.array([-direction[1], direction[0]])
    boundaries, covered = _cycle_boundaries(time, motion, duration_s, thresholds, analysis_window_s)
    count = len(boundaries)-1
    if not covered:
        return {'passed': False, 'errors': ['Insufficient complete steady-state cycles'],
                'complete_cycles': count, 'direction_world_xy': direction.tolist()}
    points = np.column_stack([np.interp(boundaries, time, com[:, i]) for i in range(2)])
    delta = np.diff(points, axis=0)
    forward = delta @ direction
    cross = delta @ lateral
    axis = Rotation.from_quat(states['head_pose_xyzw'][:, 3:]).apply([1., 0., 0.])
    heading = np.unwrap(np.arctan2(axis[:, 1], axis[:, 0]))
    yaw = np.interp(boundaries, time, heading)
    cycles = [{'start_s': float(a), 'end_s': float(b), 'forward_m': float(f),
               'lateral_m': float(c), 'heading_change_deg': float(h)}
              for a, b, f, c, h in zip(boundaries[:-1], boundaries[1:], forward, cross,
                                      np.rad2deg(np.diff(yaw)))]
    steady = (time >= boundaries[0]) & (time <= boundaries[-1])
    trace = np.vstack([points[0], com[steady, :2], points[-1]])
    path = np.linalg.norm(np.diff(trace, axis=0), axis=1).sum()
    lateral_excursion = np.max(np.abs((trace-points[0]) @ lateral))
    heading_excursion = np.max(np.abs(np.r_[heading[steady], yaw]-yaw[0]))
    result = {
        'direction_world_xy': direction.tolist(), 'complete_cycles': count, 'cycles': cycles,
        'steady_window_s': [float(boundaries[0]), float(boundaries[-1])],
        'forward_displacement_m': float(forward.sum()),
        'lateral_displacement_m': float(cross.sum()),
        'forward_per_cycle_mean_m': float(forward.mean()),
        'forward_per_cycle_min_m': float(forward.min()),
        'positive_cycle_fraction': float(np.mean(forward >= thresholds['min_forward_per_cycle_m'])),
        'lateral_excursion_max_m': float(lateral_excursion),
        'heading_drift_deg': float(np.rad2deg(yaw[-1]-yaw[0])),
        'heading_cycle_change_max_deg': float(np.max(np.abs(np.rad2deg(np.diff(yaw))))),
        'heading_excursion_max_deg': float(np.rad2deg(heading_excursion)),
        'steady_com_path_m': float(path),
        'forward_to_path_ratio': float(forward.sum()/max(path, 1e-12)),
        'acceptance_thresholds': thresholds,
    }
    errors = []
    if result['positive_cycle_fraction'] < thresholds['min_positive_cycle_fraction']:
        errors.append('Insufficient sustained progress in the specified direction')
    if abs(result['lateral_displacement_m']) > thresholds['max_lateral_to_forward_ratio']*max(result['forward_displacement_m'], 0.):
        errors.append('Excessive lateral displacement relative to forward progress')
    if abs(result['heading_drift_deg']) > thresholds['max_heading_drift_deg']:
        errors.append('Excessive steady heading drift')
    if result['heading_cycle_change_max_deg'] > thresholds['max_heading_change_per_cycle_deg']:
        errors.append('Excessive per-cycle turning')
    if 'max_penetration_m' in states:
        result['max_penetration_m'] = float(np.max(states['max_penetration_m']))
        if result['max_penetration_m'] > thresholds['max_penetration_m']:
            errors.append('Excessive collision penetration')
    if {'body_ground_normal_force_n', 'body_contact_slip_m_s'}.issubset(states):
        load = states['body_ground_normal_force_n'][steady]
        slip = states['body_contact_slip_m_s'][steady]
        result['load_weighted_contact_slip_m_s'] = float(np.sum(load*slip)/max(np.sum(load), 1e-12))
        result['body_support_fraction'] = np.mean(load > .001, axis=0).tolist()
        result['body_load_fraction'] = (load.sum(axis=0)/max(load.sum(), 1e-12)).tolist()
    if 'joint_effort_nm' in states:
        result['joint_peak_abs_effort_nm'] = np.max(np.abs(states['joint_effort_nm'][steady]), axis=0).tolist()
    if 'joint_velocity_rad_s' in states:
        result['joint_peak_abs_velocity_rad_s'] = np.max(np.abs(states['joint_velocity_rad_s'][steady]), axis=0).tolist()
    result.update(passed=not errors, errors=errors)
    return result


def _schedule_safety(states, thresholds):
    """Apply declared contact/actuator limits to all supplied stage samples."""
    errors, result = [], {}
    result['joint_tracking_max_error_rad'] = float(np.max(np.abs(
        states['joint_position_rad']-states['joint_target_rad'])))
    if result['joint_tracking_max_error_rad'] > thresholds['max_joint_tracking_error_rad']:
        errors.append('Actual joint tracking exceeds tolerance')
    for field, threshold in (('max_penetration_m', 'max_penetration_m'),
                             ('joint_effort_nm', 'max_joint_effort_nm'),
                             ('joint_velocity_rad_s', 'max_joint_velocity_rad_s')):
        if threshold not in thresholds:
            continue
        if field not in states:
            errors.append(f'Missing safety evidence: {field}')
        else:
            result[field] = float(np.max(np.abs(states[field])))
            if result[field] > thresholds[threshold]:
                errors.append(f'Safety threshold exceeded: {threshold}')
    for field in ('external_applied_force_max', 'solver_overflow'):
        if field not in states:
            errors.append(f'Missing safety evidence: {field}')
        else:
            result[field] = float(np.max(np.abs(states[field])))
            if result[field] != 0:
                errors.append(f'Nonzero safety diagnostic: {field}')
    if 'ground_contact_count' not in states:
        errors.append('Missing safety evidence: ground_contact_count')
    else:
        result['ground_contact_fraction'] = float(np.mean(states['ground_contact_count'] > 0))
        if result['ground_contact_fraction'] < thresholds['min_ground_contact_fraction']:
            errors.append('Insufficient measured ground contact')
    if 'max_contact_slip_m_s' in thresholds:
        if not {'body_ground_normal_force_n', 'body_contact_slip_m_s'}.issubset(states):
            errors.append('Missing safety evidence: contact load/slip')
        else:
            load, slip = states['body_ground_normal_force_n'], states['body_contact_slip_m_s']
            if load.shape != slip.shape or load.ndim != 2 or np.any(load < 0) or np.any(slip < 0):
                raise ValueError('Contact load and slip must be matching nonnegative sample/body arrays')
            if load.sum() <= 0:
                errors.append('No positive contact load for slip evaluation')
            else:
                result['load_weighted_contact_slip_m_s'] = float(np.sum(load*slip)/load.sum())
                if result['load_weighted_contact_slip_m_s'] > thresholds['max_contact_slip_m_s']:
                    errors.append('Excessive load-weighted contact slip')
    result.update(passed=not errors, errors=errors)
    return result


def _schedule_reference(stage, arrays, locks, *, first):
    """Verify a fixed direction or a causally recorded stage-start lock."""
    declared = stage['reference']
    rule = declared.get('rule')
    result = {'rule': rule}
    if rule == 'world_fixed':
        direction = np.asarray(declared.get('direction_world_xy'), dtype=float)
        if direction.shape != (2,) or not np.isfinite(direction).all() or np.linalg.norm(direction) == 0:
            raise ValueError('world_fixed requires a finite nonzero direction_world_xy')
        direction = direction/np.linalg.norm(direction)
        if first and not np.allclose(direction, [1., 0.], atol=1e-12, rtol=0):
            raise ValueError('The first straight stage must use fixed world +X')
        result.update(direction_world_xy=direction.tolist(), passed=True, errors=[])
        return result
    if first or rule != 'stage_start_head_x':
        raise ValueError('Straight reference must be world_fixed or stage_start_head_x')
    lock = locks.get(stage['id'])
    if lock is None:
        return dict(result, passed=False, errors=['Missing runtime stage-start direction lock'])
    errors = []
    if lock.get('source') != 'runtime_stage_start_head_x' or lock.get('locked_before_control') is not True:
        errors.append('Direction lock lacks a causal runtime stage-start declaration')
    stamp, tick = lock.get('time_s'), lock.get('physics_dt_s')
    if (stamp is None or tick is None or not np.isfinite([stamp, tick]).all() or tick <= 0):
        return dict(result, passed=False, errors=errors+['Direction lock requires finite time_s and positive physics_dt_s'])
    # Runtime observes the preceding actual state before commanding the new stage.
    if not stage['start_s']-tick-1e-7 <= stamp <= stage['start_s']+1e-7:
        errors.append('Direction was not locked within the preceding physics tick at stage start')
    if 'source_state_time_s' in lock and not np.isclose(lock['source_state_time_s'], stamp, atol=1e-7, rtol=0):
        errors.append('Direction lock and source state timestamps differ')
    direction = np.asarray(lock.get('direction_world_xy'), dtype=float)
    if direction.shape != (2,) or not np.isfinite(direction).all() or np.linalg.norm(direction) == 0:
        return dict(result, passed=False, errors=errors+['Invalid recorded direction lock'])
    direction = direction/np.linalg.norm(direction)
    time = arrays['time_s']
    if not time[0] <= stamp <= time[-1]:
        return dict(result, passed=False, errors=errors+['Direction lock timestamp lacks recorded pose coverage'])
    right = min(max(int(np.searchsorted(time, stamp, side='right')), 1), len(time)-1)
    left = right-1
    spacing = float(time[right]-time[left])
    if tick > spacing+1e-7:
        errors.append('Recorded physics tick exceeds the state sampling interval')
    rotations = Rotation.from_quat(arrays['head_pose_xyzw'][left:right+1, 3:])
    predicted_axis = Slerp(time[left:right+1], rotations)([stamp]).apply([1., 0., 0.])[0]
    horizontal = float(np.linalg.norm(predicted_axis[:2]))
    if horizontal < .2:
        errors.append('Head forward axis is too vertical for a stage-start lock')
    predicted = predicted_axis[:2]/max(horizontal, 1e-12)
    angle = float(abs(np.arctan2(direction[0]*predicted[1]-direction[1]*predicted[0], direction@predicted)))
    angular_speed = float((rotations[0].inv()*rotations[1]).magnitude()/spacing)
    tolerance = max(1e-4, angular_speed*(spacing+tick)/max(horizontal, .2))
    if angle > tolerance:
        errors.append('Recorded direction differs from the measured stage-start head axis')
    result.update(direction_world_xy=direction.tolist(), lock_time_s=float(stamp),
                  physics_dt_s=float(tick), state_bracket_s=time[left:right+1].tolist(),
                  state_sample_interval_s=spacing, verification_angle_error_rad=angle,
                  verification_angle_tolerance_rad=tolerance,
                  direction_source='Recorded runtime lock; never fitted to the subsequent path',
                  passed=not errors, errors=errors)
    return result


def _stop_metrics(states, analysis_window_s, thresholds):
    """Check actual motion throughout the declared terminal interval."""
    time = states['time_s']
    left, right = analysis_window_s
    if left < time[0] or right > time[-1]+1e-7:
        return {'passed': False, 'errors': ['Stop window lacks measured state coverage']}
    interior = (time > left) & (time < right)
    samples = np.r_[left, time[interior], right]
    points = np.column_stack([np.interp(samples, time, states['com_world_m'][:, i]) for i in range(3)])
    # Segment velocity exposes periodic motion even if the final net displacement is zero.
    velocity = np.diff(points, axis=0)/np.diff(samples)[:, None]
    axis = Rotation.from_quat(states['head_pose_xyzw'][:, 3:]).apply([1., 0., 0.])
    heading = np.unwrap(np.arctan2(axis[:, 1], axis[:, 0]))
    yaw = np.interp(samples, time, heading)
    peak_speed = float(np.max(np.linalg.norm(velocity[:, :2], axis=1)))
    excursion = float(np.rad2deg(np.max(np.abs(yaw-yaw[0]))))
    rate = float(np.rad2deg(np.max(np.abs(np.diff(yaw)/np.diff(samples)))))
    selected = (time >= left) & (time <= right+1e-7)
    safety = _schedule_safety({key: value[selected] for key, value in states.items()}, thresholds)
    errors = list(safety['errors'])
    if peak_speed > thresholds['max_com_speed_m_s']:
        errors.append('Stop COM speed exceeds tolerance')
    if excursion > thresholds['max_heading_drift_deg']:
        errors.append('Stop heading excursion exceeds tolerance')
    if 'max_heading_rate_deg_s' in thresholds and rate > thresholds['max_heading_rate_deg_s']:
        errors.append('Stop heading rate exceeds tolerance')
    return {'analysis_window_s': [float(left), float(right)],
            'com_speed_max_m_s': peak_speed,
            'com_speed_3d_max_m_s': float(np.max(np.linalg.norm(velocity, axis=1))),
            'com_net_xy_displacement_m': float(np.linalg.norm(points[-1, :2]-points[0, :2])),
            'heading_drift_deg': float(np.rad2deg(yaw[-1]-yaw[0])),
            'heading_excursion_max_deg': excursion, 'heading_rate_max_deg_s': rate,
            'speed_source': 'Actual COM consecutive-sample XY displacement / simulation-time interval; boundary positions interpolated',
            'safety': safety, 'acceptance_thresholds': dict(thresholds),
            'passed': not errors, 'errors': errors}


def command_schedule_metrics(states, motion, duration_s, thresholds, *, joint_names, reference_locks=None):
    """Validate a predeclared >=60 s straight/left/straight/right/stop sequence.

    ``motion.command_schedule`` is five contiguous dictionaries with ``id``,
    ``type``, ``start_s``, ``end_s``, absolute ``analysis_window_s``, and
    ``reference``. Turn stages add ``yaw_bias_rad`` and use reference rule
    ``body_forward``. Their complete yaw group comes from the existing
    ``gait.yaw_steering.joint_direction_sign``; no new joint mapping is accepted.
    Threshold dictionaries are ``straight``, ``turn``, ``stop``. Straight uses
    original locomotion limits plus the turn actuator/contact safety limits.
    An explicit analysis window has already excluded transitions, so envelope
    and discarded-cycle offsets are not applied again. Returned times are
    absolute recording time.

    The first straight direction must be fixed world +X. Later straight stages
    may use ``stage_start_head_x`` only with a lock record in ``reference_locks``
    keyed by stage id. It must have time_s, actual physics_dt_s, a recorded XY
    direction, source='runtime_stage_start_head_x', and locked_before_control=True.
    The lock may precede stage start by one physics tick. It is checked against
    the surrounding actual head poses; the future COM path is never fitted.
    Stop's declared analysis window is exactly the final second, with its own
    actual-speed, heading-excursion, contact and tracking limits.
    """
    names = list(joint_names)
    if not names or len(set(names)) != len(names):
        raise ValueError('Actual joint_names must be nonempty and unique')
    minimum = thresholds.get('min_duration_s', 60.)
    if not np.isfinite([minimum, duration_s]).all() or minimum < 60 or duration_s <= 0:
        raise ValueError('Command schedule requires a finite duration and min_duration_s >= 60')
    stages = deepcopy(motion.get('command_schedule'))
    if (not isinstance(stages, list) or any(not isinstance(s, dict) for s in stages)
            or [s.get('type') for s in stages] != ['straight', 'left', 'straight', 'right', 'stop']):
        raise ValueError('Command schedule must declare straight, left, straight, right, stop in order')
    ids = [s.get('id') for s in stages]
    if any(not isinstance(s, str) or not s for s in ids) or len(set(ids)) != len(ids):
        raise ValueError('Command schedule stage ids must be nonempty and unique')
    previous_end = 0.
    for stage in stages:
        if any(k not in stage for k in ('start_s', 'end_s', 'analysis_window_s', 'reference')):
            raise ValueError('Each stage must declare timing, analysis_window_s and reference')
        start, end = stage['start_s'], stage['end_s']
        window = np.asarray(stage['analysis_window_s'], dtype=float)
        if (not np.isfinite([start, end]).all() or not np.isclose(start, previous_end, atol=1e-9, rtol=0)
                or end <= start or window.shape != (2,) or not np.isfinite(window).all()
                or not start <= window[0] < window[1] <= end):
            raise ValueError('Stage intervals must be contiguous with contained finite analysis windows')
        previous_end = end
    if not np.isclose(previous_end, duration_s, atol=1e-9, rtol=0):
        raise ValueError('Command stages must cover the declared duration exactly')
    if not np.allclose(stages[-1]['analysis_window_s'], [duration_s-1, duration_s], atol=1e-9, rtol=0):
        raise ValueError('Stop analysis_window_s must be the final one second')
    if stages[-1]['reference'].get('rule') != 'stop_window_start_head_x':
        raise ValueError('Stop reference rule must be stop_window_start_head_x')
    groups = {}
    for group in ('straight', 'turn', 'stop'):
        if group not in thresholds:
            raise ValueError(f'Missing command schedule threshold group: {group}')
        groups[group] = deepcopy(thresholds[group])
        if any(not np.isscalar(v) or not np.isfinite(v) or v < 0 for v in groups[group].values()):
            raise ValueError(f'{group} thresholds must contain finite nonnegative scalars')
    safety_keys = ('max_joint_tracking_error_rad', 'max_penetration_m', 'max_joint_effort_nm',
                   'max_joint_velocity_rad_s', 'min_ground_contact_fraction', 'max_contact_slip_m_s')
    for key in safety_keys:
        if key not in groups['turn']:
            raise ValueError(f'Turn stages must retain safety threshold: {key}')
    for key in ('min_complete_cycles', 'min_forward_per_cycle_m', 'min_positive_cycle_fraction',
                'max_lateral_to_forward_ratio', 'max_heading_drift_deg',
                'max_heading_change_per_cycle_deg', 'max_penetration_m'):
        if key not in groups['straight']:
            raise ValueError(f'Straight stages must retain original threshold: {key}')
    if (groups['straight']['min_complete_cycles'] < 1
            or groups['straight']['min_complete_cycles'] != int(groups['straight']['min_complete_cycles'])
            or groups['straight']['min_forward_per_cycle_m'] <= 0
            or not 0 < groups['straight']['min_positive_cycle_fraction'] <= 1):
        raise ValueError('Straight progress thresholds require positive cycles, displacement and fraction')
    for key in ('max_com_speed_m_s', 'max_heading_drift_deg',
                'min_ground_contact_fraction', 'max_joint_tracking_error_rad'):
        if key not in groups['stop']:
            raise ValueError(f'Stop requires its own declared threshold: {key}')
    for group in groups.values():
        if group.get('min_ground_contact_fraction', 0) > 1:
            raise ValueError('Ground contact fraction must be at most one')
    signs = motion.get('gait', {}).get('yaw_steering', {}).get('joint_direction_sign')
    if (not isinstance(signs, dict) or not signs or set(signs)-set(names)
            or any(isinstance(v, bool) or v not in (-1, 1) for v in signs.values())):
        raise ValueError('Command schedule needs the existing complete audited yaw steering group')
    steering = motion['gait']['yaw_steering']
    if steering.get('keyframes') is not None:
        keys = steering['keyframes']
        times = np.array([key['time_s'] for key in keys], dtype=float)
        angles = np.array([key['angle_rad'] for key in keys], dtype=float)
        if (len(times) < 2 or not np.isfinite(times).all() or not np.isfinite(angles).all()
                or not np.all(np.diff(times) > 0) or times[0] > 0 or times[-1] < duration_s):
            raise ValueError('Yaw keyframes must cover the command schedule with finite ordered times')
        for stage in stages:
            if stage['type'] not in ('left', 'right'):
                continue
            left, right = stage['analysis_window_s']
            check_times = np.r_[left, times[(times > left) & (times < right)], right]
            # Equal adjacent endpoint angles imply the same plateau for the
            # controller's smooth interpolation as for this linear check.
            if 'yaw_bias_rad' not in stage or not np.allclose(
                    np.interp(check_times, times, angles), stage['yaw_bias_rad'], atol=1e-12, rtol=0):
                raise ValueError('Declared turn bias must match the yaw-keyframe plateau throughout its analysis window')
    arrays = {key: np.asarray(value) for key, value in states.items()}
    required = ('time_s', 'com_world_m', 'head_pose_xyzw', 'joint_position_rad', 'joint_target_rad')
    if set(required)-set(arrays):
        raise ValueError('Command schedule lacks required measured states')
    time = arrays['time_s']
    if time.ndim != 1 or len(time) < 2 or not np.all(np.diff(time) > 0):
        raise ValueError('Measured timestamps must strictly increase')
    if any(value.ndim < 1 or len(value) != len(time) for value in arrays.values()):
        raise ValueError('Every state array must share the recorded sample dimension')
    for key, shape in (('com_world_m', (len(time), 3)), ('head_pose_xyzw', (len(time), 7)),
                       ('joint_position_rad', (len(time), len(names))), ('joint_target_rad', (len(time), len(names)))):
        if arrays[key].shape != shape:
            raise ValueError(f'{key} does not match sample or joint order')
    result = {'scope': 'predeclared_command_schedule', 'duration_s': float(duration_s),
              'minimum_duration_s': float(minimum), 'declared_stages': stages,
              'yaw_joint_names': list(signs), 'stages': [], 'acceptance_thresholds': deepcopy(thresholds)}
    errors = []
    if duration_s < minimum:
        errors.append('Command schedule duration is below the predeclared minimum')
    if time[-1] < duration_s-1e-7:
        errors.append('Recording does not reach the declared command-schedule end')
    if any(not np.isfinite(value).all() for value in arrays.values()):
        return dict(result, passed=False, errors=errors+['Nonfinite measured state'])
    if np.any(np.linalg.norm(arrays['head_pose_xyzw'][:, 3:], axis=1) < 1e-12):
        return dict(result, passed=False, errors=errors+['Invalid measured head quaternion'])
    timestamp_tolerance = max(1e-7, float(np.median(np.diff(time)))*.001)
    for index, stage in enumerate(stages):
        a, b = stage['start_s'], stage['end_s']
        selected = (time >= a-timestamp_tolerance) & (time <= b+timestamp_tolerance)
        entry = {'id': stage['id'], 'type': stage['type'], 'stage_window_s': [a, b],
                 'analysis_window_s': stage['analysis_window_s']}
        if selected.sum() < 2:
            entry.update(passed=False, errors=['Stage lacks measured samples'])
        else:
            local = {key: value[selected].copy() for key, value in arrays.items()}
            local['time_s'] -= a
            window = np.asarray(stage['analysis_window_s'])-a
            local_motion = deepcopy(motion)
            stage_errors = []
            if stage['type'] == 'straight':
                ref = _schedule_reference(stage, arrays, reference_locks or {}, first=index == 0)
                entry['reference'] = ref
                stage_errors.extend(ref['errors'])
                if ref['passed']:
                    local_motion['locomotion_goal'] = {'direction_world_xy': ref['direction_world_xy']}
                    metric = locomotion_metrics(local, local_motion, b-a, groups['straight'], analysis_window_s=window)
                else:
                    metric = {'passed': False, 'errors': []}
                safety_thresholds = {key: groups['turn'][key] for key in safety_keys}
                # A straight-specific gate may be stricter, never silently weaker.
                for key in safety_keys:
                    if key in groups['straight']:
                        combine = max if key.startswith('min_') else min
                        safety_thresholds[key] = combine(safety_thresholds[key], groups['straight'][key])
                safety = _schedule_safety(local, safety_thresholds)
                entry['safety'] = safety
                stage_errors.extend(safety['errors'])
            elif stage['type'] in ('left', 'right'):
                if stage['reference'].get('rule') != 'body_forward':
                    raise ValueError('Turn stages must declare the body_forward reference rule')
                if 'yaw_bias_rad' not in stage:
                    raise ValueError('Turn stage must predeclare yaw_bias_rad')
                local_motion['steering_goal'] = {
                    'expected_turn_sign': 1 if stage['type'] == 'left' else -1,
                    'yaw_bias_rad': stage['yaw_bias_rad'], 'yaw_joint_names': list(signs)}
                metric = steering_metrics(local, local_motion, b-a, groups['turn'],
                                          joint_names=names, analysis_window_s=window)
            else:
                metric = _stop_metrics(local, window, groups['stop'])
                safety_thresholds = {key: groups['turn'][key] for key in safety_keys}
                for key in safety_keys:
                    if key in groups['stop']:
                        combine = max if key.startswith('min_') else min
                        safety_thresholds[key] = combine(safety_thresholds[key], groups['stop'][key])
                entry['safety'] = _schedule_safety(local, safety_thresholds)
                stage_errors.extend(entry['safety']['errors'])
            for key in ('steady_window_s', 'analysis_window_s'):
                if key in metric:
                    metric[key] = [float(value+a) for value in metric[key]]
            for cycle in metric.get('cycles', []):
                cycle['start_s'] += a
                cycle['end_s'] += a
            stage_errors = list(dict.fromkeys([*stage_errors, *metric['errors']]))
            entry.update(metrics=metric, passed=not stage_errors, errors=stage_errors)
        result['stages'].append(entry)
        errors.extend(f"{stage['id']}: {error}" for error in entry['errors'])
    result.update(passed=not errors, errors=errors)
    return result


def steering_metrics(states, motion, duration_s, thresholds, *, joint_names, analysis_window_s=None):
    """Check a declared constant-yaw turn without imposing straight-line gates.

    ``motion['steering_goal']`` declares ``expected_turn_sign`` (+1 is world
    counterclockwise), the complete ``yaw_joint_names`` and ``yaw_bias_rad``.
    Bias and turn signs are independent declarations, never inferred from the
    measured path. If the reference declares ``gait.yaw_steering``, its complete
    joint group must match and its audited axis signs map joint coordinates to
    the common bending angle. Optional ``pitch_joint_names`` are recorded and
    checked for overlap. Columns use the caller's actual public ``joint_names``.

    Progress integrates each COM segment against the measured head local +X
    projected onto the ground. A second gate uses the cycle endpoint chord in
    the mean endpoint heading; closed periodic wobble cannot count as progress.
    Heading changes use equal gait phases after the envelope and discarded
    cycles. Translation per radian rejects near-stationary rotation. Safety
    fields are required whenever their thresholds are supplied; this function
    does not replace the runner's free-root, joint-limit and model audits.
    """
    goal = motion['steering_goal']
    turn_sign, bias = goal['expected_turn_sign'], float(goal['yaw_bias_rad'])
    if isinstance(turn_sign, bool) or turn_sign not in (-1, 1):
        raise ValueError('expected_turn_sign must be declared as -1 or +1')
    if not np.isfinite(bias) or bias == 0:
        raise ValueError('A finite nonzero yaw_bias_rad is required for steering')
    names = list(joint_names)
    yaw_names = list(goal['yaw_joint_names'])
    pitch_names = list(goal.get('pitch_joint_names', []))
    if not names or len(set(names)) != len(names):
        raise ValueError('Actual joint_names must be nonempty and unique')
    for group, selected in (('yaw', yaw_names), ('pitch', pitch_names)):
        if ((group == 'yaw' and not selected) or len(set(selected)) != len(selected)
                or set(selected)-set(names)):
            raise ValueError(f'Invalid declared {group} joint names')
    if set(yaw_names) & set(pitch_names):
        raise ValueError('Declared pitch and yaw joint groups must be disjoint')
    yaw_indices = [names.index(name) for name in yaw_names]
    steering = motion['gait'].get('yaw_steering')
    yaw_signs = np.ones(len(yaw_names))
    if steering is not None:
        signs = steering['joint_direction_sign']
        if set(signs) != set(yaw_names) or any(sign not in (-1, 1) for sign in signs.values()):
            raise ValueError('Steering evaluation must name the complete commanded yaw group and audited signs')
        yaw_signs = np.array([signs[name] for name in yaw_names])
    required_thresholds = (
        'min_complete_cycles', 'min_forward_per_cycle_m', 'min_positive_cycle_fraction',
        'min_expected_turn_per_cycle_deg', 'min_correct_turn_cycle_fraction',
        'min_forward_to_path_ratio', 'min_translation_per_turn_rad_m',
        'max_yaw_joint_error_rad', 'max_yaw_joint_spread_rad', 'min_yaw_same_sign_fraction')
    for key in required_thresholds:
        if key not in thresholds or not np.isfinite(thresholds[key]) or thresholds[key] < 0:
            raise ValueError(f'A finite nonnegative steering threshold is required: {key}')
    for key in ('min_cycle_chord_forward_m', 'max_yaw_target_error_rad', 'min_heading_horizontal_norm',
                'max_joint_tracking_error_rad', 'max_penetration_m', 'max_joint_effort_nm',
                'max_joint_velocity_rad_s', 'min_ground_contact_fraction', 'max_contact_slip_m_s',
                'min_expected_signed_heading_deg'):
        if key in thresholds and (not np.isfinite(thresholds[key]) or thresholds[key] < 0):
            raise ValueError(f'Steering threshold must be finite and nonnegative: {key}')
    if thresholds.get('min_cycle_chord_forward_m', 1) <= 0:
        raise ValueError('min_cycle_chord_forward_m must be positive')
    if not 0 < thresholds.get('min_heading_horizontal_norm', .2) <= 1:
        raise ValueError('min_heading_horizontal_norm must be in (0, 1]')
    if thresholds.get('min_ground_contact_fraction', 0) > 1:
        raise ValueError('min_ground_contact_fraction must be at most one')
    for key in ('min_forward_per_cycle_m', 'min_expected_turn_per_cycle_deg',
                'min_forward_to_path_ratio', 'min_translation_per_turn_rad_m',
                'min_positive_cycle_fraction', 'min_correct_turn_cycle_fraction',
                'min_yaw_same_sign_fraction'):
        if thresholds[key] <= 0:
            raise ValueError(f'Steering threshold must be positive: {key}')
    for key in ('min_positive_cycle_fraction', 'min_correct_turn_cycle_fraction',
                'min_forward_to_path_ratio', 'min_yaw_same_sign_fraction'):
        if thresholds[key] > 1:
            raise ValueError(f'Steering fraction must be at most one: {key}')
    if int(thresholds['min_complete_cycles']) != thresholds['min_complete_cycles'] or thresholds['min_complete_cycles'] < 1:
        raise ValueError('min_complete_cycles must be a positive integer')
    frequency = float(motion['gait']['frequency_hz'])
    envelope = motion['envelope']
    discard = thresholds.get('discard_initial_cycles', 0)
    if (not np.isfinite([frequency, duration_s, discard, envelope['rest_s'], envelope['ramp_s']]).all()
            or frequency <= 0 or discard < 0 or envelope['rest_s'] <= 0 or envelope['ramp_s'] <= 0):
        raise ValueError('Steering requires finite timing, positive frequency/rest/ramp and nonnegative discard')
    arrays = {key: np.asarray(value) for key, value in states.items()}
    required_states = ('time_s', 'com_world_m', 'head_pose_xyzw', 'joint_position_rad', 'joint_target_rad')
    missing = set(required_states)-set(arrays)
    if missing:
        raise ValueError(f'Missing steering state fields: {sorted(missing)}')
    time = arrays['time_s']
    if time.ndim != 1 or len(time) < 2:
        raise ValueError('Steering timestamps must be a one-dimensional sequence')
    for key, shape in (('com_world_m', (len(time), 3)), ('head_pose_xyzw', (len(time), 7)),
                       ('joint_position_rad', (len(time), len(names))),
                       ('joint_target_rad', (len(time), len(names)))):
        if arrays[key].shape != shape:
            raise ValueError(f'{key} does not match the actual sample/joint order')
    result = {'scope': 'steering_diagnostic', 'expected_turn_sign': int(turn_sign),
              'yaw_bias_rad': bias, 'yaw_joint_names': yaw_names, 'pitch_joint_names': pitch_names,
              'yaw_joint_direction_sign': dict(zip(yaw_names, yaw_signs.astype(int).tolist())),
              'acceptance_thresholds': dict(thresholds)}
    if any(not np.isfinite(value).all() for value in arrays.values()):
        return dict(result, passed=False, errors=['Nonfinite measured state'])
    if not np.all(np.diff(time) > 0):
        raise ValueError('Measured timestamps must strictly increase')
    boundaries, covered = _cycle_boundaries(time, motion, duration_s, thresholds, analysis_window_s)
    count = len(boundaries)-1
    result['complete_cycles'] = count
    if not covered:
        return dict(result, passed=False, errors=['Insufficient complete steady-state cycles'])
    quaternion = arrays['head_pose_xyzw'][:, 3:]
    if np.any(np.linalg.norm(quaternion, axis=1) < 1e-12):
        return dict(result, passed=False, errors=['Invalid measured head quaternion'])
    axis = Rotation.from_quat(quaternion).apply([1., 0., 0.])
    heading = np.unwrap(np.arctan2(axis[:, 1], axis[:, 0]))
    yaw = np.interp(boundaries, time, heading)
    turn = np.diff(yaw)
    steady = (time >= boundaries[0]) & (time <= boundaries[-1])
    if not np.any(steady):
        return dict(result, passed=False, errors=['No measured samples inside the steady window'])
    forward, chord_forward, lateral, path, chord_length, cycles = [], [], [], [], [], []
    for index, (left, right) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        sample_time = np.r_[left, time[(time > left) & (time < right)], right]
        points = np.column_stack([np.interp(sample_time, time, arrays['com_world_m'][:, j]) for j in range(2)])
        segment = np.diff(points, axis=0)
        angle = np.interp(sample_time, time, heading)
        midpoint = .5*(angle[:-1]+angle[1:])
        direction = np.column_stack((np.cos(midpoint), np.sin(midpoint)))
        cross_direction = np.column_stack((-np.sin(midpoint), np.cos(midpoint)))
        f = float(np.sum(segment*direction))
        cross = float(np.sum(segment*cross_direction))
        distance = float(np.linalg.norm(segment, axis=1).sum())
        chord = points[-1]-points[0]
        mean_heading = .5*(yaw[index]+yaw[index+1])
        cf = float(chord @ np.array([np.cos(mean_heading), np.sin(mean_heading)]))
        forward.append(f); chord_forward.append(cf); lateral.append(cross)
        path.append(distance); chord_length.append(float(np.linalg.norm(chord)))
        cycles.append({'start_s': float(left), 'end_s': float(right), 'body_forward_m': f,
                       'cycle_chord_forward_m': cf, 'body_lateral_m': cross, 'com_path_m': distance,
                       'com_chord_m': chord_length[-1], 'heading_start_deg': float(np.rad2deg(yaw[index])),
                       'heading_end_deg': float(np.rad2deg(yaw[index+1])),
                       'heading_change_deg': float(np.rad2deg(turn[index])),
                       'expected_signed_heading_change_deg': float(turn_sign*np.rad2deg(turn[index]))})
    forward, chord_forward, path = np.asarray(forward), np.asarray(chord_forward), np.asarray(path)
    expected_turn = turn_sign*np.rad2deg(turn)
    yaw_measured = arrays['joint_position_rad'][steady][:, yaw_indices]*yaw_signs
    yaw_target = arrays['joint_target_rad'][steady][:, yaw_indices]*yaw_signs
    yaw_error = np.abs(yaw_measured-bias)
    positive = ((forward >= thresholds['min_forward_per_cycle_m'])
                & (chord_forward >= thresholds.get('min_cycle_chord_forward_m', thresholds['min_forward_per_cycle_m'])))
    result.update(
        steady_window_s=[float(boundaries[0]), float(boundaries[-1])], cycles=cycles,
        same_phase_heading_change_deg=np.rad2deg(turn).tolist(),
        same_phase_heading_total_deg=float(np.rad2deg(turn.sum())),
        expected_signed_heading_total_deg=float(expected_turn.sum()),
        correct_turn_cycle_fraction=float(np.mean(expected_turn >= thresholds['min_expected_turn_per_cycle_deg'])),
        body_forward_displacement_m=float(forward.sum()), forward_per_cycle_mean_m=float(forward.mean()),
        forward_per_cycle_min_m=float(forward.min()), cycle_chord_forward_min_m=float(chord_forward.min()),
        positive_cycle_fraction=float(np.mean(positive)), body_lateral_displacement_m=float(np.sum(lateral)),
        steady_com_path_m=float(path.sum()), forward_to_path_ratio=float(forward.sum()/max(path.sum(), 1e-12)),
        translation_per_turn_rad_m=float(np.sum(chord_length)/max(np.abs(turn).sum(), 1e-12)),
        yaw_joint_mean_rad=yaw_measured.mean(axis=0).tolist(),
        yaw_joint_max_error_rad=yaw_error.max(axis=0).tolist(),
        yaw_joint_error_max_rad=float(yaw_error.max()),
        yaw_joint_spread_max_rad=float(np.ptp(yaw_measured, axis=1).max()),
        yaw_target_error_max_rad=float(np.max(np.abs(yaw_target-bias))),
        yaw_same_sign_fraction=float(np.mean(np.all(yaw_measured*np.sign(bias) > 0, axis=1))),
        joint_tracking_max_error_rad=float(np.max(np.abs(arrays['joint_position_rad']-arrays['joint_target_rad']))),
        heading_horizontal_norm_min=float(np.linalg.norm(axis[steady, :2], axis=1).min()))
    errors = []
    for metric, threshold, label in (
            ('positive_cycle_fraction', 'min_positive_cycle_fraction', 'Insufficient sustained body-forward COM progress'),
            ('correct_turn_cycle_fraction', 'min_correct_turn_cycle_fraction', 'Insufficient turning in the declared direction'),
            ('forward_to_path_ratio', 'min_forward_to_path_ratio', 'Insufficient body-forward progress relative to COM path'),
            ('translation_per_turn_rad_m', 'min_translation_per_turn_rad_m', 'Insufficient COM translation per turn; possible in-place rotation'),
            ('yaw_same_sign_fraction', 'min_yaw_same_sign_fraction', 'Not all declared yaw joints bend with the commanded sign')):
        if result[metric] < thresholds[threshold]:
            errors.append(label)
    for metric, threshold, label in (
            ('yaw_joint_error_max_rad', 'max_yaw_joint_error_rad', 'Measured yaw joints differ from the declared common angle'),
            ('yaw_joint_spread_max_rad', 'max_yaw_joint_spread_rad', 'Excessive measured angle difference within the yaw group'),
            ('joint_tracking_max_error_rad', 'max_joint_tracking_error_rad', 'Actual joint tracking exceeds tolerance')):
        if threshold in thresholds and result[metric] > thresholds[threshold]:
            errors.append(label)
    if result['yaw_target_error_max_rad'] > thresholds.get('max_yaw_target_error_rad', 1e-6):
        errors.append('Yaw targets are not the declared common angle in the steady window')
    if result['heading_horizontal_norm_min'] < thresholds.get('min_heading_horizontal_norm', .2):
        errors.append('Head forward axis is too vertical to define horizontal steering')
    if result['expected_signed_heading_total_deg'] < thresholds.get('min_expected_signed_heading_deg', 0.):
        errors.append('Cumulative heading change is below the predeclared turn-stage goal')
    for field, threshold, metric in (
            ('max_penetration_m', 'max_penetration_m', 'max_penetration_m'),
            ('joint_effort_nm', 'max_joint_effort_nm', 'joint_peak_abs_effort_nm'),
            ('joint_velocity_rad_s', 'max_joint_velocity_rad_s', 'joint_peak_abs_velocity_rad_s')):
        if field in arrays:
            result[metric] = float(np.max(np.abs(arrays[field])))
            if threshold in thresholds and result[metric] > thresholds[threshold]:
                errors.append(f'Safety threshold exceeded: {threshold}')
        elif threshold in thresholds:
            errors.append(f'Missing safety evidence: {field}')
    for field in ('external_applied_force_max', 'solver_overflow'):
        if field in arrays:
            result[field] = float(np.max(np.abs(arrays[field])))
            if result[field] != 0:
                errors.append(f'Nonzero safety diagnostic: {field}')
    if 'ground_contact_count' in arrays:
        result['ground_contact_fraction'] = float(np.mean(arrays['ground_contact_count'][steady] > 0))
        if result['ground_contact_fraction'] < thresholds.get('min_ground_contact_fraction', 0.):
            errors.append('Insufficient measured ground contact')
    elif 'min_ground_contact_fraction' in thresholds:
        errors.append('Missing safety evidence: ground_contact_count')
    if {'body_ground_normal_force_n', 'body_contact_slip_m_s'}.issubset(arrays):
        load, slip = arrays['body_ground_normal_force_n'][steady], arrays['body_contact_slip_m_s'][steady]
        if load.shape != slip.shape or load.ndim != 2 or np.any(load < 0) or np.any(slip < 0):
            raise ValueError('Contact load and slip must be matching nonnegative sample/body arrays')
        if load.sum() <= 0:
            errors.append('No positive contact load for slip evaluation')
        else:
            result['load_weighted_contact_slip_m_s'] = float(np.sum(load*slip)/load.sum())
            if result['load_weighted_contact_slip_m_s'] > thresholds.get('max_contact_slip_m_s', np.inf):
                errors.append('Excessive load-weighted contact slip')
    elif 'max_contact_slip_m_s' in thresholds:
        errors.append('Missing safety evidence: contact load/slip')
    result.update(passed=not errors, errors=errors)
    return result


def _task_window_observations(arrays, motion, names, window):
    """Exact declared endpoints plus separate complete equal-phase cycles."""
    time = arrays['time_s']
    begin, end = map(float, window)
    if begin < time[0] or end > time[-1]+1e-7:
        return {'passed': False, 'errors': ['Declared motion window lacks measured coverage']}
    frequency = float(motion['gait']['frequency_hz'])
    if not np.isfinite(frequency) or frequency <= 0:
        raise ValueError('Task motion requires a finite positive frequency')
    points = np.column_stack([np.interp([begin, end], time, arrays['com_world_m'][:, i]) for i in range(3)])
    axis = Rotation.from_quat(arrays['head_pose_xyzw'][:, 3:]).apply([1., 0., 0.])
    heading = np.unwrap(np.arctan2(axis[:, 1], axis[:, 0]))
    yaw = np.interp([begin, end], time, heading)
    count = int(np.floor((end-begin)*frequency+1e-8))
    bounds = begin+np.arange(count+1)/frequency
    if count < 1:
        return {'passed': False, 'errors': ['No complete cycle in the declared motion window']}
    commanded_yaw = set(motion['gait'].get('yaw_steering', {}).get('joint_direction_sign', {}))
    pitch_names = [name for name in names
                   if motion['gait']['amplitude_rad'].get(name, 0.) > 0 and name not in commanded_yaw]
    if not pitch_names:
        raise ValueError('Task motion requires the existing nonzero Pitch wave group')
    indices = [names.index(name) for name in pitch_names]
    cycles = []
    for left, right in zip(bounds[:-1], bounds[1:]):
        sample = np.r_[left, time[(time > left) & (time < right)], right]
        design = np.column_stack((np.ones(len(sample)), np.sin(2*np.pi*frequency*sample),
                                  np.cos(2*np.pi*frequency*sample)))
        amplitudes = {}
        for field, label in (('joint_position_rad', 'measured'), ('joint_target_rad', 'target')):
            values = np.column_stack([np.interp(sample, time, arrays[field][:, i]) for i in indices])
            fit = np.linalg.lstsq(design, values, rcond=None)[0]
            amplitudes[label+'_pitch_amplitudes_rad'] = np.hypot(fit[1], fit[2]).tolist()
        x = np.interp([left, right], time, arrays['com_world_m'][:, 0])
        h = np.interp([left, right], time, heading)
        cycles.append(dict(start_s=float(left), end_s=float(right), forward_fixed_X_m=float(x[1]-x[0]),
                           heading_change_deg=float(np.rad2deg(h[1]-h[0])), **amplitudes))
    mask = (time >= begin) & (time <= end)
    result = {
        'analysis_window_s': [begin, end], 'direction_world_xy': [1., 0.],
        'forward_displacement_m': float(points[1, 0]-points[0, 0]),
        'mean_forward_speed_m_s': float((points[1, 0]-points[0, 0])/(end-begin)),
        'lateral_displacement_m': float(points[1, 1]-points[0, 1]),
        'heading_change_deg': float(np.rad2deg(yaw[1]-yaw[0])),
        'complete_cycle_window_s': [float(bounds[0]), float(bounds[-1])],
        'complete_cycles': count, 'cycles': cycles, 'pitch_joint_names': pitch_names,
        'measured_pitch_cycle_amplitude_min_rad': min(min(c['measured_pitch_amplitudes_rad']) for c in cycles),
        'target_pitch_cycle_amplitude_min_rad': min(min(c['target_pitch_amplitudes_rad']) for c in cycles),
        'shape_measurement': 'Per-joint least-squares constant + sin + cos fit over each complete gait cycle; no target substituted for measured joints',
        'same_phase_heading_change_deg': float(np.rad2deg(np.diff(np.interp([bounds[0], bounds[-1]], time, heading)))[0]),
        'passed': True, 'errors': [],
    }
    if {'body_ground_normal_force_n', 'body_contact_slip_m_s'}.issubset(arrays):
        load = arrays['body_ground_normal_force_n'][mask]
        slip = arrays['body_contact_slip_m_s'][mask]
        result['load_weighted_contact_slip_m_s'] = float(np.sum(load*slip)/max(load.sum(), 1e-12))
    return result


def task_motion_metrics(states, motion, duration_s, thresholds, *, joint_names):
    """Additional predeclared S04/S05/S06 goals, without changing legacy gates.

    Common-window speed is actual COM displacement along fixed world +X divided
    by elapsed simulation time, not frequency times an unrelated cycle mean.
    Complete same-phase cycles and measured shape are reported separately.
    S05 uses the declared signed heading change and the existing steering
    evaluator supplies body-forward progress; straight drift gates do not apply.
    Baseline references are frozen into the capture and independently verified
    by the dataset layer. This function has no filesystem or simulator access.
    """
    kind = thresholds.get('kind')
    if kind not in ('fast_forward', 'large_turn', 'steady_forward'):
        raise ValueError('Unknown task motion validation kind')
    if not np.isfinite(duration_s) or duration_s < 14:
        raise ValueError('Task motion validation requires at least 14 recorded seconds')
    names = list(joint_names)
    if not names or len(set(names)) != len(names):
        raise ValueError('Actual joint_names must be nonempty and unique')
    arrays = {key: np.asarray(value) for key, value in states.items()}
    required = ('time_s', 'com_world_m', 'head_pose_xyzw', 'joint_position_rad', 'joint_target_rad')
    if set(required)-set(arrays):
        raise ValueError('Task motion lacks required measured states')
    time = arrays['time_s']
    if time.ndim != 1 or len(time) < 2 or not np.all(np.diff(time) > 0):
        raise ValueError('Measured timestamps must strictly increase')
    for key, shape in (('com_world_m', (len(time), 3)), ('head_pose_xyzw', (len(time), 7)),
                       ('joint_position_rad', (len(time), len(names))), ('joint_target_rad', (len(time), len(names)))):
        if arrays[key].shape != shape:
            raise ValueError(f'{key} does not match the measured sample/joint order')
    if any(value.ndim < 1 or len(value) != len(time) for value in arrays.values()):
        raise ValueError('All measured state arrays must share the sample dimension')
    if any(not np.isfinite(value).all() for value in arrays.values()):
        return {'passed': False, 'errors': ['Nonfinite measured state']}
    screening = duration_s < 60
    window_key = 'screen_window_s' if screening else 'common_window_s'
    window = np.asarray(thresholds[window_key], dtype=float)
    expected_window = [5., 11.] if screening else [5., 57.]
    if window.shape != (2,) or not np.array_equal(window, expected_window):
        raise ValueError('Task motion must retain the predeclared common 5–11 or 5–57 second window')
    safety_keys = ('max_joint_tracking_error_rad', 'max_penetration_m', 'max_joint_effort_nm',
                   'max_joint_velocity_rad_s', 'min_ground_contact_fraction', 'max_contact_slip_m_s')
    safety_thresholds = thresholds['safety']
    if any(key not in safety_thresholds for key in safety_keys):
        raise ValueError('Task motion must retain all actuator/contact safety limits')
    if any(not np.isscalar(value) or not np.isfinite(value) or value < 0 for value in safety_thresholds.values()):
        raise ValueError('Task motion safety limits must be finite nonnegative scalars')
    observation = _task_window_observations(arrays, motion, names, window)
    safety = _schedule_safety(arrays, safety_thresholds)
    result = {'scope': 'predeclared_task_motion', 'kind': kind, 'screening': screening,
              'common_window': observation, 'safety': safety, 'acceptance_thresholds': deepcopy(thresholds)}
    errors = [*observation['errors'], *safety['errors']]
    if not observation['passed']:
        return dict(result, passed=False, errors=errors)
    if kind in ('fast_forward', 'steady_forward'):
        direction = motion.get('locomotion_goal', {}).get('direction_world_xy')
        if not np.array_equal(direction, [1., 0.]):
            raise ValueError('Straight task motion must predeclare fixed world +X')
        limit = float(thresholds['max_heading_drift_deg'])
        if not np.isfinite(limit) or not 0 < limit <= 5.:
            raise ValueError('New straight heading drift gate must be positive and at most 5 degrees')
        if abs(observation['heading_change_deg']) > limit:
            errors.append('New straight common-window heading drift exceeds five-degree goal')
        if duration_s > 60:
            full = _task_window_observations(arrays, motion, names, [5., duration_s-3.])
            result['full_steady_window'] = full
            errors.extend(full['errors'])
            if full['passed'] and abs(full['heading_change_deg']) > limit:
                errors.append('New straight full-duration heading drift exceeds five-degree goal')
    if kind == 'fast_forward':
        baseline = thresholds['baseline_reference']
        speed_key = 'screen_speed_m_s' if screening else 'common_speed_m_s'
        reference = float(baseline[speed_key])
        minimum = float(thresholds['min_speed_ratio'])
        if not np.isfinite([reference, minimum]).all() or reference <= 0 or minimum < 1.5:
            raise ValueError('Fast motion requires a positive baseline speed and ratio at least 1.5')
        ratio = observation['mean_forward_speed_m_s']/reference
        result.update(baseline_reference=deepcopy(baseline), speed_ratio=float(ratio))
        if ratio < minimum:
            errors.append('Measured common-window fixed-world forward speed is below the declared baseline ratio')
        for metric, threshold in (
                ('measured_pitch_cycle_amplitude_min_rad', 'min_measured_pitch_amplitude_rad'),
                ('target_pitch_cycle_amplitude_min_rad', 'min_target_pitch_amplitude_rad')):
            limit = float(thresholds[threshold])
            if not np.isfinite(limit) or limit <= 0:
                raise ValueError('Pitch shape preservation limits must be finite and positive')
            if observation[metric]+1e-12 < limit:
                errors.append(f'Pitch deformation below the declared minimum: {threshold}')
    elif kind == 'large_turn':
        if motion.get('heading_feedback', {}).get('enabled', False):
            raise ValueError('Constant common-Yaw large-turn strategy must disable straight heading feedback')
        turn_sign = motion['steering_goal']['expected_turn_sign']
        if isinstance(turn_sign, bool) or turn_sign not in (-1, 1):
            raise ValueError('Large-turn expected sign must be predeclared as +1 or -1')
        threshold = 'min_screen_expected_signed_heading_deg' if screening else 'min_expected_signed_heading_deg'
        minimum = float(thresholds[threshold])
        if not np.isfinite(minimum) or minimum <= 0 or (not screening and minimum < 60.):
            raise ValueError('Formal large-turn goal must be at least 60 degrees')
        if not np.isclose(observation['complete_cycle_window_s'][-1], window[-1], atol=1e-8, rtol=0):
            raise ValueError('Large-turn common window must cover complete same-phase cycles')
        angle = float(turn_sign*observation['same_phase_heading_change_deg'])
        result.update(expected_turn_sign=int(turn_sign), expected_signed_heading_deg=angle)
        if angle < minimum:
            errors.append('Same-phase heading change is below the predeclared large-turn goal')
    result.update(passed=not errors, errors=errors)
    return result
