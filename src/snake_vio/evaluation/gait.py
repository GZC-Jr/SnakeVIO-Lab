"""Direction-aware locomotion metrics from measured free-body states.

Cycle boundaries exclude both startup and shutdown envelopes. The reference
direction is fixed before the experiment, never fitted to the resulting path.
"""
import numpy as np
from scipy.spatial.transform import Rotation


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


def locomotion_metrics(states, motion, duration_s, thresholds):
    time = np.asarray(states['time_s'])
    com = np.asarray(states['com_world_m'])
    if len(time) < 2 or not np.all(np.diff(time) > 0):
        raise ValueError('Measured timestamps must strictly increase')
    direction = np.asarray(motion['locomotion_goal']['direction_world_xy'], dtype=float)
    if direction.shape != (2,) or not np.isfinite(direction).all() or np.linalg.norm(direction) == 0:
        raise ValueError('A finite nonzero fixed world XY direction is required')
    direction /= np.linalg.norm(direction)
    lateral = np.array([-direction[1], direction[0]])
    frequency = motion['gait']['frequency_hz']
    if frequency <= 0:
        raise ValueError('Locomotion cycle metrics require positive frequency')
    envelope = motion['envelope']
    start = envelope['rest_s'] + envelope['ramp_s']
    stop = duration_s - start
    start += thresholds.get('discard_initial_cycles', 0)/frequency
    count = max(0, int(np.floor((stop-start)*frequency + 1e-8)))
    boundaries = start + np.arange(count+1)/frequency
    if count < thresholds['min_complete_cycles'] or boundaries[0] < time[0] or boundaries[-1] > time[-1]+1e-8:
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
    if 'body_ground_normal_force_n' in states:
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


def steering_metrics(states, motion, duration_s, thresholds, *, joint_names):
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
                'max_joint_velocity_rad_s', 'min_ground_contact_fraction', 'max_contact_slip_m_s'):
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
    start = envelope['rest_s']+envelope['ramp_s']+discard/frequency
    stop = duration_s-envelope['rest_s']-envelope['ramp_s']
    count = max(0, int(np.floor((stop-start)*frequency+1e-8)))
    boundaries = start+np.arange(count+1)/frequency
    result['complete_cycles'] = count
    if count < thresholds['min_complete_cycles'] or boundaries[0] < time[0] or boundaries[-1] > time[-1]+1e-8:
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
