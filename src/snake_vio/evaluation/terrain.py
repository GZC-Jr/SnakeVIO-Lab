"""Explicit terrain contract metrics and offline contact reconstruction."""
from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from snake_vio.evaluation.gait import _schedule_safety, locomotion_metrics
from snake_vio.simulation.terrain_contacts import (
    CONTACT_SCHEMA, ContactPairPersistence, compile_contact_manifest, terrain_contact_observations,
    EXTERNAL_CONTACT_SCHEMA, EXTERNAL_NARROW_BUFFERS, CONTACT_PARAMETER_WIDTHS,
    validate_external_contact_parameters,
)


TERRAIN_STATE_FIELDS = (
    'terrain_support_contact_count', 'terrain_obstacle_contact_count', 'terrain_self_contact_count',
    'terrain_diagnostic_contact_count', 'terrain_unknown_contact_count',
    'body_support_normal_force_n', 'body_support_slip_m_s', 'body_support_vertical_force_n',
    'support_normal_world', 'support_center_of_pressure_world_m',
    'support_polygon_margin_m', 'support_polygon_valid',
    'support_contact_normal_angle_max_deg',
    'terrain_body_pose_xyzw', 'terrain_body_velocity_world',
)


def terrain_state_values(observation, body_pose, body_velocity):
    """One canonical projection into the saved gait state arrays."""
    result = {f'terrain_{name}_contact_count': observation['counts'][name]
              for name in ('support', 'obstacle', 'self', 'diagnostic', 'unknown')}
    for key in TERRAIN_STATE_FIELDS[5:-2]:
        result[key] = observation[key]
    result.update(terrain_body_pose_xyzw=body_pose, terrain_body_velocity_world=body_velocity)
    return result


def _validate_thresholds(terrain, locomotion):
    if terrain.get('protocol_id') != 'terrain_contact_v1':
        raise ValueError('An explicit terrain_contact_v1 protocol is required')
    direction = np.asarray(terrain['direction_world_xy'], dtype=float)
    if direction.shape != (2,) or not np.isfinite(direction).all() or np.linalg.norm(direction) == 0:
        raise ValueError('Terrain route requires a finite, fixed world XY direction')
    if not np.allclose(direction/np.linalg.norm(direction), [1., 0.], rtol=0, atol=1e-12):
        raise ValueError('terrain_contact_v1 fixes the route to world +X before acquisition')
    if not 0 < float(terrain['min_support_normal_world_z']) <= 1:
        raise ValueError('Terrain support requires an explicit upward-normal threshold')
    safety = terrain['safety']
    for key, bound in (('max_joint_tracking_error_rad', .015), ('max_penetration_m', .002),
                       ('max_joint_effort_nm', 1.0001), ('max_joint_velocity_rad_s', 4.),
                       ('max_contact_slip_m_s', .1)):
        if key not in safety or not np.isfinite(safety[key]) or not 0 < safety[key] <= bound:
            raise ValueError(f'Terrain contract must retain {key} <= {bound}')
    if not .8 <= safety.get('min_ground_contact_fraction', 0) <= 1:
        raise ValueError('Terrain contract must retain contact fraction >= 0.8')
    for key, bound in (('min_forward_per_cycle_m', .003), ('min_positive_cycle_fraction', .9)):
        if key not in locomotion or not np.isfinite(locomotion[key]) or locomotion[key] < bound:
            raise ValueError(f'Terrain route must retain {key} >= {bound}')
    for key, bound in (('max_lateral_to_forward_ratio', .25), ('max_heading_drift_deg', 15.),
                       ('max_heading_change_per_cycle_deg', 5.), ('max_penetration_m', .002)):
        if key not in locomotion or not np.isfinite(locomotion[key]) or not 0 < locomotion[key] <= bound:
            raise ValueError(f'Terrain route must retain {key} <= {bound}')
    if locomotion.get('min_complete_cycles', 0) < 3:
        raise ValueError('Terrain route requires at least three complete cycles')
    if not 1. <= terrain.get('nonplanar_normal_min_angle_deg', 0.) <= 90.:
        raise ValueError('Nonplanar contact angle must retain the declared minimum of one degree')
    if not .01 <= terrain.get('min_nonplanar_support_fraction', 0.) <= 1:
        raise ValueError('Nonplanar contact fraction must retain the declared minimum of 0.01')
    if not 0 < terrain.get('contact_surface_max_distance_m', .0005) <= .0005:
        raise ValueError('Terrain contact/surface correspondence must retain the 0.5 mm limit')
    return direction / np.linalg.norm(direction)


def _window_series(time, values, start, end):
    inside = (time > start) & (time < end)
    sample_time = np.r_[start, time[inside], end]
    values = np.asarray(values)
    flat = values.reshape((len(time), -1))
    sampled = np.column_stack([np.interp(sample_time, time, flat[:, i]) for i in range(flat.shape[1])])
    return sample_time, sampled.reshape((len(sample_time), *values.shape[1:]))


def _motion_window(states, motion, duration_s, terrain, locomotion, window):
    direction = _validate_thresholds(terrain, locomotion)
    reference_motion = deepcopy(motion)
    reference_motion['locomotion_goal'] = {'direction_world_xy': direction.tolist()}
    result = locomotion_metrics(states, reference_motion, duration_s, locomotion, analysis_window_s=window)
    if not result.get('steady_window_s'):
        return result
    time = states['time_s']
    start, end = result['steady_window_s']
    mask = (time >= start-1e-9) & (time <= end+1e-9)
    sample_time, points = _window_series(time, states['com_world_m'], start, end)
    delta = np.diff(points, axis=0)
    progress = float((points[-1, :2]-points[0, :2]) @ direction)
    path3d = float(np.linalg.norm(delta, axis=1).sum())
    power = np.maximum(states['joint_effort_nm']*states['joint_velocity_rad_s'], 0.)
    energy_time, sampled_power = _window_series(time, power, start, end)
    # Sampled positive mechanical joint work, not electrical consumption.
    per_joint_work = np.trapezoid(sampled_power, energy_time, axis=0)
    work = float(per_joint_work.sum())
    normals = states['support_normal_world'][mask]
    load = states['body_support_normal_force_n'][mask]
    slip = states['body_support_slip_m_s'][mask]
    supported = np.linalg.norm(normals, axis=1) > .5
    route3 = np.r_[direction, 0.]
    tangent_direction = route3-np.einsum('ij,j->i', normals, route3)[:, None]*normals
    tangent_norm = np.linalg.norm(tangent_direction, axis=1)
    valid = supported & (tangent_norm > 1e-8)
    tangent_direction = np.divide(tangent_direction, tangent_norm[:, None],
                                  out=np.zeros_like(tangent_direction), where=tangent_norm[:, None] > 1e-8)
    head_axis = Rotation.from_quat(states['head_pose_xyzw'][mask, 3:]).apply([1., 0., 0.])
    head_tangent = head_axis-np.einsum('ij,ij->i', head_axis, normals)[:, None]*normals
    head_norm = np.linalg.norm(head_tangent, axis=1)
    valid &= head_norm > 1e-8
    head_tangent = np.divide(head_tangent, head_norm[:, None], out=np.zeros_like(head_tangent),
                             where=head_norm[:, None] > 1e-8)
    local_heading = np.rad2deg(np.arctan2(
        np.einsum('ij,ij->i', normals, np.cross(tangent_direction, head_tangent)),
        np.einsum('ij,ij->i', tangent_direction, head_tangent)))
    velocity = np.gradient(states['com_world_m'], time, axis=0)[mask]
    tangent_velocity = velocity-np.einsum('ij,ij->i', velocity, normals)[:, None]*normals
    along_tangent = np.einsum('ij,ij->i', tangent_velocity, tangent_direction)
    normal_angle = np.rad2deg(np.arccos(np.clip(normals[:, 2], -1, 1)))
    nonplanar = supported & (states['support_contact_normal_angle_max_deg'][mask] >=
                            terrain.get('nonplanar_normal_min_angle_deg', 1.))
    polygon_valid = states['support_polygon_valid'][mask].astype(bool)
    margin = states['support_polygon_margin_m'][mask]
    result.update(
        route_reference='Fixed declared world XY direction; vertical motion earns no route progress',
        route_progress_m=progress, route_progress_mean_velocity_m_s=progress/(end-start),
        world_mean_velocity_xyz_m_s=((points[-1]-points[0])/(end-start)).tolist(),
        com_path_3d_m=path3d, com_height_change_m=float(points[-1, 2]-points[0, 2]),
        com_height_range_m=[float(points[:, 2].min()), float(points[:, 2].max())],
        positive_joint_work_proxy_j=work, positive_joint_work_proxy_by_joint_j=per_joint_work.tolist(),
        positive_joint_work_per_route_m_j_m=work/progress if progress > 0 else None,
        power_proxy_semantics='Trapezoidal integral at recorded joint rate of sum(max(actual actuator torque * actual joint speed, 0)); no electrical or regenerative model',
        support_contact_fraction=float(np.mean(states['terrain_support_contact_count'][mask] > 0)),
        support_normal_angle_max_deg=float(states['support_contact_normal_angle_max_deg'][mask].max()),
        support_nonplanar_sample_fraction=float(np.mean(nonplanar)),
        support_normal_definition='Load-weighted actual support contact normals; zero explicitly means no support',
        local_tangent_valid_fraction=float(np.mean(valid)),
        local_tangent_heading_abs_max_deg=float(np.abs(local_heading[valid]).max()) if valid.any() else None,
        local_tangent_heading_rms_deg=float(np.sqrt(np.mean(local_heading[valid]**2))) if valid.any() else None,
        local_tangent_projected_velocity_mean_m_s=float(np.mean(along_tangent[valid])) if valid.any() else None,
        local_tangent_metric_role='Diagnostic of supported motion; acceptance and per-metre cost use fixed XY route progress',
        support_polygon_valid_fraction=float(np.mean(polygon_valid)),
        support_polygon_margin_min_m=float(margin[polygon_valid].min()) if polygon_valid.any() else None,
        support_polygon_com_inside_fraction=float(np.mean(margin[polygon_valid] >= 0)) if polygon_valid.any() else None,
        support_polygon_semantics='Geometric COM projection into contact hull in load-weighted contact plane; not a dynamic stability proof',
        body_support_fraction=np.mean(load > .001, axis=0).tolist(),
        body_load_fraction=(load.sum(axis=0)/max(load.sum(), 1e-12)).tolist(),
        load_weighted_contact_slip_m_s=float(np.sum(load*slip)/max(load.sum(), 1e-12)))
    if result['support_nonplanar_sample_fraction'] < terrain.get('min_nonplanar_support_fraction', 0.):
        result['errors'].append('Route does not sufficiently contact the declared nonplanar support')
    result['passed'] = not result['errors']
    return result


def terrain_locomotion_metrics(states, motion, duration_s, terrain, *, locomotion_thresholds,
                               analysis_window_s=None, control='wave'):
    """Route acceptance plus terrain support, local heading and work diagnostics."""
    if motion.get('terrain_route'):
        return _native_route_physical_metrics(states, motion, duration_s, terrain,
            locomotion_thresholds=locomotion_thresholds, analysis_window_s=analysis_window_s, control=control)
    _validate_thresholds(terrain, locomotion_thresholds)
    if control not in ('wave', 'hold'):
        raise ValueError('Terrain motion metrics require a declared wave or hold control')
    motion_direction = np.asarray(motion.get('locomotion_goal', {}).get('direction_world_xy', []))
    if motion_direction.shape != (2,) or not np.allclose(motion_direction, [1., 0.], rtol=0, atol=1e-12):
        raise ValueError('Terrain motion reference must remain the declared world +X')
    arrays = {key: np.asarray(value) for key, value in states.items()}
    required = set(TERRAIN_STATE_FIELDS) | {'time_s', 'com_world_m', 'head_pose_xyzw',
        'joint_effort_nm', 'joint_velocity_rad_s', 'joint_position_rad', 'joint_target_rad',
        'max_penetration_m', 'ground_contact_count', 'body_ground_normal_force_n',
        'body_contact_slip_m_s', 'external_applied_force_max', 'solver_overflow'}
    missing = sorted(required-set(arrays))
    if missing:
        return dict(passed=False, errors=['Missing terrain evidence: '+', '.join(missing)])
    if (len(arrays['time_s']) < 2 or not np.all(np.diff(arrays['time_s']) > 0)
            or any(len(value) != len(arrays['time_s']) or not np.isfinite(value).all()
                   for value in arrays.values())):
        raise ValueError('Terrain evidence must be finite, complete and strictly time ordered')
    errors = []
    for original, actual in (('ground_contact_count', 'terrain_support_contact_count'),
                             ('body_ground_normal_force_n', 'body_support_normal_force_n'),
                             ('body_contact_slip_m_s', 'body_support_slip_m_s')):
        if not np.array_equal(arrays[original], arrays[actual]):
            errors.append(f'Terrain support alias differs: {original}')
    safety = _schedule_safety(arrays, terrain['safety'])
    errors.extend(safety['errors'])
    for name in ('diagnostic', 'unknown'):
        if np.any(arrays[f'terrain_{name}_contact_count']):
            errors.append(f'Prohibited {name} contact in terrain acceptance')
    if control == 'hold':
        return dict(protocol_id=terrain['protocol_id'], safety_full_record=safety,
                    scope='static_placement_hold_diagnostic_only', motion_acceptance=False,
                    passed=not errors, errors=errors, acceptance_thresholds=deepcopy(terrain))
    if analysis_window_s is None:
        key = 'common_window_s' if duration_s >= terrain['common_window_s'][1] else 'screen_window_s'
        window = terrain[key]
    else:
        window = analysis_window_s
    metrics = _motion_window(arrays, motion, duration_s, terrain, locomotion_thresholds, window)
    errors.extend(metrics['errors'])
    result = dict(protocol_id=terrain['protocol_id'], safety_full_record=safety,
        motion=metrics, acceptance_thresholds=deepcopy(terrain),
        contact_counts_max={name: int(arrays[f'terrain_{name}_contact_count'].max())
                            for name in ('support', 'obstacle', 'self', 'diagnostic', 'unknown')})
    if duration_s >= 120 and analysis_window_s is None:
        late_window = terrain.get('endurance_late_window_s', [57., 117.])
        late = _motion_window(arrays, motion, duration_s, terrain, locomotion_thresholds, late_window)
        errors.extend('Late endurance: '+error for error in late['errors'])
        compare = {}
        for key in ('route_progress_mean_velocity_m_s', 'forward_per_cycle_mean_m',
                    'load_weighted_contact_slip_m_s', 'positive_joint_work_per_route_m_j_m',
                    'support_contact_fraction', 'heading_drift_deg'):
            a, b = metrics.get(key), late.get(key)
            compare[key] = dict(early=a, late=b, late_minus_early=b-a if a is not None and b is not None else None,
                               late_over_early=b/a if a is not None and b is not None and a != 0 else None)
        result.update(endurance_late=late, endurance_comparison=compare)
    result.update(passed=not errors, errors=errors)
    return result


def _native_route_physical_metrics(states, motion, duration_s, terrain, *, locomotion_thresholds,
                                   analysis_window_s=None, control='wave'):
    """Keep physical measurements descriptive for the explicit native routes.

    Finite real states, genuine support, correct contact identity, unforced
    dynamics and capacity remain mandatory. Historical performance thresholds
    remain visible without making a turn or deliberate descent fail a straight
    flat-ground test. The historical terrain_contact_v1 branch is unchanged.
    """
    from snake_vio.motion.terrain_route import terrain_route_config
    route = terrain_route_config(motion)
    if terrain.get('protocol_id') != 'terrain_contact_v1' or control not in ('wave', 'hold'):
        raise ValueError('Native routes require the declared terrain contact identity and wave/hold control')
    if not 0 < float(terrain['min_support_normal_world_z']) <= 1:
        raise ValueError('Terrain support requires a finite positive upward-normal threshold')
    arrays = {key: np.asarray(value) for key, value in states.items()}
    required = set(TERRAIN_STATE_FIELDS) | {'time_s', 'com_world_m', 'head_pose_xyzw',
        'joint_effort_nm', 'joint_velocity_rad_s', 'joint_position_rad', 'joint_target_rad',
        'max_penetration_m', 'ground_contact_count', 'body_ground_normal_force_n',
        'body_contact_slip_m_s', 'external_applied_force_max', 'solver_overflow'}
    missing = sorted(required-set(arrays))
    if missing:
        return dict(passed=False, errors=['Missing terrain evidence: '+', '.join(missing)])
    time = arrays['time_s']
    if (len(time) < 2 or not np.all(np.diff(time) > 0)
            or any(len(value) != len(time) or not np.isfinite(value).all() for value in arrays.values())):
        raise ValueError('Terrain evidence must be finite, complete and strictly time ordered')
    errors = []
    for alias, source in (('ground_contact_count', 'terrain_support_contact_count'),
                           ('body_ground_normal_force_n', 'body_support_normal_force_n'),
                           ('body_contact_slip_m_s', 'body_support_slip_m_s')):
        if not np.array_equal(arrays[alias], arrays[source]):
            errors.append(f'Terrain support alias differs: {alias}')
    for field in ('external_applied_force_max', 'solver_overflow'):
        if np.any(arrays[field] != 0):
            errors.append(f'Invalid native terrain dynamics: nonzero {field}')
    for kind in ('diagnostic', 'unknown'):
        if np.any(arrays[f'terrain_{kind}_contact_count']):
            errors.append(f'Prohibited {kind} contact in terrain acceptance')
    if not np.any(arrays['terrain_support_contact_count'] > 0):
        errors.append('No actual terrain support contact during the native route')
    safety = _schedule_safety(arrays, terrain['safety'])
    descriptive = list(safety['errors'])
    safety['acceptance_role'] = 'Descriptive physical measurements; no old performance threshold is a route gate'
    direction = np.array([np.cos(route['reference_heading_rad']), np.sin(route['reference_heading_rad'])])
    # Native routes already declare their world heading. Older terrain recipes
    # can additionally carry a direction; if present it must still agree.
    declared_direction = np.asarray(terrain.get('direction_world_xy', direction), dtype=float)
    if (declared_direction.shape != (2,) or not np.isfinite(declared_direction).all()
            or not np.allclose(declared_direction, direction, rtol=0, atol=1e-10)):
        errors.append('Terrain diagnostic direction differs from the declared route heading')
    reference_motion = deepcopy(motion)
    reference_motion['locomotion_goal'] = {'direction_world_xy': direction.tolist()}
    window = analysis_window_s
    if window is None:
        window = terrain['common_window_s'] if duration_s >= terrain['common_window_s'][1] else terrain['screen_window_s']
    metrics = locomotion_metrics(arrays, reference_motion, duration_s, locomotion_thresholds,
                                 analysis_window_s=window) if control == 'wave' else {}
    descriptive.extend(metrics.get('errors', []))
    points = arrays['com_world_m']
    delta = points[-1]-points[0]
    work = float(np.trapezoid(np.maximum(arrays['joint_effort_nm']*arrays['joint_velocity_rad_s'], 0.).sum(1), time))
    load, slip = arrays['body_support_normal_force_n'], arrays['body_support_slip_m_s']
    supported = arrays['terrain_support_contact_count'] > 0
    metrics.update(acceptance_role='Descriptive; actual route behavior is validated separately',
        full_record_route_progress_m=float(delta[:2] @ direction),
        com_path_3d_m=float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()),
        com_height_change_m=float(delta[2]), com_height_range_m=[float(points[:, 2].min()), float(points[:, 2].max())],
        positive_joint_work_proxy_j=work,
        load_weighted_contact_slip_m_s=float(np.sum(load*slip)/max(load.sum(), 1e-12)),
        support_contact_fraction=float(supported.mean()),
        support_normal_angle_max_deg=float(arrays['support_contact_normal_angle_max_deg'].max()),
        support_nonplanar_sample_fraction=float(np.mean(supported &
            (arrays['support_contact_normal_angle_max_deg'] >= terrain.get('nonplanar_normal_min_angle_deg', 1.)))))
    if metrics['support_nonplanar_sample_fraction'] < terrain.get('min_nonplanar_support_fraction', 0.):
        descriptive.append('Route does not sufficiently contact the historically declared nonplanar support fraction')
    return dict(protocol_id='terrain_native_route_single_run_v1', passed=not errors, errors=errors,
        safety_full_record=safety, motion=metrics, descriptive_threshold_exceedances=descriptive,
        historical_thresholds=deepcopy(terrain), cross_run_comparison_required=False,
        contact_counts_max={name: int(arrays[f'terrain_{name}_contact_count'].max())
                           for name in ('support', 'obstacle', 'self', 'diagnostic', 'unknown')})


def _same_numeric(left, right, tolerance=1e-10):
    a, b = np.asarray(left), np.asarray(right)
    return a.shape == b.shape and np.allclose(a, b, rtol=0, atol=tolerance)


def route_validation_config(config):
    """The requested behavior has explicit, route-specific pre-run bounds."""
    from snake_vio.motion.terrain_route import terrain_route_config
    route = terrain_route_config(config['motion'])
    declared = config.get('route_validation', {})
    common = {'schema', 'min_progress_m'}
    fields = ({'min_turn_deg', 'min_obstacle_clearance_m'} if route['kind'] == 'rock_bypass'
              else {'max_cross_track_m', 'max_heading_error_deg'})
    if route['kind'] == 'crater_entry':
        fields.add('min_descent_m')
    if route['kind'] == 'summit_straight':
        fields.add('max_summit_distance_m')
    if (not isinstance(declared, dict) or set(declared) != common | fields
            or declared.get('schema') != 'terrain_route_behavior_v1'):
        raise ValueError('Explicit route-specific terrain_route_behavior_v1 thresholds are required')
    result = deepcopy(declared)
    for key in fields | {'min_progress_m'}:
        value = declared[key]
        if isinstance(value, bool) or not isinstance(value, (float, int)) or not np.isfinite(value) or value <= 0:
            raise ValueError(f'Route behavior threshold {key} must be finite and positive')
    if result.get('max_heading_error_deg', 1.) >= 90 or result.get('min_turn_deg', 1.) >= 90:
        raise ValueError('Route heading/turn thresholds must lie below 90 degrees')
    return result


def validate_route_evidence(path, config):
    """Replay geometry triggers against native GT, then measure actual behavior.

    Smoke records must be complete and authentic; route completion is measured
    but is required only by the declared formal stage. No repeat-run comparison
    or rendered-image interpretation is performed.
    """
    from snake_vio.motion.heading_control import GT_SOURCE, heading_config
    from snake_vio.motion.terrain_route import TerrainRoute, TRACE_SCHEMA, terrain_route_config
    from snake_vio.datasets.heading_validation import _native_poses, _same_record
    from snake_vio.recording.schedule import Schedule
    from snake_vio.simulation.terrain_assets import sample_heightfield

    path, errors, stats = Path(path), [], {}
    try:
        route = terrain_route_config(config['motion'])
        if route is None:
            raise ValueError('Native terrain route evidence requires an explicit motion route')
        thresholds = route_validation_config(config)
        if config.get('capture_stage') not in ('smoke', 'formal'):
            raise ValueError('Native terrain routes require an explicit smoke or formal capture stage')
        asset_path = path/'scene/terrain_manifest.json'
        asset = json.loads(asset_path.read_text())
        manifest_route = asset['route']
        if (manifest_route.get('kind') != route['kind']
                or not _same_numeric(manifest_route.get('reference_heading_rad'), route['reference_heading_rad'])):
            raise ValueError('Native route identity/heading differs from the source asset route')
        if route['kind'] == 'rock_bypass':
            selected = [entry for entry in asset['collision']['obstacles'] if entry['id'] == route['obstacle']['id']]
            if (len(selected) != 1 or manifest_route.get('target_obstacle_id') != route['obstacle']['id']
                    or not _same_numeric(np.asarray(selected[0]['bounds_world_m'])[:, :2],
                                         route['obstacle']['bounds_world_xy_m'])):
                raise ValueError('Bypass obstacle identity or bounds differ from the archived original geometry')
            obstacle = selected[0]
            relative_hull = Path(obstacle['geometry'])
            hull_path = path/'scene'/relative_hull
            if (relative_hull.is_absolute() or '..' in relative_hull.parts or hull_path.is_symlink()
                    or not hull_path.resolve().is_relative_to((path/'scene').resolve())):
                raise ValueError('Bypass source hull escapes the archived scene')
            with np.load(hull_path, allow_pickle=False) as hull:
                vertices = np.asarray(hull['vertices_m'])+np.asarray(obstacle['translation_world_m'])
            if (vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices)
                    or not np.isfinite(vertices).all()
                    or not _same_numeric([vertices.min(0), vertices.max(0)], obstacle['bounds_world_m'], tolerance=1e-5)):
                raise ValueError('Bypass declared bounds differ from the actual source-authored convex support geometry')
        raw = json.loads((path/'control/route_observations.json').read_text())
        gait_meta = json.loads((path/'gait_metadata.json').read_text())
        cfg = heading_config(config['motion'])
        dt, origin = gait_meta['actual_dt_s'], gait_meta['origin_step']
        schedule = Schedule(config['simulation']['physics_hz'],
            {'joint': config['simulation']['joint_hz'], 'gt': config['simulation']['gt_hz']},
            config['duration_s'], physics_dt_s=dt)
        period = round(schedule.hz/cfg.update_hz)
        if period < 1 or abs(period*cfg.update_hz-schedule.hz) > 1e-9:
            raise ValueError('Route observations must divide the actual physics rate')
        native = _native_poses(path, {'actual_physics_dt_s': dt,
            'simulation_origin_physics_step': origin}, schedule)
        if (raw.get('schema') != TRACE_SCHEMA or raw.get('parameters') != route
                or raw.get('source') != GT_SOURCE or raw.get('measurement_is_imu_or_vio') is not False
                or raw.get('visual_obstacle_perception') is not False or raw.get('complete') is not True
                or raw.get('completed_physics_steps') != schedule.steps
                or raw.get('expected_physics_steps') != schedule.steps
                or len(raw['samples']) != len(range(0, schedule.steps, period))
                or gait_meta.get('terrain_route', {}).get('parameters') != route
                or gait_meta.get('terrain_route', {}).get('enabled') is not True):
            raise ValueError('Route trace metadata/count does not describe a complete causal GT recording')
        controller = TerrainRoute(route)
        for sample, step in zip(raw['samples'], range(0, schedule.steps, period)):
            expected = controller.observe(native[step].tolist(), step*dt)
            expected.update(source_physics_step=origin+step, command_time_s=(step+1)*dt)
            if not _same_record(sample, expected):
                raise ValueError(f'Route trigger/state differs from actual preceding native GT at physics step {origin+step}')
        if not _same_record(raw['output'], controller.snapshot()):
            raise ValueError('Route final state/events differ from causal native-GT replay')
        # Use every actual integrator state for route geometry and clearance;
        # the independent native/body-GT binding above is at the recorded GT rate.
        poses = native[1:]
        points = poses[:, :3]
        initial = native[0, :3]
        direction = np.array([np.cos(route['reference_heading_rad']), np.sin(route['reference_heading_rad'])])
        left = np.array([-direction[1], direction[0]])
        relative = points[:, :2]-initial[:2]
        progress = float(relative[-1] @ direction)
        lateral = relative @ left
        axis = Rotation.from_quat(poses[:, 3:]).apply([1., 0., 0.])
        if np.min(np.linalg.norm(axis[:, :2], axis=1)) < .2:
            raise ValueError('Actual head forward axis is too vertical to establish the route heading')
        heading = np.arctan2(axis[:, 1], axis[:, 0])
        heading_error = np.rad2deg(np.angle(np.exp(1j*(heading-route['reference_heading_rad']))))
        behavior_errors = []
        if progress < thresholds['min_progress_m']:
            behavior_errors.append('Actual head progress is insufficient for the declared route')
        stats.update(kind=route['kind'], measurement_source=GT_SOURCE, measurement_is_imu_or_vio=False,
            visual_obstacle_perception=False, geometry_source='Archived original terrain and rock geometry',
            asset_manifest_sha256=hashlib.sha256(asset_path.read_bytes()).hexdigest(),
            observation_count=len(raw['samples']), physics_steps=schedule.steps,
            behavior_sample_scope='Every discrete native physics state; no continuous swept-path guarantee',
            actual_duration_s=schedule.steps*dt, head_progress_m=progress,
            head_path_xy_m=float(np.linalg.norm(np.diff(np.vstack((initial[:2], points[:, :2])), axis=0), axis=1).sum()),
            head_cross_track_abs_max_m=float(np.abs(lateral).max()),
            actual_heading_error_abs_max_deg=float(np.abs(heading_error).max()),
            thresholds=thresholds, final_state=controller.snapshot())
        if route['kind'] == 'rock_bypass':
            sign = 1 if route['bypass_side'] == 'left' else -1
            turn = float((sign*heading_error).max())
            bounds = np.asarray(route['obstacle']['bounds_world_xy_m'])
            xy = np.vstack((initial[:2], points[:, :2]))
            outside = np.maximum(np.maximum(bounds[0]-xy, xy-bounds[1]), 0.)
            clearance = float(np.linalg.norm(outside, axis=1).min())
            if controller.phase != 'complete':
                behavior_errors.append('Actual head has not completed the geometry-triggered rock bypass')
            if turn < thresholds['min_turn_deg']:
                behavior_errors.append('Actual head did not turn enough toward the declared bypass side')
            if clearance < thresholds['min_obstacle_clearance_m']:
                behavior_errors.append('Actual head enters the declared original-rock XY bound clearance')
            stats.update(actual_expected_side_turn_max_deg=turn, min_head_to_obstacle_xy_aabb_m=clearance,
                clearance_scope='Actual head point versus original rock XY AABB; not a swept whole-body collision proof')
        else:
            if stats['head_cross_track_abs_max_m'] > thresholds['max_cross_track_m']:
                behavior_errors.append('Actual straight route cross-track excursion exceeds its declared bound')
            if stats['actual_heading_error_abs_max_deg'] > thresholds['max_heading_error_deg']:
                behavior_errors.append('Actual straight route heading exceeds its declared bound')
            relative_file = Path(asset['collision']['geometry'])
            geometry = path/'scene'/relative_file
            if (relative_file.is_absolute() or '..' in relative_file.parts or geometry.is_symlink()
                    or not geometry.resolve().is_relative_to((path/'scene').resolve())):
                raise ValueError('Route terrain geometry escapes the archived scene')
            with np.load(geometry, allow_pickle=False) as grid:
                surface, _ = sample_heightfield(grid['x_m'], grid['y_m'], grid['heights_m'],
                    np.vstack((initial[:2], points[:, :2])))
                stats['actual_head_ground_surface_height_change_m'] = float(surface[-1]-surface[0])
                stats['actual_head_ground_surface_height_range_m'] = [float(surface.min()), float(surface.max())]
                if route['kind'] == 'crater_entry':
                    if surface[0]-surface[-1] < thresholds['min_descent_m']:
                        behavior_errors.append('Actual route does not descend far enough into the declared crater surface')
                else:
                    summit = np.asarray(manifest_route['summit_xy_m'], dtype=float)
                    if summit.shape != (2,) or not np.isfinite(summit).all():
                        raise ValueError('Summit route requires a declared original-grid summit point')
                    ix, iy = int(np.argmin(abs(grid['x_m']-summit[0]))), int(np.argmin(abs(grid['y_m']-summit[1])))
                    heights = grid['heights_m']
                    if (ix < 1 or iy < 1 or ix >= len(grid['x_m'])-1 or iy >= len(grid['y_m'])-1
                            or not _same_numeric([grid['x_m'][ix], grid['y_m'][iy]], summit, tolerance=1e-6)):
                        raise ValueError('Declared summit must coincide with an interior original-grid vertex')
                    neighborhood = heights[iy-1:iy+2, ix-1:ix+2]
                    if heights[iy, ix] < neighborhood.max()-1e-8 or heights[iy, ix] <= neighborhood.min()+1e-8:
                        raise ValueError('Declared summit is not a nonflat eight-neighbor maximum of original terrain')
                    distance = float(np.linalg.norm(points[:, :2]-summit, axis=1).min())
                    if distance > thresholds['max_summit_distance_m']:
                        behavior_errors.append('Actual head does not traverse the declared source summit neighborhood')
                    stats.update(summit_xy_m=summit.tolist(), summit_local_grid_maximum_verified=True,
                                 min_head_to_source_summit_distance_m=distance)
        behavior_required = config['capture_stage'] == 'formal'
        stats.update(behavior_required=behavior_required, behavior_completed=not behavior_errors,
                     behavior_errors=behavior_errors, cross_run_comparison_required=False)
        if behavior_required:
            errors.extend(behavior_errors)
    except (ValueError, KeyError, TypeError, IndexError, OSError) as exc:
        errors.append(f'Native terrain route evidence: {type(exc).__name__}: {exc}')
    return dict(passed=not errors, errors=errors, **stats)


def _partition_contact_pairs(geometries, pairs, central_label):
    terrain = [entry for entry in geometries if entry['role'] == 'terrain_support']
    central = [entry['geom_id'] for entry in terrain if entry['shape_label'] == central_label]
    if len(central) != 1:
        raise ValueError('Partition contact evidence requires exactly one actual central terrain geom')
    outside = {entry['geom_id'] for entry in terrain if entry['geom_id'] != central[0]}
    if any(int(geom) in outside for pair in pairs for geom in pair):
        raise ValueError('Partition contact references an outer terrain tile despite the central seam guard')
    return central[0]


def validate_terrain_seam_guard(path, config, model, states):
    """Recompute partition clearance from every archived native body origin."""
    path, errors, stats = Path(path), [], {'enabled': False}
    try:
        asset_path = path/'scene/terrain_manifest.json'
        if not asset_path.exists() and not config.get('scene', {}).get('terrain'):
            return dict(passed=True, errors=[], **stats)
        asset = json.loads(asset_path.read_text())
        collision = asset['collision']
        if not collision.get('partition'):
            return dict(passed=True, errors=[], **stats)
        stats['enabled'] = True
        from snake_vio.datasets.terrain_archive import heightfield_partition_tiles
        from snake_vio.recording.schedule import Schedule
        relative = Path(collision['geometry'])
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('Seam guard geometry escapes the archived scene')
        with np.load(path/'scene'/relative, allow_pickle=False) as grid:
            tiles = heightfield_partition_tiles(collision, grid['x_m'], grid['y_m'], grid['heights_m'])
        declared = collision['partition']['seam_guard']
        central = next(tile for tile in tiles if tile['id'] == declared['central_tile_id'])
        bounds = np.array([central['x_m'][0], central['x_m'][-1], central['y_m'][0], central['y_m'][-1]])
        saved = json.loads((path/'terrain_seam_guard.json').read_text())
        definition = saved['definition']
        if (saved['schema'] != 'snake_vio_terrain_seam_guard_v1'
                or definition['schema'] != 'snake_vio_terrain_seam_guard_definition_v1'
                or model.get('terrain_seam_guard') != definition
                or definition['archive_manifest_sha256'] != hashlib.sha256(asset_path.read_bytes()).hexdigest()
                or definition['central_tile_id'] != central['id']
                or definition['minimum_robot_collision_aabb_clearance_m'] != .25
                or definition['numerical_bound_padding_m'] != 1e-6
                or definition['clearance_side_order'] != ['xmin','xmax','ymin','ymax']
                or definition['raw_evidence'] != 'terrain_seam_guard.npz'
                or not _same_numeric(definition['central_bounds_xy_m'], bounds)):
            raise ValueError('Seam guard definition differs from its archived model or fixed partition contract')
        compiled = json.loads((path/'model/compiled_mapping.json').read_text())
        raw_geometry = definition['actual_geometry']
        geometry = {key: np.asarray(value) for key, value in raw_geometry.items()}
        geom_count = len(compiled['geom_bodyid'])
        shapes = {'geom_rbound': (1, geom_count), 'geom_pos': (1, geom_count, 3),
                  'geom_bodyid': (geom_count,), 'geom_type': (geom_count,),
                  'mujoco_body_to_native': (len(compiled['mujoco_body_to_newton']),)}
        for key, shape in shapes.items():
            field = definition['actual_geometry_fields'][key]
            source = 'solver.mjw_model.'+key if key != 'mujoco_body_to_native' else 'solver.mjc_body_to_newton[0]'
            if (geometry[key].shape != shape or not np.isfinite(geometry[key]).all()
                    or field['shape'] != list(shape) or field['source'] != source
                    or field['dtype'] != ('float32' if key in ('geom_rbound','geom_pos') else 'int32')
                    or not field['device'].startswith('cuda:')):
                raise ValueError('Seam guard actual geometry readback layout/source differs: '+key)
        for key, expected in [('geom_bodyid',compiled['geom_bodyid']),('geom_type',compiled['geom_type']),
                              ('mujoco_body_to_native',compiled['mujoco_body_to_newton'])]:
            if not np.array_equal(geometry[key], expected):
                raise ValueError('Seam guard actual geometry identity differs: '+key)
        bodies = np.asarray(model['body_indices'], dtype=int)
        if (len(set(bodies.tolist())) != len(bodies) or definition['native_body_indices'] != bodies.tolist()
                or definition['body_paths'] != model['body_paths']):
            raise ValueError('Seam guard robot body coverage differs from the actual model')
        geom_body = geometry['mujoco_body_to_native'].astype(int)[geometry['geom_bodyid'].astype(int)]
        selected = np.flatnonzero(np.isin(geom_body, bodies))
        if (definition['included_robot_geom_ids'] != selected.tolist()
                or not np.array_equal(geom_body, model['terrain_mujoco_geom_to_native_body'])):
            raise ValueError('Seam guard omitted or remapped an actual robot collision geometry')
        radii = geometry['geom_rbound'][0, selected]
        if np.any(radii <= 0):
            raise ValueError('Seam guard actual robot collision radii must be positive')
        outer = np.linalg.norm(geometry['geom_pos'][0, selected], axis=1)+radii
        body_radius = []
        for body in bodies:
            mask = geom_body[selected] == body
            if not mask.any():
                raise ValueError('Seam guard lacks a collision bound for a robot body')
            body_radius.append(float(outer[mask].max()+1e-6))
        body_radius = np.asarray(body_radius)
        if not _same_numeric(body_radius, definition['body_radius_m']):
            raise ValueError('Seam guard body collision radius was not derived from actual geom bounds')
        sim = config['simulation']
        schedule = Schedule(sim['physics_hz'], {'gt':sim['gt_hz'],'joint':sim['joint_hz']},
                            config['duration_s'], physics_dt_s=compiled['actual_dt_s'])
        origin = round(sim['warmup_s']*sim['physics_hz'])
        last = origin+schedule.steps
        metadata = json.loads((path/'gait_metadata.json').read_text())
        if (definition['initial_physics_step'] != 0 or definition['recording_origin_step'] != origin
                or definition['expected_last_physics_step'] != last or metadata['origin_step'] != origin
                or not saved['complete'] or not saved['passed'] or saved['first_violation'] is not None):
            raise ValueError('Seam guard is incomplete, violated, or has a wrong reset/warmup boundary')
        with np.load(path/'terrain_seam_guard.npz', allow_pickle=False) as archive:
            trace = {key: archive[key] for key in archive.files}
        step, origins = trace['physics_step'], trace['body_origins_world_m']
        if (step.dtype != np.int64 or not np.array_equal(step, np.arange(last+1,dtype=np.int64))
                or origins.dtype != np.float32 or origins.shape != (last+1,len(bodies),3)
                or not np.isfinite(origins).all() or saved['samples'] != last+1):
            raise ValueError('Seam guard raw states do not cover every initialization, warmup and recording physics step')
        lower = (origins[:,:,:2].astype(np.float64)-body_radius[None,:,None]).min(axis=1)
        upper = (origins[:,:,:2].astype(np.float64)+body_radius[None,:,None]).max(axis=1)
        clearance = np.column_stack((lower[:,0]-bounds[0],bounds[1]-upper[:,0],lower[:,1]-bounds[2],bounds[3]-upper[:,1]))
        for key, value in [('lower_xy_m',lower),('upper_xy_m',upper),('clearance_sides_m',clearance)]:
            if not _same_numeric(trace[key], value):
                raise ValueError('Seam guard derived envelope differs from raw native origins: '+key)
        minimum = float(clearance.min())
        flat_min = int(np.argmin(clearance))
        if (minimum < .25 or not _same_numeric(saved['minimum_clearance_m'],minimum)
                or saved['minimum_physics_step'] != flat_min//4
                or saved['minimum_side'] != ['xmin','xmax','ymin','ymax'][flat_min%4]):
            raise ValueError('Seam guard raw collision envelope violates the declared 0.25 m clearance or summary')
        joint_steps = np.asarray(list(schedule.sample_steps('joint')),dtype=int)
        native_poses = np.asarray(states['terrain_body_pose_xyzw'])
        if (len(native_poses) != len(joint_steps)
                or not np.array_equal(origins[origin+joint_steps], native_poses[:,bodies,:3].astype(np.float32))):
            raise ValueError('Seam guard raw body origins differ from actual contact states at joint samples')
        gt_steps = list(schedule.sample_steps('gt'))
        expected_gt_rows = len(gt_steps)*len(bodies)
        gt_rows = 0
        with (path/'groundtruth/body_poses.csv').open() as stream:
            for index, row in enumerate(csv.DictReader(stream)):
                if index >= expected_gt_rows:
                    raise ValueError('Seam guard body GT contains excess samples')
                frame, body_index = divmod(index,len(bodies))
                sample_step = gt_steps[frame]
                point = np.array([float(row[key]) for key in ('px','py','pz')],dtype=np.float32)
                if (int(row['timestamp_ns']) != schedule.timestamp_ns(sample_step)
                        or row['body'] != model['body_paths'][body_index]
                        or not np.array_equal(point,origins[origin+sample_step,body_index])):
                    raise ValueError('Seam guard raw body origins differ from native 200 Hz body GT')
                gt_rows += 1
        if gt_rows != expected_gt_rows:
            raise ValueError('Seam guard body GT is incomplete')
        head_rows = 0
        if config.get('record_sensors',True):
            head_path = config['robot']['prim_path']+'/'+config['robot']['head_relative']
            head_index = model['body_paths'].index(head_path)
            with (path/'imu0/physics_state.csv').open() as stream:
                for index,row in enumerate(csv.DictReader(stream)):
                    if index > schedule.steps:
                        raise ValueError('Seam guard native head trace contains excess states')
                    point = np.array([float(row[key]) for key in ('pose_px','pose_py','pose_pz')],dtype=np.float32)
                    if (int(row['physics_step']) != origin+index or int(row['timestamp_ns']) != schedule.timestamp_ns(index)
                            or not np.array_equal(point,origins[origin+index,head_index])):
                        raise ValueError('Seam guard raw head origin differs from native full-rate physics trace')
                    head_rows += 1
            if head_rows != schedule.steps+1:
                raise ValueError('Seam guard native head trace is incomplete')
        stats.update(sample_count=len(step),warmup_steps=origin,recording_physics_steps=schedule.steps,
            central_collision_label=central['label'],
            minimum_collision_envelope_clearance_m=minimum,minimum_physics_step=flat_min//4,
            robot_collision_geometries=len(selected),robot_bodies=len(bodies),body_gt_rows_checked=gt_rows,
            full_rate_head_rows_checked=head_rows,temporal_scope='Every discrete integrator state; continuous swept paths are not claimed')
    except (ValueError, KeyError, TypeError, IndexError, OSError, StopIteration) as exc:
        errors.append(str(exc))
    return dict(passed=not errors,errors=errors,**stats)


def validate_external_contact_evidence(path, config, model, samples):
    """Check full-rate raw pipeline counters and native bridged materials."""
    path, errors, stats = Path(path), [], {'enabled': False}
    if config['simulation'].get('solver', {}).get('use_mujoco_contacts', True):
        return dict(passed=True, errors=[], **stats)
    stats['enabled'] = True
    try:
        definition = model['external_contact_audit']
        saved = json.loads((path/'external_contact_capacity.json').read_text())
        if (definition != saved['definition'] or definition['schema'] != EXTERNAL_CONTACT_SCHEMA
                or definition['provider'] != 'NewtonCollisionPipeline'
                or definition['requested_use_mujoco_contacts'] is not False
                or definition['actual_use_mujoco_contacts'] is not False
                or definition['actual_run_collision_detection'] is not False
                or definition['actual_needs_collision_pipeline'] is not True
                or definition['actual_report_contacts'] is not False
                or definition['actual_pipeline_deterministic'] is not False
                or definition['actual_manager_deterministic_mode'] != 'NOT_GUARANTEED'
                or definition['actual_num_substeps'] != 1
                or not definition['runtime_device'].startswith('cuda:')
                or definition['raw_evidence'] != 'external_contact_capacity.npz'):
            raise ValueError('External provider, raw counter ownership, sensor or sort identity differs')
        metadata = json.loads((path/'gait_metadata.json').read_text())
        physics_hz = config['simulation']['physics_hz']
        first = definition['initial_physics_step']
        origin = first+round(config['simulation']['warmup_s']*physics_hz)
        last = origin+round(config['duration_s']*physics_hz)
        if (first != 0 or definition['recording_origin_step'] != origin or metadata['origin_step'] != origin
                or definition['expected_last_physics_step'] != last):
            raise ValueError('External contact audit warmup/recording clock coverage differs')
        with np.load(path/'external_contact_capacity.npz',allow_pickle=False) as archive:
            raw = {key: archive[key] for key in archive.files}
        steps = raw['physics_step']
        if steps.dtype != np.int64 or not np.array_equal(steps,np.arange(first,last+1)):
            raise ValueError('External contact audit omits or reorders a physics state')
        fields = definition['counters']
        required = {'rigid_contact_count','contact_generation','broad_phase_pair_count','split_query_count',
                    'reduction_ht_occupied','reduction_ht_insert_failures','mjw_nacon'} | {key for key,_ in EXTERNAL_NARROW_BUFFERS}
        if set(fields) != required:
            raise ValueError('External contact audit lacks a required pipeline counter definition')
        for name in ('rigid_contact_count','contact_generation','broad_phase_pair_count','gjk_candidate_pairs_count','mjw_nacon'):
            if not fields[name]['available']:
                raise ValueError('Required external pipeline counter is unavailable: '+name)
        options = definition['narrow_phase_options']
        if fields['split_query_count']['available'] != options['split_gjk_mpr']:
            raise ValueError('Split query audit differs from the actual narrow-phase allocation')
        if any(fields[key]['available'] != options['global_contact_reducer']
               for key in ('reduction_ht_occupied','reduction_ht_insert_failures')):
            raise ValueError('Hash reducer audit differs from the actual narrow-phase allocation')
        maxima, allowed = {}, {'physics_step','mjw_overflow'}
        sources = {'rigid_contact_count': 'manager.get_contacts().rigid_contact_count',
            'contact_generation': 'manager.get_contacts().contact_generation',
            'broad_phase_pair_count': 'manager._collision_pipeline.broad_phase_pair_count',
            'mjw_nacon': 'solver.mjw_data.nacon',
            'split_query_count': ('manager._collision_pipeline.broad_phase_pair_count' if options['sparse_gjk_pairs'] else
                                  'manager._collision_pipeline.narrow_phase.gjk_candidate_pairs_count'),
            'reduction_ht_occupied': 'manager._collision_pipeline.narrow_phase.global_contact_reducer.hashtable.active_slots[capacity]',
            'reduction_ht_insert_failures': 'manager._collision_pipeline.narrow_phase.global_contact_reducer.ht_insert_failures'}
        sources.update({name:'manager._collision_pipeline.narrow_phase.'+name for name,_ in EXTERNAL_NARROW_BUFFERS})
        for name,field in fields.items():
            if field['source'] != sources[name]:
                raise ValueError('External pipeline counter source differs: '+name)
            if not field['available']:
                if name in raw or 'capacity__'+name in raw:
                    raise ValueError('Unavailable native counter was replaced by a fabricated trace: '+name)
                continue
            shape = [field['capacity']+1] if name == 'reduction_ht_occupied' else [1]
            if (field['dtype'] != 'int32' or field['shape'] != shape
                    or not field['device'].startswith('cuda:') or not field['source']
                    or (name == 'reduction_ht_occupied' and field['element_index'] != field['capacity'])):
                raise ValueError('External raw native counter layout/source differs: '+name)
            values = raw[name]
            allowed.add(name)
            if values.shape != steps.shape or values.dtype != np.int64 or np.any(values < 0):
                raise ValueError('External raw pipeline count is malformed or negative: '+name)
            cap = field['capacity']
            if cap is not None:
                capacity = raw['capacity__'+name]
                allowed.add('capacity__'+name)
                if (not isinstance(cap,int) or cap < 0 or capacity.dtype != np.int64
                        or capacity.shape != steps.shape or not np.all(capacity == cap) or np.any(values > capacity)):
                    raise ValueError('External raw pipeline count exceeds its capacity: '+name)
                storage = field['storage']
                if storage is not None and (storage['shape'][0] != cap or not storage['device'].startswith('cuda:')):
                    raise ValueError('External pipeline capacity differs from allocated storage: '+name)
            maxima[name] = int(values.max())
        if set(raw) != allowed:
            raise ValueError('External pipeline trace has missing or unexpected fields')
        if (np.any(raw['rigid_contact_count'] > raw['capacity__mjw_nacon'])
                or np.any(raw['mjw_nacon'] > raw['rigid_contact_count'])):
            raise ValueError('External raw count risks MJWarp clipping or has been replaced by converted contacts')
        if not np.array_equal(raw['contact_generation'][1:],(raw['contact_generation'][:-1]+1)%2147483648):
            raise ValueError('External collision generation did not advance at every physics step')
        if raw['mjw_overflow'].shape[0] != len(steps) or raw['mjw_overflow'].dtype != np.int32 or np.any(raw['mjw_overflow'] != 0):
            raise ValueError('External pipeline audit has nonzero or missing actual MJWarp overflow')
        if not saved['complete'] or not saved['passed'] or saved['samples'] != len(steps) or saved['first_violation'] is not None:
            raise ValueError('External pipeline audit did not complete without a violation')
        compiled = json.loads((path/'model/compiled_mapping.json').read_text())
        material = definition['materials']
        if (material['npair'] != 0 or material['cone'] != 0 or material['float32_mixing_absolute_tolerance'] != 1e-7
                or set(material['per_contact_fields']) != {'rigid_contact_stiffness','rigid_contact_damping','rigid_contact_friction'}
                or any(field['available'] for field in material['per_contact_fields'].values())):
            raise ValueError('External materials include an unapproved pair/cone/per-contact override')
        geom_count = len(compiled['geom_bodyid'])
        widths = {'geom_condim': None,'geom_priority': None,'geom_solmix': (), 'geom_solref': (2,),
                  'geom_solimp': (5,), 'geom_friction': (3,), 'geom_margin': (), 'geom_gap': ()}
        if set(material['geom_fields']) != set(widths):
            raise ValueError('External material geom field coverage differs')
        for key,width in widths.items():
            field = material['geom_fields'][key]
            shape = (geom_count,) if width is None else (1,geom_count,*width)
            array = np.asarray(field['value'])
            expected = np.asarray(compiled[key],dtype=np.float32 if width is not None else np.int32)
            if width is not None:
                expected = expected[None]
            if (not field['available'] or field['source'] != 'solver.mjw_model.'+key
                    or not field['device'].startswith('cuda:') or field['shape'] != list(shape)
                    or array.shape != shape or not np.isfinite(array).all()
                    or field['dtype'] != ('int32' if width is None else 'float32')
                    or not np.allclose(array,expected,rtol=0,atol=1e-7)):
                raise ValueError('Actual external geom material differs from the compiled model: '+key)
        for key,source in (('shape_margin','solver.model.shape_margin'), ('solref_mode','solver.model.mujoco.solref_mode'),
                            ('geom_to_newton_shape','solver.mjc_geom_to_newton_shape')):
            field = material[key]
            if field['source'] != source or (key != 'solref_mode' and not field['available']):
                raise ValueError('External Newton material override evidence is missing: '+key)
            if field['available']:
                value = np.asarray(field['value'])
                if (field['shape'] != list(value.shape) or not field['device'].startswith('cuda:')
                        or field['dtype'] != ('float32' if key == 'shape_margin' else 'int32')
                        or not np.isfinite(value).all()):
                    raise ValueError('External Newton material override readback is malformed: '+key)
        mapping = np.asarray(material['geom_to_newton_shape']['value'],dtype=int)
        if mapping.shape != (1,geom_count) or not np.array_equal(mapping[0],compiled['mujoco_geom_to_newton_shape']):
            raise ValueError('External material geom/shape identity differs')
        if config.get('scene',{}).get('terrain') and not np.array_equal(mapping[0],model['terrain_mujoco_geom_to_newton_shape']):
            raise ValueError('External material mapping differs from the terrain contact manifest')
        shape_count = len(model['shape_labels'])
        margin = np.asarray(material['shape_margin']['value'])
        modes = material['solref_mode']
        if (margin.shape != (shape_count,) or np.any(margin != 0)
                or np.any(np.asarray(material['geom_fields']['geom_margin']['value']) != 0)
                or (modes['available'] and (np.asarray(modes['value']).shape != (shape_count,)
                    or not np.isin(modes['value'],[0,1,2]).all()))):
            raise ValueError('External material shape margin/mode coverage differs')
        for key,width in CONTACT_PARAMETER_WIDTHS.items():
            field = definition['native_contact_parameter_fields'][key]
            if (field['source'] != 'solver.mjw_data.contact.'+key or not field['device'].startswith('cuda:')
                    or field['value_width'] != list(width) or field['shape'] != [fields['mjw_nacon']['capacity']]):
                raise ValueError('Native external contact parameter layout/source differs: '+key)
        maximum_error, total_contacts = 0., 0
        expected_sample_steps = origin+np.arange(1,round(config['duration_s']*config['simulation']['joint_hz'])+1)*round(physics_hz/config['simulation']['joint_hz'])
        if [sample['physics_step'] for sample in samples] != expected_sample_steps.tolist():
            raise ValueError('External contact samples do not cover the complete joint schedule')
        for sample in samples:
            index = sample['physics_step']-first
            pairs = sample['geom_pairs']
            if len(pairs) != raw['mjw_nacon'][index]:
                raise ValueError('Recorded external contact list differs from the full-rate native count')
            maximum_error = max(maximum_error,validate_external_contact_parameters(definition,pairs,sample['native_contact_parameters']))
            total_contacts += len(pairs)
        stats.update(physics_states_checked=len(steps), warmup_steps=origin-first,
            counter_maxima=maxima, native_material_contacts_checked=total_contacts,
            maximum_material_mixing_error=maximum_error,
            raw_count_scope='Post-step original Newton counters; actual contact reporting disabled; no clipped counts substituted')
    except (ValueError, KeyError, TypeError, IndexError, OSError) as exc:
        errors.append(str(exc))
    return dict(passed=not errors,errors=errors,**stats)


def _surface_correspondence(path, contact_manifest, points, normals, limit, *, external_contacts=False):
    """Bind solver witness points to archived source/compiled triangle surfaces."""
    from snake_vio.simulation.terrain_assets import sample_heightfield
    correspondence = contact_manifest['surface_correspondence']
    if correspondence['archive_manifest'] != 'scene/terrain_manifest.json':
        raise ValueError('Terrain contact correspondence must use the archived scene manifest')
    manifest_path = path/'scene/terrain_manifest.json'
    content = manifest_path.read_bytes()
    if hashlib.sha256(content).hexdigest() != correspondence['archive_manifest_sha256']:
        raise ValueError('Contact surface manifest SHA-256 differs')
    asset = json.loads(content)
    collision = asset['collision']
    relative = Path(collision['geometry'])
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError('Contact collision geometry must remain inside the archived scene')
    geometry = path/'scene'/relative
    if not geometry.resolve().is_relative_to((path/'scene').resolve()) or geometry.is_symlink():
        raise ValueError('Contact collision geometry escapes the archived scene')
    if correspondence['collision_geometry'] != str(Path('scene')/relative):
        raise ValueError('Contact collision geometry identity differs')
    if collision['type'] != 'heightfield':
        raise ValueError('Terrain contact surface correspondence requires an explicit heightfield')
    for entry in contact_manifest['entries']:
        if entry['role'] == 'terrain_support' and entry['source_asset_sha256'] != asset['source']['sha256']:
            raise ValueError('Terrain contact source asset identity differs')
    active_arrays = 'terrain_compiled_heightfield.npz'
    if external_contacts:
        physics = json.loads((path/'terrain_physics.json').read_text())
        if (physics['schema'] != 'native_terrain_physics_v4'
                or physics['collision_provider'] != 'NewtonCollisionPipeline'
                or physics['mjwarp_collision_active'] is not False
                or physics['active_surface_arrays_file'] != 'terrain_newton_heightfield.npz'):
            raise ValueError('External contact surface must use the actual Newton v4 heightfield evidence')
        active_arrays = 'terrain_newton_heightfield.npz'
    with np.load(geometry, allow_pickle=False) as source, np.load(path/active_arrays, allow_pickle=False) as compiled:
        source_z, source_normal = sample_heightfield(source['x_m'], source['y_m'], source['heights_m'], points[:, :2])
        compiled_z, compiled_normal = sample_heightfield(compiled['x_m'], compiled['y_m'], compiled['heights_m'], points[:, :2])
    residual = points[:, 2]-compiled_z
    geometry_height_error = np.abs(compiled_z-source_z)
    geometry_normal_error = np.rad2deg(np.arccos(np.clip(np.sum(compiled_normal*source_normal, axis=1), -1, 1)))
    actual_normal_difference = np.rad2deg(np.arccos(np.clip(np.sum(compiled_normal*normals, axis=1), -1, 1)))
    budget = collision['error_budget']
    geometry_errors, witness_errors = [], []
    if geometry_height_error.max() > budget['max_height_m'] or geometry_normal_error.max() > budget['max_normal_deg']:
        geometry_errors.append('Source/compiled terrain geometry exceeds the declared error budget at actual contacts')
    if np.max(np.abs(residual)) > limit:
        witness_errors.append('Reconstructed terrain-side contact point exceeds the declared surface distance limit')
    errors = geometry_errors+witness_errors
    mean_normal = normals.mean(axis=0)
    mean_normal /= np.linalg.norm(mean_normal)
    normal_variation = np.rad2deg(np.arccos(np.clip(normals @ mean_normal, -1, 1)))
    plane = np.column_stack((points[:, :2], np.ones(len(points))))
    coefficients, _, rank, _ = np.linalg.lstsq(plane, points[:, 2], rcond=None)
    detrended = points[:, 2]-plane @ coefficients
    return dict(passed=not errors, errors=errors, geometry_errors=geometry_errors,
        witness_point_errors=witness_errors, active_surface_arrays_file=active_arrays,
        contact_count=len(points), contact_bounds_world_m=[points.min(0).tolist(), points.max(0).tolist()],
        contact_height_span_m=float(np.ptp(points[:, 2])),
        contact_fitted_plane_z_xy_offset=coefficients.tolist(), contact_fitted_plane_rank=int(rank),
        contact_plane_detrended_rms_m=float(np.sqrt(np.mean(detrended**2))),
        contact_plane_detrended_peak_to_peak_m=float(np.ptp(detrended)),
        contact_normal_mean_world=mean_normal.tolist(),
        contact_normal_variation_from_mean_p95_max_deg=np.percentile(normal_variation, [95, 100]).tolist(),
        contact_height_correspondence_max_abs_m=float(np.max(np.abs(residual))),
        contact_height_correspondence_rms_m=float(np.sqrt(np.mean(residual**2))),
        source_compiled_height_max_error_at_contacts_m=float(geometry_height_error.max()),
        source_compiled_normal_max_error_at_contacts_deg=float(geometry_normal_error.max()),
        solver_contact_vs_triangle_normal_p95_max_deg=np.percentile(actual_normal_difference, [95, 100]).tolist(),
        normal_comparison_scope='Diagnostic: edge contact constraint normals may lie in a normal cone rather than equal one triangle normal',
        point_semantics='Terrain-side witness point reconstructed from midpoint, signed distance and geom0-to-geom1 normal',
        contact_surface_max_distance_m=limit, geometry_error_budget=budget)


def validate_terrain_evidence(path, config, model, states, *, external_contact_result=None):
    """Reconstruct saved terrain contacts independently of the capture process."""
    errors, path, stats = [], Path(path), {}
    seam_guard = validate_terrain_seam_guard(path, config, model, states)
    errors.extend(seam_guard['errors'])
    external_contacts = {'enabled': False, 'passed': True, 'errors': []}
    try:
        manifest = json.loads((path/'terrain_contact_manifest.json').read_text())
        force_file = json.loads((path/'contact/forces.json').read_text())
        if force_file.get('terrain_contact_schema') != CONTACT_SCHEMA:
            raise ValueError('Missing explicit terrain contact schema')
        if force_file.get('sample_hz') != config['simulation']['joint_hz']:
            raise ValueError('Terrain contact sampling rate differs from the contract')
        expected = compile_contact_manifest(manifest, model, model['terrain_mujoco_geom_to_newton_shape'],
                                             model['terrain_mujoco_geom_to_native_body'])
        if manifest['compiled_geometries'] != expected['compiled_geometries']:
            raise ValueError('Recorded terrain shape mapping differs from actual model evidence')
        if manifest['robot_body_count'] != len(model['body_indices']):
            raise ValueError('Terrain contact manifest robot body count differs')
        samples = force_file['samples']
        external_contacts = (validate_external_contact_evidence(path,config,model,samples)
                             if external_contact_result is None else external_contact_result)
        errors.extend(external_contacts['errors'])
        arrays = {key: np.asarray(value) for key, value in states.items()}
        if len(samples) != len(arrays['time_s']):
            raise ValueError('Terrain contact sample count differs from measured states')
        if not all(key in arrays for key in TERRAIN_STATE_FIELDS):
            raise ValueError('Missing raw native body state or terrain support arrays')
        tracker = ContactPairPersistence()
        all_positions, support_normals, support_slopes = [], [], []
        active_pairs = set()
        max_episode_s = 0.
        undefined_candidates = 0
        degenerate_count, degenerate_max_penetration, degenerate_max_scalar_force = 0, 0., 0.
        native_indices = model['body_indices']
        local_com = np.asarray(model['body_com_m'])
        last_step = None
        expected_stride = config['simulation']['physics_hz']/config['simulation']['joint_hz']
        for index, sample in enumerate(samples):
            if seam_guard.get('enabled') and seam_guard['passed']:
                _partition_contact_pairs(expected['compiled_geometries'], sample['geom_pairs'],
                                         seam_guard['central_collision_label'])
            time_s = float(arrays['time_s'][index])
            step = sample['physics_step']
            if last_step is not None and step-last_step != expected_stride:
                raise ValueError('Terrain contact physics steps do not cover every joint sample')
            last_step = step
            if abs(float(sample.get('time_s', -1))-time_s) > 1e-10:
                raise ValueError('Terrain contact timestamps differ from gait states')
            poses, velocities = arrays['terrain_body_pose_xyzw'][index], arrays['terrain_body_velocity_world'][index]
            if poses.shape != (len(local_com), 7) or velocities.shape != (len(local_com), 6):
                raise ValueError('Terrain native body evidence has the wrong shape')
            if not _same_numeric(poses[native_indices], arrays['body_pose_xyzw'][index]):
                raise ValueError('Contact robot poses differ from measured body states')
            if not np.allclose(np.linalg.norm(poses[:, 3:], axis=1), 1., rtol=0, atol=1e-5):
                raise ValueError('Terrain body quaternion is not normalized')
            centers = poses[:, :3]+Rotation.from_quat(poses[:, 3:]).apply(local_com)
            solver_evidence = sample.get('solver_evidence')
            if (solver_evidence is not None and
                    solver_evidence.get('layout') != model.get('terrain_solver_contact_layout')):
                raise ValueError('Contact solver evidence layout differs from the actual compiled model')
            observation = terrain_contact_observations(manifest, sample['geom_pairs'], sample['distance_m'],
                sample['force_torque_contact_frame'], sample['position_world_m'], sample['frame_world'],
                centers, velocities, min_support_normal_world_z=config['terrain_validation']['min_support_normal_world_z'],
                com_world_m=arrays['com_world_m'][index], efc_addresses=sample.get('efc_address'),
                solver_evidence=solver_evidence, physics_step=step)
            projected = terrain_state_values(observation, poses, velocities)
            projected.update(ground_contact_count=observation['counts']['support'],
                ground_normal_force_n=observation['support_normal_force_n'],
                body_ground_normal_force_n=observation['body_support_normal_force_n'],
                body_contact_slip_m_s=observation['body_support_slip_m_s'],
                max_penetration_m=observation['max_penetration_m'])
            for key, value in projected.items():
                if key not in arrays or not _same_numeric(value, arrays[key][index]):
                    raise ValueError(f'Terrain reconstructed contact differs from states: {key} at sample {index}')
            recorded_contacts = sample.get('terrain_contacts', [])
            if len(recorded_contacts) != len(observation['contacts']):
                raise ValueError('Terrain contact detail count differs')
            for observed, recorded in zip(observation['contacts'], recorded_contacts):
                undefined_candidates += int(observed['category'] == 'inactive_candidate')
                if observed['category'] == 'degenerate_zero_jacobian':
                    degenerate_count += 1
                    degenerate_max_penetration = max(degenerate_max_penetration, observed['penetration_m'])
                    degenerate_max_scalar_force = max(degenerate_max_scalar_force, abs(observed['normal_force_n']))
                for key, value in observed.items():
                    other = recorded.get(key)
                    if value is None:
                        same = other is None and key in recorded
                    elif isinstance(value, str) or (isinstance(value, list) and value and isinstance(value[0], str)):
                        same = value == other
                    else:
                        same = other is not None and _same_numeric(value, other)
                    if not same:
                        raise ValueError(f'Terrain contact detail mismatch: {key} at sample {index}')
                if observed['active'] and observed['category'] == 'support':
                    all_positions.append(observed['nearest_point_geom0_world_m'] if observed['shape_roles'][0] != 'self' else
                        observed['nearest_point_geom1_world_m'])
                    support_normals.append(observed['normal_on_robot_world'])
                    support_slopes.append(np.rad2deg(np.arccos(np.clip(observed['normal_on_robot_world'][2], -1, 1))))
            persistence = tracker.observe(time_s, observation['contacts'])
            if sample.get('terrain_pair_persistence') != persistence:
                raise ValueError('Terrain sampled shape-pair persistence differs')
            for row in persistence:
                active_pairs.add(tuple(row['shape_ids']))
                max_episode_s = max(max_episode_s, row['observed_duration_s'])
        stats = dict(sample_count=len(samples), actual_contact_sample_hz=config['simulation']['joint_hz'],
                     undefined_unconstrained_zero_force_candidates=undefined_candidates,
                     degenerate_zero_jacobian_contacts=degenerate_count,
                     degenerate_zero_jacobian_max_penetration_m=degenerate_max_penetration,
                     degenerate_zero_jacobian_max_raw_scalar_force_n=degenerate_max_scalar_force,
                     active_shape_pair_count=len(active_pairs), max_observed_pair_episode_s=max_episode_s,
                     support_contact_point_count=len(all_positions),
                     support_contact_height_range_m=[float(np.min(np.asarray(all_positions)[:, 2])),
                                                     float(np.max(np.asarray(all_positions)[:, 2]))] if all_positions else None,
                     support_contact_normal_angle_max_deg=float(max(support_slopes)) if support_slopes else None,
                     recomputed_from='Archived actual geom mapping, contact frames/forces/distances, native body poses/velocities')
        metrics = terrain_locomotion_metrics(arrays, config['motion'], config['duration_s'], config['terrain_validation'],
            locomotion_thresholds=config['locomotion_validation'], control=config.get('gait_control', 'wave'))
        errors.extend(metrics['errors'])
        stats['metrics'] = metrics
        if not all_positions:
            raise ValueError('No actual terrain support contact for surface correspondence')
        stats['surface_correspondence'] = _surface_correspondence(path, manifest, np.asarray(all_positions),
            np.asarray(support_normals), config['terrain_validation'].get('contact_surface_max_distance_m', .0005),
            external_contacts=not config['simulation'].get('solver',{}).get('use_mujoco_contacts',True))
        from snake_vio.recording.capture_contract import is_terrain_native_route_capture
        surface = stats['surface_correspondence']
        if is_terrain_native_route_capture(config):
            surface.update(
                acceptance_role='Source/compiled geometry identity is required; solver witness-point precision is descriptive',
                native_route_acceptance_passed=not surface['geometry_errors'])
            stats['descriptive_threshold_exceedances'] = surface['witness_point_errors']
            errors.extend(surface['geometry_errors'])
        else:
            errors.extend(surface['errors'])
    except (ValueError, KeyError, TypeError, IndexError, OSError) as exc:
        errors.append(str(exc))
    return dict(passed=not errors, errors=errors, seam_guard=seam_guard, external_contacts=external_contacts, **stats)
