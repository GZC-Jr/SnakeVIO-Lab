"""CPU route mechanics and evidence fixtures; none of these are captures."""
import json
import math

import numpy as np
import pytest

from snake_vio.motion.terrain_route import TerrainRoute, terrain_route_config
from snake_vio.evaluation.terrain import terrain_locomotion_metrics
from test_terrain_metrics import fixture as physical_fixture


def motion(kind='rock_bypass', heading=0., side='left'):
    route = dict(schema='terrain_route_v1', kind=kind, reference_heading_rad=heading)
    if kind == 'rock_bypass':
        route.update(obstacle={'id': 'source_instance_1130', 'bounds_world_xy_m': [[.4, -.1], [.7, .1]]},
            trigger_distance_m=.3, bypass_side=side, deflection_rad=math.pi/3,
            side_clearance_m=.1, pass_margin_m=.05, min_trigger_time_s=5.)
    return {'heading_feedback': {'enabled': True, 'reference_heading_rad': heading,
        'max_angle_rad': .10 if kind == 'rock_bypass' else .04, 'max_rate_rad_s': .02},
        'terrain_route': route}


def pose(x, y):
    return [x, y, .05, 0., 0., 0., 1.]


@pytest.mark.parametrize('side,sign', [('left', 1.), ('right', -1.)])
def test_bypass_is_triggered_by_actual_geometry_and_completes_after_passing(side, sign):
    controller = TerrainRoute(terrain_route_config(motion(side=side)))
    # Time alone cannot trigger a distant stone; proximity before the declared
    # startup time also cannot trigger. No final/planned position is supplied.
    assert controller.observe(pose(.15, 0.), 0.)['phase'] == 'approach'
    assert controller.observe(pose(-1., 0.), 5.)['phase'] == 'approach'
    trigger = controller.observe(pose(.15, 0.), 6.)
    assert trigger['event'] == 'obstacle_proximity_trigger'
    assert trigger['reference_heading_rad'] == pytest.approx(sign*math.pi/3)
    assert controller.observe(pose(.3, sign*.19), 7.)['phase'] == 'turn_away'
    passing = controller.observe(pose(.5, sign*.21), 8.)
    assert passing['phase'] == 'pass' and passing['reference_heading_rad'] == 0.
    assert controller.observe(pose(.74, sign*.21), 9.)['phase'] == 'pass'
    assert controller.observe(pose(.76, sign*.21), 10.)['phase'] == 'complete'
    assert len(controller.snapshot()['events']) == 3
    assert controller.observe(pose(.77, sign*.21), 11.)['phase'] == 'complete'


def test_rotated_reference_projects_original_world_geometry_without_rotating_asset():
    recipe = motion(heading=math.pi/2)
    recipe['terrain_route']['obstacle']['bounds_world_xy_m'] = [[-.1, .4], [.1, .7]]
    controller = TerrainRoute(terrain_route_config(recipe))
    assert controller.observe(pose(0., .15), 5.)['phase'] == 'turn_away'
    assert controller.observe(pose(-.21, .5), 6.)['phase'] == 'pass'
    assert controller.observe(pose(-.21, .76), 7.)['phase'] == 'complete'


@pytest.mark.parametrize('kind', ['summit_straight', 'crater_entry'])
def test_fixed_routes_keep_a_declared_world_heading(kind):
    controller = TerrainRoute(terrain_route_config(motion(kind, heading=math.pi)))
    for stamp in (0., .01, 5., 60.):
        sample = controller.observe(pose(-stamp*.02, 0.), stamp)
        assert sample['reference_heading_rad'] == math.pi
        assert sample['phase'] == 'straight' and sample['event'] is None


@pytest.mark.parametrize('fault', ['no_feedback', 'unbounded', 'unknown', 'degenerate_rock',
    'direction_mismatch', 'schedule', 'future_source', 'nonfinite', 'bad_quaternion'])
def test_invalid_or_noncausal_route_inputs_are_rejected(fault):
    recipe = motion()
    if fault == 'no_feedback': recipe['heading_feedback']['enabled'] = False
    elif fault == 'unbounded': recipe['heading_feedback']['max_angle_rad'] = .1001
    elif fault == 'unknown': recipe['terrain_route']['fake_visual_perception'] = True
    elif fault == 'degenerate_rock': recipe['terrain_route']['obstacle']['bounds_world_xy_m'][1][0] = .4
    elif fault == 'direction_mismatch': recipe['heading_feedback']['reference_heading_rad'] = 1.
    elif fault == 'schedule': recipe['command_schedule'] = []
    if fault not in ('future_source', 'nonfinite', 'bad_quaternion'):
        with pytest.raises(ValueError): terrain_route_config(recipe)
        return
    controller = TerrainRoute(terrain_route_config(recipe))
    controller.observe(pose(0., 0.), 1.)
    observed = pose(0., 0.)
    if fault == 'nonfinite': observed[0] = float('nan')
    elif fault == 'bad_quaternion': observed[-1] = 0.
    with pytest.raises(ValueError):
        controller.observe(observed, .99 if fault == 'future_source' else 2.)


def test_new_route_reports_legacy_physics_thresholds_without_hiding_invalid_dynamics():
    states, recipe, duration, terrain, locomotion = physical_fixture()
    recipe.update(motion('summit_straight'))
    states['max_penetration_m'][:] = .005
    states['joint_position_rad'][:] = .03
    states['support_contact_normal_angle_max_deg'][:] = 0.
    result = terrain_locomotion_metrics(states, recipe, duration, terrain, locomotion_thresholds=locomotion)
    assert result['passed'] and result['descriptive_threshold_exceedances']
    assert result['safety_full_record']['passed'] is False
    assert result['motion']['support_nonplanar_sample_fraction'] == 0.
    states['external_applied_force_max'][100] = .01
    assert not terrain_locomotion_metrics(states, recipe, duration, terrain, locomotion_thresholds=locomotion)['passed']
    states['external_applied_force_max'][:] = 0.
    states['solver_overflow'][100] = 1
    assert not terrain_locomotion_metrics(states, recipe, duration, terrain, locomotion_thresholds=locomotion)['passed']


def test_no_route_retains_historical_physical_failure():
    states, recipe, duration, terrain, locomotion = physical_fixture()
    states['max_penetration_m'][:] = .005
    result = terrain_locomotion_metrics(states, recipe, duration, terrain, locomotion_thresholds=locomotion)
    assert not result['passed']
    assert 'descriptive_threshold_exceedances' not in result


@pytest.mark.parametrize('heading', [0., math.pi/2, math.pi])
def test_native_route_heading_does_not_require_a_legacy_direction_field(heading):
    states, recipe, duration, terrain, locomotion = physical_fixture()
    recipe.update(motion('summit_straight', heading=heading))
    terrain.pop('direction_world_xy')
    result = terrain_locomotion_metrics(states, recipe, duration, terrain, locomotion_thresholds=locomotion)
    assert result['passed'], result['errors']
    terrain['direction_world_xy'] = [math.cos(heading)+.1, math.sin(heading)]
    result = terrain_locomotion_metrics(states, recipe, duration, terrain, locomotion_thresholds=locomotion)
    assert 'Terrain diagnostic direction differs from the declared route heading' in result['errors']


def test_runtime_route_summary_keeps_descriptive_tracking_and_hard_unforced_dynamics():
    from snake_vio.simulation.newton_gait import gait_statistics
    states, recipe, duration, terrain, locomotion = physical_fixture()
    recipe.update(motion('summit_straight'))
    states['joint_position_rad'][:] = .03
    config = dict(motion=recipe, duration_s=duration, terrain_validation=terrain,
        locomotion_validation=locomotion, gait_control='wave', robot={}, validation={
            'max_joint_tracking_error_rad': .015, 'min_ground_contact_fraction': .8,
            'min_com_net_displacement_m': .01, 'max_hold_com_drift_m': .01})
    model = {'fixed_base': False, 'actual_public_dof_limits': [[-1., 1.]]}
    result = gait_statistics(states, model, config)
    assert result['passed'] and 'Actual joint tracking exceeds tolerance' in result['descriptive_threshold_exceedances']
    states['external_applied_force_max'][10] = .01
    assert 'External applied force detected' in gait_statistics(states, model, config)['errors']


def route_evidence_fixture(path, kind='summit_straight'):
    from scipy.spatial.transform import Rotation
    from snake_vio.motion.terrain_route import TRACE_SCHEMA
    from snake_vio.recording.schedule import Schedule
    from test_heading_evidence import _csv, _json
    recipe = motion(kind)
    if kind == 'rock_bypass':
        recipe['terrain_route']['min_trigger_time_s'] = 0.
    route = terrain_route_config(recipe)
    config = {'motion': recipe, 'duration_s': .5, 'capture_stage': 'formal',
        'simulation': {'physics_hz': 1200, 'joint_hz': 100, 'gt_hz': 200},
        'route_validation': {'schema': 'terrain_route_behavior_v1', 'min_progress_m': .3}}
    if kind == 'rock_bypass':
        config['route_validation'].update(min_turn_deg=20., min_obstacle_clearance_m=.05)
    else:
        config['route_validation'].update(max_cross_track_m=.03, max_heading_error_deg=5.)
        if kind == 'summit_straight':
            config['route_validation']['max_summit_distance_m'] = .03
        else:
            config['route_validation']['min_descent_m'] = .05
    dt = float(np.float32(1/1200))
    schedule = Schedule(1200, {'joint': 100, 'gt': 200}, .5, physics_dt_s=dt)
    stamps = np.arange(schedule.steps+1)*dt
    points = np.column_stack((stamps, np.zeros(len(stamps)), np.full(len(stamps), .1)))
    yaw = np.zeros(len(stamps))
    if kind == 'rock_bypass':
        points[:, 0] = np.interp(stamps, [0., .1, .25, .5], [0., .15, .3, .8])
        points[:, 1] = np.interp(stamps, [0., .1, .25, .5], [0., 0., .25, .25])
        yaw = np.interp(stamps, [0., .1, .2, .35, .5], [0., 0., 1., 0., 0.])
    poses = np.column_stack((points, Rotation.from_euler('z', yaw[:, None]).as_quat())).astype(np.float32)
    fields = ('px', 'py', 'pz', 'qx', 'qy', 'qz', 'qw')
    _csv(path/'imu0/physics_state.csv', ['timestamp_ns', 'physics_step', *('pose_'+key for key in fields)],
        [dict(timestamp_ns=schedule.timestamp_ns(step), physics_step=2400+step,
              **dict(zip(('pose_'+key for key in fields), row))) for step, row in enumerate(poses)])
    _csv(path/'groundtruth/base_pose.csv', ['timestamp_ns', *fields],
        [dict(timestamp_ns=schedule.timestamp_ns(step), **dict(zip(fields, poses[step])))
         for step in schedule.sample_steps('gt')])
    controller, samples = TerrainRoute(route), []
    for step in range(0, schedule.steps, 12):
        item = controller.observe(poses[step].tolist(), step*dt)
        item.update(source_physics_step=2400+step, command_time_s=(step+1)*dt)
        samples.append(item)
    raw = dict(schema=TRACE_SCHEMA, parameters=route, samples=samples,
        source='simulation_ground_truth_head_pose', measurement_is_imu_or_vio=False,
        visual_obstacle_perception=False, complete=True, completed_physics_steps=schedule.steps,
        expected_physics_steps=schedule.steps, output=controller.snapshot())
    _json(path/'control/route_observations.json', raw)
    _json(path/'gait_metadata.json', dict(actual_dt_s=dt, origin_step=2400,
        terrain_route={'enabled': True, 'parameters': route}))
    axis = np.linspace(-1., 1., 21)
    xx, yy = np.meshgrid(axis, axis)
    heights = -.2*xx if kind == 'crater_entry' else 1.-.1*((xx-.2)**2+yy**2)
    asset = {'route': {'kind': kind, 'reference_heading_rad': 0., 'summit_xy_m': [.2, 0.]},
             'collision': {'type': 'heightfield', 'geometry': 'heightfield.npz'}}
    if kind == 'rock_bypass':
        asset['route']['target_obstacle_id'] = route['obstacle']['id']
        bounds = route['obstacle']['bounds_world_xy_m']
        asset['collision']['obstacles'] = [{'id': route['obstacle']['id'],
            'bounds_world_m': [[*bounds[0], 0.], [*bounds[1], .5]],
            'geometry': 'rock.npz', 'translation_world_m': [0., 0., 0.]}]
    _json(path/'scene/terrain_manifest.json', asset)
    np.savez(path/'scene/heightfield.npz', x_m=axis, y_m=axis, heights_m=heights)
    if kind == 'rock_bypass':
        vertices = np.array([[x, y, z] for x in (.4, .7) for y in (-.1, .1) for z in (0., .5)])
        np.savez(path/'scene/rock.npz', vertices_m=vertices)
    return config, raw, asset


@pytest.mark.parametrize('kind', ['summit_straight', 'crater_entry', 'rock_bypass'])
def test_route_behavior_is_measured_from_native_gt_and_original_geometry(tmp_path, kind):
    from snake_vio.evaluation.terrain import validate_route_evidence
    config, _, _ = route_evidence_fixture(tmp_path, kind)
    result = validate_route_evidence(tmp_path, config)
    assert result['passed'], result['errors']
    assert result['behavior_completed'] and result['behavior_required']
    assert result['cross_run_comparison_required'] is False
    if kind == 'crater_entry':
        assert result['actual_head_ground_surface_height_change_m'] < -.09
    elif kind == 'summit_straight':
        assert result['summit_local_grid_maximum_verified']
    else:
        assert result['final_state']['phase'] == 'complete'


@pytest.mark.parametrize('fault', ['future_source', 'late_trigger', 'wrong_bounds', 'wrong_geometry_identity', 'wrong_hull'])
def test_route_trace_corruption_or_changed_original_geometry_is_rejected(tmp_path, fault):
    from snake_vio.evaluation.terrain import validate_route_evidence
    config, raw, asset = route_evidence_fixture(tmp_path, 'rock_bypass')
    if fault == 'future_source': raw['samples'][20]['source_physics_step'] += 1
    elif fault == 'late_trigger': raw['samples'][20]['phase'] = 'approach'
    elif fault == 'wrong_bounds': asset['collision']['obstacles'][0]['bounds_world_m'][0][0] += .01
    elif fault == 'wrong_geometry_identity': asset['route']['target_obstacle_id'] = 'another_source_rock'
    else:
        with np.load(tmp_path/'scene/rock.npz') as original:
            vertices = original['vertices_m'].copy()
        vertices[0, 0] -= .01
        np.savez(tmp_path/'scene/rock.npz', vertices_m=vertices)
    (tmp_path/'control/route_observations.json').write_text(json.dumps(raw))
    (tmp_path/'scene/terrain_manifest.json').write_text(json.dumps(asset))
    assert not validate_route_evidence(tmp_path, config)['passed']


def test_incomplete_behavior_remains_visible_in_smoke_and_rejects_formal(tmp_path):
    from snake_vio.evaluation.terrain import validate_route_evidence
    config, _, _ = route_evidence_fixture(tmp_path)
    config['route_validation']['min_progress_m'] = 1.
    assert not validate_route_evidence(tmp_path, config)['passed']
    config['capture_stage'] = 'smoke'
    result = validate_route_evidence(tmp_path, config)
    assert result['passed'] and not result['behavior_completed']
    assert not result['behavior_required'] and result['behavior_errors']


def test_a_route_label_cannot_make_a_flat_source_a_summit(tmp_path):
    from snake_vio.evaluation.terrain import validate_route_evidence
    config, _, _ = route_evidence_fixture(tmp_path)
    axis = np.linspace(-1., 1., 21)
    np.savez(tmp_path/'scene/heightfield.npz', x_m=axis, y_m=axis, heights_m=np.zeros((21, 21)))
    assert 'eight-neighbor maximum' in validate_route_evidence(tmp_path, config)['errors'][0]
