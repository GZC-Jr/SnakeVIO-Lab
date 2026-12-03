"""Offline control-record corruption tests; these fixtures are not captures."""
import csv
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from snake_vio.datasets.heading_validation import (
    POSE_FIELDS, compare_target_references, validate_ground_controls,
)
from snake_vio.motion.gait import gait_from_config
from snake_vio.motion.heading_control import GT_SOURCE, HeadingPI, heading_config, heading_reference
from snake_vio.motion.targets import envelope_state
from snake_vio.recording.schedule import Schedule
from test_gait_kinematics import imported_example


def _csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def _json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def control_fixture(path, *, heading_sign=1., stages=False, feedforward=True, terrain_route=None):
    names = ['unusual_pitch', 'unusual_yaw']
    model = dict(imported_example(), public_dof_names=names, actual_public_dof_limits=[[-1., 1.]]*2)
    motion = {'selected_joint_names': names, 'velocity_feedforward': feedforward,
              'envelope': {'rest_s': .01, 'ramp_s': .02},
              'heading_feedback': {'enabled': True, 'source': GT_SOURCE, 'reference_heading_rad': 0.,
                  'kp': .4, 'ki': .02, 'filter_time_constant_s': .5,
                  'max_angle_rad': .04, 'max_rate_rad_s': .02, 'update_hz': 100.},
              'gait': {'amplitude_rad': dict(zip(names, [.1, 0.])),
                  'neutral_position_rad': dict.fromkeys(names, 0.), 'frequency_hz': 1.,
                  'direction_sign': dict(zip(names, [1, -1])), 'soft_limits_rad': dict.fromkeys(names, [-1., 1.]),
                  'yaw_steering': {'joint_direction_sign': {'unusual_yaw': -1}, 'angle_rad': 0.}}}
    if stages:
        motion['command_schedule'] = [
            {'id': 'first', 'type': 'straight', 'start_s': 0., 'end_s': .1,
             'reference': {'rule': 'world_fixed', 'direction_world_xy': [1., 0.]}},
            {'id': 'left', 'type': 'left', 'start_s': .1, 'end_s': .2, 'reference': {'rule': 'body_forward'}},
            {'id': 'second', 'type': 'straight', 'start_s': .2, 'end_s': .3, 'reference': {'rule': 'stage_start_head_x'}},
            {'id': 'right', 'type': 'right', 'start_s': .3, 'end_s': .4, 'reference': {'rule': 'body_forward'}},
            {'id': 'stop', 'type': 'stop', 'start_s': .4, 'end_s': .5, 'reference': {'rule': 'stop_window_start_head_x'}},
        ]
    if terrain_route:
        motion['terrain_route'] = deepcopy(terrain_route)
    config = {'motion': motion, 'duration_s': .5, 'gait_control': 'wave', 'robot': {'prim_path': '/R', 'base_relative': 'base'}}
    dt = float(np.float32(1/1200))
    schedule = Schedule(1200, {'joint': 100, 'gt': 200}, config['duration_s'], physics_dt_s=dt)
    meta = {'simulation_origin_physics_step': 2400, 'actual_physics_dt_s': dt,
            'control_mode': deepcopy(motion['heading_feedback'])}
    # Vary the source at every physics tick so a future or stale pose is exposed.
    angles = heading_sign*(.03+np.arange(schedule.steps+1)*.0001)
    poses = np.column_stack((np.zeros((schedule.steps+1, 3)), Rotation.from_euler('z', angles[:, None]).as_quat())).astype(np.float32)
    physics = [dict(timestamp_ns=schedule.timestamp_ns(step), physics_step=2400+step,
                    **dict(zip(POSE_FIELDS, poses[step]))) for step in range(schedule.steps+1)]
    _csv(path/'imu0/physics_state.csv', ['timestamp_ns', 'physics_step', *POSE_FIELDS], physics)
    pose_fields = ('px', 'py', 'pz', 'qx', 'qy', 'qz', 'qw')
    gt = [dict(timestamp_ns=schedule.timestamp_ns(step), **dict(zip(pose_fields, poses[step])))
          for step in schedule.sample_steps('gt')]
    _csv(path/'groundtruth/base_pose.csv', ['timestamp_ns', *pose_fields], gt)
    gait = gait_from_config(motion)
    controller = HeadingPI(heading_config(motion))
    from snake_vio.motion.terrain_route import TerrainRoute, TRACE_SCHEMA, terrain_route_config
    route = TerrainRoute(terrain_route_config(motion)) if terrain_route else None
    route_samples = []
    observations, commands, targets, locks = [], [], [], {}
    for step in range(1, schedule.steps+1):
        t = step*dt
        for stage in motion.get('command_schedule', []):
            if stage['reference']['rule'] == 'stage_start_head_x' and stage['id'] not in locks and t >= stage['start_s']:
                axis = Rotation.from_quat(poses[step-1, 3:]).apply([1., 0., 0.])[:2]
                locks[stage['id']] = {'time_s': (step-1)*dt, 'source_state_time_s': (step-1)*dt,
                    'physics_dt_s': dt, 'direction_world_xy': (axis/np.linalg.norm(axis)).tolist(),
                    'head_pose_xyzw': poses[step-1].tolist(), 'source': 'runtime_stage_start_head_x',
                    'locked_before_control': True, 'source_physics_step': 2400+step-1}
        if (step-1) % 12 == 0:
            axis = Rotation.from_quat(poses[step-1, 3:]).apply([1., 0., 0.])
            if route:
                route_sample = route.observe(poses[step-1].tolist(), (step-1)*dt)
                route_sample.update(source_physics_step=2400+step-1, command_time_s=t)
                route_samples.append(route_sample)
                reference, active = route_sample['reference_heading_rad'], route_sample['active']
                stage_id = 'terrain_route:'+route_sample['phase']
            else:
                reference, active, stage_id = heading_reference(motion, t, locks)
            sample = controller.observe(float(np.arctan2(axis[1], axis[0])), (step-1)*dt, reference=reference, active=active)
            observations.append(dict(sample, head_pose_xyzw=poses[step-1].tolist(), physics_step=2400+step-1,
                                     command_time_s=t, stage_id=stage_id))
        blend = envelope_state(t, .5, .01, .02)
        correction, rate = controller.advance(dt, envelope=blend[0])
        q, v, _ = gait.compute_state(t, envelope=blend)
        q[gait.steering_indices] += gait.steering_signs*correction
        v[gait.steering_indices] += gait.steering_signs*rate
        if not feedforward:
            v[:] = 0.
        if schedule.due('joint', step):
            targets.append(dict(timestamp_ns=schedule.timestamp_ns(step), **dict(zip([n+':target_rad' for n in names], q))))
            commands.append(dict(timestamp_ns=schedule.timestamp_ns(step), physics_step=2400+step,
                common_yaw_correction_rad=correction, rate_rad_s=rate,
                **dict(zip([n+':position_target_readback_rad' for n in names], q.astype(np.float32))),
                **dict(zip([n+':velocity_target_readback_rad_s' for n in names], v.astype(np.float32)))))
    record = {'samples': observations, 'source': GT_SOURCE, 'measurement_is_imu_or_vio': False, 'output': controller.snapshot()}
    route_record = ({'schema': TRACE_SCHEMA, 'parameters': motion['terrain_route'],
        'samples': route_samples, 'source': GT_SOURCE, 'measurement_is_imu_or_vio': False,
        'visual_obstacle_perception': False, 'complete': True,
        'completed_physics_steps': schedule.steps, 'expected_physics_steps': schedule.steps,
        'output': route.snapshot()} if route else None)
    def save():
        _csv(path/'control/heading_commands.csv', list(commands[0]), commands)
        _csv(path/'encoder/target.csv', list(targets[0]), targets)
        _json(path/'control/heading_observations.json', record)
        _json(path/'gait_metadata.json', {'heading_feedback': {'enabled': True, 'measurement_source': GT_SOURCE,
              'measurement_is_imu_or_vio': False, 'parameters': motion['heading_feedback']}})
        if locks:
            _json(path/'reference_locks.json', locks)
        if route:
            _json(path/'control/route_observations.json', route_record)
    save()
    return dict(path=path, meta=meta, config=config, model=model, schedule=schedule,
                commands=commands, targets=targets, record=record, locks=locks, save=save,
                route_record=route_record)


def test_geometry_triggered_route_replays_the_same_bounded_joint_commands(tmp_path):
    route = {'schema': 'terrain_route_v1', 'kind': 'rock_bypass', 'reference_heading_rad': 0.,
        'obstacle': {'id': 'source_rock_7', 'bounds_world_xy_m': [[.2, -.1], [.4, .1]]},
        'trigger_distance_m': .3, 'bypass_side': 'left', 'deflection_rad': .7,
        'side_clearance_m': .1, 'pass_margin_m': .05, 'min_trigger_time_s': .1}
    fixture = control_fixture(tmp_path, terrain_route=route)
    errors, statistics, _ = validate(fixture)
    assert not errors
    assert statistics['heading_feedback']['terrain_route']['phase'] == 'turn_away'
    assert any(row['reference_heading_rad'] == .7 for row in fixture['record']['samples'])
    assert statistics['heading_feedback']['max_correction_rad'] <= .04
    fixture['route_record']['samples'][20]['source_physics_step'] += 1
    fixture['save']()
    assert 'causal GT replay' in validate(fixture)[0][0]


def validate(fixture):
    return validate_ground_controls(*(fixture[key] for key in ('path', 'meta', 'config', 'model', 'schedule')))


@pytest.mark.parametrize('feedforward', [True, False])
@pytest.mark.parametrize('stages', [False, True])
def test_native_precision_causal_replay_and_actual_actuator_readback(tmp_path, stages, feedforward):
    fixture = control_fixture(tmp_path, stages=stages, feedforward=feedforward)
    errors, stats, locks = validate(fixture)
    assert not errors
    assert stats['heading_feedback']['passed']
    assert stats['heading_feedback']['observation_count'] == 50
    assert stats['heading_feedback']['physics_steps_replayed'] == 600
    assert stats['heading_feedback']['actuator_readback_count'] == 50
    assert len(locks) == int(stages)


@pytest.mark.parametrize('fault', ['future_step', 'stale_pose', 'missing_observation', 'filter_state',
    'wrong_reference', 'pretend_vio', 'pitch_target', 'yaw_target', 'position_readback',
    'velocity_readback', 'correction_rate', 'missing_command', 'final_state', 'wrong_mapping'])
def test_control_corruption_is_rejected(tmp_path, fault):
    fixture = control_fixture(tmp_path)
    sample = fixture['record']['samples'][20]
    if fault == 'future_step': sample['physics_step'] += 1
    elif fault == 'stale_pose': sample['head_pose_xyzw'] = fixture['record']['samples'][19]['head_pose_xyzw']
    elif fault == 'missing_observation': fixture['record']['samples'].pop()
    elif fault == 'filter_state': sample['filtered_error_rad'] += .01
    elif fault == 'wrong_reference': sample['reference_heading_rad'] += .1
    elif fault == 'pretend_vio': fixture['record']['source'] = 'vio_estimate'
    elif fault == 'pitch_target': fixture['targets'][20]['unusual_pitch:target_rad'] += .01
    elif fault == 'yaw_target': fixture['targets'][20]['unusual_yaw:target_rad'] *= -1
    elif fault == 'position_readback': fixture['commands'][20]['unusual_yaw:position_target_readback_rad'] += .001
    elif fault == 'velocity_readback': fixture['commands'][20]['unusual_pitch:velocity_target_readback_rad_s'] += .001
    elif fault == 'correction_rate': fixture['commands'][20]['rate_rad_s'] += .001
    elif fault == 'missing_command': fixture['commands'].pop(10)
    elif fault == 'final_state': fixture['record']['output']['integral_error_rad_s'] += .001
    elif fault == 'wrong_mapping': fixture['model']['joint_axis'][-1] = [0., 0., 1.]
    fixture['save']()
    errors, stats, _ = validate(fixture)
    assert errors and not stats['heading_feedback']['passed']


@pytest.mark.parametrize('fault', ['late_lock', 'fitted_direction', 'future_pose', 'inactive_turn'])
def test_stage_policy_cannot_use_final_or_future_heading(tmp_path, fault):
    fixture = control_fixture(tmp_path, stages=True)
    lock = fixture['locks']['second']
    if fault == 'late_lock': lock['time_s'] += .01
    elif fault == 'fitted_direction': lock['direction_world_xy'] = [1., 0.]
    elif fault == 'future_pose': lock['head_pose_xyzw'] = fixture['record']['samples'][-1]['head_pose_xyzw']
    else:
        next(row for row in fixture['record']['samples'] if row['stage_id'] == 'left')['active'] = True
    fixture['save']()
    assert validate(fixture)[0]


def test_feedback_disabled_keeps_old_archive_without_new_logs_valid(tmp_path):
    errors, stats, _ = validate_ground_controls(tmp_path, {}, {'motion': {}}, {}, None)
    assert not errors and stats['heading_feedback'] == {'enabled': False, 'passed': True, 'errors': []}


def test_forged_observation_and_physics_pose_still_fail_independent_gt_binding(tmp_path):
    fixture = control_fixture(tmp_path)
    physics_file = tmp_path/'imu0/physics_state.csv'
    with physics_file.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    # Position does not enter the controller, so replay alone would pass this
    # coordinated corruption. The separately recorded base GT must expose it.
    rows[240]['pose_px'] = .01
    fixture['record']['samples'][20]['head_pose_xyzw'][0] = .01
    _csv(physics_file, list(rows[0]), rows)
    fixture['save']()
    assert 'independently recorded base ground truth' in validate(fixture)[0][0]


def test_independent_feedback_yaw_targets_are_not_mistaken_for_static_references(tmp_path):
    a = control_fixture(tmp_path/'a', heading_sign=1.)
    b = control_fixture(tmp_path/'b', heading_sign=-1.)
    checks = [{'statistics': validate(fixture)[1]} for fixture in (a, b)]
    errors, stats = compare_target_references(a['targets'], b['targets'], a['config'], checks)
    assert not errors
    assert stats['maximum_absolute_error']['unusual_yaw:target_rad'] > 1e-4
    assert stats['maximum_absolute_error']['unusual_pitch:target_rad'] == 0.
    assert stats['physical_state_repeat_tolerances_changed'] is False
    # The same difference must still fail the old, disabled/open-loop policy.
    disabled = deepcopy(a['config'])
    disabled['motion']['heading_feedback']['enabled'] = False
    assert compare_target_references(a['targets'], b['targets'], disabled, checks)[0]
    checks[1]['statistics']['heading_feedback']['passed'] = False
    assert 'both complete independent' in compare_target_references(a['targets'], b['targets'], a['config'], checks)[0][0]


@pytest.mark.parametrize('joint,value', [('unusual_pitch', .001), ('unusual_yaw', .081)])
def test_feedback_comparison_keeps_pitch_exact_and_yaw_bounded(tmp_path, joint, value):
    fixture = control_fixture(tmp_path)
    other = deepcopy(fixture['targets'])
    other[20][joint+':target_rad'] += value
    check = {'statistics': validate(fixture)[1]}
    assert compare_target_references(fixture['targets'], other, fixture['config'], [check, check])[0]


def test_control_replay_runs_from_archived_sources_without_simulator_imports(tmp_path):
    from snake_vio.common.io import CODE
    fixture = control_fixture(tmp_path, stages=True)
    archived = tmp_path/'provenance/source/src'
    shutil.copytree(CODE/'src', archived, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    _json(tmp_path/'fixture.json', {key: fixture[key] for key in ('meta', 'config', 'model')})
    script = '''import json,sys
from pathlib import Path
from snake_vio.datasets.heading_validation import validate_ground_controls
from snake_vio.recording.schedule import Schedule
path=Path.cwd()
fixture=json.loads((path/'fixture.json').read_text())
schedule=Schedule(1200, {'joint':100,'gt':200}, .5, physics_dt_s=fixture['meta']['actual_physics_dt_s'])
errors,stats,locks=validate_ground_controls(path,fixture['meta'],fixture['config'],fixture['model'],schedule)
sources={name:module.__file__ for name,module in sys.modules.items() if name.startswith('snake_vio') and getattr(module,'__file__',None)}
sdk=[name for name in sys.modules if name.split('.')[0] in ('isaaclab','isaacsim','omni','warp','mujoco','mujoco_warp','pxr','torch')]
print(json.dumps({'errors':errors,'statistics':stats,'sources':sources,'sdk_modules':sdk}))
raise SystemExit(bool(errors or sdk))
'''
    child = subprocess.run([sys.executable, '-B', '-c', script], cwd=tmp_path,
                           env=dict(os.environ, PYTHONPATH=str(archived), PYTHONDONTWRITEBYTECODE='1'),
                           capture_output=True, text=True)
    assert child.returncode == 0, child.stdout+child.stderr
    receipt = json.loads(child.stdout)
    assert not receipt['sdk_modules']
    assert receipt['statistics']['heading_feedback']['passed']
    assert all(Path(value).is_relative_to(archived) for value in receipt['sources'].values())
