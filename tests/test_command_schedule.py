"""Predeclared segment references, causal locks and terminal-motion rejection."""
import copy

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from snake_vio.evaluation.gait import command_schedule_metrics


def schedule_fixture():
    time = np.arange(1, 6001)/100
    names = ['joint_7', 'joint_4', 'joint_1', 'joint_12', 'joint_3', 'joint_2',
             'joint_13', 'joint_5', 'joint_6', 'joint_8', 'joint_9', 'joint_10', 'joint_11']
    yaw_names = [f'joint_{i}' for i in range(2, 13, 2)]
    signs = {name: -1 for name in yaw_names}
    stages = [
        {'id': 'straight1', 'type': 'straight', 'start_s': 0., 'end_s': 14.,
         'analysis_window_s': [5., 13.], 'reference': {'rule': 'world_fixed', 'direction_world_xy': [1., 0.]}},
        {'id': 'left', 'type': 'left', 'start_s': 14., 'end_s': 28.,
         'analysis_window_s': [16., 26.], 'reference': {'rule': 'body_forward'}, 'yaw_bias_rad': -.05},
        {'id': 'straight2', 'type': 'straight', 'start_s': 28., 'end_s': 42.,
         'analysis_window_s': [30., 40.], 'reference': {'rule': 'stage_start_head_x'}},
        {'id': 'right', 'type': 'right', 'start_s': 42., 'end_s': 56.,
         'analysis_window_s': [44., 54.], 'reference': {'rule': 'body_forward'}, 'yaw_bias_rad': .05},
        {'id': 'stop', 'type': 'stop', 'start_s': 56., 'end_s': 60.,
         'analysis_window_s': [59., 60.], 'reference': {'rule': 'stop_window_start_head_x'}},
    ]
    speed, turn_rate = .02, .05
    points = np.zeros((len(time), 3)); points[:, 2] = .05
    angles = np.zeros(len(time))
    origin, angle = np.zeros(2), 0.
    q = np.zeros((len(time), len(names)))
    for stage in stages:
        selected = (time >= stage['start_s']) & (time <= stage['end_s'])
        local = time[selected]-stage['start_s']
        rate = {'left': turn_rate, 'right': -turn_rate}.get(stage['type'], 0.)
        stage_speed = 0. if stage['type'] == 'stop' else speed
        if rate:
            displacement = stage_speed/rate*np.column_stack((
                np.sin(angle+rate*local)-np.sin(angle),
                -np.cos(angle+rate*local)+np.cos(angle)))
        else:
            displacement = stage_speed*local[:, None]*np.array([np.cos(angle), np.sin(angle)])
        points[selected, :2] = origin+displacement
        angles[selected] = angle+rate*local
        for name in yaw_names:
            q[selected, names.index(name)] = -stage.get('yaw_bias_rad', 0.)
        origin += displacement[-1]
        angle += rate*(stage['end_s']-stage['start_s'])
    pose = np.column_stack((points, Rotation.from_euler('z', angles[:, None]).as_quat()))
    states = {'time_s': time, 'com_world_m': points, 'head_pose_xyzw': pose,
              'joint_position_rad': q.copy(), 'joint_target_rad': q.copy(),
              'joint_effort_nm': np.zeros_like(q), 'joint_velocity_rad_s': np.zeros_like(q),
              'max_penetration_m': np.full(len(time), .0001), 'ground_contact_count': np.full(len(time), 2),
              'body_ground_normal_force_n': np.ones((len(time), 2)),
              'body_contact_slip_m_s': np.full((len(time), 2), .003),
              'external_applied_force_max': np.zeros(len(time)), 'solver_overflow': np.zeros(len(time))}
    motion = {'gait': {'frequency_hz': .5, 'yaw_steering': {'joint_direction_sign': signs,
               'keyframes': [{'time_s': s, 'angle_rad': a} for s, a in
                             [(0., 0.), (14., 0.), (16., -.05), (26., -.05), (28., 0.),
                              (42., 0.), (44., .05), (54., .05), (56., 0.), (60., 0.)]]}},
              'envelope': {'rest_s': 1., 'ramp_s': 2.}, 'command_schedule': stages}
    thresholds = {
        'min_duration_s': 60.,
        'straight': {'min_complete_cycles': 3, 'discard_initial_cycles': 1,
                     'min_forward_per_cycle_m': .003, 'min_positive_cycle_fraction': .9,
                     'max_lateral_to_forward_ratio': .25, 'max_heading_drift_deg': 15.,
                     'max_heading_change_per_cycle_deg': 5., 'max_penetration_m': .002},
        'turn': {'min_complete_cycles': 3, 'discard_initial_cycles': 1,
                 'min_forward_per_cycle_m': .003, 'min_positive_cycle_fraction': .9,
                 'min_expected_turn_per_cycle_deg': .3, 'min_correct_turn_cycle_fraction': .9,
                 'min_forward_to_path_ratio': .4, 'min_translation_per_turn_rad_m': .05,
                 'max_yaw_joint_error_rad': .015, 'max_yaw_joint_spread_rad': .02,
                 'min_yaw_same_sign_fraction': .9, 'max_joint_tracking_error_rad': .015,
                 'max_penetration_m': .002, 'max_joint_effort_nm': 1.0001,
                 'max_joint_velocity_rad_s': 4., 'min_ground_contact_fraction': .8,
                 'max_contact_slip_m_s': .1},
        'stop': {'max_com_speed_m_s': .002, 'max_heading_drift_deg': .5,
                 'max_heading_rate_deg_s': 1., 'min_ground_contact_fraction': .8,
                 'max_joint_tracking_error_rad': .015}}
    tick = 1/1200
    locked_heading = turn_rate*(14-tick)
    locks = {'straight2': {'source': 'runtime_stage_start_head_x', 'locked_before_control': True,
                          'time_s': 28-tick, 'physics_dt_s': tick,
                          'direction_world_xy': [np.cos(locked_heading), np.sin(locked_heading)]}}
    return states, motion, thresholds, names, locks


def evaluate(states, motion, thresholds, names, locks, duration=60.):
    return command_schedule_metrics(states, motion, duration, thresholds,
                                    joint_names=names, reference_locks=locks)


def test_full_schedule_uses_explicit_windows_original_gates_and_causal_reference():
    data = schedule_fixture()
    states, motion, thresholds, names, locks = data
    before = copy.deepcopy(motion)
    result = evaluate(*data)
    assert result['passed'], result['errors']
    assert motion == before
    assert [s['type'] for s in result['stages']] == ['straight', 'left', 'straight', 'right', 'stop']
    assert [s['metrics']['complete_cycles'] for s in result['stages'][:-1]] == [4, 5, 5, 5]
    assert result['stages'][0]['metrics']['steady_window_s'] == [5., 13.]
    assert result['stages'][1]['metrics']['steady_window_s'] == [16., 26.]
    assert result['stages'][1]['metrics']['cycles'][0]['start_s'] == 16.
    assert result['stages'][2]['reference']['direction_world_xy'] == pytest.approx(locks['straight2']['direction_world_xy'])
    assert result['stages'][2]['metrics']['forward_displacement_m'] == pytest.approx(.2, rel=1e-6)
    assert result['stages'][1]['metrics']['same_phase_heading_total_deg'] == pytest.approx(np.rad2deg(.5))
    assert result['stages'][3]['metrics']['same_phase_heading_total_deg'] == pytest.approx(-np.rad2deg(.5))
    assert result['stages'][4]['metrics']['com_speed_max_m_s'] == pytest.approx(0.)
    assert result['stages'][4]['metrics']['analysis_window_s'] == [59., 60.]
    # A left arc need not satisfy fixed-world straight-line lateral gates.
    assert result['stages'][1]['metrics']['acceptance_thresholds'] == thresholds['turn']


@pytest.mark.parametrize('fault', ['missing', 'late', 'fitted_direction', 'not_causal', 'missing_tick'])
def test_posthoc_or_missing_stage_start_locks_cannot_pass(fault):
    states, motion, thresholds, names, locks = schedule_fixture()
    lock = locks['straight2']
    if fault == 'missing':
        locks.clear()
    elif fault == 'late':
        lock['time_s'] = 35.
    elif fault == 'fitted_direction':
        lock['direction_world_xy'] = [1., 0.]
    elif fault == 'not_causal':
        lock['locked_before_control'] = False
    else:
        del lock['physics_dt_s']
    result = evaluate(states, motion, thresholds, names, locks)
    assert not result['passed']
    assert not result['stages'][2]['passed']


def test_first_straight_cannot_fit_its_direction_to_a_rotated_path():
    states, motion, thresholds, names, locks = schedule_fixture()
    motion['command_schedule'][0]['reference']['direction_world_xy'] = [0., 1.]
    with pytest.raises(ValueError, match='fixed world .X'):
        evaluate(states, motion, thresholds, names, locks)


def test_straight2_is_checked_against_the_locked_heading_not_the_future_path():
    states, motion, thresholds, names, locks = schedule_fixture()
    ix = (states['time_s'] >= 28) & (states['time_s'] <= 42)
    # Head remains on the locked direction while the COM moves sideways.
    states['com_world_m'][ix, :2] += (states['time_s'][ix]-28)[:, None]*[0., .04]
    result = evaluate(states, motion, thresholds, names, locks)
    assert not result['stages'][2]['passed']
    assert any('lateral displacement' in error for error in result['stages'][2]['errors'])


@pytest.mark.parametrize('fault', ['periodic_translation', 'periodic_heading', 'airborne', 'tracking', 'effort_before_window'])
def test_stop_rejects_actual_motion_and_safety_faults_even_with_zero_net_motion(fault):
    states, motion, thresholds, names, locks = schedule_fixture()
    time = states['time_s']; ix = time >= 59
    phase = 2*np.pi*(time[ix]-59)
    if fault == 'periodic_translation':
        states['com_world_m'][ix, 0] += .01*np.sin(phase)
    elif fault == 'periodic_heading':
        states['head_pose_xyzw'][ix, 3:] = Rotation.from_euler('z', (.05*np.sin(phase))[:, None]).as_quat()
    elif fault == 'airborne':
        states['ground_contact_count'][ix] = 0
    elif fault == 'tracking':
        states['joint_position_rad'][ix, 0] += .02
    else:
        states['joint_effort_nm'][np.argmin(abs(time-57)), 0] = 1.1
    result = evaluate(states, motion, thresholds, names, locks)
    assert not result['stages'][-1]['passed'], fault
    if fault == 'periodic_translation':
        assert result['stages'][-1]['metrics']['com_net_xy_displacement_m'] < 1e-10
        assert result['stages'][-1]['metrics']['com_speed_max_m_s'] > .05
    if fault == 'periodic_heading':
        assert abs(result['stages'][-1]['metrics']['heading_drift_deg']) < 1e-10
        assert result['stages'][-1]['metrics']['heading_excursion_max_deg'] > 2.


@pytest.mark.parametrize('fault', ['wrong_turn', 'turn_target', 'turn_effort_transition', 'missing_slip', 'missing_external_force'])
def test_turn_and_full_stage_safety_are_not_replaced_by_straight_metrics(fault):
    states, motion, thresholds, names, locks = schedule_fixture()
    time = states['time_s']; ix = (time >= 14) & (time < 28)
    if fault == 'wrong_turn':
        states['head_pose_xyzw'][ix, 3:] = Rotation.from_euler('z', (-.05*(time[ix]-14))[:, None]).as_quat()
    elif fault == 'turn_target':
        states['joint_target_rad'][ix, names.index('joint_2')] = -.05
    elif fault == 'turn_effort_transition':
        states['joint_effort_nm'][np.argmin(abs(time-14.5)), 0] = 1.1
    elif fault == 'missing_slip':
        del states['body_contact_slip_m_s']
    else:
        del states['external_applied_force_max']
    result = evaluate(states, motion, thresholds, names, locks)
    assert not result['passed'], fault
    if fault != 'missing_external_force':
        assert not result['stages'][1]['passed']


@pytest.mark.parametrize('fault', ['overlap', 'order', 'stop_window', 'missing_safety', 'missing_straight_gate', 'inconsistent_keyframes'])
def test_invalid_declarations_are_rejected_before_evaluation(fault):
    states, motion, thresholds, names, locks = schedule_fixture()
    if fault == 'overlap':
        motion['command_schedule'][1]['start_s'] = 13.
    elif fault == 'order':
        motion['command_schedule'][1]['type'] = 'right'
    elif fault == 'stop_window':
        motion['command_schedule'][-1]['analysis_window_s'] = [58., 60.]
    elif fault == 'missing_safety':
        del thresholds['turn']['max_joint_effort_nm']
    elif fault == 'missing_straight_gate':
        del thresholds['straight']['max_heading_drift_deg']
    else:
        motion['gait']['yaw_steering']['keyframes'][2]['angle_rad'] = .05
    with pytest.raises(ValueError):
        evaluate(states, motion, thresholds, names, locks)


def test_float32_physics_tick_accumulation_does_not_drop_final_state():
    states, motion, thresholds, names, locks = schedule_fixture()
    states['time_s'] *= float(np.float32(1/1200))/(1/1200)
    result = evaluate(states, motion, thresholds, names, locks)
    assert result['passed'], result['errors']


def test_short_and_truncated_records_cannot_be_reported_as_full_schedule():
    states, motion, thresholds, names, locks = schedule_fixture()
    states = {key: value[:-50] for key, value in states.items()}
    result = evaluate(states, motion, thresholds, names, locks)
    assert not result['passed']
    assert any('does not reach' in error for error in result['errors'])
    assert not result['stages'][-1]['passed']


def test_nonfinite_state_fails_before_rotation_or_reference_inference():
    states, motion, thresholds, names, locks = schedule_fixture()
    states['head_pose_xyzw'][0, 3] = np.nan
    result = evaluate(states, motion, thresholds, names, locks)
    assert not result['passed']
    assert 'Nonfinite measured state' in result['errors']
