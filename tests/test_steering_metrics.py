"""Curve progression, declared steering sign and common-yaw safety checks."""
import copy

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from snake_vio.evaluation.gait import steering_metrics


def fixture(turn_sign=1, speed=.025, yaw_rate=.15):
    time = np.arange(1, 1201)/100
    yaw_names = ['joint_1_2', 'joint_5', 'joint_10', 'joint_15', 'joint_20', 'joint_25', 'joint_30']
    pitch_names = ['joint_4', 'joint_9', 'joint_14', 'joint_19', 'joint_24', 'joint_29', 'joint_34']
    # Deliberately interleave and reorder columns; group names, not array positions, define yaw.
    names = ['joint_34', *yaw_names[::-1], *pitch_names[:-1], 'joint_1_1']
    omega = turn_sign*yaw_rate
    heading = omega*time
    com = np.column_stack((speed/omega*np.sin(heading), speed/omega*(1-np.cos(heading)), np.full(len(time), .05)))
    pose = np.column_stack((com, Rotation.from_euler('z', heading[:, None]).as_quat()))
    q = np.zeros((len(time), len(names)))
    q[:, [names.index(name) for name in yaw_names]] = turn_sign*.04
    states = {'time_s': time, 'com_world_m': com, 'head_pose_xyzw': pose,
              'joint_position_rad': q.copy(), 'joint_target_rad': q.copy(),
              'joint_effort_nm': np.zeros_like(q), 'joint_velocity_rad_s': np.zeros_like(q),
              'max_penetration_m': np.full(len(time), .0001),
              'ground_contact_count': np.full(len(time), 2),
              'body_ground_normal_force_n': np.ones((len(time), 2)),
              'body_contact_slip_m_s': np.full((len(time), 2), .003),
              'external_applied_force_max': np.zeros(len(time)), 'solver_overflow': np.zeros(len(time))}
    motion = {'gait': {'frequency_hz': 1.}, 'envelope': {'rest_s': 1., 'ramp_s': 2.},
              'steering_goal': {'expected_turn_sign': turn_sign, 'yaw_bias_rad': turn_sign*.04,
                                'yaw_joint_names': yaw_names, 'pitch_joint_names': pitch_names}}
    thresholds = {'min_complete_cycles': 3, 'discard_initial_cycles': 1,
                  'min_forward_per_cycle_m': .003, 'min_positive_cycle_fraction': .9,
                  'min_expected_turn_per_cycle_deg': 1., 'min_correct_turn_cycle_fraction': .9,
                  'min_forward_to_path_ratio': .5, 'min_translation_per_turn_rad_m': .01,
                  'max_yaw_joint_error_rad': .01, 'max_yaw_joint_spread_rad': .01,
                  'min_yaw_same_sign_fraction': .99, 'max_joint_tracking_error_rad': .015,
                  'max_penetration_m': .002, 'max_joint_effort_nm': 20.,
                  'max_joint_velocity_rad_s': 10., 'min_ground_contact_fraction': .5,
                  'max_contact_slip_m_s': .05}
    return states, motion, thresholds, names


def evaluate(states, motion, thresholds, names, duration=12.):
    return steering_metrics(states, motion, duration, thresholds, joint_names=names)


@pytest.mark.parametrize('sign', [-1, 1])
def test_declared_left_and_right_curves_pass_with_named_joint_columns(sign):
    states, motion, thresholds, names = fixture(sign)
    result = evaluate(states, motion, thresholds, names)
    assert result['passed'], result['errors']
    assert result['steady_window_s'] == [4., 9.]
    assert result['complete_cycles'] == 5
    assert result['forward_per_cycle_mean_m'] == pytest.approx(.025, rel=1e-6)
    assert result['same_phase_heading_total_deg'] == pytest.approx(sign*np.rad2deg(.75))
    assert result['expected_signed_heading_total_deg'] > 0
    assert result['translation_per_turn_rad_m'] == pytest.approx(.025/.15, rel=.001)
    assert result['yaw_joint_mean_rad'] == pytest.approx([sign*.04]*7)
    assert result['load_weighted_contact_slip_m_s'] == pytest.approx(.003)


def test_expected_turn_sign_is_not_inferred_from_bias_or_measured_motion():
    states, motion, thresholds, names = fixture()
    motion['steering_goal']['expected_turn_sign'] = -1
    result = evaluate(states, motion, thresholds, names)
    assert not result['passed']
    assert 'Insufficient turning in the declared direction' in result['errors']
    # Bias may have the opposite sign to world turning on a verified robot.
    states['joint_position_rad'] *= -1
    states['joint_target_rad'] *= -1
    motion['steering_goal'].update(expected_turn_sign=1, yaw_bias_rad=-.04)
    assert evaluate(states, motion, thresholds, names)['passed']


def test_curve_metrics_are_invariant_to_initial_world_heading():
    states, motion, thresholds, names = fixture()
    reference = evaluate(states, motion, thresholds, names)
    rotation = Rotation.from_euler('z', 1.2)
    states['com_world_m'] = rotation.apply(states['com_world_m'])
    states['head_pose_xyzw'][:, 3:] = (rotation*Rotation.from_quat(states['head_pose_xyzw'][:, 3:])).as_quat()
    result = evaluate(states, motion, thresholds, names)
    assert result['passed'], result['errors']
    for key in ('body_forward_displacement_m', 'same_phase_heading_total_deg', 'forward_to_path_ratio'):
        assert result[key] == pytest.approx(reference[key])


def test_reference_and_evaluation_require_the_same_complete_yaw_group():
    states, motion, thresholds, names = fixture()
    signs = {name: 1 for name in motion['steering_goal']['yaw_joint_names']}
    signs['joint_1_2'] = -1
    motion['gait']['yaw_steering'] = {'joint_direction_sign': signs, 'angle_rad': .04}
    column = names.index('joint_1_2')
    states['joint_position_rad'][:, column] *= -1
    states['joint_target_rad'][:, column] *= -1
    assert evaluate(states, motion, thresholds, names)['passed']
    motion['steering_goal']['yaw_joint_names'].remove('joint_1_2')
    with pytest.raises(ValueError, match='complete commanded yaw group'):
        evaluate(states, motion, thresholds, names)


@pytest.mark.parametrize('fault', ['backwards', 'stationary_spin', 'tiny_circle', 'startup_only', 'periodic_wobble', 'no_sustained_turn'])
def test_motion_and_heading_alone_do_not_establish_curve_progress(fault):
    states, motion, thresholds, names = fixture()
    time = states['time_s']
    if fault == 'backwards':
        states['com_world_m'][:, :2] *= -1
    elif fault == 'stationary_spin':
        states['com_world_m'][:, :2] = 0.
    elif fault == 'tiny_circle':
        states['com_world_m'][:, :2] *= .006
        thresholds['min_forward_per_cycle_m'] = .00001
    elif fault == 'startup_only':
        states['com_world_m'][time >= 3, :2] = states['com_world_m'][np.searchsorted(time, 3), :2]
    elif fault == 'periodic_wobble':
        # Body-forward integration can be positive on this closed loop; its cycle chord is zero.
        angle = 2*np.pi*time
        states['com_world_m'][:, :2] = .01*np.column_stack((np.sin(angle), -np.cos(angle)))
        states['head_pose_xyzw'][:, 3:] = Rotation.from_euler('z', angle[:, None]).as_quat()
        thresholds['min_translation_per_turn_rad_m'] = 1e-8
    else:
        states['head_pose_xyzw'][:, 3:] = Rotation.from_euler('z', (.2*np.sin(2*np.pi*time))[:, None]).as_quat()
    result = evaluate(states, motion, thresholds, names)
    assert not result['passed'], fault
    if fault == 'tiny_circle':
        assert any('in-place rotation' in error for error in result['errors'])
    if fault == 'periodic_wobble':
        assert result['forward_per_cycle_mean_m'] > .05
        assert result['positive_cycle_fraction'] == 0.


def test_same_phase_heading_ignores_periodic_head_wobble_and_unwraps():
    states, motion, thresholds, names = fixture(yaw_rate=.5)
    angle = .5*states['time_s']+.3*np.sin(2*np.pi*states['time_s'])
    states['head_pose_xyzw'][:, 3:] = Rotation.from_euler('z', angle[:, None]).as_quat()
    result = evaluate(states, motion, thresholds, names)
    assert result['passed'], result['errors']
    assert result['same_phase_heading_change_deg'] == pytest.approx([np.rad2deg(.5)]*5)
    assert result['same_phase_heading_total_deg'] == pytest.approx(np.rad2deg(2.5))


def test_declared_large_turn_stage_requires_its_total_angle():
    states, motion, thresholds, names = fixture(yaw_rate=.15)
    thresholds['min_expected_signed_heading_deg'] = 60.
    result = evaluate(states, motion, thresholds, names)
    assert not result['passed']
    assert 'Cumulative heading change is below the predeclared turn-stage goal' in result['errors']
    states['head_pose_xyzw'][:, 3:] = Rotation.from_euler('z', (.25*states['time_s'])[:, None]).as_quat()
    result = evaluate(states, motion, thresholds, names)
    assert result['passed'], result['errors']


@pytest.mark.parametrize('fault', ['wrong_joint_sign', 'unequal_angles', 'unequal_targets', 'slip', 'penetration', 'effort', 'velocity', 'airborne', 'external_force', 'overflow', 'vertical_head', 'nonfinite'])
def test_joint_contact_and_safety_faults_fail(fault):
    states, motion, thresholds, names = fixture()
    index = names.index('joint_1_2')
    if fault == 'wrong_joint_sign':
        states['joint_position_rad'][:, index] *= -1
    elif fault == 'unequal_angles':
        states['joint_position_rad'][:, index] += .012
    elif fault == 'unequal_targets':
        states['joint_target_rad'][:, index] += .001
    elif fault == 'slip':
        states['body_contact_slip_m_s'][:] = .06
    elif fault == 'penetration':
        states['max_penetration_m'][0] = .003
    elif fault == 'effort':
        states['joint_effort_nm'][0, index] = 21.
    elif fault == 'velocity':
        states['joint_velocity_rad_s'][0, index] = -11.
    elif fault == 'airborne':
        states['ground_contact_count'][:] = 0
    elif fault == 'external_force':
        states['external_applied_force_max'][0] = .01
    elif fault == 'overflow':
        states['solver_overflow'][0] = 1
    elif fault == 'vertical_head':
        states['head_pose_xyzw'][:, 3:] = Rotation.from_euler('y', np.full((len(states['time_s']), 1), np.pi/2)).as_quat()
    else:
        states['com_world_m'][0, 0] = np.nan
    assert not evaluate(states, motion, thresholds, names)['passed'], fault


def test_missing_required_safety_evidence_cannot_pass():
    states, motion, thresholds, names = fixture()
    del states['max_penetration_m']
    result = evaluate(states, motion, thresholds, names)
    assert not result['passed']
    assert 'Missing safety evidence: max_penetration_m' in result['errors']


def test_short_recording_and_invalid_group_declarations_are_rejected():
    states, motion, thresholds, names = fixture()
    assert not evaluate(states, motion, thresholds, names, duration=8.)['passed']
    bad = copy.deepcopy(motion)
    bad['steering_goal']['pitch_joint_names'].append('joint_1_2')
    with pytest.raises(ValueError, match='disjoint'):
        evaluate(states, bad, thresholds, names)
    bad = copy.deepcopy(motion)
    bad['steering_goal']['yaw_joint_names'].append('unknown_joint')
    with pytest.raises(ValueError, match='yaw joint names'):
        evaluate(states, bad, thresholds, names)
    bad = copy.deepcopy(motion)
    bad['steering_goal']['expected_turn_sign'] = 0
    with pytest.raises(ValueError, match='expected_turn_sign'):
        evaluate(states, bad, thresholds, names)
