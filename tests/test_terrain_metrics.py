"""Terrain progress must not credit elevation, side-slip or cyclic sway."""
import numpy as np
import pytest

from snake_vio.evaluation.terrain import TERRAIN_STATE_FIELDS, terrain_locomotion_metrics


def fixture(duration=14., speed=.01):
    time = np.arange(1, int(duration*100)+1)/100
    n = len(time)
    com = np.column_stack((speed*time, np.zeros(n), .1+.002*time))
    pose = np.column_stack((com, np.tile([0., 0., 0., 1.], (n, 1))))
    ones = np.ones(n)
    states = dict(time_s=time, com_world_m=com, head_pose_xyzw=pose,
        body_pose_xyzw=pose[:, None, :], joint_position_rad=np.zeros((n, 1)),
        joint_target_rad=np.zeros((n, 1)), joint_velocity_rad_s=np.full((n, 1), .5),
        joint_effort_nm=np.full((n, 1), .2), max_penetration_m=np.zeros(n),
        external_applied_force_max=np.zeros(n), solver_overflow=np.zeros(n),
        ground_contact_count=ones.copy(), ground_normal_force_n=ones.copy(),
        body_ground_normal_force_n=ones[:, None].copy(), body_contact_slip_m_s=np.full((n, 1), .01))
    for key in TERRAIN_STATE_FIELDS:
        states[key] = np.zeros(n)
    states.update(terrain_support_contact_count=ones.copy(), body_support_normal_force_n=ones[:, None].copy(),
        body_support_slip_m_s=np.full((n, 1), .01), body_support_vertical_force_n=ones[:, None].copy(),
        support_normal_world=np.tile([-.2, 0., 1.]/np.linalg.norm([-.2, 0., 1.]), (n, 1)),
        support_center_of_pressure_world_m=com.copy(), support_polygon_valid=np.zeros(n, dtype=bool),
        support_contact_normal_angle_max_deg=np.full(n, 11.3), terrain_body_pose_xyzw=pose[:, None, :],
        terrain_body_velocity_world=np.tile([speed, 0., .002, 0., 0., 0.], (n, 1, 1)))
    motion = {'gait': {'frequency_hz': .5}, 'locomotion_goal': {'direction_world_xy': [1., 0.]}}
    terrain = dict(protocol_id='terrain_contact_v1', direction_world_xy=[1, 0], min_support_normal_world_z=.5,
        common_window_s=[5, 57], screen_window_s=[5, 11], nonplanar_normal_min_angle_deg=1.,
        min_nonplanar_support_fraction=.01, safety=dict(max_joint_tracking_error_rad=.015,
        max_penetration_m=.002, max_joint_effort_nm=1.0001, max_joint_velocity_rad_s=4.,
        min_ground_contact_fraction=.8, max_contact_slip_m_s=.1))
    locomotion = dict(min_complete_cycles=3, discard_initial_cycles=1, min_forward_per_cycle_m=.003,
        min_positive_cycle_fraction=.9, max_lateral_to_forward_ratio=.25,
        max_heading_drift_deg=15., max_heading_change_per_cycle_deg=5., max_penetration_m=.002)
    return states, motion, duration, terrain, locomotion


def evaluate(item):
    states, motion, duration, terrain, locomotion = item
    return terrain_locomotion_metrics(states, motion, duration, terrain, locomotion_thresholds=locomotion)


def test_route_progress_3d_distance_and_positive_work_are_separate():
    result = evaluate(fixture())
    assert result['passed'], result['errors']
    motion = result['motion']
    assert motion['route_progress_m'] == pytest.approx(.06)
    assert motion['com_path_3d_m'] > motion['route_progress_m']
    assert motion['forward_per_cycle_mean_m'] == pytest.approx(.02)
    assert motion['positive_joint_work_proxy_j'] == pytest.approx(.6)
    assert motion['positive_joint_work_per_route_m_j_m'] == pytest.approx(10.)
    assert motion['local_tangent_heading_abs_max_deg'] == pytest.approx(0.)


@pytest.mark.parametrize('fault', ['elevation', 'side_slip', 'cyclic_sway', 'reverse'])
def test_3d_motion_does_not_replace_sustained_route_progress(fault):
    item = fixture(); states = item[0]; time = states['time_s']
    if fault == 'elevation':
        states['com_world_m'][:, 0] = 0
        states['com_world_m'][:, 2] = time*.5
    elif fault == 'side_slip':
        states['com_world_m'][:, 1] = time*.1
    elif fault == 'cyclic_sway':
        states['com_world_m'][:, 0] = np.sin(np.pi*time)
    else:
        states['com_world_m'][:, 0] *= -1
    assert not evaluate(item)['passed']


@pytest.mark.parametrize('key,value', [('joint_effort_nm', 1.001), ('joint_velocity_rad_s', 4.01),
    ('max_penetration_m', .00201), ('joint_position_rad', .01501),
    ('terrain_diagnostic_contact_count', 1), ('terrain_unknown_contact_count', 1)])
def test_full_record_safety_cannot_be_hidden_by_analysis_window(key, value):
    item = fixture(); item[0][key][0] = value
    assert not evaluate(item)['passed']


def test_support_slip_and_contact_fraction_keep_original_limits():
    item = fixture()
    for key in ('body_support_slip_m_s', 'body_contact_slip_m_s'):
        item[0][key][:] = .10001
    assert not evaluate(item)['passed']
    item = fixture()
    for key in ('terrain_support_contact_count', 'ground_contact_count'):
        item[0][key][::3] = 0
    assert not evaluate(item)['passed']


def test_posthoc_relaxation_of_safety_and_progress_is_rejected():
    item = fixture(); item[3]['safety']['max_penetration_m'] = .0021
    with pytest.raises(ValueError, match='retain'):
        evaluate(item)
    item = fixture(); item[4]['min_forward_per_cycle_m'] = .002
    with pytest.raises(ValueError, match='retain'):
        evaluate(item)


def test_flat_contact_does_not_meet_declared_nonplanar_contact_requirement():
    item = fixture(); item[0]['support_contact_normal_angle_max_deg'][:] = 0
    result = evaluate(item)
    assert not result['passed']
    assert any('nonplanar' in error for error in result['errors'])


def test_endurance_reports_late_work_per_progress_and_rejects_late_stall():
    item = fixture(duration=120.)
    states = item[0]; time = states['time_s']
    states['com_world_m'][:, 0] = .01*np.minimum(time, 57.)+.005*np.maximum(time-57., 0.)
    result = evaluate(item)
    assert result['passed']
    assert result['endurance_comparison']['forward_per_cycle_mean_m']['late_over_early'] == pytest.approx(.5)
    assert result['endurance_comparison']['positive_joint_work_per_route_m_j_m']['late_over_early'] == pytest.approx(2.)
    states['com_world_m'][:, 0] = .01*np.minimum(time, 57.)
    assert not evaluate(item)['passed']


def test_short_hold_is_only_a_placement_safety_diagnostic():
    states, motion, _, terrain, locomotion = fixture(duration=4.)
    states['com_world_m'][:] = states['com_world_m'][0]
    result = terrain_locomotion_metrics(states, motion, 4., terrain, locomotion_thresholds=locomotion, control='hold')
    assert result['passed']
    assert result['scope'] == 'static_placement_hold_diagnostic_only'
    assert result['motion_acceptance'] is False
