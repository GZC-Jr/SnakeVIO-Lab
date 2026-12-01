"""Reject turning, reverse motion, startup impulses and periodic COM wobble."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from snake_vio.common.io import CODE, load_sequence
from snake_vio.evaluation.gait import locomotion_metrics, contact_observations
from snake_vio.motion.gait import gait_from_config


def fixture():
    config = load_sequence(CODE/'configs/sequences/pitch_advance.yaml')
    config['duration_s'] = 20
    time = np.arange(1, 2001)/100
    pose = np.zeros((len(time), 7)); pose[:, 6] = 1.
    com = np.zeros((len(time), 3)); com[:, 0] = .01*time
    states = {'time_s': time, 'com_world_m': com, 'head_pose_xyzw': pose,
              'max_penetration_m': np.zeros(len(time))}
    return states, config


def metrics(states, config):
    return locomotion_metrics(states, config['motion'], config['duration_s'], config['locomotion_validation'])


def test_forward_cycles_and_boundary_interpolation():
    states, c = fixture()
    result = metrics(states, c)
    assert result['passed']
    assert result['complete_cycles'] == 6
    assert result['forward_per_cycle_mean_m'] == pytest.approx(.02)
    assert result['steady_window_s'] == [5., 17.]


@pytest.mark.parametrize('fault', ['reverse', 'lateral', 'wobble', 'startup', 'turning', 'penetration'])
def test_net_motion_does_not_replace_sustained_progress(fault):
    states, c = fixture(); time = states['time_s']
    if fault == 'reverse': states['com_world_m'][:, 0] *= -1
    if fault == 'lateral': states['com_world_m'][:, 1] = .02*time
    if fault == 'wobble': states['com_world_m'][:, 0] = .03*np.sin(np.pi*time)
    if fault == 'startup': states['com_world_m'][:, 0] = .05*np.minimum(time, 2.)
    if fault == 'turning': states['head_pose_xyzw'][:, 3:] = Rotation.from_euler('z', (.4*time)[:, None]).as_quat()
    if fault == 'penetration': states['max_penetration_m'][3] = .004
    assert not metrics(states, c)['passed']


def test_short_cruise_cannot_pass():
    states, c = fixture(); c['duration_s'] = 8
    assert metrics(states, c)['errors'] == ['Insufficient complete steady-state cycles']


def test_spatial_phase_changes_on_both_axes_when_wave_number_changes():
    c = load_sequence(CODE/'configs/sequences/pitch_advance.yaml')
    before = gait_from_config(c['motion'])
    c['motion']['gait']['wave_number_rad_per_m'] += 3.
    after = gait_from_config(c['motion'])
    for name in ('joint_4', 'joint_5', 'joint_34'):
        i = before.joint_names.index(name)
        assert after.phase[i]-before.phase[i] == pytest.approx(-3*before.cfg.body_coordinate_m[name])


def test_ambiguous_phase_configuration_is_rejected():
    c = load_sequence(CODE/'configs/sequences/pitch_advance.yaml')
    c['motion']['gait']['phase_rad']['joint_4'] = 0.
    c['motion']['gait']['phase_offset_rad']['joint_4'] = 0.
    with pytest.raises(ValueError, match='either'):
        gait_from_config(c['motion'])


def test_straight_pitch_reference_has_no_yaw_excitation():
    _, c = fixture(); gait = gait_from_config(c['motion'])
    yaw = list(c['motion']['gait']['yaw_steering']['joint_direction_sign'])
    for time in np.linspace(0, 2, 20):
        target = gait.compute_position_targets(time)
        assert np.array_equal(target[[gait.joint_names.index(n) for n in yaw]], np.zeros(7))


def test_contact_slip_uses_material_point_velocity_and_ignores_airborne_contacts():
    # A rolling point is stationary even though the COM translates.
    load, slip = contact_observations(np.array([-1, 0]), np.array([[0,1],[0,1]]),
        [-.0001, .001], np.array([[2.,0,0,0,0,0],[100.,0,0,0,0,0]]),
        np.array([[0.,0,0],[0.,0,0]]), np.array([[0.,0,1.]]),
        np.array([[1.,0,0,0,1.,0]]))
    assert load == pytest.approx([2.])
    assert slip == pytest.approx([0.])
