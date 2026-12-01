"""Reference adaptation: spatial phase, real-name mapping and contact evidence."""
import numpy as np
import pytest

from snake_vio.common.io import CODE, load_sequence
from snake_vio.motion.gait import SnakeGaitConfig, SnakeGaitReference, gait_from_config
from snake_vio.motion.targets import target_state
from snake_vio.simulation.newton_gait import gait_statistics
from snake_vio.recording.writer import Recorder


def config():
    return SnakeGaitConfig(amplitude_rad={'front': .2, 'back': .3},
        neutral_position_rad={'front': .01, 'back': -.02}, frequency_hz=.5,
        body_coordinate_m={'front': .1, 'back': .25}, wave_number_rad_per_m=4.,
        initial_phase_rad=.2, direction_sign={'back': -1})


def test_metric_phase_explicit_override_and_shuffled_articulation():
    cfg = config()
    cfg.phase_rad = {'front': .7}
    gait = SnakeGaitReference(['back','front'], cfg)
    assert gait.resolve_joint_indices(['unused','front','back']) == [2,1]
    assert gait.phase == pytest.approx([-.8,.7])
    t = .35
    assert gait.compute_position_targets(t) == pytest.approx([
        -.02-.3*np.sin(np.pi*t-.8), .01+.2*np.sin(np.pi*t+.7)])
    # Calling another time cannot alter a previously sampled phase (pause/replay).
    before = gait.compute_position_targets(t)
    gait.compute_position_targets(9.)
    assert np.array_equal(before, gait.compute_position_targets(t))


def test_disabled_joint_and_saturated_reference_have_zero_velocity():
    cfg = config()
    cfg.enabled = {'back': False}
    cfg.phase_rad = {'front': np.pi/2}
    cfg.soft_limits_rad = {'front': [-.05,.05]}
    q, v, a = SnakeGaitReference(['front','back'], cfg).compute_state(0.)
    assert q == pytest.approx([.05,-.02])
    assert np.array_equal(v, [0.,0.]) and np.array_equal(a, [0.,0.])


@pytest.mark.parametrize('time_s', [-1.,np.nan,np.inf])
def test_nonphysical_time_rejected(time_s):
    with pytest.raises(ValueError, match='time'):
        SnakeGaitReference(['front','back'], config()).compute_state(time_s)


@pytest.mark.parametrize('bad', ['missing_coordinate','unknown_phase','nan_frequency','bad_axis','bad_limits'])
def test_invalid_mappings_fail_before_simulation(bad):
    cfg = config()
    if bad == 'missing_coordinate': cfg.body_coordinate_m = {'front': .1}
    if bad == 'unknown_phase': cfg.phase_rad = {'invented': .2}
    if bad == 'nan_frequency': cfg.frequency_hz = np.nan
    if bad == 'bad_axis': cfg.direction_sign = {'front': 0}
    if bad == 'bad_limits': cfg.soft_limits_rad = {'front': [.1,-.1]}
    with pytest.raises(ValueError): SnakeGaitReference(['front','back'], cfg)


def test_ground_recipe_analytic_derivatives_and_runtime_order():
    c = load_sequence(CODE/'configs/sequences/pitch_advance.yaml')
    gait = gait_from_config(c['motion'])
    names = ['unselected']+gait.joint_names[::-1]
    limits = {name: [-.436,.436] for name in names}
    for t in (.5,1.5,2.5,4.,11.5,12.5,13.5):
        h = 1e-5
        q, v, a = target_state(c['motion'], names, t, limits, c['duration_s'])
        qm, vm, _ = target_state(c['motion'], names, t-h, limits, c['duration_s'])
        qp, vp, _ = target_state(c['motion'], names, t+h, limits, c['duration_s'])
        assert (q[0],v[0],a[0]) == (0.,0.,0.)
        assert np.max(np.abs((qp-qm)/(2*h)-v)) < 1e-8
        assert np.max(np.abs((vp-vm)/(2*h)-a)) < 1e-8
    with pytest.raises(ValueError, match='missing'):
        gait.resolve_joint_indices(names[2:])


def measured_fixture():
    c = load_sequence(CODE/'configs/sequences/pitch_advance.yaml')
    c['duration_s'] = 20
    c['gait_control'] = 'wave'
    n = 101
    com = np.zeros((n,3)); com[:,0] = np.linspace(0,.2,n)
    states = {'time_s':np.linspace(0,20,n), 'com_world_m':com,
        'joint_position_rad':np.zeros((n,15)), 'joint_target_rad':np.zeros((n,15)),
        'ground_contact_count':np.full(n,3), 'ground_normal_force_n':np.full(n,20.),
        'external_applied_force_max':np.zeros(n), 'solver_overflow':np.zeros(n),
        'max_penetration_m':np.zeros(n),
        'head_pose_xyzw':np.tile([0,0,.05,0,0,0,1.],(n,1))}
    return states, {'fixed_base':False, 'actual_public_dof_limits':[[-.436,.436]]*15}, c


def test_in_place_motion_cannot_pass_as_locomotion():
    states, model, c = measured_fixture()
    assert gait_statistics(states, model, c)['passed']
    states['com_world_m'][:,0] = .02*np.sin(np.linspace(0,2*np.pi,101))
    result = gait_statistics(states, model, c)
    assert result['com_path_xy_m'] > .05
    assert not result['passed'] and 'No sufficient self-propelled COM displacement' in result['errors']


@pytest.mark.parametrize('fault',['external_force','no_contact','fixed_base','overflow','tracking'])
def test_physical_evidence_cannot_be_replaced_by_displacement(fault):
    states, model, c = measured_fixture()
    if fault == 'external_force': states['external_applied_force_max'][1] = 1.
    if fault == 'no_contact': states['ground_contact_count'][:] = 0
    if fault == 'fixed_base': model['fixed_base'] = True
    if fault == 'overflow': states['solver_overflow'][1] = 1
    if fault == 'tracking': states['joint_position_rad'][:,3] = .1
    assert not gait_statistics(states, model, c)['passed']


def test_hold_baseline_requires_small_com_drift():
    states, model, c = measured_fixture()
    c['gait_control'] = 'hold'
    assert not gait_statistics(states, model, c)['passed']
    states['com_world_m'][:] = 0.
    assert gait_statistics(states, model, c)['passed']


def test_deterministic_motion_recipe_excludes_unsupported_sensor_stage(tmp_path):
    c = load_sequence(CODE/'configs/sequences/pitch_advance.yaml')
    assert c['simulation']['deterministic_mode'] == 'run_to_run'
    assert c['simulation']['solver']['disable_sensors'] is True
    assert c['record_sensors'] is False
    recorder = Recorder(tmp_path, ['verified_joint'], record_sensors=False)
    recorder.close()
    assert (tmp_path/'encoder/data.csv').is_file()
    assert (tmp_path/'groundtruth/body_poses.csv').is_file()
    assert not any((tmp_path/channel).exists() for channel in ('cam0','cam1','imu0'))
