"""Pitch propulsion remains a wave; one smooth physical yaw command steers it."""
import copy

import numpy as np
import pytest

from snake_vio.motion.gait import SnakeGaitConfig, SnakeGaitReference
from snake_vio.motion.targets import envelope_state, target_state


# Actual neutral Newton axes, including the head yaw ancestor of the trunk.
YAW_SIGNS = {name: 1 for name in (
    'joint_1_2', 'joint_5', 'joint_10', 'joint_15', 'joint_20', 'joint_25', 'joint_30')}
PITCH_SIGNS = {name: -1 for name in (
    'joint_4', 'joint_9', 'joint_14', 'joint_19', 'joint_24', 'joint_29')}
PITCH_SIGNS['joint_34'] = 1


def config():
    signs = {'joint_1_1': 1, **YAW_SIGNS, **PITCH_SIGNS}
    return SnakeGaitConfig(
        amplitude_rad={name: .15 if name in PITCH_SIGNS else 0. for name in signs},
        neutral_position_rad={name: 0. for name in signs}, frequency_hz=.5,
        phase_rad={name: -.7*index for index, name in enumerate(PITCH_SIGNS)},
        direction_sign=signs, soft_limits_rad={name: [-.42, .42] for name in signs},
        yaw_steering={'joint_direction_sign': YAW_SIGNS.copy(), 'angle_rad': .12})


def scheduled_config():
    cfg = config()
    cfg.yaw_steering = {'joint_direction_sign': YAW_SIGNS.copy(), 'keyframes': [
        {'time_s': 2., 'angle_rad': .05}, {'time_s': 4., 'angle_rad': .2},
        {'time_s': 7., 'angle_rad': -.1}, {'time_s': 10., 'angle_rad': .08}]}
    return cfg


def test_inherited_scalar_yaw_can_be_explicitly_cleared_for_a_schedule():
    cfg = scheduled_config()
    cfg.yaw_steering['angle_rad'] = None
    gait = SnakeGaitReference(list(cfg.amplitude_rad), cfg)
    q, _, _ = gait.compute_state(7.)
    for name in YAW_SIGNS:
        assert q[gait.joint_names.index(name)] == pytest.approx(-.1)
    cfg.yaw_steering['angle_rad'] = .1
    with pytest.raises(ValueError, match='either'):
        cfg.validate()


def test_constant_yaw_is_uniform_in_physical_coordinates_with_native_sign_mapping():
    cfg = config()
    cfg.direction_sign['joint_10'] = -1
    cfg.yaw_steering['joint_direction_sign']['joint_10'] = -1
    names = list(reversed(cfg.amplitude_rad))
    gait = SnakeGaitReference(names, cfg)
    for t in (0., .7, 2., 5.3):
        q, v, a = gait.compute_state(t)
        for name, sign in cfg.yaw_steering['joint_direction_sign'].items():
            i = names.index(name)
            assert q[i]/sign == pytest.approx(.12)
            assert (v[i], a[i]) == (0., 0.)


def test_yaw_uses_envelope_derivatives_without_changing_pitch_phases_or_head_hold():
    cfg = config()
    names = list(cfg.amplitude_rad)
    gait = SnakeGaitReference(names, cfg)
    legacy = copy.deepcopy(cfg)
    legacy.yaw_steering = None
    envelope = (.6, .2, -.3)
    actual = gait.compute_state(2.3, envelope=envelope)
    prior = SnakeGaitReference(names, legacy).compute_state(2.3, envelope=envelope)
    for name in PITCH_SIGNS | {'joint_1_1': 1}:
        i = names.index(name)
        assert np.array_equal(np.array(actual)[:, i], np.array(prior)[:, i])
    for name in YAW_SIGNS:
        i = names.index(name)
        assert np.array(actual)[:, i] == pytest.approx(.12*np.array(envelope))


@pytest.mark.parametrize('time_s,angle', [(0., .05), (2., .05), (4., .2),
                                         (7., -.1), (10., .08), (12., .08)])
def test_keyframe_endpoints_and_outside_holds_have_zero_rate_and_acceleration(time_s, angle):
    cfg = scheduled_config()
    names = list(cfg.amplitude_rad)
    q, v, a = SnakeGaitReference(names, cfg).compute_state(time_s)
    indices = [names.index(name) for name in YAW_SIGNS]
    assert q[indices] == pytest.approx([angle]*len(indices))
    assert np.array_equal(v[indices], np.zeros(len(indices)))
    assert np.array_equal(a[indices], np.zeros(len(indices)))


@pytest.mark.parametrize('time_s', [1.4, 2.7, 3.3, 4., 5.8, 7., 8.4, 10., 11.2, 12.5])
def test_keyframe_and_envelope_product_has_correct_analytic_derivatives(time_s):
    cfg = scheduled_config()
    names = list(cfg.amplitude_rad)
    gait = SnakeGaitReference(names, cfg)
    def state(t):
        return gait.compute_state(t, envelope=envelope_state(t, 14., 1., 3.))
    h = 1e-6
    q, v, a = state(time_s)
    qm, vm, _ = state(time_s-h)
    qp, vp, _ = state(time_s+h)
    np.testing.assert_allclose((qp-qm)/(2*h), v, atol=2e-9, rtol=1e-7)
    # The quintic is C2 at each knot, but its third derivative can jump there.
    np.testing.assert_allclose((vp-vm)/(2*h), a, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize('time_s', [0., 1., 4., 10., 13., 14.])
def test_zero_envelope_removes_steering_without_a_neutral_warmup_offset(time_s):
    cfg = scheduled_config()
    state = SnakeGaitReference(list(cfg.amplitude_rad), cfg).compute_state(time_s, envelope=(0., 0., 0.))
    assert np.array_equal(np.array(state), np.zeros((3, len(cfg.amplitude_rad))))


def test_existing_target_state_adapter_applies_and_withdraws_yaw():
    cfg = scheduled_config()
    names = list(reversed(cfg.amplitude_rad))
    motion = {'mode': 'joint_traveling_wave', 'selected_joint_names': list(cfg.amplitude_rad),
              'gait': vars(cfg), 'envelope': {'rest_s': 1., 'ramp_s': 3.}}
    for t in (0., .5, 13., 14.):
        state = target_state(motion, names, t, cfg.soft_limits_rad, 14.)
        assert np.array_equal(np.array(state), np.zeros((3, len(names))))
    q, _, _ = target_state(motion, names, 7., cfg.soft_limits_rad, 14.)
    assert q[[names.index(name) for name in YAW_SIGNS]] == pytest.approx([-.1]*7)


@pytest.mark.parametrize('conflict,match', [
    ('amplitude', 'zero sinusoid amplitude'), ('neutral', 'zero sinusoid amplitude'),
    ('disabled', 'must be enabled'), ('sign', 'direction sign differs'),
    ('unknown', 'unknown joints'), ('unselected', 'must be selected')])
def test_incompatible_steering_configuration_fails_before_simulation(conflict, match):
    cfg = config()
    names = list(cfg.amplitude_rad)
    if conflict == 'amplitude': cfg.amplitude_rad['joint_5'] = .01
    if conflict == 'neutral': cfg.neutral_position_rad['joint_5'] = .01
    if conflict == 'disabled': cfg.enabled = {'joint_5': False}
    if conflict == 'sign': cfg.yaw_steering['joint_direction_sign']['joint_5'] = -1
    if conflict == 'unknown': cfg.yaw_steering['joint_direction_sign']['missing'] = 1
    if conflict == 'unselected': names.remove('joint_5')
    with pytest.raises(ValueError, match=match):
        SnakeGaitReference(names, cfg)


@pytest.mark.parametrize('command', [
    {}, {'angle_rad': .1, 'keyframes': []}, {'angle_rad': np.nan},
    {'keyframes': [{'time_s': 1., 'angle_rad': .1}]},
    {'keyframes': [{'time_s': 1., 'angle_rad': 0.}, {'time_s': 1., 'angle_rad': .1}]},
    {'keyframes': [{'time_s': -1., 'angle_rad': 0.}, {'time_s': 2., 'angle_rad': .1}]},
    {'keyframes': [{'time_s': 1., 'angle_rad': 0.}, {'time_s': 2., 'angle_rad': np.inf}]},
    {'keyframes': [{'time_s': 1., 'angle_rad': 0.}, {'time': 2., 'angle_rad': .1}]},
])
def test_invalid_steering_command_schema_is_rejected(command):
    cfg = config()
    cfg.yaw_steering = {'joint_direction_sign': YAW_SIGNS.copy(), **command}
    with pytest.raises(ValueError, match='Yaw steering'):
        SnakeGaitReference(list(cfg.amplitude_rad), cfg)


@pytest.mark.parametrize('scheduled', [False, True])
def test_steering_command_must_fit_every_native_soft_limit(scheduled):
    cfg = scheduled_config() if scheduled else config()
    cfg.direction_sign['joint_10'] = -1
    cfg.yaw_steering['joint_direction_sign']['joint_10'] = -1
    cfg.soft_limits_rad['joint_10'] = [-.1, .42]
    with pytest.raises(ValueError, match='uniform yaw steering command exceeds soft limits'):
        SnakeGaitReference(list(cfg.amplitude_rad), cfg)


def test_composed_steering_cannot_silently_clip_to_unequal_joint_angles():
    cfg = config()
    cfg.yaw_steering['angle_rad'] = .3
    cfg.soft_limits_rad['joint_10'] = [-.35, .35]
    gait = SnakeGaitReference(list(cfg.amplitude_rad), cfg)
    with pytest.raises(ValueError, match='refusing unequal clipped angles'):
        gait.compute_state(3., envelope=(1.2, 0., 0.))


def test_legacy_wave_without_steering_retains_native_offsets_and_saturation():
    cfg = SnakeGaitConfig(amplitude_rad={'pitch': .2, 'yaw': .3},
        neutral_position_rad={'pitch': .01, 'yaw': -.02}, frequency_hz=.5,
        phase_rad={'pitch': np.pi/2, 'yaw': 0.}, direction_sign={'yaw': -1},
        soft_limits_rad={'pitch': [-.5, .5], 'yaw': [-.25, .25]})
    q, v, a = SnakeGaitReference(['pitch', 'yaw'], cfg).compute_state(.5)
    assert q == pytest.approx([.01, -.25])
    assert v == pytest.approx([-.2*np.pi, 0.])
    assert a == pytest.approx([0., 0.], abs=1e-14)
