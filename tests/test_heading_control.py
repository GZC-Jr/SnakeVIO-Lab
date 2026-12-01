"""Behavioral tests for common-Yaw feedback and causal stage references."""
import copy
import math
import struct

import pytest

from snake_vio.motion.heading_control import (
    GT_SOURCE, HeadingPI, HeadingPIConfig, heading_config, heading_reference,
)
from snake_vio.motion.targets import envelope_state


def tick(controller, time_s, heading, *, reference=0., active=True, envelope=1., subdivisions=12):
    record = controller.observe(heading, time_s, reference, active)
    outputs = [controller.advance(.01/subdivisions, envelope) for _ in range(subdivisions)]
    return record, outputs


def test_large_error_reaches_angle_bound_without_integral_windup_or_rate_violation():
    control = HeadingPI()
    previous = 0.
    for step in range(1000):
        _, outputs = tick(control, step*.01, 1.)
        for angle, rate in outputs:
            assert 0 <= angle <= .04+1e-12
            assert abs(rate) <= .02+1e-12
            assert abs(angle-previous) <= .02/1200+1e-12
            previous = angle
    state = control.snapshot()
    assert previous == pytest.approx(.04)
    assert state['integral_error_rad_s'] == pytest.approx(0.)
    assert state['integrator_hold_reason'] == 'amplitude_limit'


def test_filter_rejects_an_instant_heading_step_without_changing_the_observed_angle():
    control = HeadingPI()
    tick(control, 0., 0.)
    before = control.snapshot()['common_yaw_correction_rad']
    record = control.observe(.2, .01, 0., True)
    assert record['common_yaw_correction_rad'] == before
    assert 0 < record['filtered_error_rad'] < .01
    assert record['raw_error_rad'] == pytest.approx(.2)
    control.advance(.01, 1.)
    for step in range(2, 102):
        tick(control, step*.01, .2)
    assert .16 < control.snapshot()['filtered_error_rad'] < .2


def test_integrator_waits_for_rate_limited_output_then_resumes():
    control = HeadingPI()
    for step in range(50):
        record, _ = tick(control, step*.01, .05)
    assert record['integrator_hold_reason'] == 'rate_limit'
    assert control.snapshot()['integral_error_rad_s'] == 0.
    assert control.snapshot()['common_yaw_correction_rad'] == pytest.approx(.01)
    for step in range(50, 200):
        tick(control, step*.01, .05)
    assert control.snapshot()['integral_error_rad_s'] > 0
    assert control.snapshot()['common_yaw_correction_rad'] > .02


def test_pi_removes_a_constant_disturbance_and_recovers_when_it_disappears():
    # A mathematical negative-gain plant exercises the audited steering sign.
    # This is an isolated unit fixture, not a robot/Newton simulation.
    control = HeadingPI()
    heading = .1
    before_removal = None
    for step in range(12000):
        time_s = step*.01
        control.observe(heading, time_s, 0., True)
        disturbance = -.01 if time_s < 60 else 0.
        for _ in range(12):
            correction, rate = control.advance(1/1200, 1.)
            heading += (disturbance-2.*correction)/1200
            assert abs(correction) <= .04+1e-12
            assert abs(rate) <= .02+1e-12
        if step == 5999:
            before_removal = (heading, correction)
    assert abs(before_removal[0]) < .003
    assert before_removal[1] == pytest.approx(-.005, abs=.001)
    assert abs(heading) < .003
    assert abs(correction) < .001


def test_existing_integral_unwinds_under_a_large_opposite_error():
    control = HeadingPI()
    for step in range(1000):
        tick(control, step*.01, .02)
    integral = control.snapshot()['integral_error_rad_s']
    assert integral > .1
    for step in range(1000, 1500):
        tick(control, step*.01, -1.)
    state = control.snapshot()
    assert state['integral_error_rad_s'] == pytest.approx(0., abs=1e-8)
    assert state['common_yaw_correction_rad'] == pytest.approx(-.04)


def test_disable_resets_memory_and_returns_smoothly_to_zero():
    control = HeadingPI()
    for step in range(300):
        tick(control, step*.01, .4)
    original = control.snapshot()['common_yaw_correction_rad']
    record = control.observe(.4, 3., 0., False)
    assert record['common_yaw_correction_rad'] == original
    assert record['desired_correction_rad'] == 0.
    assert record['integral_error_rad_s'] == 0.
    angle, rate = control.advance(.01, 1.)
    assert angle == pytest.approx(original-.0002)
    assert rate == pytest.approx(-.02)
    last = angle
    for step in range(301, 550):
        _, outputs = tick(control, step*.01, .4, active=False)
        for angle, rate in outputs:
            assert 0 <= angle <= last+1e-12
            last = angle
    assert last == pytest.approx(0.)
    assert control.snapshot()['common_yaw_correction_rate_rad_s'] == pytest.approx(0.)


def test_reference_change_does_not_jump_output_and_drops_old_integral():
    control = HeadingPI()
    for step in range(300):
        tick(control, step*.01, .03)
    before = control.snapshot()['common_yaw_correction_rad']
    assert control.snapshot()['integral_error_rad_s'] > 0
    record = control.observe(.03, 3., .03, True)
    assert record['reference_changed']
    assert record['common_yaw_correction_rad'] == before
    assert record['integral_error_rad_s'] == 0.
    assert record['filtered_error_rad'] == pytest.approx(0.)
    angle, rate = control.advance(1/1200, 1.)
    assert angle > 0
    assert abs(angle-before) <= .02/1200+1e-12
    assert rate == pytest.approx(-.02)


def test_envelope_drop_changes_request_without_bypassing_the_rate_limit():
    control = HeadingPI()
    for step in range(300):
        tick(control, step*.01, 1.)
    control.observe(1., 3., 0., True)
    angle, rate = control.advance(.01, 0.)
    assert control.snapshot()['desired_correction_rad'] == 0.
    assert angle == pytest.approx(.0398)
    assert rate == pytest.approx(-.02)
    for step in range(301, 550):
        tick(control, step*.01, 1., envelope=0.)
    assert control.snapshot()['common_yaw_correction_rad'] == pytest.approx(0.)
    assert control.snapshot()['integral_error_rad_s'] == pytest.approx(0.)


@pytest.mark.parametrize('duration_s', [14, 60, 120])
def test_actual_float32_stop_envelope_preserves_bounds_and_canonical_record(duration_s):
    physics_hz = 1200
    actual_dt = struct.unpack('f', struct.pack('f', 1/physics_hz))[0]
    boundary_step = (duration_s-3)*physics_hz
    boundary_envelope = envelope_state(boundary_step*actual_dt, duration_s, 1., 2.)[0]
    if duration_s == 14:
        # Exact trigger from the failed native 14 s capture: command step 13200.
        assert boundary_step == 13200 and boundary_envelope > 1.
        assert boundary_envelope <= 1.+16*math.ulp(1.)
    control, canonical = HeadingPI(), HeadingPI()
    first_step = boundary_step-1
    for step in range(first_step, (duration_s-1)*physics_hz+2):
        if (step-first_step) % 12 == 0:
            for observer in (control, canonical):
                observer.observe(.2, (step-1)*actual_dt)
        envelope = envelope_state(step*actual_dt, duration_s, 1., 2.)[0]
        clamped = min(1., max(0., envelope))
        angle, rate = control.advance(actual_dt, envelope)
        assert (angle, rate) == canonical.advance(actual_dt, clamped)
        assert control.snapshot()['envelope'] == clamped
        assert 0 <= control.snapshot()['envelope'] <= 1.
        assert abs(angle) <= .04+1e-12 and abs(rate) <= .02+1e-12
    assert control.snapshot()['envelope'] == 0.


@pytest.mark.parametrize('envelope', [-17*math.ulp(1.), 1.+17*math.ulp(1.)])
def test_envelope_outside_double_roundoff_band_is_rejected_atomically(envelope):
    control = HeadingPI()
    control.observe(.1, 0.)
    before = control.snapshot()
    with pytest.raises(ValueError, match='envelope'):
        control.advance(1/1200, envelope)
    assert control.snapshot() == before


def test_yaw_wrap_uses_the_short_heading_error_and_preserves_equivalent_reference():
    control = HeadingPI()
    record, _ = tick(control, 0., -math.pi+.01, reference=math.pi-.01)
    assert record['raw_error_rad'] == pytest.approx(.02)
    record, _ = tick(control, .01, -math.pi+.01, reference=math.pi-.01-2*math.pi)
    assert not record['reference_changed']
    assert record['raw_error_rad'] == pytest.approx(.02)


@pytest.mark.parametrize('field,value', [
    ('source', 'imu'), ('source', 'vio'), ('kp', float('nan')), ('ki', float('inf')),
    ('kp', -.1), ('ki', -.1), ('filter_time_constant_s', 0.),
    ('max_angle_rad', 0.), ('max_rate_rad_s', -1.), ('update_hz', 0.),
])
def test_invalid_configuration_or_non_gt_source_is_rejected(field, value):
    with pytest.raises(ValueError):
        HeadingPIConfig(**{field: value})


@pytest.mark.parametrize('field,value', [
    ('actual_heading_rad', float('nan')), ('actual_heading_rad', float('inf')),
    ('time_s', float('nan')), ('time_s', -.01), ('time_s', 0.), ('time_s', .02),
    ('reference', float('-inf')), ('active', 1),
])
def test_invalid_observation_is_atomic(field, value):
    control = HeadingPI()
    tick(control, 0., .01)
    before = control.snapshot()
    values = dict(actual_heading_rad=.01, time_s=.01, reference=0., active=True)
    values[field] = value
    with pytest.raises(ValueError):
        control.observe(**values)
    assert control.snapshot() == before


@pytest.mark.parametrize('dt,envelope', [
    (0., 1.), (-.01, 1.), (float('nan'), 1.), (float('inf'), 1.), (.02, 1.),
    (.01, -.1), (.01, 1.1), (.01, float('nan')),
])
def test_abnormal_physics_tick_or_envelope_is_atomic(dt, envelope):
    control = HeadingPI()
    control.observe(.1, 0., 0., True)
    before = control.snapshot()
    with pytest.raises(ValueError):
        control.advance(dt, envelope)
    assert control.snapshot() == before


def test_stale_gt_is_rejected_and_float32_tick_roundoff_is_accepted():
    control = HeadingPI()
    control.observe(.1, 0., 0., True)
    control.advance(.01, 1.)
    control.advance(.01, 1.)
    with pytest.raises(ValueError, match='stale'):
        control.advance(1/1200, 1.)
    control = HeadingPI()
    period = .01000000024214387
    for step in range(100):
        control.observe(.01, step*period, 0., True)
        for _ in range(12):
            control.advance(period/12, 1.)
    record = control.snapshot()
    assert record['measurement_source'] == 'simulation_ground_truth_head_pose'
    assert record['measurement_is_imu_or_vio'] is False
    assert record['observation_count'] == 100
    assert record['advance_count'] == 1200
    assert record['controller_id'] == 'bounded_heading_pi_v1'


def test_feedback_is_disabled_by_default_and_does_not_forward_policy_parameters():
    assert heading_config({}) is None
    assert heading_config({'heading_feedback': {}}) is None
    assert heading_config({'heading_feedback': {'enabled': False, 'source': GT_SOURCE}}) is None
    motion = {'heading_feedback': {'enabled': True, 'source': GT_SOURCE,
                                   'reference_heading_rad': .3}}
    before = copy.deepcopy(motion)
    config = heading_config(motion)
    assert config == HeadingPIConfig()
    assert not hasattr(config, 'reference_heading_rad')
    assert heading_reference(motion, 5.) == (.3, True, None)
    assert motion == before


@pytest.mark.parametrize('settings', [
    None, [], True, {'enabled': 1}, {'enabled': 'false'},
    {'enabled': False, 'source': 'imu'}, {'enabled': False, 'source': 'vio'},
    {'enabled': False, 'sensor': GT_SOURCE}, {'enabled': False, 'max_angle_rad': -1.},
    {'enabled': False, 'reference_heading_rad': float('nan')},
    {'enabled': True, 'schema': 'unrecognized'},
])
def test_invalid_feedback_schema_is_rejected_even_when_disabled(settings):
    with pytest.raises(ValueError):
        heading_config({'heading_feedback': settings})


@pytest.fixture
def motion_and_lock():
    motion = {'heading_feedback': {'enabled': True, 'source': GT_SOURCE},
              'command_schedule': [
                  {'id': 'initial', 'type': 'straight', 'start_s': 0., 'end_s': 14.,
                   'reference': {'rule': 'world_fixed', 'direction_world_xy': [1., 0.]}},
                  {'id': 'left', 'type': 'left', 'start_s': 14., 'end_s': 28.,
                   'reference': {'rule': 'body_forward'}},
                  {'id': 'after_left', 'type': 'straight', 'start_s': 28., 'end_s': 42.,
                   'reference': {'rule': 'stage_start_head_x'}},
                  {'id': 'right', 'type': 'right', 'start_s': 42., 'end_s': 56.,
                   'reference': {'rule': 'body_forward'}},
                  {'id': 'stop', 'type': 'stop', 'start_s': 56., 'end_s': 60.,
                   'reference': {'rule': 'stop_window_start_head_x'}},
              ]}
    stamp = 28.-1/1200
    locks = {'after_left': {'time_s': stamp, 'source_state_time_s': stamp,
                           'physics_dt_s': 1/1200, 'direction_world_xy': [0., 2.],
                           'source': 'runtime_stage_start_head_x', 'locked_before_control': True}}
    return motion, locks


def test_policy_selects_command_phase_with_a_causal_lock_and_preserves_inputs(motion_and_lock):
    motion, locks = motion_and_lock
    before = copy.deepcopy((motion, locks))
    assert heading_reference(motion, 0.) == (0., True, 'initial')
    assert heading_reference(motion, math.nextafter(14., 0.)) == (0., True, 'initial')
    assert heading_reference(motion, 14.) == (0., False, 'left')
    # The commanded stage is already straight, although the supplied GT state
    # used for its start lock is the immediately preceding turn physics tick.
    assert heading_reference(motion, 28., locks) == (math.pi/2, True, 'after_left')
    assert heading_reference(motion, 40., locks) == (math.pi/2, True, 'after_left')
    assert heading_reference(motion, 42., locks) == (0., False, 'right')
    assert heading_reference(motion, 56., locks) == (0., False, 'stop')
    assert heading_reference(motion, 60., locks) == (0., False, 'stop')
    assert (motion, locks) == before


def test_policy_uses_declared_world_direction_and_inactive_phases_request_zero(motion_and_lock):
    motion, _ = motion_and_lock
    motion['heading_feedback']['reference_heading_rad'] = .8
    motion['command_schedule'][0]['reference']['direction_world_xy'] = [-2., -2.]
    heading, active, stage = heading_reference(motion, 8.)
    assert heading == pytest.approx(-3*math.pi/4)
    assert active is True and stage == 'initial'
    assert heading_reference(motion, 18.) == (0., False, 'left')
    assert heading_reference({}, 100.) == (0., True, None)


@pytest.mark.parametrize('time_s', [-.00001, float('nan'), float('inf'), 60.00001])
def test_policy_rejects_nonfinite_negative_or_outside_times(motion_and_lock, time_s):
    motion, locks = motion_and_lock
    with pytest.raises(ValueError):
        heading_reference(motion, time_s, locks)


@pytest.mark.parametrize('physics_hz', [1200, 2400])
def test_actual_float32_tick_endpoint_is_accepted_without_early_stage_transition(motion_and_lock, physics_hz):
    motion, locks = motion_and_lock
    actual_dt = struct.unpack('f', struct.pack('f', 1/physics_hz))[0]
    final_time = 60*physics_hz*actual_dt
    assert final_time > 60.
    assert heading_reference(motion, final_time, locks) == (0., False, 'stop')
    just_before = 14.-1e-8
    assert heading_reference(motion, just_before, locks) == (0., True, 'initial')
    with pytest.raises(ValueError, match='outside'):
        heading_reference(motion, 60.+2*60.*2**-24, locks)


@pytest.mark.parametrize('field,value', [
    ('source', 'posthoc_trajectory_fit'), ('locked_before_control', False),
    ('locked_before_control', 1), ('time_s', 28.01), ('time_s', 27.9),
    ('time_s', float('nan')), ('physics_dt_s', 0.), ('physics_dt_s', -1.),
    ('physics_dt_s', float('inf')), ('source_state_time_s', 27.5),
    ('direction_world_xy', [0., 0.]), ('direction_world_xy', [1.]),
    ('direction_world_xy', [0., float('nan')]),
])
def test_policy_rejects_noncausal_or_malformed_locks(motion_and_lock, field, value):
    motion, locks = motion_and_lock
    locks['after_left'][field] = value
    with pytest.raises(ValueError):
        heading_reference(motion, 28., locks)


def test_policy_requires_current_lock_but_does_not_require_future_locks(motion_and_lock):
    motion, _ = motion_and_lock
    assert heading_reference(motion, 13.) == (0., True, 'initial')
    assert heading_reference(motion, 27.) == (0., False, 'left')
    with pytest.raises(ValueError, match='Missing runtime'):
        heading_reference(motion, 28.)
    with pytest.raises(ValueError, match='mapping'):
        heading_reference(motion, 28., [])


@pytest.mark.parametrize('change', ['empty', 'gap', 'overlap', 'duplicate', 'bad_type',
                                   'bad_rule', 'bad_direction', 'missing_reference'])
def test_policy_rejects_invalid_schedules_before_control(motion_and_lock, change):
    motion, locks = motion_and_lock
    stages = motion['command_schedule']
    if change == 'empty':
        stages.clear()
    elif change == 'gap':
        stages[1]['start_s'] = 14.1
    elif change == 'overlap':
        stages[1]['start_s'] = 13.9
    elif change == 'duplicate':
        stages[1]['id'] = stages[0]['id']
    elif change == 'bad_type':
        stages[0]['type'] = 'unknown'
    elif change == 'bad_rule':
        stages[-1]['reference']['rule'] = 'fitted_from_final_path'
    elif change == 'bad_direction':
        stages[0]['reference']['direction_world_xy'] = [0., 0.]
    else:
        del stages[0]['reference']
    with pytest.raises(ValueError):
        heading_reference(motion, .1, locks)


def test_entering_a_turn_disables_feedback_without_an_output_jump(motion_and_lock):
    motion, locks = motion_and_lock
    control = HeadingPI(heading_config(motion))
    for step in range(300):
        reference, active, _ = heading_reference(motion, 11.+step*.01, locks)
        tick(control, 11.+step*.01-1/1200, .3, reference=reference, active=active)
    before = control.snapshot()['common_yaw_correction_rad']
    assert before == pytest.approx(.04)
    reference, active, stage = heading_reference(motion, 14., locks)
    record = control.observe(.3, 14.-1/1200, reference, active)
    assert stage == 'left' and not active
    assert record['common_yaw_correction_rad'] == before
    angle, rate = control.advance(1/1200, 1.)
    assert 0 < angle < before
    assert rate == pytest.approx(-.02)
