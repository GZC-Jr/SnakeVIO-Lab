"""Bounded common-Yaw correction from simulation ground truth, without an SDK.

This module observes a supplied scalar head heading. It does not load a model,
read an IMU/VIO estimate, select joints, or write a root state. The caller adds
the returned common physical angle/rate through its existing audited yaw group.

Error is wrap(actual - reference): in the audited v2 steering convention a
positive common physical Yaw angle produces negative world heading change.
The output is already envelope-aware; do not multiply it by an envelope again.
"""
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
import math


GT_SOURCE = 'simulation_ground_truth_head_pose'


def _finite(value, name):
    if isinstance(value, bool):
        raise ValueError(f'{name} must be a finite scalar, not a Boolean')
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f'{name} must be a finite scalar') from error
    if not math.isfinite(result):
        raise ValueError(f'{name} must be finite')
    return result


def _wrap(angle):
    return math.remainder(angle, 2.*math.pi)


def _clip(value, bound):
    return max(-bound, min(bound, value))


@dataclass(frozen=True)
class HeadingPIConfig:
    """Angles are rad; kp is rad/rad, ki is 1/s; rates use simulation seconds."""

    source: str = GT_SOURCE
    kp: float = .4
    ki: float = .02
    filter_time_constant_s: float = .5
    max_angle_rad: float = .04
    max_rate_rad_s: float = .02
    update_hz: float = 100.

    def __post_init__(self):
        if self.source != GT_SOURCE:
            raise ValueError(f'Heading feedback source must be {GT_SOURCE}')
        for name in ('kp', 'ki', 'filter_time_constant_s', 'max_angle_rad', 'max_rate_rad_s', 'update_hz'):
            value = _finite(getattr(self, name), name)
            if value < 0 or (name not in ('kp', 'ki') and value == 0):
                raise ValueError(f'{name} must be {"nonnegative" if name in ("kp", "ki") else "positive"}')
            object.__setattr__(self, name, value)


def _feedback_settings(motion):
    if not isinstance(motion, Mapping):
        raise ValueError('motion must be a mapping')
    settings = motion.get('heading_feedback', {})
    allowed = {'enabled', 'source', 'kp', 'ki', 'filter_time_constant_s',
               'max_angle_rad', 'max_rate_rad_s', 'update_hz', 'reference_heading_rad'}
    if not isinstance(settings, Mapping) or set(settings)-allowed:
        raise ValueError('Invalid heading_feedback fields')
    if type(settings.get('enabled', False)) is not bool:
        raise ValueError('heading_feedback.enabled must be a Boolean')
    return settings


def heading_config(motion):
    """Return validated PI parameters when explicitly enabled, otherwise None.

    The feedback block is optional and ``enabled`` defaults to false. Unknown
    keys, invalid numeric parameters, non-Boolean switches and non-GT sources
    are rejected even in a disabled block. ``reference_heading_rad`` belongs
    to the phase policy and is deliberately not a HeadingPIConfig field.
    """
    settings = _feedback_settings(motion)
    _finite(settings.get('reference_heading_rad', 0.), 'reference_heading_rad')
    config = HeadingPIConfig(**{k: v for k, v in settings.items()
                                if k not in ('enabled', 'reference_heading_rad')})
    return config if settings.get('enabled', False) else None


def _direction_heading(direction, name):
    if (not isinstance(direction, Sequence) or isinstance(direction, (str, bytes))
            or len(direction) != 2):
        raise ValueError(f'{name} must contain two finite direction components')
    x, y = (_finite(v, name) for v in direction)
    if x == 0. and y == 0.:
        raise ValueError(f'{name} must be nonzero')
    return math.atan2(y, x)


def _policy_stages(schedule):
    if (not isinstance(schedule, Sequence) or isinstance(schedule, (str, bytes))
            or not schedule):
        raise ValueError('command_schedule must be a nonempty sequence')
    result, ids, previous_end = [], set(), 0.
    for stage in schedule:
        if not isinstance(stage, Mapping):
            raise ValueError('Each command stage must be a mapping')
        stage_id = stage.get('id')
        if not isinstance(stage_id, str) or not stage_id or stage_id in ids:
            raise ValueError('Command stage ids must be nonempty and unique')
        ids.add(stage_id)
        start = _finite(stage.get('start_s'), 'stage.start_s')
        end = _finite(stage.get('end_s'), 'stage.end_s')
        if start != previous_end or end <= start:
            raise ValueError('Command stages must be contiguous from zero with positive duration')
        previous_end = end
        reference = stage.get('reference')
        if not isinstance(reference, Mapping):
            raise ValueError('Each command stage must declare a reference mapping')
        allowed = {'straight': ('world_fixed', 'stage_start_head_x'),
                   'left': ('body_forward',), 'right': ('body_forward',),
                   'stop': ('stop_window_start_head_x',)}
        kind, rule = stage.get('type'), reference.get('rule')
        if not isinstance(kind, str) or kind not in allowed or rule not in allowed[kind]:
            raise ValueError('Unknown or incompatible command stage type/reference rule')
        if rule == 'world_fixed':
            _direction_heading(reference.get('direction_world_xy'), 'reference.direction_world_xy')
        result.append((stage, start, end))
    return result


def heading_reference(motion, time_s, reference_locks=None):
    """Return (world heading rad, active, declared stage id or None).

    Call with the current *command* time, while ``HeadingPI.observe`` receives
    the preceding actual state time. This chooses a stage only after its
    runtime start lock exists. No observations, files, model or joints are read.

    Without a schedule the reference is the configured fixed world heading
    (default zero), active is true and stage id is None. With a schedule only
    straight stages activate feedback. Their reference is a declared world
    direction or an already-recorded causal runtime head-X lock. Turns/stops
    return zero/inactive. The final endpoint belongs to the last stage and is
    inactive. Only that endpoint permits duration * 2**-24 + 1e-12 s of excess,
    the relative rounding bound for an actual float32 physics timestep; larger
    excess is rejected. Internal stage boundaries have no such tolerance.

    This checks lock metadata and preceding-tick timing. The independent
    recorder validation must also compare the lock against the original pose
    and physics-step evidence; this policy never estimates a direction from a
    later trajectory or modifies a supplied lock.
    """
    heading_config(motion)
    stamp = _finite(time_s, 'time_s')
    if stamp < 0:
        raise ValueError('time_s must be nonnegative')
    if 'command_schedule' not in motion:
        reference = _finite(_feedback_settings(motion).get('reference_heading_rad', 0.),
                            'reference_heading_rad')
        return reference, True, None
    stages = _policy_stages(motion['command_schedule'])
    if reference_locks is not None and not isinstance(reference_locks, Mapping):
        raise ValueError('reference_locks must be a mapping')
    locks = {} if reference_locks is None else reference_locks
    duration = stages[-1][2]
    endpoint_tolerance = duration*2**-24+1e-12
    if stamp > duration+endpoint_tolerance:
        raise ValueError('time_s is outside the command schedule')
    if stamp >= duration:
        return 0., False, stages[-1][0]['id']
    stage, start, _ = next(item for item in stages if item[1] <= stamp < item[2])
    if stage['type'] != 'straight':
        return 0., False, stage['id']
    reference = stage['reference']
    if reference['rule'] == 'world_fixed':
        return _direction_heading(reference.get('direction_world_xy'),
                                  'reference.direction_world_xy'), True, stage['id']
    lock = locks.get(stage['id'])
    if not isinstance(lock, Mapping):
        raise ValueError('Missing runtime stage-start direction lock')
    if lock.get('source') != 'runtime_stage_start_head_x' or lock.get('locked_before_control') is not True:
        raise ValueError('Direction lock requires a causal runtime source')
    locked_at = _finite(lock.get('time_s'), 'lock.time_s')
    tick = _finite(lock.get('physics_dt_s'), 'lock.physics_dt_s')
    if (tick <= 0 or locked_at < 0 or locked_at > stamp
            or not start-tick-1e-7 <= locked_at <= start+1e-7):
        raise ValueError('Direction lock must precede control within one physics tick of stage start')
    if 'source_state_time_s' in lock:
        source_time = _finite(lock['source_state_time_s'], 'lock.source_state_time_s')
        if not math.isclose(source_time, locked_at, rel_tol=0., abs_tol=1e-7):
            raise ValueError('Direction lock and source state timestamps differ')
    return _direction_heading(lock.get('direction_world_xy'),
                              'lock.direction_world_xy'), True, stage['id']


class HeadingPI:
    """Observe at 100 Hz; advance at a positive physics tick <= 1/update_hz.

    ``observe(actual_heading_rad, time_s, reference, active)`` validates a new
    timestamp and updates the wrapped-error low-pass filter and PI integral.
    ``reference`` is a supplied world heading in rad, fixed beforehand or taken
    from a separately logged causal stage-start lock. Reference changes clear
    the old filter/integral history, while preserving the current output.

    ``advance(dt, envelope)`` returns (common_yaw_correction_rad, rate_rad_s).
    It scales the amplitude-clipped PI request by envelope, then rate-limits
    the output toward that request. Inactive requests are zero and return to
    zero at the same rate limit. A sudden envelope decrease therefore changes
    the request immediately but never jumps the output.

    Anti-windup conditionally holds integration when amplitude/rate limits
    prevent following the request, and during a partial envelope. Existing
    integral is allowed to unwind toward zero during an error reversal even
    if the opposite output limit is active. Its contribution is also bounded
    by max_angle_rad. A disabled controller clears stored integral/filter state.
    """

    def __init__(self, config=None):
        self.config = HeadingPIConfig() if config is None else config
        if not isinstance(self.config, HeadingPIConfig):
            raise TypeError('config must be a HeadingPIConfig')
        self._time = None
        self._actual = None
        self._reference = None
        self._active = False
        self._raw_error = 0.
        self._filtered_error = 0.
        self._integral = 0.
        self._angle = 0.
        self._rate = 0.
        self._envelope = 1.
        self._request = 0.
        self._age = 0.
        self._advance_dt = None
        self._observe_dt = None
        self._integral_hold_reason = 'no_observation'
        self._reference_changed = False
        self._rate_limited = False
        self._angle_saturated = False
        self._observations = 0
        self._advances = 0

    @property
    def observation_period_s(self):
        return 1./self.config.update_hz

    def _pi_request(self, filtered_error=None, integral=None):
        error = self._filtered_error if filtered_error is None else filtered_error
        value = self._integral if integral is None else integral
        return self.config.kp*error+self.config.ki*value

    def observe(self, actual_heading_rad, time_s, reference=0., active=True):
        """Update from actual GT, returning a JSON-serializable control record.

        Calls after the first must be one configured update period apart
        (0.1% timestamp tolerance, also accommodating float32 physics ticks).
        Invalid inputs are rejected before changing the controller state.
        """
        actual = _finite(actual_heading_rad, 'actual_heading_rad')
        stamp = _finite(time_s, 'time_s')
        reference = _finite(reference, 'reference')
        if not isinstance(active, bool):
            raise ValueError('active must be a Boolean')
        if stamp < 0:
            raise ValueError('time_s must be nonnegative')
        difference = actual-reference
        if not math.isfinite(difference):
            raise ValueError('Heading difference must be finite')
        raw_error = _wrap(difference)
        elapsed = None if self._time is None else stamp-self._time
        period = self.observation_period_s
        if elapsed is not None and (elapsed <= 0 or not math.isclose(elapsed, period, rel_tol=.001, abs_tol=1e-9)):
            raise ValueError('Observation timestamps must increase by one configured update period')
        changed = self._reference is not None and abs(_wrap(reference-self._reference)) > 1e-10
        reset_filter = self._time is None or changed or not self._active
        integral = 0. if reset_filter or not active else self._integral
        hold_reason = None
        if not active:
            filtered = 0.
            hold_reason = 'inactive_reset'
        elif reset_filter:
            filtered = raw_error
            hold_reason = 'reference_reset' if changed else 'initial_observation'
        else:
            alpha = -math.expm1(-elapsed/self.config.filter_time_constant_s)
            filtered = _wrap(self._filtered_error+alpha*_wrap(raw_error-self._filtered_error))
            if self.config.ki == 0:
                integral = 0.
                hold_reason = 'integral_disabled'
            elif self._envelope < 1.-1e-12:
                hold_reason = 'partial_envelope'
            else:
                proposed = integral+filtered*elapsed
                unwinding = integral*filtered < 0
                if unwinding and integral*proposed < 0:
                    proposed = 0.
                raw_request = self._pi_request(filtered, proposed)
                amplitude_blocked = abs(raw_request) > self.config.max_angle_rad and raw_request*filtered > 0
                requested = _clip(raw_request, self.config.max_angle_rad)
                gap = requested-self._angle
                rate_blocked = (abs(gap) > self.config.max_rate_rad_s*elapsed+1e-12 and gap*filtered > 0)
                if not unwinding and amplitude_blocked:
                    hold_reason = 'amplitude_limit'
                elif not unwinding and rate_blocked:
                    hold_reason = 'rate_limit'
                else:
                    integral = _clip(proposed, self.config.max_angle_rad/self.config.ki)
                    if integral != proposed:
                        hold_reason = 'integral_bound'
        self._time, self._actual, self._reference = stamp, actual, reference
        self._active, self._raw_error = active, raw_error
        self._filtered_error, self._integral = filtered, integral
        self._observe_dt, self._age = elapsed, 0.
        self._integral_hold_reason, self._reference_changed = hold_reason, changed
        self._observations += 1
        self._request = self._requested_angle(self._envelope)
        self._angle_saturated = active and abs(self._pi_request()) > self.config.max_angle_rad
        return self.snapshot()

    def _requested_angle(self, envelope):
        if not self._active or self._time is None:
            return 0.
        return envelope*_clip(self._pi_request(), self.config.max_angle_rad)

    def advance(self, dt, envelope=1.):
        """Apply the physics-tick rate bound; no model or root operations."""
        elapsed, envelope = _finite(dt, 'dt'), _finite(envelope, 'envelope')
        if elapsed <= 0 or elapsed > self.observation_period_s+1e-12:
            raise ValueError('dt must be positive and no greater than the observation period')
        # A quintic evaluated at an actual float32-timestep boundary can exceed
        # one by double-precision roundoff. Canonicalize only that narrow band.
        envelope_tolerance = 16*math.ulp(1.)
        if not -envelope_tolerance <= envelope <= 1.+envelope_tolerance:
            raise ValueError('envelope must lie in [0, 1]')
        envelope = min(1., max(0., envelope))
        # Never continue active feedback indefinitely from a stale GT sample.
        if self._time is not None and self._age+elapsed > 2*self.observation_period_s+1e-9:
            raise ValueError('GT observation is stale by more than two update periods')
        requested = self._requested_angle(envelope)
        difference = requested-self._angle
        limit = self.config.max_rate_rad_s*elapsed
        change = _clip(difference, limit)
        self._angle += change
        self._rate = change/elapsed
        self._envelope, self._request, self._advance_dt = envelope, requested, elapsed
        self._age += elapsed
        self._rate_limited = abs(difference) > limit+1e-12
        self._angle_saturated = self._active and abs(self._pi_request()) > self.config.max_angle_rad
        self._advances += 1
        return self._angle, self._rate

    def snapshot(self):
        """Complete source, parameter, observer, limiter and output record."""
        proportional = self.config.kp*self._filtered_error
        integral = self.config.ki*self._integral
        return {
            'controller_id': 'bounded_heading_pi_v1',
            'measurement_source': GT_SOURCE,
            'measurement_is_imu_or_vio': False,
            'parameters': asdict(self.config),
            'error_definition': 'wrap(actual_world_head_heading_rad - reference_world_heading_rad)',
            'steering_convention': 'Positive correction in the audited common physical Yaw coordinate decreases world heading',
            'observation_time_s': self._time,
            'observation_dt_s': self._observe_dt,
            'actual_heading_rad': self._actual,
            'reference_heading_rad': self._reference,
            'reference_changed': self._reference_changed,
            'active': self._active,
            'raw_error_rad': self._raw_error,
            'filtered_error_rad': self._filtered_error,
            'integral_error_rad_s': self._integral,
            'proportional_term_rad': proportional,
            'integral_term_rad': integral,
            'unclipped_pi_request_rad': proportional+integral if self._active else 0.,
            'envelope': self._envelope,
            'desired_correction_rad': self._request,
            'common_yaw_correction_rad': self._angle,
            'common_yaw_correction_rate_rad_s': self._rate,
            'amplitude_saturated': self._angle_saturated,
            'rate_limited': self._rate_limited,
            'rate_limit_flag_scope': 'Most recent advance call',
            'integrator_held': self._integral_hold_reason is not None,
            'integrator_hold_reason': self._integral_hold_reason,
            'advance_dt_s': self._advance_dt,
            'observation_age_s': self._age,
            'observation_count': self._observations,
            'advance_count': self._advances,
        }
