"""Joint-space waves and uniform yaw steering, without a simulator SDK.

The reference equation is q0 + A sin(2 pi f t + phi), phi = phi0 - k s.
This project keeps numerical targets as NumPy arrays; only the simulator adapter
converts them to device tensors. No wall clock, root motion or SDK dependency.
"""
from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np


def _yaw_steering_data(steering):
    """Validate the command schema and return explicit signs and angle knots.

    Angles describe one physical yaw rotation, with each supplied sign mapping
    it to a native joint coordinate. Keyframe times use the simulation clock;
    adjacent angles blend with a quintic, holding the first/last angle outside
    the interval. The gait's envelope also applies to this command.
    """
    if not isinstance(steering, Mapping) or set(steering) - {
            'joint_direction_sign', 'angle_rad', 'keyframes'}:
        raise ValueError('Invalid yaw_steering fields')
    signs = steering.get('joint_direction_sign')
    if not isinstance(signs, Mapping) or not signs:
        raise ValueError('Yaw steering requires an explicit nonempty joint_direction_sign mapping')
    if any(isinstance(sign, (bool, np.bool_)) or sign not in (-1, 1) for sign in signs.values()):
        raise ValueError('Yaw steering direction signs must be -1 or +1')
    # An extends-based recipe can explicitly clear its inherited scalar when
    # replacing it with a time sequence. Two active commands remain invalid.
    has_angle = steering.get('angle_rad') is not None
    if has_angle == ('keyframes' in steering):
        raise ValueError('Yaw steering requires either angle_rad or keyframes')
    if has_angle:
        times = np.array([0.])
        try:
            angles = np.asarray([steering['angle_rad']], dtype=float)
        except (TypeError, ValueError) as error:
            raise ValueError('Yaw steering angle_rad must be a finite scalar') from error
        if angles.shape != (1,) or not np.isfinite(angles).all():
            raise ValueError('Yaw steering angle_rad must be a finite scalar')
    else:
        entries = steering['keyframes']
        if (not isinstance(entries, Sequence) or len(entries) < 2
                or any(not isinstance(entry, Mapping) or set(entry) != {'time_s', 'angle_rad'}
                       for entry in entries)):
            raise ValueError('Yaw steering keyframes require at least two time_s/angle_rad entries')
        try:
            knots = np.asarray([[entry['time_s'], entry['angle_rad']] for entry in entries], dtype=float)
        except (TypeError, ValueError) as error:
            raise ValueError('Yaw steering keyframes must contain finite scalar values') from error
        if knots.shape != (len(entries), 2) or not np.isfinite(knots).all():
            raise ValueError('Yaw steering keyframes must contain finite scalar values')
        times, angles = knots.T
        if times[0] < 0 or np.any(np.diff(times) <= 0):
            raise ValueError('Yaw steering keyframe times must be nonnegative and strictly increasing')
    return signs, times, angles


def sinusoid_state(time_s, *, neutral, amplitude, frequency_hz, phase_rad,
                   envelope=(1., 0., 0.)):
    """Position and exact first/second derivatives, including a smooth envelope."""
    if not np.isfinite(time_s) or time_s < 0:
        raise ValueError('Simulation time must be finite and nonnegative')
    e, ed, edd = envelope
    w = 2*np.pi*np.asarray(frequency_hz)
    angle = w*time_s + phase_rad
    sine, cosine = np.sin(angle), np.cos(angle)
    amplitude = np.asarray(amplitude)
    return (neutral + amplitude*e*sine,
            amplitude*(ed*sine + w*e*cosine),
            amplitude*((edd-w*w*e)*sine + 2*w*ed*cosine))


@dataclass
class SnakeGaitConfig:
    """Parameters keyed by verified joint names; angles rad, coordinates metres."""
    amplitude_rad: Mapping[str, float]
    neutral_position_rad: Mapping[str, float]
    frequency_hz: float
    phase_rad: Mapping[str, float] = field(default_factory=dict)
    enabled: Mapping[str, bool] | None = None
    soft_limits_rad: Mapping[str, Sequence[float]] | None = None
    body_coordinate_m: Mapping[str, float] | None = None
    wave_number_rad_per_m: float | None = None
    initial_phase_rad: float = 0.
    direction_sign: Mapping[str, int] = field(default_factory=dict)
    phase_offset_rad: Mapping[str, float] = field(default_factory=dict)
    yaw_steering: Mapping | None = None

    def validate(self):
        names = set(self.amplitude_rad)
        if not names or names != set(self.neutral_position_rad):
            raise ValueError('Amplitude and neutral position must name the same nonempty joint set')
        if not np.isfinite(self.frequency_hz) or self.frequency_hz < 0:
            raise ValueError('frequency_hz must be finite and nonnegative')
        if not np.isfinite(self.initial_phase_rad):
            raise ValueError('initial_phase_rad must be finite')
        for key in ('amplitude_rad', 'neutral_position_rad', 'phase_rad', 'phase_offset_rad', 'body_coordinate_m'):
            values = getattr(self, key) or {}
            if set(values) - names or not all(np.isfinite(x) for x in values.values()):
                raise ValueError(f'{key} contains unknown joints or nonfinite values')
        if set(self.phase_rad) & set(self.phase_offset_rad):
            raise ValueError('Use either an explicit phase or a spatial phase offset for each joint')
        if self.phase_offset_rad and self.wave_number_rad_per_m is None:
            raise ValueError('Spatial phase offsets require a wave number')
        if any(x < 0 for x in self.amplitude_rad.values()):
            raise ValueError('Use direction_sign for axis orientation; amplitudes must be nonnegative')
        for key in ('enabled', 'soft_limits_rad', 'direction_sign'):
            if set(getattr(self, key) or {}) - names:
                raise ValueError(f'{key} contains unknown joints')
        if any(x not in (-1, 1) for x in self.direction_sign.values()):
            raise ValueError('direction_sign must be -1 or +1')
        if self.enabled is not None and any(type(x) is not bool for x in self.enabled.values()):
            raise ValueError('enabled values must be booleans')
        if self.wave_number_rad_per_m is not None:
            if not np.isfinite(self.wave_number_rad_per_m) or self.body_coordinate_m is None:
                raise ValueError('A finite wave number requires body_coordinate_m')
            missing = names - set(self.phase_rad) - set(self.body_coordinate_m)
            if missing:
                raise ValueError(f'Missing body coordinates for {sorted(missing)}')
        for name, bounds in (self.soft_limits_rad or {}).items():
            if len(bounds) != 2 or not np.isfinite(bounds).all() or bounds[0] > bounds[1]:
                raise ValueError(f'Invalid soft limits for {name}')
            if not bounds[0] <= self.neutral_position_rad[name] <= bounds[1]:
                raise ValueError(f'Neutral position outside soft limits: {name}')
        if self.yaw_steering is not None:
            signs, _, angles = _yaw_steering_data(self.yaw_steering)
            if set(signs) - names:
                raise ValueError('Yaw steering contains unknown joints')
            for name, sign in signs.items():
                if self.amplitude_rad[name] != 0 or self.neutral_position_rad[name] != 0:
                    raise ValueError(f'{name}: yaw steering requires zero sinusoid amplitude and neutral position')
                if not (self.enabled or {}).get(name, True):
                    raise ValueError(f'{name}: yaw steering joint must be enabled')
                if sign != self.direction_sign.get(name, 1):
                    raise ValueError(f'{name}: yaw steering direction sign differs from the gait mapping')
                low, high = (self.soft_limits_rad or {}).get(name, (-np.inf, np.inf))
                if np.any(sign*angles < low) or np.any(sign*angles > high):
                    raise ValueError(f'{name}: uniform yaw steering command exceeds soft limits')


class SnakeGaitReference:
    """Deterministic name-ordered targets, with explicit phase taking precedence."""
    def __init__(self, selected_joint_names: Sequence[str], config: SnakeGaitConfig):
        self.joint_names = list(selected_joint_names)
        if not self.joint_names or len(set(self.joint_names)) != len(self.joint_names):
            raise ValueError('Selected joint names must be nonempty and unique')
        config.validate()
        if set(self.joint_names) - set(config.amplitude_rad):
            raise ValueError('Selected joints have no gait parameters')
        self.cfg = config
        self.neutral = np.array([config.neutral_position_rad[n] for n in self.joint_names])
        self.amplitude = np.array([config.amplitude_rad[n]*config.direction_sign.get(n, 1)
                                   if (config.enabled or {}).get(n, True) else 0.
                                   for n in self.joint_names])
        self.phase = np.array([self._phase_for(n) for n in self.joint_names])
        self.limits = np.array([(config.soft_limits_rad or {}).get(n, (-np.inf, np.inf))
                                for n in self.joint_names])
        self.steering_indices = np.array([], dtype=int)
        if config.yaw_steering is not None:
            signs, self.steering_times, self.steering_angles = _yaw_steering_data(config.yaw_steering)
            if set(signs) - set(self.joint_names):
                raise ValueError('All yaw steering joints must be selected')
            self.steering_indices = np.array([self.joint_names.index(name) for name in signs], dtype=int)
            self.steering_signs = np.array(list(signs.values()))

    def _phase_for(self, name):
        if name in self.cfg.phase_rad:
            return float(self.cfg.phase_rad[name])
        if self.cfg.wave_number_rad_per_m is not None:
            return (self.cfg.initial_phase_rad
                    - self.cfg.wave_number_rad_per_m*self.cfg.body_coordinate_m[name]
                    + self.cfg.phase_offset_rad.get(name, 0.))
        return 0.

    def _steering_state(self, time_s):
        """One physical yaw angle and its exact first/second time derivatives."""
        index = int(np.searchsorted(self.steering_times, time_s, side='right'))
        if index == 0:
            return self.steering_angles[0], 0., 0.
        if index == len(self.steering_times):
            return self.steering_angles[-1], 0., 0.
        width = self.steering_times[index] - self.steering_times[index-1]
        u = (time_s - self.steering_times[index-1])/width
        delta = self.steering_angles[index] - self.steering_angles[index-1]
        blend = np.clip(u**3*(10.-15.*u+6.*u*u), 0., 1.)
        slope = 30.*u*u*(1.-u)**2/width
        curvature = 60.*u*(1.-u)*(1.-2.*u)/width**2
        return self.steering_angles[index-1] + delta*blend, delta*slope, delta*curvature

    def compute_state(self, sim_time_s, *, envelope=(1., 0., 0.)):
        q, v, a = sinusoid_state(sim_time_s, neutral=self.neutral, amplitude=self.amplitude,
            frequency_hz=self.cfg.frequency_hz, phase_rad=self.phase, envelope=envelope)
        if self.steering_indices.size:
            if not np.isfinite(envelope).all():
                raise ValueError('Yaw steering envelope must be finite')
            e, ed, edd = envelope
            angle, rate, acceleration = self._steering_state(sim_time_s)
            indices, signs = self.steering_indices, self.steering_signs
            q[indices] = signs*e*angle
            v[indices] = signs*(ed*angle + e*rate)
            a[indices] = signs*(edd*angle + 2.*ed*rate + e*acceleration)
            if (np.any(q[indices] < self.limits[indices, 0])
                    or np.any(q[indices] > self.limits[indices, 1])):
                raise ValueError('Uniform yaw steering exceeds soft limits; refusing unequal clipped angles')
        saturated = (q <= self.limits[:, 0]) | (q >= self.limits[:, 1])
        q = np.clip(q, self.limits[:, 0], self.limits[:, 1])
        return q, np.where(saturated, 0., v), np.where(saturated, 0., a)

    def compute_position_targets(self, sim_time_s):
        return self.compute_state(sim_time_s)[0]

    def compute_velocity_targets(self, sim_time_s):
        return self.compute_state(sim_time_s)[1]

    def resolve_joint_indices(self, articulation_joint_names):
        names = list(articulation_joint_names)
        if len(set(names)) != len(names):
            raise ValueError('Actual articulation contains duplicate joint names')
        missing = set(self.joint_names) - set(names)
        if missing:
            raise ValueError(f'Gait joints missing from actual articulation: {sorted(missing)}')
        return [names.index(n) for n in self.joint_names]


def gait_from_config(motion):
    """Build once per simulation, using the recipe's explicit selected order."""
    return SnakeGaitReference(motion['selected_joint_names'], SnakeGaitConfig(**motion['gait']))
