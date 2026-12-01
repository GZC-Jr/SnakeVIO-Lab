"""Targets only; actual states must always be read from the articulation."""
import numpy as np
from snake_vio.motion.gait import gait_from_config, sinusoid_state


def smoothstep(value):
    """Quintic blend with zero first and second derivatives at both ends."""
    u = np.clip(value, 0., 1.)
    return u**3 * (10. - 15.*u + 6.*u*u)


def slide_target(config, time_s, duration_s):
    """Integrate a quintic velocity ramp analytically; return m, m/s, m/s²."""
    rest, ramp, speed = (float(config[key]) for key in ('rest_s', 'ramp_s', 'speed_m_s'))
    cruise = duration_s - 2*rest - 2*ramp
    if rest <= 0 or ramp <= 0 or cruise < 0 or speed < 0:
        raise ValueError('Slide duration must contain both rests and ramps')
    t = float(time_s) - rest
    def integral(u):
        return 2.5*u**4 - 3.*u**5 + u**6
    def slope(u):
        return 30.*u*u*(1.-u)**2
    if t <= 0:
        return 0., 0., 0.
    if t < ramp:
        u = t/ramp
        return speed*ramp*integral(u), speed*smoothstep(u), speed/ramp*slope(u)
    if t < ramp+cruise:
        return speed*(t-.5*ramp), speed, 0.
    if t < 2*ramp+cruise:
        u = (t-ramp-cruise)/ramp
        return speed*(.5*ramp+cruise+ramp*(u-integral(u))), speed*(1.-smoothstep(u)), -speed/ramp*slope(u)
    return speed*(cruise+ramp), 0., 0.


def envelope_state(time_s, duration_s, rest_s, ramp_s):
    """Quintic start/stop envelope and analytic derivatives in 1/s and 1/s²."""
    if rest_s <= 0 or ramp_s <= 0 or duration_s < 2*(rest_s+ramp_s):
        raise ValueError('Excitation must contain two rests and ramps')
    def blend(t):
        u = np.clip(t/ramp_s, 0., 1.)
        if t <= 0 or t >= ramp_s:
            return float(smoothstep(u)), 0., 0.
        return float(smoothstep(u)), 30*u*u*(1-u)**2/ramp_s, 60*u*(1-u)*(1-2*u)/ramp_s**2
    a, ad, add = blend(time_s-rest_s)
    b, bd, bdd = blend(duration_s-rest_s-time_s)
    return a*b, ad*b-a*bd, add*b-2*ad*bd+a*bdd


def excitation_entries(config):
    """Expand explicit topological groups; phase is rad per effective group segment."""
    entries = list(config.get('excitation', []))
    for group_name, group in config.get('wave_groups', {}).items():
        for entry in group['joints']:
            entries.append(dict(entry, group=group_name, amplitude_rad=group['amplitude_rad'],
                frequency_hz=group['frequency_hz'], offset_rad=group['offset_rad'],
                phase_rad=group['phase_offset_rad']-entry['topology_position']*group['phase_step_rad_per_segment']))
    if len({e['joint'] for e in entries}) != len(entries):
        raise ValueError('Duplicate excitation joints')
    return entries


def target_state(config, names, time_s, limits, duration_s):
    """Return position, velocity and acceleration; never substitute for actual state."""
    if config['mode'] == 'joint_traveling_wave':
        gait = gait_from_config(config)
        q = np.full(len(names), float(config.get('target_rad', 0.)))
        v, a = np.zeros(len(names)), np.zeros(len(names))
        envelope = config.get('envelope')
        blend = envelope_state(time_s, duration_s, envelope['rest_s'], envelope['ramp_s']) if envelope else (1., 0., 0.)
        indices = gait.resolve_joint_indices(names)
        q[indices], v[indices], a[indices] = gait.compute_state(time_s, envelope=blend)
        for name, value in zip(names, q):
            if not limits[name][0] <= value <= limits[name][1]:
                raise ValueError(f'{name}: target outside audited limits')
        return q, v, a
    if config['mode'] != 'articulated_spatial_wave':
        raise ValueError('Analytic full-state targets require an articulated wave recipe')
    q = np.full(len(names), float(config.get('target_rad', 0.)))
    v, a = np.zeros(len(names)), np.zeros(len(names))
    si = names.index(config['slide']['joint'])
    q[si], v[si], a[si] = slide_target(config['slide'], time_s, duration_s)
    rest, ramp = config['slide']['rest_s'], config['slide']['ramp_s']
    e, ed, edd = envelope_state(time_s, duration_s, rest, ramp)
    for entry in excitation_entries(config):
        i = names.index(entry['joint'])
        amplitude = entry.get('direction_sign', 1)*entry['amplitude_rad']
        phase = entry['phase_rad']-2*np.pi*entry['frequency_hz']*rest
        q[i], v[i], a[i] = sinusoid_state(time_s, neutral=entry['offset_rad'],
            amplitude=amplitude, frequency_hz=entry['frequency_hz'], phase_rad=phase, envelope=(e, ed, edd))
    for name, value in zip(names, q):
        if not limits[name][0] <= value <= limits[name][1]:
            raise ValueError(f'{name}: target outside audited limits')
    return q, v, a


def targets(config, names, time_s, limits, duration_s=None):
    if config['mode'] in ('articulated_spatial_wave', 'joint_traveling_wave'):
        return target_state(config, names, time_s, limits, duration_s)[0]
    result = np.full(len(names), float(config.get("target_rad", 0.)))
    if config["mode"] == "sinusoid":
        index = names.index(config["joint"])
        result[index] = config["offset_rad"] + config["amplitude_rad"] * np.sin(2 * np.pi * config["frequency_hz"] * time_s)
    elif config['mode'] == 'synthetic_slide':
        if duration_s is None:
            raise ValueError('Synthetic slide requires the actual capture duration')
        result[names.index(config['slide']['joint'])] = slide_target(config['slide'], time_s, duration_s)[0]
        rest, ramp = config['slide']['rest_s'], config['slide']['ramp_s']
        envelope = smoothstep((time_s-rest)/ramp)*smoothstep((duration_s-rest-time_s)/ramp)
        for entry in config['excitation']:
            result[names.index(entry['joint'])] = entry['offset_rad'] + envelope*entry['amplitude_rad']*np.sin(
                2*np.pi*entry['frequency_hz']*(time_s-rest)+entry['phase_rad'])
    elif config["mode"] != "position_drive":
        raise ValueError(f"Unsupported motion mode: {config['mode']}")
    for name, value in zip(names, result):
        low, high = limits[name]
        if not low <= value <= high:
            raise ValueError(f"{name}: target outside audited limits")
    return result
