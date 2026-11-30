"""Targets only; actual states must always be read from the articulation."""
import numpy as np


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


def targets(config, names, time_s, limits, duration_s=None):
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
