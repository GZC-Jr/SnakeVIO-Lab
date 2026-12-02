"""Read-only native IMU bandwidth diagnostics, never a sensor correction.

The solver's full-rate acceleration evidence and the recorded sensor samples
remain unchanged. Spectral power describes this simulated signal; it is not a
claim about a physical IMU's analog bandwidth or a VIO accuracy result.
"""
from pathlib import Path
import hashlib
import json

import numpy as np
from scipy.signal import periodogram
from scipy.spatial.transform import Rotation

from snake_vio.common.io import load_yaml


def spectrum(values, physics_hz, sensor_hz):
    """Hann periodogram of all declared-window samples, with constant detrend."""
    values = np.asarray(values, dtype=float)
    if (values.ndim != 2 or values.shape[1] != 3 or len(values) < 4
            or not np.isfinite(values).all() or not 0 < sensor_hz <= physics_hz):
        raise ValueError('Expected finite N-by-3 evidence and positive ordered sample rates')
    frequency, psd = periodogram(values, fs=physics_hz, window='hann',
                                detrend='constant', scaling='density', axis=0)
    power = psd * (frequency[1] - frequency[0])
    total = float(power.sum())
    high = float(power[frequency > sensor_hz / 2].sum())
    scalar = psd.sum(axis=1)
    candidates = np.flatnonzero(frequency > sensor_hz / 2)
    peaks = candidates[np.argsort(scalar[candidates])[-5:][::-1]]
    return {
        'sample_count': len(values), 'physics_hz': physics_hz, 'sensor_hz': sensor_hz,
        'sensor_nyquist_hz': sensor_hz / 2,
        'axis_ac_power': power.sum(axis=0).tolist(),
        'combined_ac_vector_rms': float(np.sqrt(total)),
        'combined_above_nyquist_vector_rms': float(np.sqrt(high)),
        'combined_fraction_above_nyquist': high / total if total > 0 else 0.,
        'peak_frequency_hz': float(frequency[np.argmax(scalar)]) if total > 0 else None,
        'high_frequency_peaks': [
            {'frequency_hz': float(frequency[i]), 'sum_axis_psd': float(scalar[i]),
             'folded_sensor_frequency_hz': float(abs((frequency[i] + sensor_hz / 2) % sensor_hz - sensor_hz / 2))}
            for i in peaks if scalar[i] > 0],
        'method': 'Hann periodogram; constant detrend; sum of three axis powers; all samples in declared interval',
    }


def sample_indices(physics_steps, sensor_steps):
    """Require a complete solver trace and exact identities, without filling."""
    physics_steps, sensor_steps = np.asarray(physics_steps), np.asarray(sensor_steps)
    if (len(physics_steps) < 2 or not np.isfinite(physics_steps).all()
            or not np.equal(physics_steps, np.round(physics_steps)).all()
            or not np.all(np.diff(physics_steps) == 1)):
        raise ValueError('Full-rate physics identities are incomplete or nonintegral')
    if (len(sensor_steps) < 2 or not np.isfinite(sensor_steps).all()
            or not np.equal(sensor_steps, np.round(sensor_steps)).all()):
        raise ValueError('Sensor step identities must be finite integers')
    steps = sensor_steps.astype(np.int64)
    stride = int(steps[1] - steps[0])
    indices = steps - int(physics_steps[0])
    if (stride <= 0 or not np.all(np.diff(steps) == stride)
            or indices[0] != stride or indices[-1] != len(physics_steps) - 1
            or not np.array_equal(physics_steps[indices], sensor_steps)):
        raise ValueError('Sensor identities do not cover the complete physics trace at a fixed stride')
    return indices, stride


def _metric(values):
    values = np.asarray(values)
    return {'component_rmse': float(np.sqrt(np.mean(values ** 2))),
            'axis_rmse': np.sqrt(np.mean(values ** 2, axis=0)).tolist(),
            'maximum_vector_norm': float(np.linalg.norm(values, axis=1).max())}


def analyze_rollout(source, *, start_s=5., end_s=57.):
    """Compare unmodified native samples with actual full-rate solver evidence."""
    source = Path(source).resolve(strict=True)
    if not np.isfinite([start_s, end_s]).all() or not 0 <= start_s < end_s:
        raise ValueError('Declare a finite positive time interval before analysis')
    names = ('imu0/physics_state.csv', 'imu0/state.csv', 'imu0/data.csv',
             'groundtruth/imu_pose.csv', 'calibration/imu.yaml', 'metadata.yaml',
             'capture_config.yaml', 'newton_model.json')
    hashes = {name: hashlib.sha256((source / name).read_bytes()).hexdigest() for name in names}
    read = lambda name: np.genfromtxt(source / name, delimiter=',', names=True, dtype=float)
    vec = lambda rows, prefix: np.column_stack([rows[prefix + axis] for axis in 'xyz'])
    quat = lambda rows, prefix: np.column_stack([rows[prefix + axis] for axis in 'xyzw'])
    physics, state, imu, pose = [read(name) for name in names[:4]]
    meta, config = load_yaml(source / 'metadata.yaml'), load_yaml(source / 'capture_config.yaml')
    mount = np.asarray(load_yaml(source / 'calibration/imu.yaml')['T_head_imu0'])
    model = json.loads((source / 'newton_model.json').read_text())
    ids, stride = sample_indices(physics['physics_step'], state['physics_step'])
    dt = float(meta['actual_physics_dt_s'])
    t = (physics['physics_step'] - meta['simulation_origin_physics_step']) * dt
    if t[0] != 0 or end_s > t[-1] + 1e-9:
        raise ValueError('Declared interval extends beyond recorded evidence')
    for timestamps in (state['timestamp_ns'], pose['timestamp_ns'], physics['timestamp_ns'][ids]):
        if not np.array_equal(timestamps, imu['timestamp_ns']):
            raise ValueError('Sensor and physics/GT source identities disagree')
    whole = (t >= start_s) & (t < end_s)
    sampled = whole[ids]
    rotation = Rotation.from_quat(quat(physics, 'pose_q'))
    site_rotation = rotation * Rotation.from_matrix(mount[:3, :3])
    head_id = model['native_body_labels'].index(meta['imu_parent_body'])
    offset = rotation.apply(mount[:3, 3] - np.asarray(model['body_com_m'][head_id]))
    velocity, omega = vec(physics, 'v_com_w_'), vec(physics, 'omega_w_')
    acceleration, alpha = vec(physics, 'a_com_w_'), vec(physics, 'alpha_w_')
    site_acceleration = acceleration + np.cross(alpha, offset) + np.cross(omega, np.cross(omega, offset))
    site_velocity = velocity + np.cross(omega, offset)
    gravity = np.asarray(config['simulation']['gravity_world_m_s2'])
    force = site_rotation.inv().apply(site_acceleration - gravity)
    native = vec(imu, 'f')
    native_world = Rotation.from_quat(quat(pose, 'q')).apply(native) + gravity
    position = vec(pose, 'p')
    fd = np.gradient(np.gradient(position, imu['timestamp_ns'] * 1e-9, axis=0, edge_order=2),
                     imu['timestamp_ns'] * 1e-9, axis=0, edge_order=2)
    ends = ids[(t[ids - stride] >= start_s) & (t[ids] < end_s)]
    if len(ends) < 2 or int(sampled.sum()) < 4:
        raise ValueError('Declared interval has insufficient native evidence')
    intervals = {}
    for label, a, v in (('head_com', acceleration, velocity), ('head_angular', alpha, omega),
                        ('imu_site', site_acceleration, site_velocity)):
        averaged = np.stack([a[k - stride + 1:k + 1].mean(axis=0) for k in ends])
        delta = v[ends] - v[ends - stride]
        intervals[label] = {
            'count': len(ends),
            'full_rate_rectangle_increment_error': _metric(averaged * stride * dt - delta),
            'sensor_rate_endpoint_increment_error': _metric(a[ends] * stride * dt - delta),
            'endpoint_vs_full_rate_interval_average': _metric(a[ends] - averaged),
        }
    result = {
        'schema_version': 1, 'source_rollout': str(source), 'input_sha256': hashes,
        'declared_interval_s': [start_s, end_s], 'interval_semantics': 'start inclusive, end exclusive',
        'actual_physics_interval_s': [float(t[whole][0]), float(t[whole][-1])],
        'physics_samples': int(whole.sum()), 'native_samples': int(sampled.sum()),
        'physics_dt_s': dt, 'sensor_stride': stride,
        'native_force_vs_full_rate_state': _metric(force[ids] - native),
        'pose_fd_at_sensor_rate_vs_native_world_acceleration': _metric((fd - native_world)[sampled]),
        'interval_integration': intervals,
        'spectra': {label: spectrum(values[whole], 1 / dt, 1 / (dt * stride)) for label, values in (
            ('head_com_acceleration_world', acceleration), ('head_angular_acceleration_world', alpha),
            ('imu_site_acceleration_world', site_acceleration), ('imu_specific_force_sensor', force))},
        'scope': 'Read-only diagnostics. No native measurement is filtered, shifted, replaced or exported.',
        'limitations': [
            'Power above the 200 Hz sensor Nyquist frequency cannot be resolved by the recorded IMU stream.',
            'Full-rate evidence is simulated solver acceleration, not independent physical hardware ground truth.',
            '100 Hz contact snapshots cannot attribute individual high-frequency components to contact events.',
            'These diagnostics establish neither VIO accuracy nor robustness.'],
    }
    if hashes != {name: hashlib.sha256((source / name).read_bytes()).hexdigest() for name in names}:
        raise RuntimeError('Source changed during read-only analysis')
    return result


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('rollout', type=Path)
    parser.add_argument('--start-s', type=float, default=5.)
    parser.add_argument('--end-s', type=float, default=57.)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args(argv)
    result = analyze_rollout(args.rollout, start_s=args.start_s, end_s=args.end_s)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
