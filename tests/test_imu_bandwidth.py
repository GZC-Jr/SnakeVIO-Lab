"""Known signals distinguish genuine unresolved power from a faster waveform."""
import numpy as np
import pytest

from snake_vio.evaluation.imu_bandwidth import sample_indices, spectrum


def test_unresolved_150_hz_signal_folds_to_50_hz_at_200_hz():
    t = np.arange(7200) / 1200
    samples = np.column_stack((np.sin(2 * np.pi * 150 * t), np.zeros_like(t), np.zeros_like(t)))
    full = spectrum(samples, 1200, 200)
    sampled = spectrum(samples[::6], 200, 200)
    assert full['combined_fraction_above_nyquist'] > .999
    assert full['peak_frequency_hz'] == pytest.approx(150)
    assert full['high_frequency_peaks'][0]['folded_sensor_frequency_hz'] == pytest.approx(50)
    assert sampled['peak_frequency_hz'] == pytest.approx(50)


def test_slow_signal_and_constant_gravity_do_not_create_high_frequency_power():
    t = np.arange(7200) / 1200
    samples = np.column_stack((np.sin(2 * np.pi * .5 * t), np.zeros_like(t), np.full_like(t, 9.81)))
    assert spectrum(samples, 1200, 200)['combined_fraction_above_nyquist'] < 1e-20
    constant = spectrum(np.zeros((100, 3)), 1200, 200)
    assert constant['combined_fraction_above_nyquist'] == 0
    assert constant['peak_frequency_hz'] is None


def test_missing_or_reused_step_is_rejected_without_filling():
    physics = np.arange(2400, 2521)
    sensor = np.arange(2406, 2521, 6)
    indices, stride = sample_indices(physics, sensor)
    assert stride == 6
    assert np.array_equal(physics[indices], sensor)
    with pytest.raises(ValueError):
        sample_indices(np.delete(physics, 12), sensor)
    with pytest.raises(ValueError):
        sample_indices(physics, np.r_[sensor[:3], sensor[2:]])
    with pytest.raises(ValueError):
        sample_indices(physics, sensor[:-1])
