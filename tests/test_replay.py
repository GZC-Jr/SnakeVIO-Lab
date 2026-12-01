"""Measured-pose replay must interpolate rotations and reject corrupt clocks."""
import csv
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from snake_vio.simulation.replay import read_poses, sample_poses


def test_replay_interpolates_translation_and_shortest_rotation_on_one_clock():
    stamps = np.array([1000000000, 2000000000], dtype=np.int64)
    poses = np.zeros((2, 2, 7))
    poses[:, :, 0] = [[0, 1], [2, 3]]
    poses[0, :, 3:] = Rotation.from_euler('z', 170, degrees=True).as_quat()
    poses[1, :, 3:] = Rotation.from_euler('z', -170, degrees=True).as_quat()
    requested = np.array([stamps[0], 1500000000, stamps[-1]])
    sampled, left, right, alpha = sample_poses(stamps, poses, requested)
    np.testing.assert_allclose(sampled[:, :, 0], [[0, 1], [1, 2], [2, 3]])
    rotation = Rotation.from_quat(sampled[1, :, 3:])
    np.testing.assert_allclose(rotation.apply([[1, 0, 0], [1, 0, 0]]), [[-1, 0, 0], [-1, 0, 0]], atol=1e-12)
    np.testing.assert_array_equal(stamps[left] + alpha * (stamps[right] - stamps[left]), requested)
    with pytest.raises(ValueError, match='outside'):
        sample_poses(stamps, poses, np.array([stamps[-1] + 1]))


@pytest.mark.parametrize('fault', ['incomplete', 'duplicate', 'reversed', 'nan', 'quaternion', 'single'])
def test_corrupt_recorded_frames_are_rejected(tmp_path, fault):
    rows = [[t, body, 0, 0, 0, 0, 0, 0, 1] for t in (1, 2) for body in ('head', 'tail')]
    if fault == 'incomplete':
        rows.pop()
    elif fault == 'duplicate':
        rows[-1][1] = 'head'
    elif fault == 'reversed':
        rows = rows[2:] + rows[:2]
    elif fault == 'nan':
        rows[-1][2] = float('nan')
    elif fault == 'quaternion':
        rows[-1][-1] = 2
    elif fault == 'single':
        rows = rows[:2]
    path = tmp_path / 'poses.csv'
    with path.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['timestamp_ns', 'body', 'px', 'py', 'pz', 'qx', 'qy', 'qz', 'qw'])
        writer.writerows(rows)
    with pytest.raises(ValueError):
        read_poses(path, ['head', 'tail'])
