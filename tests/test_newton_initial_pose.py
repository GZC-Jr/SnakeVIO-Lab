"""World placement preserves the installed SDK quaternion convention."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from snake_vio.simulation.newton_scene import robot_initial_pose


def test_initial_yaw_rotates_robot_forward_without_rotating_source_terrain():
    quaternion = Rotation.from_euler('z', 90, degrees=True).as_quat()
    pose = robot_initial_pose({'world_translation_m': [2., -3., .2],
                               'world_quaternion_xyzw': quaternion})
    assert pose['pos'] == (2., -3., .2)
    np.testing.assert_allclose(Rotation.from_quat(pose['rot']).apply([1., 0., 0.]),
                               [0., 1., 0.], atol=1e-14)
    assert robot_initial_pose({'world_translation_m': [0., 0., .048]})['rot'] == (0., 0., 0., 1.)


@pytest.mark.parametrize('quaternion', [[0., 0., 0., 0.], [0., 0., 0., 2.],
                                       [0., 0., 1.], [0., 0., float('nan'), 1.]])
def test_invalid_initial_rotation_is_rejected_without_silent_normalization(quaternion):
    with pytest.raises(ValueError, match='unit XYZW'):
        robot_initial_pose({'world_translation_m': [0., 0., 0.],
                            'world_quaternion_xyzw': quaternion})
