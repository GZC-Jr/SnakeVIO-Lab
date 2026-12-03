"""Observer geometry only; these fixtures are not native captures."""
from itertools import product
from types import SimpleNamespace
import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from snake_vio.simulation.replay import fixed_cameras


@pytest.mark.parametrize('heading', [0., math.pi/2, math.pi])
@pytest.mark.parametrize('side', ['left', 'right'])
def test_route_side_observer_is_broadside_and_frames_all_actual_body_bounds(heading, side):
    rotation = Rotation.from_euler('z', heading)
    local = np.asarray(list(product([-.1, .1], [-.04, .04], [-.03, .03])))
    poses = np.zeros((2, 2, 7))
    positions = np.array([[[0., 0., .1], [-.45, 0., .1]], [[.25, 0., .12], [-.2, 0., .12]]])
    poses[..., :3] = rotation.apply(positions.reshape(-1, 3)).reshape(positions.shape)
    poses[..., 3:] = rotation.as_quat()
    bounds = np.tile(local, (2, 1, 1))
    added = []
    spec = SimpleNamespace(worldbody=SimpleNamespace(add_camera=lambda **kwargs: added.append(kwargs)))
    cameras, recorded_bounds = fixed_cameras(spec, poses, bounds, 640, 480,
                                            reference_heading_rad=heading, observer_side=side)
    world = (poses[..., None, :3]+rotation.apply(local)[None, None]).reshape(-1, 3)
    low, high = world.min(0), world.max(0)
    target = (low+high)/2
    assert np.allclose(recorded_bounds['minimum_m'], low)
    assert np.allclose(recorded_bounds['maximum_m'], high)
    direction = rotation.apply([1., 0., 0.])
    left = rotation.apply([0., 1., 0.])
    side_offset = np.asarray(cameras[1]['position_world_m'])-target
    assert abs(side_offset @ direction) < 1e-12
    assert side_offset @ left * (1 if side == 'left' else -1) > 0
    for camera, actual in zip(cameras, added):
        assert np.array_equal(camera['position_world_m'], actual['pos'])
        q = np.asarray(camera['quaternion_world_camera_wxyz'])
        axes = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()
        view = (world-camera['position_world_m']) @ axes
        assert np.all(view[:, 2] < 0.)
        tangent = math.tan(math.radians(camera['fovy_deg']/2))
        assert np.all(abs(view[:, 1]) < -view[:, 2]*tangent)
        assert np.all(abs(view[:, 0]) < -view[:, 2]*tangent*640/480)


@pytest.mark.parametrize('heading,side', [(float('nan'), 'left'), (0., 'center')])
def test_observer_reference_rejects_invalid_geometry(heading, side):
    with pytest.raises(ValueError, match='Observer heading'):
        fixed_cameras(None, None, None, 640, 480, reference_heading_rad=heading, observer_side=side)
