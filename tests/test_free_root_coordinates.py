"""A free root's quaternion coordinates cannot be indexed like acceleration."""
import numpy as np
import pytest
from snake_vio.simulation.newton_coordinates import free_root_mapping, scalar_mapping


def example():
    return {'public_dof_names': ['a', 'b'], 'fixed_base': False,
        'dof_specifications': [{'name': 'a', 'native_joint_index': 1, 'kind': 'revolute'},
                               {'name': 'b', 'native_joint_index': 2, 'kind': 'revolute'}],
        'joint_types': [4, 1, 1], 'joint_dof_start': [0, 6, 7, 8]}


def test_free_root_maps_reordered_scalar_dofs_separately_from_qpos():
    result = free_root_mapping(example(), [[0, 1, 2, 3, 4, 5, 7, 6]], [0, 8, 7], [1, 9], [1, 8])
    assert result['public_to_mjc_dof'] == [7, 6]
    assert result['public_to_mjc_qpos'] == [8, 7]
    assert result['quaternion_coordinates'] == [3, 4, 5, 6]
    assert result['free_root_mjc_dof'] == list(range(6))
    acceleration = np.arange(8)*10
    np.testing.assert_array_equal(acceleration[result['public_to_mjc_dof']], [70, 60])


@pytest.mark.parametrize('mapping,qpos,qvel,starts', [
    ([[0, 1, 2, 3, 4, 5, 6, 6]], [1, 9], [1, 8], [0, 7, 8]),
    ([list(range(8))], [1, 8], [1, 8], [0, 7, 8]),
    ([list(range(8))], [1, 9], [1, 8], [0, 6, 8]),
])
def test_incomplete_or_overlapping_coordinate_maps_fail(mapping, qpos, qvel, starts):
    with pytest.raises(ValueError):
        free_root_mapping(example(), mapping, starts, qpos, qvel)


def test_old_scalar_contract_still_rejects_a_free_root():
    with pytest.raises(ValueError):
        scalar_mapping(example(), [list(range(8))], [0, 7, 8], [1, 9], [1, 8])
