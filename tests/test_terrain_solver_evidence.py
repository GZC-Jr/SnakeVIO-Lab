"""Full native-buffer decoding and strict degenerate-contact counterexamples."""
from types import SimpleNamespace

import numpy as np
import pytest

from snake_vio.simulation.terrain_contacts import (
    ContactPairPersistence, read_contact_solver_evidence, terrain_contact_observations,
)
from test_terrain_contacts import frame, manifest


class Buffer:
    """Read-only NumPy fixture with Warp's actual .shape/.numpy() interface."""

    def __init__(self, values):
        self.values = np.asarray(values)
        self.shape = self.values.shape
        self.device = 'cuda:0'  # Synthetic fixture of the capture's GPU metadata.

    def numpy(self):
        return self.values.copy()


def native_fixture(*, sparse=False):
    # Sentinels outside contact 2 ensure the reader selects the real row/column
    # offsets and does not mistake the entire buffer for an all-zero matrix.
    jacobian = np.full((1, 1, 128) if sparse else (1, 16, 8), 7., dtype=np.float32)
    efc = dict(force=Buffer(np.full((1, 16), .0006411789800040424, dtype=np.float32)),
        id=Buffer(np.repeat(np.arange(4), 4)[None, :]), type=Buffer(np.full((1, 16), 6)))
    if sparse:
        row_address = np.arange(16)[None, :]*5
        row_nnz = np.full((1, 16), 3)
        columns = np.zeros((1, 1, 128), dtype=int)
        for row in range(16):
            offset = row_address[0, row]
            columns[0, 0, offset:offset+3] = [5, 2, 0]
            if 8 <= row < 12:
                jacobian[0, 0, offset:offset+3] = 0.
        efc.update(J_rowadr=Buffer(row_address), J_rownnz=Buffer(row_nnz), J_colind=Buffer(columns))
    else:
        jacobian[0, 8:12, :] = 0.
    efc['J'] = Buffer(jacobian)
    data = SimpleNamespace(nworld=1, nacon=Buffer([3]), time=Buffer([11.970000241417438]),
        nefc=Buffer([12]), efc=SimpleNamespace(**efc), contact=SimpleNamespace(
            geom=Buffer([[0, 1]]*3), worldid=Buffer([0, 0, 0]), dim=Buffer([3, 3, 3]),
            efc_address=Buffer(np.arange(12).reshape((3, 4)))))
    model = SimpleNamespace(nv=6, is_sparse=sparse, opt=SimpleNamespace(cone=0))
    world_wrench = np.array([[0, 0, 2, 0, 0, 0], [0, 0, 1, 0, 0, 0], [0.]*6])
    return model, data, world_wrench


def observation(evidence, *, frame_values=None, distance=-3.9280230623717216e-8, step=14364):
    return terrain_contact_observations(manifest(), [[0, 1]]*3, [-.0001, -.0002, distance],
        [[2., 0, 0, 0, 0, 0], [1., 0, 0, 0, 0, 0], [.0025647159200161695, 0, 0, 0, 0, 0]],
        np.zeros((3, 3)), [frame([0, 0, 1]), frame([0, 0, 1]), np.zeros((3, 3)) if frame_values is None else frame_values],
        np.zeros((3, 3)), np.zeros((3, 6)), min_support_normal_world_z=.5, com_world_m=[0, 0, .1],
        efc_addresses=np.arange(12).reshape((3, 4)), solver_evidence=evidence, physics_step=step)


@pytest.mark.parametrize('sparse', [False, True])
def test_exact_zero_native_rows_are_preserved_without_phantom_load(sparse):
    model, data, world_wrench = native_fixture(sparse=sparse)
    evidence = read_contact_solver_evidence(model, data, [2], world_wrench, physics_step=14364)
    assert np.any(data.efc.J.numpy() != 0.)
    assert len(evidence['contacts'][0]['rows']) == 4
    row = evidence['contacts'][0]['rows'][0]
    assert row['column_indices'] == ([5, 2, 0] if sparse else list(range(8)))
    assert row['row_address'] == (40 if sparse else None)
    assert not np.any(row['jacobian_values'])
    result = observation(evidence)
    contact = result['contacts'][2]
    assert contact['category'] == contact['frame_status'] == 'degenerate_zero_jacobian'
    assert not contact['active'] and not contact['frame_valid']
    assert contact['normal_force_n'] == .0025647159200161695
    assert contact['penetration_m'] == 3.9280230623717216e-8
    assert contact['normal_on_robot_world'] is None
    assert contact['relative_tangential_velocity_world_m_s'] is None
    assert contact['slip_m_s'] is None
    assert contact['nearest_point_geom0_world_m'] is None
    assert result['support_normal_force_n'] == 3.
    assert result['counts']['support'] == 2
    assert all(row['category'] == 'support' for row in ContactPairPersistence().observe(.01, result['contacts']))
    # Degeneracy never exempts a real distance from the penetration safety gate.
    assert observation(evidence, distance=-.003)['max_penetration_m'] == .003


@pytest.mark.parametrize('sparse', [False, True])
@pytest.mark.parametrize('fault', ['nonzero_jacobian', 'nonzero_force_world', 'nonzero_torque_world',
    'missing_evidence', 'missing_row', 'wrong_contact', 'wrong_type', 'wrong_world', 'wrong_step',
    'partial_frame', 'nan_jacobian', 'truncated_columns', 'wrong_storage_shape', 'cpu_shadow', 'fake_zero_summary'])
def test_degenerate_classification_rejects_missing_or_nonzero_native_evidence(sparse, fault):
    model, data, world_wrench = native_fixture(sparse=sparse)
    evidence = read_contact_solver_evidence(model, data, [2], world_wrench, physics_step=14364)
    kwargs = {}
    row = evidence['contacts'][0]['rows'][0]
    if fault == 'nonzero_jacobian':
        row['jacobian_values'][-1] = 1e-30
    elif fault.startswith('nonzero_'):
        evidence['contacts'][0]['native_force_torque_world'][0 if fault == 'nonzero_force_world' else 5] = 1e-30
    elif fault == 'missing_evidence':
        evidence = None
    elif fault == 'missing_row':
        evidence['contacts'][0]['rows'].pop()
    elif fault == 'wrong_contact':
        row['constraint_id'] = 1
    elif fault == 'wrong_type':
        row['constraint_type'] = 0
    elif fault == 'wrong_world':
        evidence['contacts'][0]['world_id'] = 1
    elif fault == 'wrong_step':
        evidence['physics_step'] += 1
    elif fault == 'partial_frame':
        kwargs['frame_values'] = np.zeros((3, 3)); kwargs['frame_values'][0, 0] = 1e-30
    elif fault == 'nan_jacobian':
        row['jacobian_values'][0] = float('nan')
    elif fault == 'truncated_columns':
        row['column_indices'].pop()
    elif fault == 'wrong_storage_shape':
        evidence['layout']['jacobian_storage_shape'][2] = 2
    elif fault == 'cpu_shadow':
        evidence['layout']['device'] = 'cpu'
    else:
        evidence['contacts'][0]['rows'] = []
        evidence['contacts'][0]['zero_jacobian'] = True
    with pytest.raises(ValueError):
        observation(evidence, **kwargs)


@pytest.mark.parametrize('sparse', [False, True])
def test_native_readback_retains_nonzero_constraint_instead_of_inventing_zeros(sparse):
    model, data, world_wrench = native_fixture(sparse=sparse)
    # Mutate a real source buffer before the readback, not the serialized proof.
    if sparse:
        data.efc.J.values[0, 0, 40] = 1e-30
    else:
        data.efc.J.values[0, 8, 7] = 1e-30  # padded column must also be read
    evidence = read_contact_solver_evidence(model, data, [2], world_wrench, physics_step=14364)
    assert np.any(np.asarray(evidence['contacts'][0]['rows'][0]['jacobian_values']) != 0.)
    with pytest.raises(ValueError, match='not orthonormal'):
        observation(evidence)


def test_sparse_duplicate_columns_cannot_hide_a_missing_dof():
    model, data, world_wrench = native_fixture(sparse=True)
    evidence = read_contact_solver_evidence(model, data, [2], world_wrench, physics_step=14364)
    evidence['contacts'][0]['rows'][0]['column_indices'] = [5, 5, 0]
    with pytest.raises(ValueError, match='sparse Jacobian'):
        observation(evidence)
