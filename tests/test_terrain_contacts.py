"""Physical contact-frame, two-body velocity and declared-role regression checks."""
from copy import deepcopy

import numpy as np
import pytest

from snake_vio.simulation.terrain_contacts import (
    MANIFEST_SCHEMA, ContactPairPersistence, compile_contact_manifest, terrain_contact_observations,
)


def manifest(*, surface_role='terrain_support', dynamic=False):
    model = dict(body_indices=[0, 1], shape_labels=['/terrain', '/robot/a', '/robot/b'],
                 shape_body_indices=[2 if dynamic else -1, 0, 1])
    declared = dict(schema=MANIFEST_SCHEMA, entries=[dict(prim_path_prefix='/terrain', role=surface_role,
        surface_id='source_patch', source_prim_path='/Original/Mesh', source_asset_sha256='a'*64)])
    return compile_contact_manifest(declared, model, [0, 1, 2], model['shape_body_indices'])


def frame(normal):
    normal = np.asarray(normal, dtype=float)
    normal /= np.linalg.norm(normal)
    tangent = np.cross(normal, [1., 0, 0])
    if np.linalg.norm(tangent) < .1:
        tangent = np.cross(normal, [0., 1, 0])
    tangent /= np.linalg.norm(tangent)
    return np.array([normal, tangent, np.cross(normal, tangent)])


def observe(*, normal=(0, 0, 1), pair=(0, 1), roles=None, velocity=None, centers=None,
            force=2., distance=-.001, point=(0, 0, 0)):
    roles = roles or manifest()
    return terrain_contact_observations(roles, [pair], [distance], [[force, 0, 0, 0, 0, 0]],
        [point], [frame(normal)], np.zeros((3, 3)) if centers is None else centers,
        np.zeros((3, 6)) if velocity is None else velocity,
        min_support_normal_world_z=.5, com_world_m=[0, 0, .1])


def test_normal_motion_on_slope_has_no_tangential_slip():
    normal = np.array([.6, 0, .8])
    velocity = np.zeros((3, 6)); velocity[0, :3] = normal
    result = observe(normal=normal, velocity=velocity)
    assert result['body_support_normal_force_n'] == pytest.approx([2, 0])
    assert result['body_support_slip_m_s'] == pytest.approx([0, 0], abs=1e-15)
    assert result['support_normal_world'] == pytest.approx(normal)


def test_dynamic_surface_uses_both_material_point_velocities():
    velocity = np.zeros((3, 6)); velocity[[0, 2], 0] = 1.
    result = observe(roles=manifest(dynamic=True), velocity=velocity)
    assert result['body_support_slip_m_s'][0] == pytest.approx(0.)
    assert result['contacts'][0]['point_velocity_geom0_world_m_s'] == [1., 0., 0.]
    velocity[2, 0] = .25
    assert observe(roles=manifest(dynamic=True), velocity=velocity)['body_support_slip_m_s'][0] == pytest.approx(.75)


def test_static_surface_is_zero_and_rolling_uses_com_lever_arm():
    centers = np.zeros((3, 3)); centers[0, 2] = 1
    velocity = np.zeros((3, 6)); velocity[0, [0, 4]] = 1
    result = observe(centers=centers, velocity=velocity)
    assert result['body_support_slip_m_s'][0] == pytest.approx(0.)
    assert result['contacts'][0]['point_velocity_geom0_world_m_s'] == [0., 0., 0.]


def test_reversed_pair_preserves_robot_support_direction():
    forward = observe()
    reverse = observe(pair=(1, 0), normal=(0, 0, -1))
    assert reverse['body_support_normal_force_n'] == pytest.approx(forward['body_support_normal_force_n'])
    assert reverse['contacts'][0]['normal_on_robot_world'] == pytest.approx([0, 0, 1])
    assert reverse['contacts'][0]['force_on_geom1_world_n'] == pytest.approx([0, 0, -2])


@pytest.mark.parametrize('role,normal,category', [
    ('obstacle', [0, 0, 1], 'obstacle'), ('terrain_support', [1, 0, 0], 'obstacle'),
    ('diagnostic_support', [0, 0, 1], 'diagnostic')])
def test_static_contact_is_not_automatically_support(role, normal, category):
    result = observe(roles=manifest(surface_role=role), normal=normal)
    assert result['counts'][category] == 1
    assert result['counts']['support'] == 0
    assert result['body_support_normal_force_n'].sum() == 0


def test_self_contact_is_separate_and_penetration_is_not_force_filtered():
    result = observe(pair=(1, 2))
    assert result['counts']['self'] == 1
    assert result['counts']['support'] == 0
    empty_force = observe(force=0, distance=-.003)
    assert empty_force['counts']['support'] == 0
    assert empty_force['max_penetration_m'] == .003
    assert observe(distance=.0001)['counts']['support'] == 0


def test_actual_compiled_identity_cannot_be_guessed_or_ambiguous():
    actual = dict(body_indices=[0], shape_labels=['/terrain_10'], shape_body_indices=[-1])
    declared = dict(schema=MANIFEST_SCHEMA, entries=[dict(prim_path_prefix='/terrain_1', role='terrain_support',
        surface_id='terrain', source_prim_path='/Mesh', source_asset_sha256='a'*64)])
    with pytest.raises(ValueError, match='exactly one'):
        compile_contact_manifest(declared, actual, [0], [-1])
    declared['entries'][0]['prim_path_prefix'] = '/terrain_10'
    declared['entries'] *= 2
    with pytest.raises(ValueError, match='exactly one'):
        compile_contact_manifest(declared, actual, [0], [-1])
    with pytest.raises(ValueError, match='identity disagree'):
        compile_contact_manifest(declared, actual, [0], [0])


def test_shape_pair_persistence_does_not_claim_material_point_identity():
    tracker = ContactPairPersistence()
    contacts = observe()['contacts']
    first = tracker.observe(.01, contacts)
    contacts[0]['shape_ids'].reverse()
    second = tracker.observe(.02, contacts+deepcopy(contacts))
    assert first[0]['episode_id'] == second[0]['episode_id']
    assert second[0]['consecutive_samples'] == 2
    assert second[0]['observed_duration_s'] == .01
    assert tracker.observe(.03, []) == []
    assert tracker.observe(.04, contacts)[0]['episode_id'] != first[0]['episode_id']


def test_support_polygon_reports_measured_footprint_margin():
    kwargs = dict(manifest=manifest(), pairs=[[0, 1]]*4, distances=[-.001]*4,
        forces=[[1, 0, 0, 0, 0, 0]]*4, positions=[[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]],
        frames=[frame([0, 0, 1])]*4, centers=np.zeros((3, 3)), velocities=np.zeros((3, 6)),
        min_support_normal_world_z=.5)
    inside = terrain_contact_observations(**kwargs, com_world_m=[0, 0, .1])
    outside = terrain_contact_observations(**kwargs, com_world_m=[2, 0, .1])
    assert inside['support_polygon_valid']
    assert inside['support_polygon_margin_m'] == pytest.approx(1.)
    assert outside['support_polygon_margin_m'] == pytest.approx(-1.)


def test_installed_mujoco_contact_frame_and_force_sign_on_cpu():
    mujoco = pytest.importorskip('mujoco')
    model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
        <geom type="plane" size="2 2 .1"/><body pos="0 0 .099">
        <freejoint/><geom type="sphere" size=".1" mass="1"/></body>
        </worldbody></mujoco>''')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    contact = data.contact[0]
    force = np.zeros(6)
    mujoco.mj_contactForce(model, data, 0, force)
    assert contact.geom.tolist() == [0, 1]
    assert contact.dist == pytest.approx(-.001)
    assert contact.frame.reshape((3, 3))[0] == pytest.approx([0, 0, 1])
    assert (force[:3] @ contact.frame.reshape((3, 3)))[2] > 0


def zero_frame_candidate(*, distance=0., force=None, addresses=None):
    return terrain_contact_observations(manifest(), [[0, 1]], [distance],
        [np.zeros(6) if force is None else force], [[0, 0, 0]], np.zeros((1, 3, 3)),
        np.zeros((3, 3)), np.zeros((3, 6)), min_support_normal_world_z=.5,
        com_world_m=[0, 0, .1], efc_addresses=addresses)


@pytest.mark.parametrize('distance', [0., .005])
def test_undefined_gap_candidate_requires_zero_wrench_and_no_constraint(distance):
    result = zero_frame_candidate(distance=distance, addresses=[[-1, -1, -1, -1]])
    contact = result['contacts'][0]
    assert not contact['frame_valid'] and not contact['active']
    assert contact['category'] == 'inactive_candidate'
    assert contact['normal_on_robot_world'] is None
    assert contact['slip_m_s'] is None
    assert contact['nearest_point_geom0_world_m'] is None
    assert result['counts']['support'] == 0
    assert result['max_penetration_m'] == 0.


@pytest.mark.parametrize('fault', ['penetration', 'normal_force', 'tangent_force', 'constraint', 'missing_constraint'])
def test_undefined_frame_never_hides_loaded_or_penetrating_contact(fault):
    kwargs = dict(addresses=[[-1, -1, -1, -1]])
    if fault == 'penetration':
        kwargs['distance'] = -1e-12
    elif fault == 'normal_force':
        kwargs['force'] = [1e-12, 0, 0, 0, 0, 0]
    elif fault == 'tangent_force':
        kwargs['force'] = [0, 1e-12, 0, 0, 0, 0]
    elif fault == 'constraint':
        kwargs['addresses'] = [[0, -1, -1, -1]]
    else:
        kwargs['addresses'] = None
    with pytest.raises(ValueError, match='not orthonormal'):
        zero_frame_candidate(**kwargs)


def test_zero_contacts_survive_json_empty_constraint_matrix_roundtrip():
    result = terrain_contact_observations(manifest(), [], [], [], [], [],
        np.zeros((3, 3)), np.zeros((3, 6)), min_support_normal_world_z=.5,
        com_world_m=[0., 0., .1], efc_addresses=[])
    assert result['contacts'] == []
    assert result['counts']['support'] == 0
    assert result['max_penetration_m'] == 0.
    assert result['body_support_normal_force_n'] == pytest.approx([0., 0.])
    with pytest.raises(ValueError, match='one row per contact'):
        zero_frame_candidate(addresses=[])
