"""Archive-only reconstruction rejects forged contacts, identities and surfaces."""
import hashlib
import json

import numpy as np
import pytest

from snake_vio.evaluation.terrain import terrain_state_values, validate_terrain_evidence
from snake_vio.simulation.terrain_contacts import CONTACT_SCHEMA, MANIFEST_SCHEMA, ContactPairPersistence, compile_contact_manifest, terrain_contact_observations
from test_terrain_contacts import frame
from test_terrain_metrics import fixture
from test_terrain_solver_evidence import native_fixture
from snake_vio.simulation.terrain_contacts import read_contact_solver_evidence


def evidence(path):
    states, motion, duration, terrain, locomotion = fixture()
    states = {key: value[9::10].copy() for key, value in states.items()}
    model = dict(body_indices=[0], body_com_m=[[0, 0, 0]], shape_labels=['/terrain', '/robot/a'],
        shape_body_indices=[-1, 0], terrain_mujoco_geom_to_newton_shape=[0, 1],
        terrain_mujoco_geom_to_native_body=[-1, 0])
    asset = dict(source={'sha256': 'a'*64}, collision=dict(type='heightfield', geometry='collision.npz',
        error_budget={'max_height_m': .0005, 'max_normal_deg': .5}))
    (path/'scene').mkdir(); (path/'contact').mkdir()
    manifest_path = path/'scene/terrain_manifest.json'
    manifest_path.write_text(json.dumps(asset))
    x, y = np.array([-1., 1.]), np.array([-1., 1.])
    heights = np.tile(.2*x, (2, 1))
    np.savez(path/'scene/collision.npz', x_m=x, y_m=y, heights_m=heights)
    np.savez(path/'terrain_compiled_heightfield.npz', x_m=x, y_m=y, heights_m=heights)
    declared = dict(schema=MANIFEST_SCHEMA, entries=[dict(prim_path_prefix='/terrain', role='terrain_support',
        surface_id='source_patch', source_prim_path='/Original/Mesh', source_asset_sha256='a'*64)],
        surface_correspondence=dict(archive_manifest='scene/terrain_manifest.json',
            archive_manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
            collision_geometry='scene/collision.npz'))
    manifest = compile_contact_manifest(declared, model, [0, 1], [-1, 0])
    (path/'terrain_contact_manifest.json').write_text(json.dumps(manifest))
    normal = np.array([-.2, 0., 1.]); normal /= np.linalg.norm(normal)
    persistence = ContactPairPersistence(); samples = []
    for index, time in enumerate(states['time_s']):
        pose = states['body_pose_xyzw'][index]
        velocity = np.array([[.01, 0, .002, 0, 0, 0]])
        surface = np.array([pose[0, 0], 0., .2*pose[0, 0]])
        midpoint = surface-.00005*normal
        raw = dict(geom_pairs=[[0, 1]], distance_m=[-.0001], force_torque_contact_frame=[[1., 0, 0, 0, 0, 0]],
            position_world_m=[midpoint.tolist()], frame_world=[frame(normal).tolist()],
            time_s=float(time), physics_step=600+int(round(time*600)))
        observed = terrain_contact_observations(manifest, raw['geom_pairs'], raw['distance_m'],
            raw['force_torque_contact_frame'], raw['position_world_m'], raw['frame_world'], pose[:, :3], velocity,
            min_support_normal_world_z=.5, com_world_m=states['com_world_m'][index])
        values = terrain_state_values(observed, pose, velocity)
        values.update(ground_contact_count=observed['counts']['support'], ground_normal_force_n=observed['support_normal_force_n'],
            body_ground_normal_force_n=observed['body_support_normal_force_n'],
            body_contact_slip_m_s=observed['body_support_slip_m_s'], max_penetration_m=observed['max_penetration_m'])
        for key, value in values.items():
            states[key][index] = value
        raw.update(terrain_contacts=observed['contacts'], terrain_pair_persistence=persistence.observe(float(time), observed['contacts']))
        samples.append(raw)
    payload = dict(terrain_contact_schema=CONTACT_SCHEMA, sample_hz=10, samples=samples)
    (path/'contact/forces.json').write_text(json.dumps(payload))
    config = dict(motion=motion, duration_s=duration, terrain_validation=terrain, locomotion_validation=locomotion,
        gait_control='wave', simulation={'physics_hz': 600, 'joint_hz': 10})
    return config, model, states, payload


def test_contact_archive_reconstructs_all_observations_without_a_simulator(tmp_path):
    config, model, states, _ = evidence(tmp_path)
    result = validate_terrain_evidence(tmp_path, config, model, states)
    assert result['passed'], result['errors']
    assert result['sample_count'] == 140
    assert result['surface_correspondence']['contact_height_correspondence_max_abs_m'] < 1e-15
    assert result['surface_correspondence']['contact_plane_detrended_rms_m'] < 1e-15
    assert result['surface_correspondence']['contact_height_span_m'] > .02


@pytest.mark.parametrize('fault', ['force', 'frame', 'relative_velocity', 'persistent_pair', 'shape', 'timestamp', 'state_load', 'state_pose'])
def test_reconstruction_rejects_mutated_raw_or_derived_evidence(tmp_path, fault):
    config, model, states, payload = evidence(tmp_path)
    sample = payload['samples'][10]
    if fault == 'force':
        sample['force_torque_contact_frame'][0][0] = 2.
    elif fault == 'frame':
        sample['frame_world'][0][0][0] += .1
    elif fault == 'relative_velocity':
        sample['terrain_contacts'][0]['relative_tangential_velocity_world_m_s'][0] += 1.
    elif fault == 'persistent_pair':
        sample['terrain_pair_persistence'][0]['consecutive_samples'] = 1234
    elif fault == 'shape':
        model['terrain_mujoco_geom_to_newton_shape'] = [1, 0]
    elif fault == 'timestamp':
        sample['time_s'] += .01
    elif fault == 'state_load':
        states['body_support_normal_force_n'][10, 0] = 2.
    else:
        states['terrain_body_pose_xyzw'][10, 0, 2] += .01
    (tmp_path/'contact/forces.json').write_text(json.dumps(payload))
    assert not validate_terrain_evidence(tmp_path, config, model, states)['passed']


def test_contact_surface_mismatch_retains_measured_failure_evidence(tmp_path):
    config, model, states, _ = evidence(tmp_path)
    with np.load(tmp_path/'terrain_compiled_heightfield.npz') as data:
        values = {key: data[key] for key in data.files}
    values['heights_m'] += .001
    np.savez(tmp_path/'terrain_compiled_heightfield.npz', **values)
    result = validate_terrain_evidence(tmp_path, config, model, states)
    assert not result['passed']
    assert result['surface_correspondence']['contact_height_correspondence_max_abs_m'] == pytest.approx(.001)


def test_native_routes_describe_solver_witness_gap_but_still_reject_source_geometry_mismatch(tmp_path):
    from snake_vio.recording.capture_contract import TERRAIN_NATIVE_ROUTES_CONTRACT
    from test_terrain_route import motion as route_motion
    config, model, states, payload = evidence(tmp_path)
    manifest = json.loads((tmp_path/'terrain_contact_manifest.json').read_text())
    persistence = ContactPairPersistence()
    for index, sample in enumerate(payload['samples']):
        sample['position_world_m'][0][2] += .001
        pose = states['terrain_body_pose_xyzw'][index]
        velocity = states['terrain_body_velocity_world'][index]
        observed = terrain_contact_observations(manifest, sample['geom_pairs'], sample['distance_m'],
            sample['force_torque_contact_frame'], sample['position_world_m'], sample['frame_world'],
            pose[:, :3], velocity, min_support_normal_world_z=.5,
            com_world_m=states['com_world_m'][index])
        for key, value in terrain_state_values(observed, pose, velocity).items():
            states[key][index] = value
        sample['terrain_contacts'] = observed['contacts']
        sample['terrain_pair_persistence'] = persistence.observe(sample['time_s'], observed['contacts'])
    (tmp_path/'contact/forces.json').write_text(json.dumps(payload))
    assert not validate_terrain_evidence(tmp_path, config, model, states)['passed']
    config['capture_contract_id'] = TERRAIN_NATIVE_ROUTES_CONTRACT
    config['motion'].update(route_motion('summit_straight'))
    result = validate_terrain_evidence(tmp_path, config, model, states)
    assert result['passed'], result['errors']
    surface = result['surface_correspondence']
    assert surface['native_route_acceptance_passed'] and surface['witness_point_errors']
    assert not surface['passed'] and surface['contact_height_correspondence_max_abs_m'] == pytest.approx(.001)
    with np.load(tmp_path/'terrain_compiled_heightfield.npz') as data:
        values = {key: data[key] for key in data.files}
    values['heights_m'] += .001
    np.savez(tmp_path/'terrain_compiled_heightfield.npz', **values)
    result = validate_terrain_evidence(tmp_path, config, model, states)
    assert not result['passed']
    assert result['surface_correspondence']['geometry_errors']


def test_undefined_inactive_candidate_is_preserved_and_recomputed_offline(tmp_path):
    config, model, states, payload = evidence(tmp_path)
    sample = payload['samples'][10]
    for key, value in dict(geom_pairs=[0, 1], distance_m=0., force_torque_contact_frame=[0.]*6,
                           position_world_m=[0., 0., 0.], frame_world=np.zeros((3, 3)).tolist()).items():
        sample[key].append(value)
    sample['efc_address'] = [[0], [-1]]
    manifest = json.loads((tmp_path/'terrain_contact_manifest.json').read_text())
    observed = terrain_contact_observations(manifest, sample['geom_pairs'], sample['distance_m'],
        sample['force_torque_contact_frame'], sample['position_world_m'], sample['frame_world'],
        states['terrain_body_pose_xyzw'][10, :, :3], states['terrain_body_velocity_world'][10],
        min_support_normal_world_z=.5, com_world_m=states['com_world_m'][10], efc_addresses=sample['efc_address'])
    sample['terrain_contacts'] = observed['contacts']
    (tmp_path/'contact/forces.json').write_text(json.dumps(payload))
    result = validate_terrain_evidence(tmp_path, config, model, states)
    assert result['passed'], result['errors']
    assert result['undefined_unconstrained_zero_force_candidates'] == 1


def add_degenerate_evidence(path, model, states, payload, *, penetration=3.9280230623717216e-8):
    sample = payload['samples'][10]
    for key, value in dict(geom_pairs=[0, 1], distance_m=-penetration,
            force_torque_contact_frame=[.0025647159200161695, 0, 0, 0, 0, 0],
            position_world_m=[0., 0., 0.], frame_world=np.zeros((3, 3)).tolist()).items():
        sample[key].append(value)
    sample['efc_address'] = [[0, 1, 2, 3], [8, 9, 10, 11]]
    native_model, native_data, world_wrench = native_fixture()
    native_data.nacon.values[0] = 2
    native_data.contact.efc_address.values[1] = [8, 9, 10, 11]
    native_data.efc.id.values[0, 8:12] = 1
    world_wrench[1] = 0.
    proof = read_contact_solver_evidence(native_model, native_data, [1], world_wrench,
                                         physics_step=sample['physics_step'])
    model['terrain_solver_contact_layout'] = proof['layout'].copy()
    sample['solver_evidence'] = proof
    manifest = json.loads((path/'terrain_contact_manifest.json').read_text())
    observed = terrain_contact_observations(manifest, sample['geom_pairs'], sample['distance_m'],
        sample['force_torque_contact_frame'], sample['position_world_m'], sample['frame_world'],
        states['terrain_body_pose_xyzw'][10, :, :3], states['terrain_body_velocity_world'][10],
        min_support_normal_world_z=.5, com_world_m=states['com_world_m'][10],
        efc_addresses=sample['efc_address'], solver_evidence=proof, physics_step=sample['physics_step'])
    sample['terrain_contacts'] = observed['contacts']
    states['max_penetration_m'][10] = observed['max_penetration_m']
    (path/'contact/forces.json').write_text(json.dumps(payload))
    return sample


def test_degenerate_constraint_is_verified_offline_and_counted_separately(tmp_path):
    config, model, states, payload = evidence(tmp_path)
    add_degenerate_evidence(tmp_path, model, states, payload)
    result = validate_terrain_evidence(tmp_path, config, model, states)
    assert result['passed'], result['errors']
    assert result['degenerate_zero_jacobian_contacts'] == 1
    assert result['undefined_unconstrained_zero_force_candidates'] == 0
    assert result['degenerate_zero_jacobian_max_penetration_m'] == 3.9280230623717216e-8
    assert result['degenerate_zero_jacobian_max_raw_scalar_force_n'] == .0025647159200161695


@pytest.mark.parametrize('fault', ['nonzero_jacobian', 'nonzero_native_wrench', 'missing_evidence',
    'missing_row', 'wrong_layout', 'wrong_step', 'fabricated_support', 'fabricated_persistence'])
def test_offline_degenerate_evidence_rejects_forged_proof_or_physical_contribution(tmp_path, fault):
    config, model, states, payload = evidence(tmp_path)
    sample = add_degenerate_evidence(tmp_path, model, states, payload)
    contact = sample['solver_evidence']['contacts'][0]
    if fault == 'nonzero_jacobian':
        contact['rows'][0]['jacobian_values'][0] = 1e-30
    elif fault == 'nonzero_native_wrench':
        contact['native_force_torque_world'][3] = 1e-30
    elif fault == 'missing_evidence':
        del sample['solver_evidence']
    elif fault == 'missing_row':
        contact['rows'].pop()
    elif fault == 'wrong_layout':
        model['terrain_solver_contact_layout']['nv'] += 1
    elif fault == 'wrong_step':
        sample['solver_evidence']['physics_step'] += 12
    elif fault == 'fabricated_support':
        sample['terrain_contacts'][1]['active'] = True
    else:
        sample['terrain_pair_persistence'].append(dict(shape_ids=[0, 1], category='degenerate_zero_jacobian',
            episode_id=9, consecutive_samples=1, observed_duration_s=0.))
    (tmp_path/'contact/forces.json').write_text(json.dumps(payload))
    assert not validate_terrain_evidence(tmp_path, config, model, states)['passed']


def test_degenerate_constraint_does_not_exempt_unsafe_penetration(tmp_path):
    config, model, states, payload = evidence(tmp_path)
    add_degenerate_evidence(tmp_path, model, states, payload, penetration=.003)
    result = validate_terrain_evidence(tmp_path, config, model, states)
    assert not result['passed']
    assert result['degenerate_zero_jacobian_max_penetration_m'] == .003
    assert any('penetration' in error.lower() for error in result['errors'])
