"""Synthetic offline counterexamples, never native acquisition evidence."""
from copy import deepcopy
import hashlib
import json

import numpy as np
import pytest

from snake_vio.common.io import CODE, load_sequence
from snake_vio.datasets.contact_material_validation import (
    AUDIT_SCHEMA, BINDING_SOURCES, GEOM_FLOAT_WIDTHS, GEOM_INT_FIELDS,
    validate_native_contact_material_evidence,
)
from snake_vio.recording.capture_contract import (
    SMOOTH_CONTACT_SOLIMP, contract_sha256, smooth_contact_enabled, validate_smooth_contact_config,
)
from snake_vio.simulation.terrain_contacts import CONTACT_PARAMETER_WIDTHS


def _write(path, value):
    path.write_text(json.dumps(value))


def _field(value, source, dtype):
    value = np.asarray(value, dtype=dtype)
    vector = source.rsplit('.', 1)[-1] in ('geom_solref', 'geom_solimp', 'geom_friction')
    return {'available': True, 'source': source, 'device': 'cuda:0', 'dtype': str(value.dtype),
            'shape': list(value.shape), 'value': value.tolist(),
            'storage_shape': list(value.shape[:-1] if vector else value.shape),
            'sha256': hashlib.sha256(value.tobytes()).hexdigest()}


def _replace(field, value):
    field.update(_field(value, field['source'], field['dtype']))


def recipe():
    config = load_sequence(CODE/'configs/sequences/USDV2_ground_formal.yaml')
    config['robot']['contact']['mujoco'] = {'solimp': list(SMOOTH_CONTACT_SOLIMP),
                                           'solref': [.008, 1.], 'priority': 1}
    return config


def material_fixture(tmp_path, *, terrain=False):
    config = recipe()
    config['duration_s'] = .02  # Small evidence fixture, not a complete capture.
    config['scene']['terrain'] = {'fixture': True} if terrain else False
    config['robot']['gait_model_adapter'] = {'id': 'snake_robot_v2_ground_v1'}
    root = config['robot']['prim_path']
    names = ['base_link', *[f'body_{i}' for i in range(1, 13)], 'tail_1']
    paths = [root+'/'+name for name in names]
    shapes = ['/World/Floor', *[name+'/collisions' for name in paths]]
    model = {'shape_labels': shapes, 'body_indices': list(range(14)), 'body_paths': paths,
             'native_body_labels': paths, 'shape_body_indices': [-1, *range(14)],
             'shape_flags': [2, *([6]*14)], 'solver_options_audit': {'runtime_device': 'cuda:0'}}
    count = 15
    compiled = {
        'geom_condim': [3]*count, 'geom_priority': [0, *([1]*14)], 'geom_bodyid': list(range(count)),
        'geom_type': [0, *([7]*14)], 'geom_contype': [1]*count, 'geom_conaffinity': [1]*count,
        'geom_solmix': [1.]*count, 'geom_solref': [[.02, 1.], *([[.008, 1.]]*14)],
        'geom_solimp': [[.9, .95, .001, .5, 2.], *([list(SMOOTH_CONTACT_SOLIMP)]*14)],
        'geom_friction': [[.8, .005, .0001]]*count, 'geom_margin': [0.]*count,
        'geom_gap': [.01]*count, 'mujoco_geom_to_newton_shape': list(range(count)),
        'mujoco_body_to_newton': [-1, *range(14)],
    }
    bindings = {'geom_to_newton_shape': [compiled['mujoco_geom_to_newton_shape']],
                'mujoco_body_to_newton': [compiled['mujoco_body_to_newton']],
                'shape_body': model['shape_body_indices'], 'shape_flags': model['shape_flags'],
                'shape_margin': [0.]*count, 'solref_mode': [0, *([1]*14)]}
    dt, origin = 1/1200, 2400
    final = origin+24
    clocks = np.concatenate((np.zeros(1, np.float32), np.add.accumulate(np.full(final, dt, np.float32))))
    snapshots = []
    for phase, step in zip(('initial', 'recording_origin', 'final'), (0, origin, final)):
        snapshots.append({'phase': phase, 'physics_step': step, 'native_time_s': float(clocks[step]),
            'native_time': _field([clocks[step]], 'solver.mjw_data.time', np.float32),
            'runtime_device': 'cuda:0', 'actual_use_mujoco_contacts': True,
            'actual_run_collision_detection': True, 'actual_use_mujoco_cpu': False,
            'actual_disable_sensors': False, 'actual_cone': 0, 'actual_npairs': 0,
            'cpu_shadow_npairs': 0, 'actual_disableflags': 0, 'actual_enableflags': 0,
            'pair_dim': _field([], 'solver.mjw_model.pair_dim', np.int32),
            'sensor_type': _field([], 'solver.mjw_model.sensor_type', np.int32),
            'geom_fields': {key: _field(compiled[key] if key in GEOM_INT_FIELDS else [compiled[key]],
                  'solver.mjw_model.'+key, np.int32 if key in GEOM_INT_FIELDS else np.float32)
                  for key in (*GEOM_INT_FIELDS, *GEOM_FLOAT_WIDTHS)},
            'bindings': {key: _field(value, BINDING_SOURCES[key], np.float32 if key == 'shape_margin' else np.int32)
                         for key, value in bindings.items()}})
    definition = {'schema': AUDIT_SCHEMA, 'requested_robot_mujoco': deepcopy(config['robot']['contact']['mujoco']),
        'requested_use_mujoco_contacts': True, 'contact_sample_hz': 100,
        'opt_in_source': 'capture_config.yaml:robot.contact.mujoco.solimp',
        'initial_physics_step': 0, 'recording_origin_step': origin, 'expected_last_physics_step': final,
        'sampling': 'Synthetic three-snapshot/100 Hz fixture; not a native acquisition',
        'native_contact_parameter_fields': {key: {'source': 'solver.mjw_data.contact.'+key,
            'device': 'cuda:0', 'dtype': 'synthetic Warp type', 'shape': [256], 'value_width': list(width),
            'value_dtype': 'int32' if key in ('type', 'dim', 'worldid') else 'float32',
            'value_shape': [256, *width]} for key, width in CONTACT_PARAMETER_WIDTHS.items()},
        'snapshots': snapshots}
    model['native_contact_material_audit'] = definition
    (tmp_path/'model').mkdir()
    _write(tmp_path/'model/compiled_mapping.json', compiled)
    _write(tmp_path/'metadata.yaml', {'actual_physics_dt_s': dt, 'solver_clock_dtype': 'float32',
        'simulation_origin_physics_step': origin, 'final_physics_step': final})
    _write(tmp_path/'gait_metadata.json', {'origin_step': origin})
    source = tmp_path/'model/source_robot.usd'
    source.write_text('#usda 1.0\n# Explicitly synthetic source fixture.\n')
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    config['robot']['gait_model_adapter']['source_sha256'] = source_hash
    _write(tmp_path/'model_adaptation.json', {'source_sha256': source_hash,
        'runtime_contact': config['robot']['contact']['mujoco']})
    lines = ['#usda 1.0', '(\n    defaultPrim = "snake_robot_v2"\n)', 'def Xform "snake_robot_v2"', '{']
    colliders = []
    for name in names:
        lines.extend([f'    def Xform "{name}"', '    {', '        def Mesh "collisions" (',
            '            apiSchemas = ["PhysicsCollisionAPI"]', '        )', '        {',
            '            custom int mjc:priority = 1', '            custom double[] mjc:solref = [0.008, 1]',
            '            custom double[] mjc:solimp = [0, 0.95, 0.001, 0.5, 2]', '        }', '    }'])
        colliders.append({'prim_path': '/snake_robot_v2/'+name+'/collisions',
            'solref': [.008, 1.], 'solimp': list(SMOOTH_CONTACT_SOLIMP), 'priority': 1})
    lines.append('}')
    derived = tmp_path/'model/robot_newton.usda'
    derived.write_text('\n'.join(lines)+'\n')
    _write(tmp_path/'model/derivation.json', {'source_sha256': source_hash,
        'derived_sha256': hashlib.sha256(derived.read_bytes()).hexdigest(), 'derived_unresolved': [],
        'contact': config['robot']['contact'], 'runtime_contact_material_readback': {
            'schema': 'usd_runtime_contact_material_v1', 'source': 'serialized_robot_newton.usda',
            'colliders': colliders}})
    samples = []
    for i in (1, 2):
        # Include reversed robot/floor order and equal-priority self contact.
        pairs = [[0, 1], [1, 0], [1, 2]]
        parameters = {'type': [1]*3, 'dim': [3]*3, 'worldid': [0]*3,
            'includemargin': [0.]*3, 'friction': [[.8, .8, .005, .0001, .0001]]*3,
            'solref': [[.008, 1.]]*3, 'solreffriction': [[0., 0.]]*3,
            'solimp': [list(SMOOTH_CONTACT_SOLIMP)]*3}
        parameters = {key: np.asarray(value, np.int32 if key in ('type', 'dim', 'worldid') else np.float32).tolist()
                      for key, value in parameters.items()}
        samples.append({'physics_step': origin+i*12, 'time_s': i*.01,
                        'native_contact_count': 3, 'geom_pairs': pairs, 'native_contact_parameters': parameters})
    return config, model, samples


@pytest.mark.parametrize('terrain', [False, True])
def test_material_gate_checks_flat_and_terrain_without_an_sdk(tmp_path, terrain):
    config, model, samples = material_fixture(tmp_path, terrain=terrain)
    result = validate_native_contact_material_evidence(tmp_path, config, model, samples)
    assert result['passed'], result
    assert result['robot_collision_geometries'] == 14
    assert result['snapshots_checked'] == 3 and result['robot_contacts_checked'] == 6
    assert result['maximum_material_mixing_error'] == 0
    assert result['all_physics_step_material_immutability_claim'] is False


def test_legacy_recipe_does_not_gain_or_require_new_evidence(tmp_path):
    config = load_sequence(CODE/'configs/sequences/USDV2_ground_formal.yaml')
    before = deepcopy(config)
    assert validate_smooth_contact_config(config) is False
    assert validate_native_contact_material_evidence(tmp_path, config, {}, []) == {
        'enabled': False, 'passed': True, 'errors': []}
    assert config == before


def test_requested_material_enters_existing_content_contract():
    config = recipe()
    old = deepcopy(config)
    del old['robot']['contact']['mujoco']['solimp']
    assert contract_sha256(config) != contract_sha256(old)


@pytest.mark.parametrize('value', [None, [], [0, .95, .001, .5], [.1, .95, .001, .5, 2],
                                  [0, .9, .001, .5, 2], [False, .95, .001, .5, 2],
                                  [0, .95, float('nan'), .5, 2]])
def test_single_declared_solimp_rejects_other_vectors(value):
    config = recipe()
    config['robot']['contact']['mujoco']['solimp'] = value
    assert smooth_contact_enabled(config)
    with pytest.raises(ValueError, match='sole declared'):
        validate_smooth_contact_config(config)


@pytest.mark.parametrize('key,value', [('priority', 0), ('priority', True), ('solref', [.02, 1]),
                                     ('unknown_override', 1)])
def test_opt_in_cannot_change_another_contact_parameter(key, value):
    config = recipe()
    config['robot']['contact']['mujoco'][key] = value
    with pytest.raises(ValueError): validate_smooth_contact_config(config)


@pytest.mark.parametrize('key,value', [('use_mujoco_contacts', False), ('tolerance', 1e-6),
                                     ('iterations', 100), ('ls_iterations', 15), ('disable_sensors', True)])
def test_contact_candidate_cannot_change_provider_or_numerics(key, value):
    config = recipe()
    config['simulation']['solver'][key] = value
    with pytest.raises(ValueError): validate_smooth_contact_config(config)


def test_effective_recipe_requires_explicit_fixed_adapter_fields():
    config = recipe()
    del config['robot']['contact']['mujoco']['priority']
    assert validate_smooth_contact_config(config)
    with pytest.raises(ValueError, match='priority'):
        validate_smooth_contact_config(config, require_adapted=True)


@pytest.mark.parametrize('mutation', ['missing_audit', 'missing_final', 'wrong_time', 'missing_contact',
    'wrong_sample_step', 'wrong_sample_time', 'cpu_device', 'source', 'hash', 'mapping', 'body',
    'shape_flags', 'solref_mode', 'missing_layout', 'bad_layout', 'pair_override', 'collision_sensor',
    'disabled_contact', 'global_override', 'provider', 'raw_d0', 'raw_clamped_d0', 'raw_solref',
    'raw_friction', 'raw_type', 'raw_missing_field', 'raw_nonfinite', 'raw_wrong_geom',
    'adaptation', 'derivation', 'derivative_hash', 'derivative_attribute', 'derivative_receipt',
    'native_count', 'storage_shape', 'nan_time', 'static_only_contact'])
def test_native_material_evidence_rejects_independent_corruptions(tmp_path, mutation):
    config, model, samples = material_fixture(tmp_path)
    definition = model['native_contact_material_audit']
    snap = definition['snapshots'][1]
    if mutation == 'missing_audit': del model['native_contact_material_audit']
    elif mutation == 'missing_final': definition['snapshots'].pop()
    elif mutation == 'wrong_time': snap['native_time_s'] += .01
    elif mutation == 'missing_contact': samples.pop()
    elif mutation == 'wrong_sample_step': samples[0]['physics_step'] += 1
    elif mutation == 'wrong_sample_time': samples[0]['time_s'] += .01
    elif mutation == 'cpu_device': snap['geom_fields']['geom_solimp']['device'] = 'cpu'
    elif mutation == 'source': snap['geom_fields']['geom_solimp']['source'] = 'solver.mj_model.geom_solimp'
    elif mutation == 'hash': snap['geom_fields']['geom_solimp']['sha256'] = '0'*64
    elif mutation == 'native_count': samples[0]['native_contact_count'] = 4
    elif mutation == 'storage_shape': snap['geom_fields']['geom_solimp']['storage_shape'] = [1, 15, 5]
    elif mutation == 'nan_time': samples[0]['time_s'] = float('nan')
    elif mutation == 'static_only_contact': samples[0]['geom_pairs'][0] = [0, 0]
    elif mutation == 'mapping': _replace(snap['bindings']['geom_to_newton_shape'], [[0]*15])
    elif mutation == 'body': _replace(snap['bindings']['shape_body'], [-1]*15)
    elif mutation == 'shape_flags': _replace(snap['bindings']['shape_flags'], [2]*14+[1])
    elif mutation == 'solref_mode': _replace(snap['bindings']['solref_mode'], [0]*15)
    elif mutation == 'missing_layout': del definition['native_contact_parameter_fields']['solimp']
    elif mutation == 'bad_layout': definition['native_contact_parameter_fields']['solimp']['value_shape'] = [256, 4]
    elif mutation == 'pair_override': snap['actual_npairs'] = 1
    elif mutation == 'collision_sensor': _replace(snap['sensor_type'], [42])
    elif mutation == 'disabled_contact': snap['actual_disableflags'] = 16
    elif mutation == 'global_override': snap['actual_enableflags'] = 1
    elif mutation == 'provider': snap['actual_use_mujoco_contacts'] = False
    elif mutation in ('raw_d0', 'raw_clamped_d0'):
        samples[0]['native_contact_parameters']['solimp'][0][0] = .45 if mutation == 'raw_d0' else .0001
    elif mutation == 'raw_solref': samples[0]['native_contact_parameters']['solref'][0][0] = .02
    elif mutation == 'raw_friction': samples[0]['native_contact_parameters']['friction'][0][0] = .4
    elif mutation == 'raw_type': samples[0]['native_contact_parameters']['type'][0] = 3
    elif mutation == 'raw_missing_field': del samples[0]['native_contact_parameters']['solimp']
    elif mutation == 'raw_nonfinite': samples[0]['native_contact_parameters']['solref'][0][0] = float('nan')
    elif mutation == 'raw_wrong_geom': samples[0]['geom_pairs'][0][0] = 100
    elif mutation in ('adaptation', 'derivation', 'derivative_receipt'):
        file = tmp_path/('model_adaptation.json' if mutation == 'adaptation' else 'model/derivation.json')
        value = json.loads(file.read_text())
        if mutation == 'adaptation': value['runtime_contact']['solimp'][0] = .9
        elif mutation == 'derivation': value['contact']['mujoco']['solimp'][0] = .9
        else: value['runtime_contact_material_readback']['colliders'][0]['solimp'][0] = .9
        _write(file, value)
    elif mutation in ('derivative_hash', 'derivative_attribute'):
        file = tmp_path/'model/robot_newton.usda'
        file.write_text(file.read_text().replace('solimp = [0,', 'solimp = [0.9,', 1))
        if mutation == 'derivative_attribute':
            receipt = tmp_path/'model/derivation.json'
            value = json.loads(receipt.read_text())
            value['derived_sha256'] = hashlib.sha256(file.read_bytes()).hexdigest()
            _write(receipt, value)
    result = validate_native_contact_material_evidence(tmp_path, config, model, samples)
    assert not result['passed'], mutation
    assert result['enabled'] and result['errors']


@pytest.mark.parametrize('change', ['ignored_d0', 'lost_priority', 'environment_d0', 'changed_solref', 'changed_gap'])
def test_self_consistent_cuda_and_cpu_tables_still_must_match_request(tmp_path, change):
    config, model, samples = material_fixture(tmp_path)
    file = tmp_path/'model/compiled_mapping.json'
    compiled = json.loads(file.read_text())
    field = {'ignored_d0': 'geom_solimp', 'lost_priority': 'geom_priority', 'environment_d0': 'geom_solimp',
             'changed_solref': 'geom_solref', 'changed_gap': 'geom_gap'}[change]
    if change == 'ignored_d0': compiled[field][1][0] = .9
    elif change == 'lost_priority': compiled[field][1] = 0
    elif change == 'environment_d0': compiled[field][0][0] = 0
    elif change == 'changed_solref': compiled[field][1][0] = .02
    else: compiled[field][1] = 0
    _write(file, compiled)
    for snapshot in model['native_contact_material_audit']['snapshots']:
        _replace(snapshot['geom_fields'][field], compiled[field] if field in GEOM_INT_FIELDS else [compiled[field]])
    result = validate_native_contact_material_evidence(tmp_path, config, model, samples)
    assert not result['passed'] and 'sole requested' in result['errors'][0]


def test_empty_contact_samples_are_kept_without_inventing_parameters(tmp_path):
    config, model, samples = material_fixture(tmp_path)
    samples[0]['geom_pairs'] = []
    samples[0]['native_contact_count'] = 0
    samples[0]['native_contact_parameters'] = {key: [] for key in CONTACT_PARAMETER_WIDTHS}
    result = validate_native_contact_material_evidence(tmp_path, config, model, samples)
    assert result['passed'], result
    assert result['contact_samples_checked'] == 2 and result['robot_contacts_checked'] == 3


@pytest.mark.parametrize('terrain', [False, True])
def test_opt_in_cannot_pass_on_cpu_compilation_without_native_audit(tmp_path, terrain):
    config = recipe()
    config['scene']['terrain'] = {'fixture': True} if terrain else False
    result = validate_native_contact_material_evidence(tmp_path, config, {}, [])
    assert result['enabled'] and not result['passed']
