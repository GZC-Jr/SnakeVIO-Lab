"""Offline regression fixtures; none of these are captured or frozen data."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from snake_vio.common.io import CODE, load_sequence, write_yaml
from snake_vio.recording.capture_contract import (
    FAST_BASELINE_ARCHIVED_PATH, GROUND_CAPTURE_CONTRACT, PROFILED_GROUND_CAPTURE_CONTRACT,
    apply_capture_options, contract_sha256, is_ground_capture, required_ground_repeats,
    has_ground_capture_evidence, validate_ground_contract, validate_ground_diagnostic_contract,
)
from snake_vio.datasets.ground_validation import compare_ground_restart_set, validate_fast_baseline
from test_capture_entrypoints import capture_harness


def recipe(sequence='S04'):
    filename = {'S05_LEFT': 'S05_left', 'S05_RIGHT': 'S05_right'}.get(sequence, sequence)
    return load_sequence(CODE/'configs/sequences'/f'{filename}_newton_formal.yaml')


@pytest.mark.parametrize('sequence', ['S04', 'S05_LEFT', 'S05_RIGHT', 'S06'])
def test_profiled_contract_has_dedicated_model_motion_scene_and_two_restarts(sequence):
    config = recipe(sequence)
    validate_ground_contract(config, require_adapted=False)
    assert required_ground_repeats(config) == 2
    initial = contract_sha256(config)
    for stage, duration in [('smoke', 14), ('formal', 60), ('repeat', 60)]:
        apply_capture_options(config, mode='collect', capture_stage=stage)
        assert config['duration_s'] == duration
        assert contract_sha256(config) == initial
    config.pop('capture_profile')
    with pytest.raises(ValueError, match='explicit matching'):
        validate_ground_contract(config, require_adapted=False)


@pytest.mark.parametrize('duration', [14, 120])
def test_formal_recipe_derives_diagnostic_but_flags_cannot_promote_it(duration):
    config = recipe()
    original_profile = deepcopy(config['capture_profile'])
    apply_capture_options(config, mode='gait-check', duration_s=duration)
    assert not is_ground_capture(config)
    assert config['duration_s'] == duration and config['capture_stage'] == 'gait_diagnostic'
    assert config['capture_profile'] == original_profile and config['record_sensors'] is True
    config.update(capture_contract_id=PROFILED_GROUND_CAPTURE_CONTRACT,
                  capture_stage='formal', duration_s=60, freeze_eligible=True)
    config['motion']['diagnostic'] = False
    with pytest.raises(ValueError, match='derived gait diagnostic'):
        validate_ground_contract(config, require_adapted=False)


@pytest.mark.parametrize('field', ['task_motion_validation', 'capture_profile', 'texture_validation'])
def test_new_profile_fields_are_part_of_smoke_source_contract(field):
    config = recipe()
    changed = deepcopy(config)
    changed[field] = {'changed': True}
    assert contract_sha256(changed) != contract_sha256(config)


@pytest.mark.parametrize('field,key,value', [
    ('validation', 'max_native_force_state_error_m_s2', .001),
    ('validation', 'max_gyro_fd_rmse_rad_s', 1.),
    ('validation', 'min_image_std', 0.),
    ('locomotion_validation', 'max_heading_drift_deg', 16.),
    ('task_motion_validation', 'min_speed_ratio', 1.49),
    ('task_motion_validation', 'max_heading_drift_deg', 6.),
])
def test_profile_extension_cannot_weaken_previous_or_declared_acceptance(field, key, value):
    config = recipe()
    config[field][key] = value
    with pytest.raises(ValueError, match='cannot weaken'):
        validate_ground_contract(config, require_adapted=False)


def test_turn_has_its_own_direction_and_sixty_degree_gate():
    config = recipe('S05_LEFT')
    config['task_motion_validation']['min_expected_signed_heading_deg'] = 59
    with pytest.raises(ValueError, match='cannot weaken'):
        validate_ground_contract(config, require_adapted=False)
    config = recipe('S05_RIGHT')
    config['motion']['steering_goal']['expected_turn_sign'] = 1
    with pytest.raises(ValueError, match='declared direction'):
        validate_ground_contract(config, require_adapted=False)


def test_legacy_ground_contract_remains_single_repeat_and_dedicated_sequence():
    config = load_sequence(CODE/'configs/sequences/USDV2_ground_formal.yaml')
    assert config['capture_contract_id'] == GROUND_CAPTURE_CONTRACT
    assert required_ground_repeats(config) == 1
    validate_ground_contract(config, require_adapted=False)
    config['sequence_id'] = 'S04'
    with pytest.raises(ValueError, match='dedicated sequence'):
        validate_ground_contract(config, require_adapted=False)


def test_continuous_diagnostic_retains_native_source_capture_without_formal_identity(capture_harness):
    from snake_vio.recording.capture_cli import main
    from snake_vio.common.io import load_yaml
    h = capture_harness
    assert main(['--mode', 'gait-check', '--sequence', str(CODE/'configs/sequences/S05_large_commands.yaml'),
                 '--previous-environment', str(h['environment']),
                 '--last-output-file', str(h['pointer'])]) == 0
    output = Path(h['pointer'].read_text().strip())
    config = load_yaml(output/'capture_config.yaml')
    assert has_ground_capture_evidence(config) and not is_ground_capture(config)
    assert config['duration_s'] == 170 and config['capture_profile'] is None
    assert config['runtime_inputs_sha256'] and config['preconditions']['environment_rollout']
    assert h['launches'][0]['expected'] == 'gait_checked'
    with pytest.raises(ValueError, match='explicit'):
        validate_ground_contract(config, require_adapted=False)


@pytest.mark.parametrize('kind', ['S04_120', 'COMMANDS_170'])
def test_long_native_diagnostic_contract_is_explicit_but_never_formal(kind):
    if kind == 'S04_120':
        config = recipe()
        apply_capture_options(config, mode='gait-check', duration_s=120)
    else:
        config = load_sequence(CODE/'configs/sequences/S05_large_commands.yaml')
    validate_ground_diagnostic_contract(config, require_adapted=False)
    with pytest.raises(ValueError, match='explicit'):
        validate_ground_contract(config, require_adapted=False)
    config['freeze_eligible'] = True
    with pytest.raises(ValueError, match='cannot be frozen'):
        validate_ground_diagnostic_contract(config, require_adapted=False)
    config['freeze_eligible'] = False
    config['simulation']['solver']['disable_sensors'] = True
    with pytest.raises(ValueError, match='native RGB/IMU'):
        validate_ground_diagnostic_contract(config, require_adapted=False)


@pytest.mark.parametrize('mutation', ['one_repeat', 'same_repeat', 'copied_process', 'missing_launcher_pid', 'valid_wrapper_pids'])
def test_two_repeat_freeze_rejects_missing_or_copied_process_evidence(tmp_path, monkeypatch, mutation):
    from snake_vio.datasets import ground_validation
    paths = [tmp_path/name for name in ('formal', 'repeat1', 'repeat2')]
    for index, path in enumerate(paths):
        path.mkdir()
        write_yaml(path/'capture_config.yaml', recipe())
        write_yaml(path/'metadata.yaml', {'capture_process_pid': 100+index})
        (path/'process.json').write_text(json.dumps({'started_utc': f'2026-12-02T01:00:0{index}+00:00',
            'finished_utc': f'2026-12-02T01:01:0{index}+00:00', 'child_pid': 200+index,
            'supervisor_pid': 300+index, 'command': ['bash', 'run_newton.sh', str(path)],
            'exit_code': 0, 'returncode': 0, 'timed_out': False}))
    monkeypatch.setattr(ground_validation, 'compare_ground_restarts', lambda *args, **kwargs: {'passed': True, 'errors': []})
    repeats = paths[1:]
    if mutation == 'one_repeat': repeats = repeats[:1]
    elif mutation == 'same_repeat': repeats = [repeats[0], repeats[0]]
    elif mutation == 'copied_process':
        (paths[2]/'metadata.yaml').write_bytes((paths[1]/'metadata.yaml').read_bytes())
        (paths[2]/'process.json').write_bytes((paths[1]/'process.json').read_bytes())
    elif mutation == 'missing_launcher_pid':
        process = json.loads((paths[2]/'process.json').read_text())
        process.pop('child_pid')
        (paths[2]/'process.json').write_text(json.dumps(process))
    result = compare_ground_restart_set(paths[0], repeats, sequence_checks=[{'passed': True}]*(len(repeats)+1))
    assert result['passed'] is (mutation == 'valid_wrapper_pids')
    if result['passed']:
        assert all(row['capture_python_pid'] != row['launcher_child_pid'] for row in result['independent_process_evidence'])


def test_fast_baseline_is_recomputed_from_archived_payload_not_external_path(tmp_path):
    config = recipe()
    times = np.arange(1, 6001)/100
    com = np.column_stack((times*.02, times*0, times*0))
    target = tmp_path/FAST_BASELINE_ARCHIVED_PATH
    target.parent.mkdir(parents=True)
    np.savez(target, time_s=times, com_world_m=com)
    baseline = config['task_motion_validation']['baseline_reference']
    baseline.update(gait_states_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                    common_speed_m_s=.02, screen_speed_m_s=.02, source_relative_path='nonexistent')
    assert not validate_fast_baseline(tmp_path, config)[0]
    baseline['common_speed_m_s'] = .01
    assert 'speed differs' in validate_fast_baseline(tmp_path, config)[0][0]


def test_tail_anchored_fk_checks_all_bodies_and_both_actual_cameras():
    from snake_vio.datasets.ground_kinematics import dynamic_camera_fk
    from snake_vio.motion.kinematics import UrdfKinematics
    names = [f'joint_{i}' for i in range(1, 14)]
    bodies = ['base_link', *[f'link_{i}' for i in range(1, 13)], 'tail_1']
    model = {'public_dof_names': names, 'native_joint_labels': names,
        'native_body_labels': ['/Robot/'+name for name in bodies],
        'body_paths': ['/Robot/'+name for name in bodies],
        'joint_parent_body_indices': list(range(13)), 'joint_child_body_indices': list(range(1, 14)),
        'joint_types': [1]*13, 'joint_dof_start': list(range(13)), 'joint_axis': [[0, 1, 0]]*13,
        'joint_parent_frame_xyz_xyzw': [[.1, 0, 0, 0, 0, 0, 1]]*13,
        'joint_child_frame_xyz_xyzw': [[0, 0, 0, 0, 0, 0, 1]]*13}
    tree = UrdfKinematics.from_newton_model(model, '/Robot/base_link')
    source = tree.audit_chain('base_link', 'tail_1')
    joints = np.arange(39).reshape(3, 13)*.001
    matrices = [tree.forward_kinematics(dict(zip(names, row))) for row in joints]
    def pose(matrix):
        return [*matrix[:3, 3], *Rotation.from_matrix(matrix[:3, :3]).as_quat()]
    body = np.asarray([[pose(sample[name]) for name in bodies] for sample in matrices])
    config = {'robot': {'prim_path': '/Robot'}, 'sensors': {'R_head_optical': np.eye(3).tolist(),
        'cam0_translation_head_m': [.03, .02, 0], 'cam1_translation_head_m': [.03, -.03, 0]},
        'validation': {'extrinsic_tolerance_m': 1e-4, 'extrinsic_rotation_tolerance_rad': 1e-4}}
    cameras = {}
    for eye in ('cam0', 'cam1'):
        mount = np.eye(4)
        mount[:3, 3] = config['sensors'][eye+'_translation_head_m']
        cameras[eye] = np.asarray([pose(sample['base_link']@mount) for sample in matrices])
    errors, stats = dynamic_camera_fk(config, model, source, joints, body, cameras)
    assert not errors and stats['body_poses']['count'] == 3*14 and stats['cam1']['count'] == 3
    cameras['cam1'][1, 0] += .001
    assert 'cam1' in dynamic_camera_fk(config, model, source, joints, body, cameras)[0][0]
    cameras['cam1'][1, 0] -= .001
    joints[1, 0] += .01
    assert dynamic_camera_fk(config, model, source, joints, body, cameras)[0]


def test_scene_visual_profile_requires_actual_native_material_readback(tmp_path):
    from snake_vio.datasets.visual_validation import validate_scene_visuals
    from snake_vio.simulation.newton_scene import room_boxes
    config = recipe('S06')
    boxes = [{**box, 'actual_materials': [{'prim': box['prim_path']+'/Mesh',
              'shader': box['prim_path']+'/Material/Shader', 'diffuse_color': box['color']}]}
             for box in room_boxes(config['scene'])]
    record = {'schema': 'native_room_visuals_v1', 'visual_condition': 'low_texture',
              'native_renderer': 'NewtonWarpRenderer', 'boxes': boxes}
    file = tmp_path/'scene_visuals.json'
    file.write_text(json.dumps(record))
    assert not validate_scene_visuals(tmp_path, config)[0]
    boxes[1]['actual_materials'][0]['diffuse_color'] = [0., 0., 0.]
    file.write_text(json.dumps(record))
    assert 'material readback' in validate_scene_visuals(tmp_path, config)[0][0]


def test_archived_normal_reference_cannot_reseal_changed_pixels(tmp_path):
    from snake_vio.datasets.visual_validation import validate_texture_reference
    from snake_vio.recording.capture_contract import NORMAL_TEXTURE_ARCHIVED_PATH
    config = recipe('S06')
    root = tmp_path/NORMAL_TEXTURE_ARCHIVED_PATH
    root.mkdir(parents=True)
    relative = 'cam0/data/offline.png'
    file = root/relative
    file.parent.mkdir(parents=True)
    file.write_bytes(b'offline fixture only')
    digest = hashlib.sha256(file.read_bytes()).hexdigest()
    sealed = root/'payload_manifest.json'
    sealed.write_text(json.dumps({'sha256': {relative: digest}}))
    reference = config['texture_validation']['reference']
    reference['payload_manifest_sha256'] = hashlib.sha256(sealed.read_bytes()).hexdigest()
    subset = {'source_rollout_id': reference['source_rollout_id'],
              'source_payload_manifest_sha256': reference['payload_manifest_sha256'],
              'sha256': {relative: digest}}
    (root/'reference_subset.json').write_text(json.dumps(subset))
    assert not validate_texture_reference(tmp_path, config)[0]
    file.write_bytes(b'changed fixture only')
    subset['sha256'][relative] = hashlib.sha256(file.read_bytes()).hexdigest()
    (root/'reference_subset.json').write_text(json.dumps(subset))
    assert 'reference hash differs' in validate_texture_reference(tmp_path, config)[0][0]


@pytest.mark.parametrize('independent_read_passes', [False, True])
def test_profiled_export_preserves_two_repeats_and_waits_for_fresh_read(tmp_path, monkeypatch, independent_read_passes):
    from types import SimpleNamespace
    import subprocess
    from snake_vio.common import io
    from snake_vio.datasets import export, ground_validation
    monkeypatch.setattr(io, 'WORKSPACE', tmp_path)
    monkeypatch.setattr(export, 'WORKSPACE', tmp_path)
    paths = [tmp_path/'outputs/rollouts'/name for name in ('formal', 'repeat1', 'repeat2')]
    (tmp_path/'data/datasets').mkdir(parents=True)
    for index, path in enumerate(paths):
        (path/'calibration').mkdir(parents=True)
        config = recipe()
        config['capture_stage'] = 'formal' if index == 0 else 'repeat'
        write_yaml(path/'capture_config.yaml', config)
        write_yaml(path/'metadata.yaml', {'sequence_id': 'S04', 'schema_version': 4})
        for name in ('stereo', 'imu'):
            write_yaml(path/'calibration'/f'{name}.yaml', {'synthetic': True})
    monkeypatch.setattr(export, 'validate_sequence', lambda path: {'passed': True, 'duration_s': 60, 'errors': []})
    monkeypatch.setattr(export, 'validate_dataset', lambda *args, **kwargs: {'passed': True, 'errors': []})
    calls = []
    def compare(source, repeats, *, sequence_checks):
        calls.append((source, repeats, sequence_checks))
        return {'passed': True, 'errors': [], 'independent_repeat_count': len(repeats)}
    monkeypatch.setattr(ground_validation, 'compare_ground_restart_set', compare)
    def reader(command, **kwargs):
        report = Path(command[command.index('--report')+1])
        report.write_text(json.dumps({'passed': independent_read_passes}))
        assert kwargs['env']['PYTHONPATH'] == '' and '--staging' in command
        return SimpleNamespace(returncode=0 if independent_read_passes else 1, stdout='', stderr='')
    monkeypatch.setattr(subprocess, 'run', reader)
    if not independent_read_passes:
        with pytest.raises(ValueError, match='not frozen'):
            export.export_dataset(paths[0], paths[1:], 'offline_fixture', tmp_path/'scratch/export')
        assert not (tmp_path/'data/datasets/offline_fixture').exists()
    else:
        destination = export.export_dataset(paths[0], paths[1:], 'offline_fixture', tmp_path/'scratch/export')
        manifest = io.load_yaml(destination/'dataset_manifest.yaml')
        assert manifest['repeat_sequences']['S04'] == ['repeat/repeat1', 'repeat/repeat2']
        assert manifest['repeat_rollout_ids'] == ['repeat1', 'repeat2']
        assert manifest['independent_read_required'] is True
        assert all((destination/'repeat'/name/'capture_config.yaml').is_file() for name in ('repeat1', 'repeat2'))
    assert len(calls) == 1 and len(calls[0][1]) == 2 and len(calls[0][2]) == 3
