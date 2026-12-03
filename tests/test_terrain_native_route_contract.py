"""Offline contract/corruption fixtures; these are not simulation acquisitions."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from snake_vio.common import io
from snake_vio.datasets import export, ground_validation, validation
from snake_vio.datasets.newton_validation import native_state_roundoff_bounds
from snake_vio.recording.capture_contract import (
    TERRAIN_NATIVE_ROUTES_CONTRACT, TERRAIN_NATIVE_ROUTES, apply_capture_options,
    contract_sha256, has_terrain_evidence, is_ground_capture, is_terrain_native_route_capture,
    required_ground_repeats, validate_ground_contract,
)
from snake_vio.recording.schedule import Schedule
from test_ground_capture_contract import physics_trace
from test_terrain_archive import terrain_recipe


def route_recipe(sequence='MARSLAB_SUMMIT'):
    config = terrain_recipe()
    kind = TERRAIN_NATIVE_ROUTES[sequence]
    config.update(capture_contract_id=TERRAIN_NATIVE_ROUTES_CONTRACT, sequence_id=sequence,
                  route_validation={'protocol_id': 'terrain_route_evidence_v1'},
                  route_capture_duration_s=120 if sequence == 'MARSLAB_ROCK_BYPASS' else 60)
    config['duration_s'] = config['route_capture_duration_s']
    config['capture_profile']['motion'] = kind
    config['motion']['terrain_route'] = {
        'schema': 'terrain_route_v1', 'kind': kind, 'reference_heading_rad': 1.2}
    config['validation'] = {key: value for key, value in config['validation'].items()
                            if not key.startswith('max_repeat_')}
    return config


@pytest.mark.parametrize('sequence', TERRAIN_NATIVE_ROUTES)
@pytest.mark.parametrize('stage,duration', [('smoke', 14), ('formal', 60)])
def test_route_stage_keeps_exact_sensor_counts_and_no_repeat(sequence, stage, duration):
    config = route_recipe(sequence)
    duration = config['route_capture_duration_s'] if stage == 'formal' else duration
    digest = contract_sha256(config)
    apply_capture_options(config, mode='collect', capture_stage=stage)
    validate_ground_contract(config, require_adapted=False)
    assert contract_sha256(config) == digest
    assert is_ground_capture(config) and has_terrain_evidence(config)
    assert is_terrain_native_route_capture(config) and required_ground_repeats(config) == 0
    schedule = Schedule(1200, {'camera': 30, 'imu': 200, 'joint': 100, 'gt': 200}, duration)
    assert schedule.count('camera') == duration*30
    assert schedule.count('imu') == duration*200


def test_route_does_not_reactivate_old_motion_or_repeat_thresholds():
    config = route_recipe('MARSLAB_ROCK_BYPASS')
    config['locomotion_validation'] = {}
    config['terrain_validation']['safety'] = {}
    config['validation']['max_joint_tracking_error_rad'] = 1e-15
    validate_ground_contract(config, require_adapted=False)
    config['validation']['max_repeat_force_error_m_s2'] = 2.
    with pytest.raises(ValueError, match='cross-run'):
        validate_ground_contract(config, require_adapted=False)


def test_legacy_contract_cannot_acquire_route_only_descriptive_motion_policy():
    config = terrain_recipe()
    config['motion']['terrain_route'] = route_recipe()['motion']['terrain_route']
    with pytest.raises(ValueError, match='explicit single-run'):
        validate_ground_contract(config, require_adapted=False)


@pytest.mark.parametrize('change', ['repeat', 'duration', 'diagnostic', 'wrong_route', 'rate', 'manifest', 'nonfinite'])
def test_route_cannot_promote_diagnostics_or_break_sensor_identity(change):
    config = route_recipe()
    if change == 'repeat':
        with pytest.raises(ValueError):
            apply_capture_options(config, mode='collect', capture_stage='repeat')
        return
    if change == 'duration': config['duration_s'] = 59
    elif change == 'diagnostic': config['diagnostic_origin'] = {'capture_contract_id': 'old_diagnostic'}
    elif change == 'wrong_route': config['motion']['terrain_route']['kind'] = 'rock_bypass'
    elif change == 'rate': config['sensors']['imu_hz'] = 100
    elif change == 'manifest': config['scene']['terrain']['asset_manifest'] = '../external'
    else: config['motion']['terrain_route']['reference_heading_rad'] = float('nan')
    with pytest.raises(ValueError):
        validate_ground_contract(config, require_adapted=False)


def test_route_protocol_and_motion_are_bound_to_same_source_smoke():
    original = route_recipe()
    for field in ('route_validation', 'terrain_validation'):
        changed = deepcopy(original)
        changed[field]['note'] = 'changed'
        assert contract_sha256(changed) != contract_sha256(original)
    changed = deepcopy(original)
    changed['route_capture_duration_s'] = 120
    assert contract_sha256(changed) != contract_sha256(original)
    with pytest.raises(ValueError, match='smoke/formal'):
        apply_capture_options(original, mode='gait-check')


def test_route_physics_residual_is_descriptive_but_missing_or_nonfinite_state_fails(physics_trace):
    path, rows, save, schedule, meta = physics_trace
    config = route_recipe()
    rows[5][2] += 1.
    save()
    errors, stats = ground_validation.validate_physics_acceleration(path, meta, config, schedule)
    assert not errors
    assert stats['physics_acceleration_crosscheck']['linear']['max_increment_error'] > .9
    assert 'Descriptive' in stats['physics_acceleration_crosscheck']['acceptance_role']
    rows[5][2] = float('nan')
    save()
    assert any('nonfinite' in error for error in
               ground_validation.validate_physics_acceleration(path, meta, config, schedule)[0])
    rows.pop(4)
    save()
    assert any('missing/off-grid' in error for error in
               ground_validation.validate_physics_acceleration(path, meta, config, schedule)[0])


def test_same_sample_roundoff_budget_scales_inputs_and_preserves_legacy_absolute_gates():
    config = route_recipe()
    inputs = (np.array([.1, .2, .3]), np.array([10., -3., 5.]),
              np.array([.4, .5, .6]), np.array([.05, .02, .03]), np.array([0., 0., -9.81]))
    gyro, force = native_state_roundoff_bounds(config, *inputs)
    assert 2e-6 < gyro < 1e-5 and .0002 < force < .001
    # Float32 tails can fit, while materially different same-state signals cannot.
    assert .0003 < force < .01
    severe = list(inputs)
    severe[1] = np.array([1000., 0., 0.])
    assert force < native_state_roundoff_bounds(config, *severe)[1] < .01
    legacy = terrain_recipe()
    assert native_state_roundoff_bounds(legacy, *severe) == (2e-6, .0002)


def export_fixture(tmp_path, monkeypatch):
    monkeypatch.setattr(io, 'WORKSPACE', tmp_path)
    monkeypatch.setattr(export, 'WORKSPACE', tmp_path)
    path = tmp_path/'outputs/rollouts/formal'
    path.mkdir(parents=True)
    (tmp_path/'data/datasets').mkdir(parents=True)
    config = route_recipe()
    io.write_yaml(path/'capture_config.yaml', config)
    io.write_yaml(path/'metadata.yaml', {'sequence_id': config['sequence_id'], 'schema_version': 4})
    reader = path/'provenance/source/src/snake_vio/datasets/archive_reader.py'
    reader.parent.mkdir(parents=True)
    reader.write_text('# Mocked exporter orchestration fixture, never actual acquisition.\n')
    monkeypatch.setattr(export, 'validate_sequence', lambda path: {'passed': True, 'duration_s': 60, 'errors': []})
    monkeypatch.setattr(export, 'validate_dataset', lambda *args, **kwargs: {'passed': True, 'errors': []})
    def forbidden(*args, **kwargs):
        pytest.fail('Single-run route invoked cross-run comparison')
    monkeypatch.setattr(ground_validation, 'compare_ground_restarts', forbidden)
    monkeypatch.setattr(ground_validation, 'compare_ground_restart_set', forbidden)
    def run_reader(command, **kwargs):
        assert '/sequences/MARSLAB_SUMMIT/provenance/source/' in command[2]
        Path(command[command.index('--report')+1]).write_text(json.dumps({'passed': True}))
        return SimpleNamespace(returncode=0, stdout='', stderr='')
    import subprocess
    monkeypatch.setattr(subprocess, 'run', run_reader)
    return path, config


def test_single_route_export_runs_archived_reader_without_repeat_artifacts(tmp_path, monkeypatch):
    path, config = export_fixture(tmp_path, monkeypatch)
    destination = export.export_dataset(path, None, 'offline_fixture', tmp_path/'scratch/export')
    manifest = io.load_yaml(destination/'dataset_manifest.yaml')
    assert not any(key.startswith('repeat_') for key in manifest)
    assert not any(file.name.startswith('repeat') for file in destination.rglob('*'))
    assert manifest['independent_repeats_required'] == 0
    assert manifest['cross_run_difference_records_generated'] is False
    assert manifest['independent_read_required'] is True
    assert manifest['scene_archives']['MARSLAB_SUMMIT']['manifest_sha256'] == 'a'*64


@pytest.mark.parametrize('invalid', ['repeat_supplied', 'smoke', 'bad_sensor_data'])
def test_single_route_export_rejects_incomplete_or_failed_capture(tmp_path, monkeypatch, invalid):
    path, config = export_fixture(tmp_path, monkeypatch)
    repeat = None
    if invalid == 'repeat_supplied': repeat = path
    elif invalid == 'smoke':
        config.update(capture_stage='smoke', duration_s=14)
        io.write_yaml(path/'capture_config.yaml', config)
    else:
        monkeypatch.setattr(export, 'validate_sequence', lambda path: {
            'passed': False, 'duration_s': 60, 'errors': ['native IMU incomplete']})
    with pytest.raises(ValueError):
        export.export_dataset(path, repeat, 'offline_fixture', tmp_path/'scratch/export')
    assert not (tmp_path/'data/datasets/offline_fixture').exists()


def test_route_dataset_validator_requires_single_run_declaration_and_rejects_repeat_records(tmp_path, monkeypatch):
    path, config = export_fixture(tmp_path, monkeypatch)
    destination = export.export_dataset(path, None, 'offline_fixture', tmp_path/'scratch/export')
    monkeypatch.setattr(validation, 'validate_sequence', lambda path: {'passed': True, 'errors': []})
    assert validation.validate_dataset(destination, require_independent_read=False)['passed']
    manifest_path = destination/'dataset_manifest.yaml'
    manifest = io.load_yaml(manifest_path)
    manifest['repeat_sequences'] = {}
    io.write_yaml(manifest_path, manifest)
    result = validation.validate_dataset(destination, require_independent_read=False)
    assert any('cross-run' in error for error in result['errors'])
