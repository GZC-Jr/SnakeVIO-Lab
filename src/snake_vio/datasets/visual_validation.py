"""Offline visual-profile gates with a self-contained normal RGB reference."""
import hashlib
import json
from pathlib import Path

import numpy as np

from snake_vio.recording.capture_contract import NORMAL_TEXTURE_ARCHIVED_PATH, is_low_texture_capture


def validate_scene_visuals(path, config):
    from snake_vio.simulation.newton_scene import room_boxes
    file = Path(path)/'scene_visuals.json'
    actual = json.loads(file.read_text())
    expected = room_boxes(config['scene'])
    errors = []
    if (actual.get('schema') != 'native_room_visuals_v1'
            or actual.get('native_renderer') != 'NewtonWarpRenderer'
            or actual.get('visual_condition') != config['scene'].get('visual_condition', 'textured')):
        errors.append('USD v2 scene visual identity differs from the declared profile')
    boxes = actual.get('boxes', [])
    if len(boxes) != len(expected):
        errors.append('USD v2 scene has missing/extra authored visual objects')
    for wanted, observed in zip(expected, boxes):
        if {key: value for key, value in observed.items() if key != 'actual_materials'} != wanted:
            errors.append('USD v2 scene geometry/material prescription differs: '+wanted['name'])
        materials = observed.get('actual_materials', [])
        if not materials or any(not item.get('prim') or not item.get('shader')
                or not np.allclose(item.get('diffuse_color'), wanted['color'], atol=1e-7, rtol=0)
                for item in materials):
            errors.append('USD v2 actual native material readback differs: '+wanted['name'])
    return errors, {'passed': not errors, 'object_count': len(boxes),
                    'visual_condition': actual.get('visual_condition'),
                    'source_sha256': hashlib.sha256(file.read_bytes()).hexdigest()}


def validate_texture_reference(path, config):
    """Verify every retained reference file against the original source seal."""
    root = Path(path)/NORMAL_TEXTURE_ARCHIVED_PATH
    reference = config['texture_validation']['reference']
    manifest = root/'payload_manifest.json'
    errors = []
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != reference['payload_manifest_sha256']:
        errors.append('S06 archived normal source seal differs')
    sealed = json.loads(manifest.read_text())['sha256']
    subset = json.loads((root/'reference_subset.json').read_text())
    if (subset.get('source_rollout_id') != reference['source_rollout_id']
            or subset.get('source_payload_manifest_sha256') != reference['payload_manifest_sha256']):
        errors.append('S06 archived normal source identity differs')
    files = {str(file.relative_to(root)) for file in root.rglob('*') if file.is_file()
             and file.name not in ('payload_manifest.json', 'reference_subset.json')}
    if files != set(subset['sha256']):
        errors.append('S06 archived normal reference file list differs')
    for relative, digest in subset['sha256'].items():
        file = (root/relative).resolve()
        if (not file.is_relative_to(root.resolve()) or sealed.get(relative) != digest
                or hashlib.sha256(file.read_bytes()).hexdigest() != digest):
            errors.append('S06 archived normal reference hash differs: '+relative)
    return errors, root


def validate_profile_visuals(path, config, *, diagnostic=False):
    errors, scene = validate_scene_visuals(path, config)
    stats = {'scene_visuals': scene}
    if not (is_low_texture_capture(config) or (diagnostic and (config.get('capture_profile') or {}).get('scene') == 'low_texture')):
        return errors, stats
    from snake_vio.evaluation.texture import compare_conditions, compare_measurements, measure_capture, reference_prefix
    more_errors, reference_root = validate_texture_reference(path, config)
    errors.extend(more_errors)
    if more_errors:
        return errors, stats
    conditions = compare_conditions(reference_root, path)
    if not conditions['passed']:
        errors.append('S06 normal/low-texture physical or sensor conditions differ: '+', '.join(conditions['differences']))
    reference, candidate = measure_capture(reference_root), measure_capture(path)
    if config['capture_stage'] == 'smoke' or (diagnostic and config['duration_s'] == 14):
        reference = reference_prefix(reference, config['texture_validation']['smoke_reference_prefix_frames_per_eye'])
        comparison = compare_measurements(reference, candidate, expected_frames=420)
        comparison['formal_acceptance'] = False
        comparison['role'] = 'Smoke prefix texture diagnostic only; full 60-second texture acceptance remains mandatory'
        if any(eye['invalid_exposure_frames'] for report in (reference, candidate) for eye in report['eyes'].values()):
            errors.append('S06 smoke normal/candidate contains invalid exposure frames')
    elif not diagnostic or config['duration_s'] == 60:
        comparison = compare_measurements(reference, candidate, expected_frames=1800)
        comparison['formal_acceptance'] = not diagnostic
        if not diagnostic:
            errors.extend('S06 full-record texture: '+error for error in comparison['errors'])
    else:
        comparison = {'formal_acceptance': False,
                      'role': 'Diagnostic duration differs from the predeclared 14/60-second texture comparison windows'}
    if diagnostic and any(eye['invalid_exposure_frames'] for report in (reference, candidate) for eye in report['eyes'].values()):
        errors.append('S06 diagnostic normal/candidate contains invalid exposure frames')
    stats['texture'] = {'conditions': conditions, 'comparison': comparison,
        'reference_source_rollout_id': config['texture_validation']['reference']['source_rollout_id'],
        'reference_from_archive': True, 'external_source_path_used': False,
        'reference_summary': {eye: data['summary'] for eye, data in reference['eyes'].items()},
        'candidate_summary': {eye: data['summary'] for eye, data in candidate['eyes'].items()},
        'computation_cache': {'reference': reference.get('computation_cache'), 'candidate': candidate.get('computation_cache')},
        'acquisition_identity_passed': reference['acquisition_identity_check_passed'] and candidate['acquisition_identity_check_passed']}
    return errors, stats
