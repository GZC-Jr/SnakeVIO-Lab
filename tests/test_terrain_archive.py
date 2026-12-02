"""Small offline fixtures test corruption gates; they are not physical runs."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from snake_vio.common.io import CODE, load_sequence
from snake_vio.recording.capture_contract import (
    TERRAIN_CAPTURE_CONTRACT, apply_capture_options, contract_sha256, has_terrain_evidence,
    is_ground_capture, required_ground_repeats, validate_ground_contract,
)
from snake_vio.datasets.terrain_archive import (
    archive_terrain_scene, file_sha256, load_archived_terrain, validate_terrain_archive,
    validate_terrain_payload, validate_terrain_projection, validate_terrain_rendering, validate_terrain_physics,
    heightfield_partition_tiles,
)


def terrain_recipe():
    config = load_sequence(CODE/'configs/sequences/USDV2_ground_formal.yaml')
    config.update(capture_contract_id=TERRAIN_CAPTURE_CONTRACT, sequence_id='MARSLAB_FIXTURE',
        capture_profile={'model': 'snake_robot_v2_ground_v1', 'motion': 'steady_forward', 'scene': 'marslab_terrain'},
        terrain_validation={'protocol_id': 'terrain_contact_v1', 'common_window_s': [5, 57], 'screen_window_s': [5, 11],
            'safety': {'max_joint_tracking_error_rad': .015, 'max_penetration_m': .002,
                'max_joint_effort_nm': 1.0001, 'max_joint_velocity_rad_s': 4.,
                'min_ground_contact_fraction': .8, 'max_contact_slip_m_s': .1}})
    config['scene'] = {'terrain': {'asset_manifest': 'assets/scenes/fixture/manifest.json', 'asset_manifest_sha256': 'a'*64}}
    return config


@pytest.mark.parametrize('stage,duration', [('smoke', 14), ('formal', 60), ('repeat', 60)])
def test_terrain_stage_uses_existing_native_contract_and_two_independent_restarts(stage, duration):
    config = terrain_recipe()
    original = contract_sha256(config)
    apply_capture_options(config, mode='collect', capture_stage=stage)
    validate_ground_contract(config, require_adapted=False)
    assert config['duration_s'] == duration and contract_sha256(config) == original
    assert is_ground_capture(config) and has_terrain_evidence(config) and required_ground_repeats(config) == 2


@pytest.mark.parametrize('mutation', ['gravity', 'rate', 'duration', 'safety', 'manifest', 'window', 'amplitude'])
def test_terrain_profile_cannot_weaken_physical_native_or_scene_gates(mutation):
    config = terrain_recipe()
    if mutation == 'gravity': config['simulation']['gravity_world_m_s2'] = [0., 0., -3.72]
    elif mutation == 'rate': config['sensors']['imu_hz'] = 100
    elif mutation == 'duration': config['duration_s'] = 59
    elif mutation == 'safety': config['terrain_validation']['safety']['max_contact_slip_m_s'] = .2
    elif mutation == 'manifest': config['scene']['terrain']['asset_manifest'] = '../manifest.json'
    elif mutation == 'window': config['terrain_validation']['common_window_s'] = [40, 50]
    else: config['motion']['gait']['frequency_hz'] = .75
    with pytest.raises(ValueError): validate_ground_contract(config, require_adapted=False)


def test_terrain_diagnostic_is_one_way_and_keeps_native_evidence():
    config = terrain_recipe()
    apply_capture_options(config, mode='gait-check', duration_s=120)
    assert not is_ground_capture(config) and has_terrain_evidence(config)
    assert config['duration_s'] == 120 and config['freeze_eligible'] is False
    config.update(capture_contract_id=TERRAIN_CAPTURE_CONTRACT, capture_stage='formal', duration_s=60, freeze_eligible=True)
    config['motion']['diagnostic'] = False
    with pytest.raises(ValueError, match='cannot be promoted'):
        validate_ground_contract(config, require_adapted=False)


@pytest.mark.parametrize('stage', ['formal', 'repeat'])
def test_formal_terrain_replay_requires_original_native_rgb(stage):
    from snake_vio.simulation.replay import validate_replay_stereo_source
    config = terrain_recipe()
    config['capture_stage'] = stage
    validate_replay_stereo_source(config, 'native')
    with pytest.raises(ValueError, match='same-capture native stereo'):
        validate_replay_stereo_source(config, 'offline-gt')
    legacy = load_sequence(CODE/'configs/sequences/USDV2_ground_formal.yaml')
    validate_replay_stereo_source(legacy, 'offline-gt')


@pytest.fixture
def terrain_payload(tmp_path):
    code, rollout = tmp_path/'code', tmp_path/'rollout'
    root = code/'assets/scenes/fixture'
    root.mkdir(parents=True)
    rollout.mkdir()
    vertices = np.asarray([[0., 0., 0.], [1., 0., .1], [0., 1., .2], [1., 1., .35]])
    triangles = np.asarray([[0, 1, 3], [0, 3, 2]], dtype=np.int32)
    uv = vertices[:, :2].astype(np.float32)
    np.savez(root/'visual.npz', vertices_m=vertices, triangles=triangles, uv=uv)
    np.savez(root/'collision.npz', vertices_m=vertices, triangles=triangles,
             x_m=np.asarray([0., 1.]), y_m=np.asarray([0., 1.]), heights_m=vertices[:, 2].reshape(2, 2))
    pixels = np.asarray([[[255, 0, 0], [0, 255, 0]], [[0, 0, 255], [255, 255, 0]]], dtype=np.uint8)
    Image.fromarray(pixels).save(root/'texture.png')
    (root/'terrain.usda').write_text('#usda 1.0\n')
    manifest = {'schema': 'marslab_terrain_asset_v1', 'asset_id': 'offline_fixture',
        'source': {'url': 'https://example.invalid/offline-fixture', 'sha256': 'b'*64, 'commit': 'c'*40},
        'coordinates': {'meters_per_unit': 1, 'up_axis': 'Z'}, 'conversion': {'kind': 'offline fixture'},
        'region': {'bounds_xy_m': [[0, 0], [1, 1]]}, 'route': {'direction_world_xy': [1, 0]},
        'native_scene': 'terrain.usda',
        'visual_meshes': [{'id': 'surface', 'geometry': 'visual.npz', 'texture': 'texture.png',
            'source_prim': '/Terrain/VisualMesh',
            'material': {'base_color': [1, 1, 1], 'roughness': 1, 'texture_origin': 'lower_left'}}],
        'collision': {'type': 'heightfield', 'representation': 'source_aligned_heightfield',
                      'geometry': 'collision.npz', 'error_budget': {'max_height_error_m': .001}, 'obstacles': []},
        'dependencies': [{'path': name, 'sha256': file_sha256(root/name), 'bytes': (root/name).stat().st_size, 'role': role}
            for name, role in [('visual.npz', 'visual_geometry'), ('collision.npz', 'collision_geometry'),
                               ('texture.png', 'texture'), ('terrain.usda', 'native_scene')]]}
    (root/'manifest.json').write_text(json.dumps(manifest))
    config = terrain_recipe()
    config['scene']['terrain']['asset_manifest_sha256'] = file_sha256(root/'manifest.json')
    config['sensors']['resolution'] = [2, 2]
    return code, rollout, root, manifest, config, pixels


def rendering_probe(rollout, config, manifest, pixels):
    import yaml
    (rollout/'metadata.yaml').write_text(yaml.safe_dump({'simulation_origin_physics_step': 2400}))
    cameras = []
    for eye in ('cam0', 'cam1'):
        record = {'camera': eye}
        for key, value in [('textured', pixels), ('untextured', np.zeros_like(pixels)), ('restored', pixels)]:
            relative = eye+'_'+key+'.png'
            Image.fromarray(value).save(rollout/relative)
            record[key+'_path'] = relative
            record[key+'_sha256'] = file_sha256(rollout/relative)
        record.update(mean_abs_difference=float(pixels.astype(float).mean()), restored_exact_match=True,
                      textured_sdk_frame=1, untextured_sdk_frame=2, restored_sdk_frame=3)
        (rollout/eye).mkdir(exist_ok=True)
        (rollout/eye/'data.csv').write_text('timestamp_ns,rendering_frame\n33333333,4\n')
        cameras.append(record)
    with np.load(rollout/'scene/visual.npz') as source:
        vertices, uv = source['vertices_m'].astype(np.float32), source['uv'].astype(np.float32)
    record = {'schema': 'terrain_native_rendering_v1',
        'archive_manifest_sha256': config['scene']['terrain']['asset_manifest_sha256'],
        'actual_mesh_uv_texture': [{'source_prim': '/Terrain/VisualMesh',
            'geometry_sha256': file_sha256(rollout/'scene/visual.npz'),
            'texture_sha256': file_sha256(rollout/'scene/texture.png'),
            'native_vertex_count': len(vertices), 'native_vertices_sha256': hashlib.sha256(vertices.tobytes()).hexdigest(),
            'uv_shape': list(uv.shape), 'uv_sha256': hashlib.sha256(uv.tobytes()).hexdigest()}],
        'texture_probe': {'physics_steps_advanced': 0, 'physics_step': 2400,
                          'excluded_from_recording': True, 'cameras': cameras}}
    (rollout/'terrain_rendering.json').write_text(json.dumps(record))
    return record


def test_archive_relocates_all_geometry_uv_texture_collision_and_never_reads_source(terrain_payload):
    code, rollout, root, manifest, config, _ = terrain_payload
    result = archive_terrain_scene(code, rollout, config['scene'])
    assert result['dependency_count'] == 4 and not result['simulation_sdk_required']
    # Removing every source dependency must not affect reading the archive.
    for file in root.iterdir(): file.unlink()
    assert load_archived_terrain(rollout, config)[0] == manifest
    assert not validate_terrain_archive(rollout, config)[0]


@pytest.mark.parametrize('mutation', ['missing_texture', 'changed_texture', 'extra_file', 'source_lock', 'symlink'])
def test_archive_rejects_incomplete_changed_unlocked_or_escaping_dependencies(terrain_payload, mutation):
    code, rollout, root, manifest, config, _ = terrain_payload
    archive_terrain_scene(code, rollout, config['scene'])
    texture = rollout/'scene/texture.png'
    if mutation == 'missing_texture': texture.unlink()
    elif mutation == 'changed_texture': texture.write_bytes(b'corrupt')
    elif mutation == 'extra_file': (rollout/'scene/extra').write_text('unsealed')
    elif mutation == 'source_lock': config['runtime_inputs_sha256'] = {'src/test.py': 'd'*64}
    else:
        texture.unlink()
        texture.symlink_to(root/'texture.png')
    assert validate_terrain_archive(rollout, config)[0]


def test_resealed_mesh_with_missing_uv_is_not_accepted(terrain_payload):
    _, _, root, manifest, _, _ = terrain_payload
    with np.load(root/'visual.npz') as source:
        vertices, triangles = source['vertices_m'], source['triangles']
    np.savez(root/'visual.npz', vertices_m=vertices, triangles=triangles)
    manifest['dependencies'][0].update(sha256=file_sha256(root/'visual.npz'), bytes=(root/'visual.npz').stat().st_size)
    with pytest.raises(ValueError, match='UV'):
        validate_terrain_payload(root, manifest)


def test_texture_probe_recomputes_source_pixels_instead_of_trusting_passed(terrain_payload):
    code, rollout, _, manifest, config, pixels = terrain_payload
    archive_terrain_scene(code, rollout, config['scene'])
    record = rendering_probe(rollout, config, manifest, pixels)
    assert not validate_terrain_rendering(rollout, config)[0]
    item = record['texture_probe']['cameras'][0]
    Image.fromarray(np.zeros_like(pixels)).save(rollout/item['restored_path'])
    item['restored_sha256'] = file_sha256(rollout/item['restored_path'])
    (rollout/'terrain_rendering.json').write_text(json.dumps(record))
    assert any('reversible' in error for error in validate_terrain_rendering(rollout, config)[0])


def test_terrain_projection_requires_native_ray_geometry_identity(terrain_payload):
    import yaml
    from snake_vio.sensors.terrain_projection import terrain_projection_check, ray_triangle_intersection
    code, rollout, _, manifest, config, _ = terrain_payload
    archive_terrain_scene(code, rollout, config['scene'])
    config['sensors']['resolution'] = [32, 24]
    pose = np.diag([1., -1., -1., 1.])
    pose[:3, 3] = [.5, .5, 1.]
    k = np.asarray([[100., 0., 16.], [0., 100., 12.], [0., 0., 1.]])
    with np.load(rollout/'scene/visual.npz') as source:
        vertices, triangles = source['vertices_m'], source['triangles']
    depth = np.empty((24, 32))
    for y in range(24):
        for x in range(32):
            ray = pose[:3, :3]@np.linalg.solve(k, [x+.5, y+.5, 1.])
            depth[y, x] = ray_triangle_intersection(pose[:3, 3], ray, vertices, triangles)[0]
    np.save(rollout/'depth.npy', depth)
    (rollout/'calibration').mkdir()
    (rollout/'calibration/stereo.yaml').write_text(yaml.safe_dump({
        'K_cam0': k.tolist(), 'K_cam1': k.tolist(),
        'mounts': {'T_head_cam0_optical': pose.tolist(), 'T_head_cam1_optical': pose.tolist()}}))
    (rollout/'imu0').mkdir()
    (rollout/'imu0/physics_state.csv').write_text(
        'timestamp_ns,pose_px,pose_py,pose_pz,pose_qx,pose_qy,pose_qz,pose_qw\n0,0,0,0,0,0,0,1\n')
    record = {'protocol_id': 'terrain_native_projection_v1', 'passed': True,
        'cameras': [dict(terrain_projection_check(manifest, rollout/'scene', depth, k, pose,
            camera=eye, archive_manifest_sha256=config['scene']['terrain']['asset_manifest_sha256']),
            depth_path='depth.npy') for eye in ('cam0', 'cam1')]}
    assert not validate_terrain_projection(rollout, config, record)[0]
    record['cameras'][1]['max_depth_error_m'] = .01
    assert validate_terrain_projection(rollout, config, record)[0]


def test_replay_compiles_actual_archived_mesh_texture_uv_without_room_or_physics(terrain_payload, monkeypatch):
    mujoco = pytest.importorskip('mujoco')
    from snake_vio.simulation import replay
    code, rollout, _, manifest, config, pixels = terrain_payload
    archive_terrain_scene(code, rollout, config['scene'])
    rendering_probe(rollout, config, manifest, pixels)
    monkeypatch.setattr(replay, 'mujoco', mujoco, raising=False)
    spec = mujoco.MjSpec()
    scene = replay.build_terrain(spec, rollout, config)
    model = spec.compile()
    assert model.ngeom == 1 and model.nmesh == 1 and model.ntex == 2
    assert not scene['hidden_support_or_room_geometry_added'] and scene['physics_enabled'] is False
    assert np.allclose(model.mesh_texcoord, [[0, 0], [1, 0], [0, 1], [1, 1]])
    texture = model.texture('terrain_visual_0_texture')
    start, count = int(texture.adr[0]), int(texture.width[0]*texture.height[0]*texture.nchannel[0])
    assert np.array_equal(model.tex_data[start:start+count].reshape(2, 2, 3), pixels[::-1])


@pytest.mark.parametrize('external_read', [False, True])
def test_archived_reader_executes_without_checkout_and_blocks_external_payload_fallback(tmp_path, external_read):
    import os
    import shutil
    import subprocess
    import sys
    import yaml
    dataset = tmp_path/'offline_bootstrap_fixture'
    sequence = dataset/'sequences/MARSLAB_FIXTURE'
    source = sequence/'provenance/source/src/snake_vio'
    (source/'datasets').mkdir(parents=True)
    for file in (source/'__init__.py', source/'datasets/__init__.py'):
        file.write_text('')
    (sequence/'scene').mkdir()
    (sequence/'scene/payload').write_text('archived fixture')
    external = tmp_path/'external_payload'
    external.write_text('forbidden fixture')
    # This intentionally tiny validator isolates reader-origin and filesystem
    # audit behavior. It never claims to validate a real acquisition.
    candidate = repr(str(external)) if external_read else "path/'sequences/MARSLAB_FIXTURE/scene/payload'"
    (source/'datasets/validation.py').write_text(
        "from pathlib import Path\ndef validate_dataset(path, **kwargs):\n"
        f"    try: Path({candidate}).read_text()\n"
        "    except PermissionError as exc: return {'passed': False, 'errors': [str(exc)]}\n"
        "    return {'passed': True, 'errors': []}\n")
    (dataset/'dataset_manifest.yaml').write_text(yaml.safe_dump({'sequences': ['MARSLAB_FIXTURE']}))
    reader = source/'datasets/archive_reader.py'
    shutil.copyfile(CODE/'src/snake_vio/datasets/archive_reader.py', reader)
    report = tmp_path/'bootstrap_read.json'
    process = subprocess.run([sys.executable, '-B', str(reader), str(dataset), '--report', str(report)],
        env=dict(os.environ, PYTHONPATH='', PYTHONDONTWRITEBYTECODE='1', CUDA_VISIBLE_DEVICES='-1'),
        capture_output=True, text=True)
    assert report.is_file(), process.stderr
    evidence = json.loads(report.read_text())
    assert evidence['passed'] is not external_read
    assert (process.returncode == 0) is not external_read
    assert evidence['sdk_modules_loaded'] == [] and evidence['all_project_modules_from_frozen_archive']
    assert evidence['reader_source'] == str(reader)
    assert bool(evidence['external_project_or_data_reads']) is external_read
    if not external_read:
        assert 'sequences/MARSLAB_FIXTURE/scene/payload' in evidence['scene_payload_reads']


@pytest.mark.parametrize('mutation', ['valid', 'extra_static_plane', 'height', 'friction', 'origin',
    'cpu_only', 'gpu_shift', 'gpu_shift_faked_heights', 'warmup_stage', 'uninitialized_post',
    'missing_initial', 'initial_uninitialized', 'runtime_hash'])
def test_actual_compiled_heightfield_and_support_identity_are_independently_recomputed(terrain_payload, mutation):
    import yaml
    code, rollout, _, manifest, config, _ = terrain_payload
    archive_terrain_scene(code, rollout, config['scene'])
    with np.load(rollout/'scene/collision.npz') as source:
        x, y, heights = [source[key] for key in ('x_m', 'y_m', 'heights_m')]
    normalized = (heights/heights.max()).astype(np.float32)
    actual = normalized.astype(float)*heights.max()
    cpu_actual = actual.copy()
    record = {'schema': 'native_terrain_physics_v2', 'passed': True,
        'phase': 'post_warmup', 'physics_step': 2400, 'world_kinematics_initialized': True,
        'readback_source': 'solver.mjw_model+solver.mjw_data',
        'archive_manifest_sha256': config['scene']['terrain']['asset_manifest_sha256'],
        'compiled_geom_type': 'mjGEOM_HFIELD', 'hidden_support_plane': False,
        'geom_id': 0, 'shape_id': 0, 'shape_label': '/World/Terrain/Collision', 'shape_flags': 2, 'hfield_id': 0,
        'static_collision_geometries': [{'geom_id': 0}], 'nrow': 2, 'ncol': 2,
        'hfield_size': [.5, .5, float(heights.max()), .1], 'geom_pos_m': [.5, .5, 0.],
        'geom_quat_wxyz': [1., 0., 0., 0.],
        'height_readback_max_error_m': float(np.abs(actual-heights).max()),
        'raw_normalized_heights_sha256': hashlib.sha256(normalized.tobytes()).hexdigest(),
        'geom_friction': [config['robot']['contact']['friction'], .005, .0001]}
    record.update(runtime_hfield_size=record['hfield_size'].copy(),
        runtime_geom_pos_m=record['geom_pos_m'].copy(), runtime_geom_xpos_m=record['geom_pos_m'].copy(),
        runtime_geom_xmat=np.eye(3).tolist(),
        runtime_height_readback_max_error_m=record['height_readback_max_error_m'],
        runtime_normalized_heights_sha256=record['raw_normalized_heights_sha256'])
    initial = deepcopy(record)
    initial.update(phase='initial', physics_step=0)
    if mutation == 'initial_uninitialized':
        initial.update(world_kinematics_initialized=False, runtime_geom_xpos_m=[0., 0., 0.],
                       runtime_geom_xmat=np.zeros((3, 3)).tolist())
    model = {'terrain_mujoco_geom_to_newton_shape': [0, 1], 'shape_labels': ['/World/Terrain/Collision', '/Robot/link'],
             'shape_body_indices': [-1, 0], 'shape_flags': [2, 2]}
    mapping = {'geom_bodyid': [0, 1], 'geom_type': [1, 7], 'geom_contype': [1, 1], 'geom_conaffinity': [1, 1]}
    if mutation == 'extra_static_plane':
        for key, value in [('geom_bodyid', 0), ('geom_type', 0), ('geom_contype', 1), ('geom_conaffinity', 1)]:
            mapping[key].append(value)
    elif mutation == 'height': actual[1, 1] += .01
    elif mutation == 'friction': record['geom_friction'][0] += .1
    elif mutation == 'origin': record['geom_pos_m'][0] += .5
    elif mutation == 'cpu_only': record['schema'] = 'native_terrain_physics_v1'
    elif mutation in ('gpu_shift', 'gpu_shift_faked_heights'):
        record['runtime_geom_pos_m'][2] += 1.9198875427246094
        record['runtime_geom_xpos_m'][2] += 1.9198875427246094
        if mutation == 'gpu_shift':
            actual += 1.9198875427246094
            record['runtime_height_readback_max_error_m'] = float(np.abs(actual-heights).max())
    elif mutation == 'warmup_stage': record.update(phase='initial', physics_step=0)
    elif mutation == 'uninitialized_post': record['world_kinematics_initialized'] = False
    elif mutation == 'runtime_hash': record['runtime_normalized_heights_sha256'] = '0'*64
    (rollout/'model').mkdir()
    (rollout/'metadata.yaml').write_text(yaml.safe_dump({'simulation_origin_physics_step': 2400}))
    (rollout/'model/compiled_mapping.json').write_text(json.dumps(mapping))
    (rollout/'terrain_physics.json').write_text(json.dumps(record))
    if mutation != 'missing_initial':
        (rollout/'terrain_physics_initial.json').write_text(json.dumps(initial))
    np.savez(rollout/'terrain_compiled_heightfield.npz', x_m=x, y_m=y,
             heights_m=actual, normalized_heights=normalized, cpu_heights_m=cpu_actual, cpu_normalized_heights=normalized)
    np.savez(rollout/'terrain_compiled_heightfield_initial.npz', x_m=x, y_m=y,
             heights_m=cpu_actual, normalized_heights=normalized, cpu_heights_m=cpu_actual, cpu_normalized_heights=normalized)
    errors, stats = validate_terrain_physics(rollout, config, model)
    passes = mutation in ('valid', 'initial_uninitialized')
    assert bool(errors) is not passes, errors
    assert stats['passed'] is passes


def test_terrain_repeat_comparison_reports_complete_and_steady_physical_windows(terrain_payload):
    import shutil
    from snake_vio.datasets.ground_validation import compare_terrain_restarts
    code, formal, _, _, config, _ = terrain_payload
    archive_terrain_scene(code, formal, config['scene'])
    repeat = formal.parent/'repeat'
    shutil.copytree(formal, repeat)
    times = np.arange(1, 6001)/100
    states = {'time_s': times, 'com_world_m': np.column_stack((times*.02, times*0, times*.001)),
              'body_support_normal_force_n': np.ones((6000, 14)),
              'body_support_slip_m_s': np.ones((6000, 14))*.01,
              'support_normal_world': np.tile([0., 0., 1.], (6000, 1))}
    for role in ('support', 'obstacle', 'self', 'diagnostic', 'unknown'):
        states['terrain_'+role+'_contact_count'] = np.ones(6000) if role == 'support' else np.zeros(6000)
    np.savez(formal/'gait_states.npz', **states)
    states['com_world_m'][-1, 0] += .05
    np.savez(repeat/'gait_states.npz', **states)
    errors, stats = compare_terrain_restarts(formal, repeat, config)
    assert not errors
    assert stats['windows']['full']['formal']['sample_count'] == 6000
    assert stats['windows']['full']['absolute_difference']['route_progress_m'] == pytest.approx(.05)
    assert stats['windows']['steady']['absolute_difference']['route_progress_m'] == 0


def test_terrain_freeze_preserves_two_repeats_scene_identity_and_archived_reader(tmp_path, monkeypatch):
    import subprocess
    from types import SimpleNamespace
    from snake_vio.common import io
    from snake_vio.datasets import export, ground_validation
    monkeypatch.setattr(io, 'WORKSPACE', tmp_path)
    monkeypatch.setattr(export, 'WORKSPACE', tmp_path)
    paths = [tmp_path/'outputs/rollouts'/name for name in ('formal', 'repeat1', 'repeat2')]
    (tmp_path/'data/datasets').mkdir(parents=True)
    for index, path in enumerate(paths):
        (path/'calibration').mkdir(parents=True)
        config = terrain_recipe()
        config['capture_stage'] = 'formal' if index == 0 else 'repeat'
        io.write_yaml(path/'capture_config.yaml', config)
        io.write_yaml(path/'metadata.yaml', {'sequence_id': 'MARSLAB_FIXTURE', 'schema_version': 4})
        for name in ('stereo', 'imu'):
            io.write_yaml(path/'calibration'/f'{name}.yaml', {'synthetic': True})
        reader = path/'provenance/source/src/snake_vio/datasets/archive_reader.py'
        reader.parent.mkdir(parents=True)
        reader.write_text('# offline mocked-export fixture only\n')
    monkeypatch.setattr(export, 'validate_sequence', lambda path: {'passed': True, 'duration_s': 60, 'errors': []})
    monkeypatch.setattr(export, 'validate_dataset', lambda *args, **kwargs: {'passed': True, 'errors': []})
    monkeypatch.setattr(ground_validation, 'compare_ground_restart_set',
                        lambda *args, **kwargs: {'passed': True, 'errors': []})
    def reader(command, **kwargs):
        assert '/sequences/MARSLAB_FIXTURE/provenance/source/' in command[2]
        Path(command[command.index('--report')+1]).write_text(json.dumps({'passed': True}))
        return SimpleNamespace(returncode=0, stdout='', stderr='')
    monkeypatch.setattr(subprocess, 'run', reader)
    destination = export.export_dataset(paths[0], paths[1:], 'offline_fixture', tmp_path/'scratch/export')
    manifest = io.load_yaml(destination/'dataset_manifest.yaml')
    assert manifest['repeat_sequences']['MARSLAB_FIXTURE'] == ['repeat/repeat1', 'repeat/repeat2']
    assert manifest['scene_archives']['MARSLAB_FIXTURE']['manifest_sha256'] == 'a'*64
    assert manifest['independent_read_required'] is True


def partition_spec():
    return {'schema_version': 'source_aligned_heightfield_partition_v1',
        'index_convention': 'inclusive_vertex_indices', 'geometry': 'collision.npz', 'central_tile_id': 'central',
        'tiles': [{'id': name, 'rows': rows, 'cols': cols, 'label': '/World/Terrain/Collision/'+name}
                  for name, rows, cols in [('central', [2, 4], [2, 6]), ('left', [0, 6], [0, 2]),
                    ('right', [0, 6], [6, 8]), ('bottom', [0, 2], [2, 6]), ('top', [4, 6], [2, 6])]],
        'coverage': {'cell_interiors': 'exactly_once', 'shared_boundary_vertices': 'allowed',
                     'source_cells': 48, 'source_top_triangles': 96},
        'height_encoding': 'per_tile_min_zero_plus_static_shape_world_z_min', 'shape_scale': [1., 1., 1.],
        'seam_guard': {'central_tile_id': 'central', 'minimum_robot_collision_aabb_clearance_m': .25, 'violation': 'fail'},
        'surface_equivalence_budget': {'max_height_m': 1e-6, 'max_normal_deg': .001}}


def partition_grid():
    x, y = np.linspace(-2., 2., 9), np.linspace(-1.5, 1.5, 7)
    xx, yy = np.meshgrid(x, y)
    return x, y, .02*xx+.03*yy+.001*xx*yy+.0003*(xx**2+yy**2)-.1


def partition_collision():
    return {'type': 'heightfield', 'geometry': 'collision.npz',
        'representation': 'source_aligned_partitioned_heightfield',
        'error_budget': {'max_height_error_m': 1e-6},
        'required_capabilities': ['source_aligned_heightfield_partition_v1'], 'partition': partition_spec(),
        'obstacles': []}


def test_partition_slices_keep_world_coordinates_and_complete_original_cells():
    x, y, heights = partition_grid()
    tiles = heightfield_partition_tiles(partition_collision(), x, y, heights)
    assert [tile['id'] for tile in tiles] == ['central', 'left', 'right', 'bottom', 'top']
    assert sum((len(tile['x_m'])-1)*(len(tile['y_m'])-1) for tile in tiles) == 48
    for tile in tiles:
        r0, r1 = tile['rows']
        c0, c1 = tile['cols']
        assert np.array_equal(tile['heights_m'], heights[r0:r1+1, c0:c1+1])
        assert np.array_equal(tile['x_m'], x[c0:c1+1]) and np.array_equal(tile['y_m'], y[r0:r1+1])
        assert np.shares_memory(tile['heights_m'], heights)
    single = heightfield_partition_tiles({'type': 'heightfield'}, x, y, heights)
    assert len(single) == 1 and single[0]['label'] == '/World/Terrain/Collision'
    assert single[0]['id'] == 'single' and np.array_equal(single[0]['heights_m'], heights)


@pytest.mark.parametrize('mutation', ['missing_capability', 'unknown_capability', 'duplicate_capability',
    'empty_partition', 'extra_tile', 'duplicate_tile', 'tile_order', 'label', 'overlap', 'hole',
    'out_of_bounds', 'bool_index', 'float_index', 'coverage', 'triangle_count', 'geometry',
    'scale', 'encoding', 'guard', 'surface_budget', 'nonuniform', 'nonfinite'])
def test_partition_rejects_unsupported_identity_coverage_or_weakened_contract(mutation):
    collision = partition_collision()
    partition = collision['partition']
    x, y, heights = partition_grid()
    if mutation == 'missing_capability': collision.pop('required_capabilities')
    elif mutation == 'unknown_capability': collision['required_capabilities'] = ['unknown_future_capability']
    elif mutation == 'duplicate_capability': collision['required_capabilities'] *= 2
    elif mutation == 'empty_partition': collision['partition'] = None
    elif mutation == 'extra_tile': partition['tiles'].append(deepcopy(partition['tiles'][0]))
    elif mutation == 'duplicate_tile': partition['tiles'][1]['id'] = 'central'
    elif mutation == 'tile_order': partition['tiles'].reverse()
    elif mutation == 'label': partition['tiles'][0]['label'] += '/hidden_floor'
    elif mutation == 'overlap': partition['tiles'][1]['cols'][1] += 1
    elif mutation == 'hole': partition['tiles'][1]['cols'][1] -= 1
    elif mutation == 'out_of_bounds': partition['tiles'][0]['rows'][0] = -1
    elif mutation == 'bool_index': partition['tiles'][0]['rows'][0] = True
    elif mutation == 'float_index': partition['tiles'][0]['rows'][0] = 2.
    elif mutation == 'coverage': partition['coverage']['source_cells'] -= 1
    elif mutation == 'triangle_count': partition['coverage']['source_top_triangles'] -= 1
    elif mutation == 'geometry': partition['geometry'] = 'other.npz'
    elif mutation == 'scale': partition['shape_scale'] = [.1, .1, .1]
    elif mutation == 'encoding': partition['height_encoding'] = 'center_and_resample'
    elif mutation == 'guard': partition['seam_guard']['minimum_robot_collision_aabb_clearance_m'] = .1
    elif mutation == 'surface_budget': partition['surface_equivalence_budget']['max_normal_deg'] = .1
    elif mutation == 'nonuniform': x[3] += .01
    elif mutation == 'nonfinite': heights[0, 0] = np.nan
    with pytest.raises(ValueError):
        heightfield_partition_tiles(collision, x, y, heights)


@pytest.fixture
def partition_payload(terrain_payload):
    code, rollout, root, manifest, config, pixels = terrain_payload
    x, y, heights = partition_grid()
    xx, yy = np.meshgrid(x, y)
    vertices = np.column_stack((xx.ravel(), yy.ravel(), heights.ravel()))
    triangles = []
    for row in range(len(y)-1):
        for col in range(len(x)-1):
            bl = row*len(x)+col
            triangles.extend(([bl, bl+1, bl+len(x)+1], [bl, bl+len(x)+1, bl+len(x)]))
    triangles = np.asarray(triangles, dtype=np.int32)
    uv = (vertices[:, :2]-vertices[:, :2].min(0))/np.ptp(vertices[:, :2], axis=0)
    np.savez(root/'visual.npz', vertices_m=vertices, triangles=triangles, uv=uv.astype(np.float32))
    np.savez(root/'collision.npz', vertices_m=vertices, triangles=triangles, x_m=x, y_m=y, heights_m=heights)
    manifest.update(schema='marslab_terrain_asset_v2', collision=partition_collision())
    for item in manifest['dependencies']:
        item.update(sha256=file_sha256(root/item['path']), bytes=(root/item['path']).stat().st_size)
    (root/'manifest.json').write_text(json.dumps(manifest))
    config['scene']['terrain']['asset_manifest_sha256'] = file_sha256(root/'manifest.json')
    return code, rollout, root, manifest, config, pixels


@pytest.mark.parametrize('fixture_name', ['terrain_payload', 'partition_payload'])
@pytest.mark.parametrize('explicit_empty', [False, True])
def test_legacy_obstacles_absent_and_empty_keep_their_asset_schema(request, fixture_name, explicit_empty):
    _, _, root, manifest, _, _ = request.getfixturevalue(fixture_name)
    if not explicit_empty:
        del manifest['collision']['obstacles']
    validate_terrain_payload(root, manifest)
    with np.load(root/'collision.npz', allow_pickle=False) as arrays:
        tiles = heightfield_partition_tiles(manifest['collision'], arrays['x_m'], arrays['y_m'], arrays['heights_m'])
    assert len(tiles) == (1 if fixture_name == 'terrain_payload' else 5)


@pytest.mark.parametrize('obstacles', [None, {}, '', False, 0, [None], [1], {'rock': {}}])
def test_invalid_obstacle_types_fail_at_both_asset_and_partition_boundaries(partition_payload, obstacles):
    _, _, root, manifest, _, _ = partition_payload
    manifest['collision']['obstacles'] = obstacles
    with pytest.raises(ValueError, match='obstacles must be a list'):
        validate_terrain_payload(root, manifest)
    with pytest.raises(ValueError, match='obstacles must be a list'):
        heightfield_partition_tiles(manifest['collision'], *partition_grid())


def test_nonempty_obstacles_still_require_their_capability(partition_payload):
    _, _, root, manifest, _, _ = partition_payload
    manifest['schema'] = 'marslab_terrain_asset_v3'
    manifest['collision']['obstacles'] = [{}]
    manifest['visual_meshes'][0]['prim_path'] = '/Terrain/VisualMesh'
    with pytest.raises(ValueError, match='explicit supported capability'):
        validate_terrain_payload(root, manifest)
    with pytest.raises(ValueError, match='explicit supported capability'):
        heightfield_partition_tiles(manifest['collision'], *partition_grid())


@pytest.mark.parametrize('explicit_empty', [False, True])
@pytest.mark.parametrize('capability', [False, True])
def test_v3_cannot_claim_obstacles_with_an_empty_or_missing_list(partition_payload, explicit_empty, capability):
    _, _, root, manifest, _, _ = partition_payload
    manifest['schema'] = 'marslab_terrain_asset_v3'
    if not explicit_empty:
        del manifest['collision']['obstacles']
    if capability:
        manifest['collision']['required_capabilities'].append('static_source_convex_obstacles_v1')
    with pytest.raises(ValueError, match='schema'):
        validate_terrain_payload(root, manifest)
    if capability:
        with pytest.raises(ValueError, match='explicit supported capability'):
            heightfield_partition_tiles(manifest['collision'], *partition_grid())


@pytest.mark.parametrize('asset,schema,obstacles', [
    ('marslab_jezero_plain', 'marslab_terrain_asset_v2', 0),
    ('marslab_main_crater', 'marslab_terrain_asset_v3', 20),
])
def test_complete_current_source_assets_keep_v2_empty_and_v3_real_obstacle_contracts(tmp_path, asset, schema, obstacles):
    root = CODE/'assets/scenes'/asset
    manifest_path = root/'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    files = [manifest_path, *(root/item['path'] for item in manifest['dependencies'])]
    before = {str(path): file_sha256(path) for path in files}
    assert manifest['schema'] == schema and len(manifest['collision']['obstacles']) == obstacles
    result = validate_terrain_payload(root, manifest)
    assert result['source_cells_covered_exactly_once'] is True
    assert result.get('static_obstacle_count', 0) == obstacles
    with np.load(root/manifest['collision']['geometry'], allow_pickle=False) as arrays:
        tiles = heightfield_partition_tiles(manifest['collision'], arrays['x_m'], arrays['y_m'], arrays['heights_m'])
    assert len(tiles) == 5
    config = {'scene': {'terrain': {'asset_manifest': str(manifest_path.relative_to(CODE)),
                                     'asset_manifest_sha256': before[str(manifest_path)]}}}
    rollout = tmp_path/'archived_real_asset'
    archived = archive_terrain_scene(CODE, rollout, config['scene'])
    assert archived['archive_manifest_sha256'] == before[str(manifest_path)]
    assert load_archived_terrain(rollout, config)[0] == manifest
    assert before == {str(path): file_sha256(path) for path in files}


def test_partition_asset_schema_cannot_be_silently_read_as_legacy_or_hide_a_new_diagonal(partition_payload):
    _, _, root, manifest, _, _ = partition_payload
    assert validate_terrain_payload(root, manifest)['source_cells_covered_exactly_once']
    old = deepcopy(manifest)
    old['schema'] = 'marslab_terrain_asset_v1'
    with pytest.raises(ValueError, match='schema'):
        validate_terrain_payload(root, old)
    old = deepcopy(manifest)
    del old['collision']['partition']
    with pytest.raises(ValueError, match='schema'):
        validate_terrain_payload(root, old)
    with np.load(root/'collision.npz') as archive:
        arrays = {key: archive[key] for key in archive.files}
    arrays['triangles'][:2] = [[0, 1, 9], [1, 10, 9]]
    np.savez(root/'collision.npz', **arrays)
    entry = next(item for item in manifest['dependencies'] if item['path'] == 'collision.npz')
    entry.update(sha256=file_sha256(root/'collision.npz'), bytes=(root/'collision.npz').stat().st_size)
    with pytest.raises(ValueError, match='original heightfield cell diagonal'):
        validate_terrain_payload(root, manifest)


@pytest.fixture
def partition_physics(partition_payload):
    import yaml
    code, rollout, _, manifest, config, _ = partition_payload
    archive_terrain_scene(code, rollout, config['scene'])
    x, y, heights = partition_grid()
    tiles = heightfield_partition_tiles(manifest['collision'], x, y, heights)
    static = [{'geom_id': index, 'shape_label': tile['label'], 'type': 1} for index, tile in enumerate(tiles)]
    fields, mosaics, sizes, counts = [], np.full(heights.shape, np.nan), [], []
    for index, tile in enumerate(tiles):
        tx, ty, z = (tile[key] for key in ('x_m', 'y_m', 'heights_m'))
        size = np.array([(tx[-1]-tx[0])/2, (ty[-1]-ty[0])/2, np.ptp(z), .1])
        position = np.array([(tx[-1]+tx[0])/2, (ty[-1]+ty[0])/2, z.min()])
        normalized = ((z-z.min())/np.ptp(z)).astype(np.float32)
        cpu_z = normalized.astype(float)*size[2]+position[2]
        runtime_size, runtime_position = size.astype(np.float32), position.astype(np.float32)
        actual_z = normalized.astype(float)*float(runtime_size[2])+float(runtime_position[2])
        arrays = {'x_m': tx, 'y_m': ty, 'heights_m': actual_z, 'normalized_heights': normalized,
                  'cpu_heights_m': cpu_z, 'cpu_normalized_heights': normalized.copy()}
        field = {'schema': 'native_terrain_physics_v2', 'passed': True, 'phase': 'post_warmup',
            'physics_step': 2400, 'world_kinematics_initialized': True,
            'readback_source': 'solver.mjw_model+solver.mjw_data',
            'archive_manifest_sha256': config['scene']['terrain']['asset_manifest_sha256'],
            'compiled_geom_type': 'mjGEOM_HFIELD', 'hidden_support_plane': False,
            'tile_id': tile['id'], 'source_rows': tile['rows'], 'source_cols': tile['cols'],
            'compiled_arrays_file': 'terrain_compiled_heightfield_'+tile['id']+'.npz',
            'geom_id': index, 'shape_id': index, 'shape_label': tile['label'], 'shape_flags': 2, 'hfield_id': index,
            'nrow': len(ty), 'ncol': len(tx), 'static_collision_geometries': static,
            'hfield_size': size.tolist(), 'geom_pos_m': position.tolist(), 'geom_quat_wxyz': [1., 0., 0., 0.],
            'height_readback_max_error_m': float(np.abs(cpu_z-z).max()),
            'raw_normalized_heights_sha256': hashlib.sha256(normalized.tobytes()).hexdigest(),
            'runtime_normalized_heights_sha256': hashlib.sha256(normalized.tobytes()).hexdigest(),
            'runtime_height_readback_max_error_m': float(np.abs(actual_z-z).max()),
            'runtime_hfield_size': runtime_size.tolist(), 'runtime_geom_pos_m': runtime_position.tolist(),
            'runtime_geom_dataid': index, 'runtime_geom_type': 1,
            'runtime_hfield_nrow': len(ty), 'runtime_hfield_ncol': len(tx),
            'runtime_hfield_adr': sum(counts),
            'runtime_geom_xpos_m': runtime_position.tolist(), 'runtime_geom_xmat': np.eye(3).tolist(),
            'geom_friction': [.8, .005, .0001], 'runtime_geom_friction': [.8, .005, .0001]}
        fields.append(field)
        sizes.append(size.tolist())
        counts.append(z.size)
        for suffix in ('', '_initial'):
            np.savez(rollout/('terrain_compiled_heightfield_'+tile['id']+suffix+'.npz'), **arrays)
        r0, r1 = tile['rows']
        c0, c1 = tile['cols']
        view = mosaics[r0:r1+1, c0:c1+1]
        missing = np.isnan(view)
        view[missing] = actual_z[missing]
    record = {'schema': 'native_terrain_physics_v3', 'passed': True, 'phase': 'post_warmup', 'physics_step': 2400,
        'readback_source': 'solver.mjw_model+solver.mjw_data',
        'archive_manifest_sha256': config['scene']['terrain']['asset_manifest_sha256'],
        'fields': fields, 'static_collision_geometries': static, 'hidden_support_plane': False,
        'source_cells_preserved': True, 'source_cell_count': 48,
        'mosaic_policy': 'first_declared_tile_at_shared_vertices', 'mosaic_arrays_file': 'terrain_compiled_heightfield.npz',
        'runtime_height_readback_max_error_m': max(item['runtime_height_readback_max_error_m'] for item in fields),
        'world_kinematics_initialized': True}
    initial = deepcopy(record)
    initial.update(phase='initial', physics_step=0, world_kinematics_initialized=False,
                   mosaic_arrays_file='terrain_compiled_heightfield_initial.npz')
    for field in initial['fields']:
        field.update(phase='initial', physics_step=0, world_kinematics_initialized=False,
            compiled_arrays_file='terrain_compiled_heightfield_'+field['tile_id']+'_initial.npz',
            runtime_geom_xpos_m=[0., 0., 0.], runtime_geom_xmat=np.zeros((3, 3)).tolist())
    model = {'terrain_mujoco_geom_to_newton_shape': list(range(6)),
             'shape_labels': [tile['label'] for tile in tiles]+['/Robot/link'],
             'shape_body_indices': [-1]*5+[0], 'shape_flags': [2]*6}
    mapping = {'geom_bodyid': [0]*5+[1], 'geom_type': [1]*5+[7], 'geom_contype': [1]*6, 'geom_conaffinity': [1]*6,
        'geom_dataid': list(range(5))+[-1], 'hfield_nrow': [len(tile['y_m']) for tile in tiles],
        'hfield_ncol': [len(tile['x_m']) for tile in tiles], 'hfield_size': sizes,
        'hfield_adr': np.r_[0, np.cumsum(counts)[:-1]].tolist()}
    (rollout/'model').mkdir()
    (rollout/'metadata.yaml').write_text(yaml.safe_dump({'simulation_origin_physics_step': 2400}))
    (rollout/'model/compiled_mapping.json').write_text(json.dumps(mapping))
    (rollout/'terrain_physics.json').write_text(json.dumps(record))
    (rollout/'terrain_physics_initial.json').write_text(json.dumps(initial))
    for suffix in ('', '_initial'):
        np.savez(rollout/('terrain_compiled_heightfield'+suffix+'.npz'), x_m=x, y_m=y, heights_m=mosaics)
    return rollout, config, model, record, initial, mapping


@pytest.mark.parametrize('mutation', ['valid', 'root_v2', 'missing_tile', 'extra_static', 'hidden_plane',
    'source_slice', 'dataid', 'storage_alias', 'cpu_size', 'phase', 'uninitialized_post', 'missing_initial',
    'tile_runtime_height', 'tile_runtime_shift', 'mosaic_source_substitution', 'mosaic_wrong_policy',
    'extra_arrays', 'initial_array_changed', 'runtime_hash', 'runtime_friction', 'source_count',
    'runtime_dataid', 'runtime_type', 'runtime_nrow', 'runtime_address', 'missing_runtime_identity'])
def test_partition_device_readbacks_source_cells_and_mosaic_are_independently_bound(partition_physics, mutation):
    rollout, config, model, record, initial, mapping = partition_physics
    if mutation == 'root_v2': record['schema'] = 'native_terrain_physics_v2'
    elif mutation == 'missing_tile': record['fields'].pop()
    elif mutation == 'extra_static':
        for key, value in [('geom_bodyid', 0), ('geom_type', 0), ('geom_contype', 1), ('geom_conaffinity', 1), ('geom_dataid', -1)]:
            mapping[key].append(value)
        model['terrain_mujoco_geom_to_newton_shape'].append(6)
    elif mutation == 'hidden_plane': record['hidden_support_plane'] = True
    elif mutation == 'source_slice': record['fields'][0]['source_cols'] = [1, 6]
    elif mutation == 'dataid': mapping['geom_dataid'][0] = 1
    elif mutation == 'storage_alias': mapping['hfield_adr'][1] = 0
    elif mutation == 'cpu_size': mapping['hfield_size'][0][2] += .001
    elif mutation == 'phase': record['fields'][0]['physics_step'] = 2399
    elif mutation == 'uninitialized_post': record['fields'][0]['world_kinematics_initialized'] = False
    elif mutation == 'missing_initial': (rollout/'terrain_physics_initial.json').unlink()
    elif mutation == 'tile_runtime_shift': record['fields'][0]['runtime_geom_xpos_m'][2] += .01
    elif mutation == 'mosaic_wrong_policy': record['mosaic_policy'] = 'average_shared_vertices'
    elif mutation == 'runtime_hash': record['fields'][0]['runtime_normalized_heights_sha256'] = '0'*64
    elif mutation == 'runtime_friction': record['fields'][0]['runtime_geom_friction'][0] = .7
    elif mutation == 'source_count': record['source_cell_count'] = 47
    elif mutation == 'runtime_dataid': record['fields'][0]['runtime_geom_dataid'] = 1
    elif mutation == 'runtime_type': record['fields'][0]['runtime_geom_type'] = 0
    elif mutation == 'runtime_nrow': record['fields'][0]['runtime_hfield_nrow'] += 1
    elif mutation == 'runtime_address': record['fields'][1]['runtime_hfield_adr'] = 0
    elif mutation == 'missing_runtime_identity': record['fields'][0].pop('runtime_geom_dataid')
    if mutation in ('tile_runtime_height', 'initial_array_changed', 'mosaic_source_substitution', 'extra_arrays'):
        suffix = '_initial' if mutation == 'initial_array_changed' else ''
        relative = 'terrain_compiled_heightfield'+('' if mutation == 'mosaic_source_substitution' else '_central')+suffix+'.npz'
        with np.load(rollout/relative) as archive:
            arrays = {key: archive[key] for key in archive.files}
        if mutation == 'mosaic_source_substitution': arrays['heights_m'] = partition_grid()[2]
        elif mutation == 'extra_arrays': relative = 'terrain_compiled_heightfield_undeclared.npz'
        elif mutation == 'initial_array_changed': arrays['normalized_heights'][0, 0] += .001
        else: arrays['heights_m'][0, 0] += .001
        np.savez(rollout/relative, **arrays)
    (rollout/'model/compiled_mapping.json').write_text(json.dumps(mapping))
    (rollout/'terrain_physics.json').write_text(json.dumps(record))
    if mutation != 'missing_initial': (rollout/'terrain_physics_initial.json').write_text(json.dumps(initial))
    errors, stats = validate_terrain_physics(rollout, config, model)
    if mutation == 'valid':
        assert not errors, errors
        assert stats['static_collision_count'] == 5 and stats['source_cell_count'] == 48
        assert not stats['readback_phases'][0]['world_surface_verified']
        assert stats['readback_phases'][1]['world_surface_verified']
        assert all(len(phase['fields']) == 5 and phase['mosaic_independently_reconstructed'] for phase in stats['readback_phases'])
    else:
        assert errors, mutation
    assert stats['passed'] is (mutation == 'valid')


@pytest.fixture
def newton_partition_physics(partition_physics):
    rollout, config, model, record, initial, mapping = partition_physics
    config['simulation']['solver']['use_mujoco_contacts'] = False
    model['solver_options_audit'] = {'runtime_device': 'cuda:0'}
    x, y, heights = partition_grid()
    tiles = heightfield_partition_tiles(partition_collision(), x, y, heights)
    for evidence, suffix in ((record, ''), (initial, '_initial')):
        initialized = not suffix
        fields, offset = [], 0
        mosaic = np.full(heights.shape, np.nan)
        mosaic_x, mosaic_y = np.full(x.shape, np.nan), np.full(y.shape, np.nan)
        for tile, shadow in zip(tiles, evidence['fields']):
            shadow['model_backend'] = 'MJWarp shadow; collision provider is NewtonCollisionPipeline'
            with np.load(rollout/shadow['compiled_arrays_file']) as archive:
                normalized = archive['normalized_heights']
            position = shadow['runtime_geom_pos_m']
            hx, hy, max_z = shadow['runtime_hfield_size'][:3]
            tx = np.linspace(-hx, hx, len(tile['x_m']))+position[0]
            ty = np.linspace(-hy, hy, len(tile['y_m']))+position[1]
            actual = normalized.astype(float)*max_z+position[2]
            relative = 'terrain_newton_heightfield_'+tile['id']+suffix+'.npz'
            transform = position+[0., 0., 0., 1.]
            field = {'passed': True, 'tile_id': tile['id'], 'shape_id': shadow['shape_id'], 'shape_label': tile['label'],
                'native_hfield_id': shadow['hfield_id'], 'shape_type': 2, 'shape_flags': 2, 'shape_body': -1,
                'source_rows': tile['rows'], 'source_cols': tile['cols'], 'nrow': len(ty), 'ncol': len(tx),
                'data_offset': offset, 'hx': hx, 'hy': hy, 'min_z': 0., 'max_z': max_z,
                'shape_scale': [1., 1., 1.], 'shape_transform_xyzw': transform,
                'pipeline_transform_xyzw': transform if initialized else [0.]*7,
                'world_kinematics_initialized': initialized,
                'height_reconstruction_origin': 'pipeline.geom_transform' if initialized else 'native.shape_transform',
                'normalized_elevations_sha256': hashlib.sha256(normalized.tobytes()).hexdigest(),
                'runtime_height_readback_max_error_m': float(np.abs(actual-tile['heights_m']).max()),
                'arrays_file': relative}
            fields.append(field)
            offset += normalized.size
            np.savez(rollout/relative, x_m=tx, y_m=ty, heights_m=actual, normalized_elevations=normalized)
            r0, r1 = tile['rows']
            c0, c1 = tile['cols']
            for view, values in ((mosaic[r0:r1+1, c0:c1+1], actual),
                                 (mosaic_x[c0:c1+1], tx), (mosaic_y[r0:r1+1], ty)):
                missing = np.isnan(view)
                view[missing] = values[missing]
        whole = 'terrain_newton_heightfield'+suffix+'.npz'
        evidence.update(schema='native_terrain_physics_v4', collision_provider='NewtonCollisionPipeline',
            mjwarp_collision_active=False, active_surface_arrays_file=whole,
            newton_collision={'schema': 'native_newton_heightfield_v1', 'phase': evidence['phase'],
                'physics_step': evidence['physics_step'], 'passed': True,
                'archive_manifest_sha256': config['scene']['terrain']['asset_manifest_sha256'],
                'readback_source': 'manager.backend.model+manager._collision_pipeline',
                'device': 'cuda:0', 'pipeline_model_identity': True,
                'pipeline_class': 'newton._src.sim.collide.CollisionPipeline', 'pipeline_deterministic': False,
                'shape_heightfield_index': list(range(5))+[-1], 'shape_type': [2]*5+[8],
                'shape_flags': model['shape_flags'].copy(), 'shape_body': model['shape_body_indices'].copy(),
                'heightfield_elevation_count': offset, 'static_collision_shape_ids': list(range(5)),
                'fields': fields, 'mosaic_arrays_file': whole,
                'mosaic_policy': 'first_declared_tile_at_shared_vertices',
                'runtime_height_readback_max_error_m': max(f['runtime_height_readback_max_error_m'] for f in fields),
                'world_kinematics_initialized': initialized})
        np.savez(rollout/whole, x_m=mosaic_x, y_m=mosaic_y, heights_m=mosaic)
    return rollout, config, model, record, initial, mapping


@pytest.mark.parametrize('mutation', ['valid', 'provider', 'mjwarp_active', 'legacy_v3', 'config_provider',
    'shadow_role', 'shadow_geometry', 'readback_source', 'device', 'model_identity', 'pipeline_class', 'sort',
    'shape_index_alias', 'shape_index_extra', 'shape_type', 'hidden_static', 'shape_flags', 'field_label',
    'source_slice', 'field_id', 'field_failed', 'storage_alias', 'storage_extra', 'scale', 'native_transform',
    'pipeline_transform', 'quat', 'extent', 'min_z', 'range', 'phase', 'uninitialized_post',
    'initial_origin', 'initial_metadata', 'missing_tile', 'raw_hash', 'raw_dtype', 'raw_height',
    'raw_x', 'raw_reconstruction', 'raw_initial', 'mosaic_substitution', 'mosaic_policy',
    'active_array_selection', 'missing_arrays', 'extra_arrays'])
def test_active_newton_provider_cannot_pass_using_shadow_or_incomplete_surface(newton_partition_physics, mutation):
    rollout, config, model, record, initial, mapping = newton_partition_physics
    active = record['newton_collision']
    field = active['fields'][0]
    if mutation == 'provider': record['collision_provider'] = 'MuJoCo'
    elif mutation == 'mjwarp_active': record['mjwarp_collision_active'] = True
    elif mutation == 'legacy_v3': record['schema'] = initial['schema'] = 'native_terrain_physics_v3'
    elif mutation == 'config_provider': config['simulation']['solver']['use_mujoco_contacts'] = True
    elif mutation == 'shadow_role': record['fields'][0]['model_backend'] = 'active MJWarp'
    elif mutation == 'shadow_geometry': record['fields'][0]['runtime_geom_xpos_m'][2] += .01
    elif mutation == 'readback_source': active['readback_source'] = 'solver.mjw_model+solver.mjw_data'
    elif mutation == 'device': active['device'] = 'cpu'
    elif mutation == 'model_identity': active['pipeline_model_identity'] = False
    elif mutation == 'pipeline_class': active['pipeline_class'] = 'private.synthetic_pipeline'
    elif mutation == 'sort': active['pipeline_deterministic'] = True
    elif mutation == 'shape_index_alias': active['shape_heightfield_index'][1] = 0
    elif mutation == 'shape_index_extra': active['shape_heightfield_index'][-1] = 0
    elif mutation == 'shape_type': active['shape_type'][0] = 1
    elif mutation == 'hidden_static':
        active['shape_body'][-1] = model['shape_body_indices'][-1] = -1
    elif mutation == 'shape_flags': active['shape_flags'][0] = 1
    elif mutation == 'field_label': field['shape_label'] += '/hidden'
    elif mutation == 'source_slice': field['source_rows'] = [1, 3]
    elif mutation == 'field_id': field['native_hfield_id'] = 1
    elif mutation == 'field_failed': field['passed'] = False
    elif mutation == 'storage_alias': active['fields'][1]['data_offset'] = 0
    elif mutation == 'storage_extra': active['heightfield_elevation_count'] += 1
    elif mutation == 'scale': field['shape_scale'] = [2., 2., 2.]
    elif mutation == 'native_transform': field['shape_transform_xyzw'][2] += .01
    elif mutation == 'pipeline_transform': field['pipeline_transform_xyzw'] = [0.]*7
    elif mutation == 'quat': field['shape_transform_xyzw'][3:] = [0., 0., 1., 0.]
    elif mutation == 'extent': field['hx'] += .01
    elif mutation == 'min_z': field['min_z'] = -.01
    elif mutation == 'range': field['max_z'] += .01
    elif mutation == 'phase': active['physics_step'] = 2399
    elif mutation == 'uninitialized_post':
        active['world_kinematics_initialized'] = field['world_kinematics_initialized'] = False
    elif mutation == 'initial_origin': initial['newton_collision']['fields'][0]['height_reconstruction_origin'] = 'pipeline.geom_transform'
    elif mutation == 'initial_metadata': initial['newton_collision']['fields'][0]['max_z'] += 1e-8
    elif mutation == 'missing_tile': active['fields'].pop()
    elif mutation == 'raw_hash': field['normalized_elevations_sha256'] = '0'*64
    elif mutation == 'mosaic_policy': active['mosaic_policy'] = 'source substitution'
    elif mutation == 'active_array_selection': record['active_surface_arrays_file'] = 'terrain_compiled_heightfield.npz'
    elif mutation == 'missing_arrays': (rollout/field['arrays_file']).unlink()
    if mutation in ('raw_dtype', 'raw_height', 'raw_x', 'raw_reconstruction', 'raw_initial',
                    'mosaic_substitution', 'extra_arrays'):
        relative = field['arrays_file']
        if mutation == 'raw_initial': relative = initial['newton_collision']['fields'][0]['arrays_file']
        elif mutation == 'mosaic_substitution': relative = active['mosaic_arrays_file']
        with np.load(rollout/relative) as archive:
            arrays = {key: archive[key] for key in archive.files}
        if mutation == 'raw_dtype': arrays['normalized_elevations'] = arrays['normalized_elevations'].astype(np.float64)
        elif mutation == 'raw_height': arrays['heights_m'][0, 0] += .002
        elif mutation == 'raw_x': arrays['x_m'][0] += .001
        elif mutation == 'raw_reconstruction': arrays['normalized_elevations'][1, 1] += .01
        elif mutation == 'raw_initial': arrays['normalized_elevations'][0, 0] += .001
        elif mutation == 'mosaic_substitution': arrays['heights_m'] = partition_grid()[2]
        else: relative = 'terrain_newton_heightfield_undeclared.npz'
        np.savez(rollout/relative, **arrays)
    (rollout/'terrain_physics.json').write_text(json.dumps(record))
    (rollout/'terrain_physics_initial.json').write_text(json.dumps(initial))
    errors, stats = validate_terrain_physics(rollout, config, model)
    if mutation == 'valid':
        assert not errors, errors
        assert stats['collision_provider'] == 'NewtonCollisionPipeline'
        assert stats['shadow_readback']['passed'] and stats['static_collision_count'] == 5
        assert not stats['readback_phases'][0]['world_surface_verified']
        assert stats['readback_phases'][1]['world_surface_verified']
        assert all(len(phase['fields']) == 5 for phase in stats['readback_phases'])
    else:
        assert errors, mutation
    assert stats['passed'] is (mutation == 'valid')

