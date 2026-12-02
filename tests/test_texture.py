"""Texture changes must be native material changes, with independent quality checks."""
from copy import deepcopy
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import yaml

from snake_vio.common.io import CODE, load_config
from snake_vio.evaluation.texture import (
    LIMITS, METRIC_PARAMETERS, PROTOCOL_ID, compare_conditions, compare_measurements, image_exposure,
    image_metrics, measure_capture, reference_prefix,
)
from snake_vio.simulation.newton_scene import audit_room_materials, room_boxes


def checker_image(size=64):
    y, x = np.indices((size, size))
    values = np.where((x//8+y//8) % 2, 216, 40).astype(np.uint8)
    return np.repeat(values[:, :, None], 3, axis=2)


def test_uniform_wall_removes_texture_without_blackening_image():
    normal = image_metrics(checker_image())
    low = image_metrics(np.full((64, 64, 3), 128, dtype=np.uint8))
    assert normal['gradient_energy'] > 0 and normal['corner_count'] > 0
    assert low['gradient_energy'] == low['corner_count'] == 0
    assert low['passed'] and low['luminance_mean'] == pytest.approx(normal['luminance_mean'])
    assert image_exposure(np.zeros((16, 16, 3), dtype=np.uint8))['black_frame']
    assert image_exposure(np.full((16, 16, 3), 255, dtype=np.uint8))['white_frame']


def test_fixed_corner_threshold_does_not_rescale_with_image_contrast():
    rgb = checker_image()
    low = (128+(rgb.astype(float)-128)*.01).astype(np.uint8)
    original, reduced = image_metrics(rgb), image_metrics(low)
    assert reduced['gradient_energy'] < original['gradient_energy']*.001
    assert original['corner_count'] > 0 and reduced['corner_count'] == 0
    with pytest.raises(ValueError, match='uint8'):
        image_metrics(rgb.astype(float))


def test_low_texture_room_preserves_all_geometry_floor_cubes_and_defaults():
    normal = load_config(CODE/'configs/scenes/local_newton_room.yaml')
    low = load_config(CODE/'configs/scenes/local_newton_low_texture.yaml')
    a, b = room_boxes(normal), room_boxes(low)
    assert len(a) == len(b) == 283
    assert [{k: v for k, v in item.items() if k != 'color'} for item in a] == [
        {k: v for k, v in item.items() if k != 'color'} for item in b]
    assert a[0] == b[0] and a[-2:] == b[-2:]
    assert a[1]['color'] == [.035, .05, .065] and a[2]['color'] == [.8, .75, .6]
    assert {tuple(item['color']) for item in b[1:-2]} == {(.4175, .4, .3325)}


def test_fast_endurance_scene_only_moves_the_noncolliding_wall():
    normal = room_boxes(load_config(CODE/'configs/scenes/local_newton_room.yaml'))
    long = room_boxes(load_config(CODE/'configs/scenes/local_newton_fast_endurance_room.yaml'))
    low = room_boxes(load_config(CODE/'configs/scenes/local_newton_low_texture.yaml'))
    assert len(normal) == len(long) == len(low)
    for original, extended, reduced in zip(normal, long, low):
        if original['name'].startswith('tile_'):
            assert original['collision'] is extended['collision'] is False
            assert extended['position'][0] == 4 and original['position'][0] == reduced['position'][0] == 2
            assert {k: v for k, v in original.items() if k != 'position'} == {
                k: v for k, v in extended.items() if k != 'position'}
            assert original['position'][1:] == extended['position'][1:]
        else:
            assert original == extended


@pytest.mark.parametrize('colors', [[[0, 0, 0]], [[0, 0, 0], [1, 2, 3]], [[0, 0, 0], [float('nan'), 0, 0]]])
def test_invalid_room_materials_are_rejected(colors):
    room = load_config(CODE/'configs/scenes/local_newton_room.yaml')
    room['checker_colors'] = colors
    with pytest.raises(ValueError):
        room_boxes(room)


def test_replay_uses_same_resolved_native_room(monkeypatch):
    from snake_vio.simulation import replay
    monkeypatch.setattr(replay, 'mujoco', SimpleNamespace(
        mjtTexture=SimpleNamespace(mjTEXTURE_SKYBOX=1), mjtBuiltin=SimpleNamespace(mjBUILTIN_GRADIENT=1),
        mjtGeom=SimpleNamespace(mjGEOM_BOX=1), mjtLightType=SimpleNamespace(mjLIGHT_DIRECTIONAL=1)), raising=False)
    recorded = []
    spec = SimpleNamespace(add_texture=lambda **kwargs: None,
        worldbody=SimpleNamespace(add_geom=lambda **kwargs: recorded.append(kwargs), add_light=lambda **kwargs: None))
    room = load_config(CODE/'configs/scenes/local_newton_low_texture.yaml')
    resolved = replay.build_room(spec, room)
    assert resolved == room_boxes(room)
    for authored, expected in zip(recorded, resolved):
        assert authored['rgba'] == [*expected['color'], 1]
        assert authored['pos'] == expected['position']
        assert authored['size'] == (np.asarray(expected['size'])/2).tolist()


def test_actual_usd_material_readback_rejects_unapplied_configuration():
    pytest.importorskip('pxr')
    from pxr import Usd, UsdGeom, UsdShade, Sdf, Gf
    stage = Usd.Stage.CreateInMemory()
    cube = UsdGeom.Cube.Define(stage, '/World/Room/Floor')
    material = UsdShade.Material.Define(stage, '/World/Material')
    shader = UsdShade.Shader.Define(stage, '/World/Material/Shader')
    shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.3, .3, .3))
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
    UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(material)
    item = room_boxes(load_config(CODE/'configs/scenes/local_newton_room.yaml'))[0]
    assert audit_room_materials(stage, [item])[0]['actual_materials'][0]['prim'] == '/World/Room/Floor'
    item['color'] = [.4, .4, .4]
    with pytest.raises(ValueError, match='color differs'):
        audit_room_materials(stage, [item])


def write_capture(root, rgb, count=3):
    root.mkdir()
    (root/'capture_config.yaml').write_text(yaml.safe_dump({'duration_s': count/30,
        'sensors': {'resolution': [rgb.shape[1], rgb.shape[0]]}}))
    traces = []
    for eye in ('cam0', 'cam1'):
        (root/eye/'data').mkdir(parents=True)
        rows = []
        for index in range(count):
            timestamp = (index+1)*33333333
            filename = f'data/{timestamp}.png'
            Image.fromarray(rgb).save(root/eye/filename)
            rows.append({'timestamp_ns': timestamp, 'filename': filename,
                'rendering_frame': index+1, 'rendering_time_s': timestamp/1e9})
            traces.append({'timestamp_ns': timestamp, 'camera': eye, 'sdk_frame': index+1,
                'physics_step': (index+1)*40, 'render_call_id': len(traces)+1})
        with (root/eye/'data.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
    (root/'sampling').mkdir()
    with (root/'sampling/camera_trace.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(traces[0]))
        writer.writeheader(); writer.writerows(traces)
    return root


def test_identical_pixels_are_legal_but_reused_sample_files_are_rejected(tmp_path):
    root = write_capture(tmp_path/'capture', np.full((16, 16, 3), 128, dtype=np.uint8))
    report = measure_capture(root)
    assert report['acquisition_identity_check_passed']
    assert report['eyes']['cam0']['repeated_content_diagnostic_only'] == 2
    images = sorted((root/'cam0/data').glob('*.png'))
    images[1].unlink()
    images[1].hardlink_to(images[0])
    with pytest.raises(ValueError, match='reused source'):
        measure_capture(root)


def test_predeclared_comparison_requires_both_eyes_and_valid_exposure(tmp_path):
    normal = measure_capture(write_capture(tmp_path/'normal', checker_image()))
    low = measure_capture(write_capture(tmp_path/'low', np.full((64, 64, 3), 128, dtype=np.uint8)))
    assert compare_measurements(normal, low, expected_frames=3)['passed']
    altered = deepcopy(low)
    altered['eyes']['cam1'] = normal['eyes']['cam1']
    assert not compare_measurements(normal, altered, expected_frames=3)['passed']
    black = measure_capture(write_capture(tmp_path/'black', np.zeros((64, 64, 3), dtype=np.uint8)))
    assert not compare_measurements(normal, black, expected_frames=3)['passed']
    assert not compare_measurements(normal, low)['passed']
    prefix = reference_prefix(normal, 2)
    assert prefix['eyes']['cam0']['count'] == 2 and not prefix['selection']['formal_acceptance']
    assert normal['eyes']['cam0']['count'] == 3


def test_changed_protocol_cannot_be_passed_as_original(tmp_path):
    normal = measure_capture(write_capture(tmp_path/'normal', checker_image()))
    changed = deepcopy(normal)
    changed['limits']['texture_median_ratio_max'] = 1.
    with pytest.raises(ValueError, match='protocol'):
        compare_measurements(normal, changed, expected_frames=3)


def conditions_fixture(root, low=False):
    (root/'model').mkdir(parents=True)
    (root/'calibration').mkdir()
    (root/'provenance/environment').mkdir(parents=True)
    room = load_config(CODE/('configs/scenes/local_newton_low_texture.yaml' if low
                            else 'configs/scenes/local_newton_room.yaml'))
    config = {'duration_s': 60, 'capture_stage': 'formal', 'robot': {'asset': 'source.usd'},
              'sensors': {'resolution': [640, 480]}, 'motion': {'frequency': .5, 'diagnostic': False},
              'simulation': {'seed': 0, 'max_wall_seconds': 14400}, 'scene': room}
    (root/'capture_config.yaml').write_text(yaml.safe_dump(config))
    (root/'model/source_robot.usd').write_bytes(b'unchanged USD bytes')
    for name in ('stereo', 'imu'):
        (root/f'calibration/{name}.yaml').write_text(yaml.safe_dump({'synthetic': True, 'mount': [1, 0, 0]}))
    environment = {key: 'unchanged' for key in ('versions', 'source_package_versions', 'isaaclab_commit',
        'python', 'torch_cuda', 'gpu_name', 'configuration')}
    (root/'provenance/environment/manifest.json').write_text(json.dumps(environment))
    model = {key: [1] for key in ('public_dof_names', 'body_paths', 'body_mass_kg', 'body_inertia_kg_m2', 'body_com_m',
        'shape_count', 'shape_labels', 'shape_flags', 'shape_body_indices', 'collision_filter_pairs')}
    (root/'newton_model.json').write_text(json.dumps(model))
    return root


@pytest.mark.parametrize('kind,key', [('model', 'body_mass_kg'), ('model', 'shape_count'), ('environment', 'versions')])
def test_missing_comparability_evidence_never_passes_even_if_missing_both_sides(tmp_path, kind, key):
    a, b = conditions_fixture(tmp_path/'normal'), conditions_fixture(tmp_path/'low', low=True)
    assert compare_conditions(a, b)['passed']
    name = 'newton_model.json' if kind == 'model' else 'provenance/environment/manifest.json'
    for root in (a, b):
        path = root/name
        values = json.loads(path.read_text()); values.pop(key)
        path.write_text(json.dumps(values))
    assert not compare_conditions(a, b)['passed']


def test_missing_or_empty_calibration_cannot_prove_comparability(tmp_path):
    a, b = conditions_fixture(tmp_path/'normal'), conditions_fixture(tmp_path/'low', low=True)
    for root in (a, b):
        (root/'calibration/stereo.yaml').write_text('')
    assert not compare_conditions(a, b)['passed']
    (b/'calibration/imu.yaml').unlink()
    with pytest.raises(FileNotFoundError):
        compare_conditions(a, b)


def test_only_explicit_diagnostic_label_can_be_ignored_for_screen_comparability(tmp_path):
    a, b = conditions_fixture(tmp_path/'normal'), conditions_fixture(tmp_path/'low', low=True)
    path = b/'capture_config.yaml'
    config = yaml.safe_load(path.read_text())
    config['motion']['diagnostic'] = True
    path.write_text(yaml.safe_dump(config))
    assert not compare_conditions(a, b)['passed']
    config.update(capture_stage='gait_diagnostic', duration_s=14)
    path.write_text(yaml.safe_dump(config))
    result = compare_conditions(a, b)
    assert result['passed'] and result['diagnostic_motion_label_ignored']
    assert result['duration_s'] == [60, 14]


def test_process_local_metrics_cache_rereads_every_frame_and_returns_independent_values(tmp_path):
    from snake_vio.evaluation import texture
    texture._METRIC_CACHE.clear()
    root = write_capture(tmp_path/'capture', np.full((16, 16, 3), 128, dtype=np.uint8))
    first = measure_capture(root)
    assert first['computation_cache']['misses'] == 1 and first['computation_cache']['hits'] == 5
    first['eyes']['cam0']['frames'][0]['luminance_mean'] = -1
    second = measure_capture(root)
    assert second['computation_cache']['hits'] == 6 and second['computation_cache']['misses'] == 0
    assert second['eyes']['cam0']['frames'][0]['luminance_mean'] > 0
    assert second['computation_cache']['all_png_bytes_reread_and_decoded']
    assert not second['computation_cache']['cross_process_reuse']


def test_same_size_same_mtime_changed_pixels_cannot_hit_old_metrics(tmp_path):
    from snake_vio.evaluation import texture
    texture._METRIC_CACHE.clear()
    root = write_capture(tmp_path/'capture', np.full((16, 16, 3), 128, dtype=np.uint8))
    path = sorted((root/'cam0/data').glob('*.png'))[0]
    Image.fromarray(np.full((16, 16, 3), 128, dtype=np.uint8)).save(path, compress_level=0)
    initial = measure_capture(root)
    stat = path.stat()
    Image.fromarray(np.zeros((16, 16, 3), dtype=np.uint8)).save(path, compress_level=0)
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert path.stat().st_size == stat.st_size and path.stat().st_mtime_ns == stat.st_mtime_ns
    changed = measure_capture(root)
    assert changed['computation_cache']['misses'] == 1
    assert changed['eyes']['cam0']['invalid_exposure_frames'] == 1
    assert initial['eyes']['cam0']['frames'][0]['rgb_sha256'] != changed['eyes']['cam0']['frames'][0]['rgb_sha256']


def test_changed_png_encoding_is_reread_even_with_identical_decoded_pixels(tmp_path):
    from PIL.PngImagePlugin import PngInfo
    from snake_vio.evaluation import texture
    texture._METRIC_CACHE.clear()
    rgb = np.full((16, 16, 3), 128, dtype=np.uint8)
    root = write_capture(tmp_path/'capture', rgb)
    first = measure_capture(root)
    path = sorted((root/'cam0/data').glob('*.png'))[0]
    metadata = PngInfo(); metadata.add_text('encoding_change', 'must not reuse sealed encoded identity')
    Image.fromarray(rgb).save(path, pnginfo=metadata)
    second = measure_capture(root)
    a, b = first['eyes']['cam0']['frames'][0], second['eyes']['cam0']['frames'][0]
    assert a['file_sha256'] != b['file_sha256'] and a['rgb_sha256'] == b['rgb_sha256']
    assert second['computation_cache']['misses'] == 1 and a['luminance_mean'] == b['luminance_mean']


@pytest.mark.parametrize('fault', ['filename', 'sdk_frame', 'render_call'])
def test_warm_metric_cache_cannot_hide_changed_acquisition_identity(tmp_path, fault):
    from snake_vio.evaluation import texture
    texture._METRIC_CACHE.clear()
    root = write_capture(tmp_path/'capture', np.full((16, 16, 3), 128, dtype=np.uint8))
    measure_capture(root)
    path = root/('sampling/camera_trace.csv' if fault == 'render_call' else 'cam0/data.csv')
    with path.open(newline='') as stream:
        reader = csv.DictReader(stream); fields, rows = reader.fieldnames, list(reader)
    key = {'filename': 'filename', 'sdk_frame': 'rendering_frame', 'render_call': 'render_call_id'}[fault]
    rows[1][key] = rows[0][key]
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    with pytest.raises(ValueError):
        measure_capture(root)


def test_fresh_process_has_no_cached_metric_results(tmp_path):
    from snake_vio.evaluation import texture
    texture._METRIC_CACHE.clear()
    root = write_capture(tmp_path/'capture', np.full((16, 16, 3), 128, dtype=np.uint8))
    measure_capture(root)
    assert measure_capture(root)['computation_cache']['misses'] == 0
    program = ('import json,sys; from snake_vio.evaluation.texture import measure_capture; '
               'print(json.dumps(measure_capture(sys.argv[1])["computation_cache"]))')
    process = subprocess.run([sys.executable, '-B', '-c', program, str(root)],
        cwd=CODE, env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONPATH': str(CODE/'src')},
        check=True, capture_output=True, text=True)
    cache = json.loads(process.stdout)
    assert cache['misses'] == 1 and cache['hits'] == 5 and not cache['cross_process_reuse']
