"""Predeclared native RGB texture/exposure measurements, independent of VIO.

All indexed pixels and frames are measured. Image-content identity is reported
separately from acquisition identity; a featureless view may repeat naturally.
No simulation SDK, resampling, masks, enhancement or image modification is used.
"""
import argparse
from collections import OrderedDict
import csv
from copy import deepcopy
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys
from threading import RLock

import numpy as np
from PIL import Image
from scipy import ndimage

from snake_vio.common.io import WORKSPACE, inside, load_yaml, write_json


_MODULE_SOURCE = Path(__file__).read_bytes()
_METRIC_SOURCE_SHA256 = hashlib.sha256(_MODULE_SOURCE).hexdigest()
_METRIC_CACHE = OrderedDict()
_METRIC_CACHE_MAX = 8192
_METRIC_CACHE_LOCK = RLock()
PROTOCOL_ID = 's06_native_low_texture_v1'
METRIC_PARAMETERS = {
    'luminance_weights': [.2126, .7152, .0722],
    'rgb_scale': 255., 'sobel_divisor': 8., 'border_pixels': 4,
    'structure_tensor_window_pixels': 3, 'corner_absolute_threshold': .0001,
    'corner_maximum_filter_pixels': 7, 'plateau_connectivity': 8,
    'padding': 'reflect', 'sampling': 'all indexed frames, both eyes, full images',
}
LIMITS = {
    'texture_median_ratio_max': .5, 'texture_p90_ratio_max': .5,
    'fraction_frames_not_higher_min': .9, 'brightness_median_ratio_range': [.75, 1.25],
    'median_dark_fraction_increase_max': .01, 'median_bright_fraction_increase_max': .01,
    'dark_luminance_max': 5/255, 'bright_luminance_min': 250/255,
    'per_frame_dark_fraction_max': .99, 'per_frame_bright_fraction_max': .99,
}


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _luminance(rgb):
    rgb = np.asarray(rgb)
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError('Texture metrics require unmodified uint8 RGB pixels')
    return np.einsum('ijk,k->ij', rgb.astype(np.float64), METRIC_PARAMETERS['luminance_weights'])/255.


def _exposure(gray):
    mean = float(gray.mean())
    dark = float(np.mean(gray <= LIMITS['dark_luminance_max']))
    bright = float(np.mean(gray >= LIMITS['bright_luminance_min']))
    black = mean < LIMITS['dark_luminance_max'] or dark > LIMITS['per_frame_dark_fraction_max']
    white = mean > LIMITS['bright_luminance_min'] or bright > LIMITS['per_frame_bright_fraction_max']
    return {'luminance_mean': mean, 'luminance_std': float(gray.std()),
            'dark_fraction': dark, 'bright_fraction': bright,
            'black_frame': bool(black), 'white_frame': bool(white), 'passed': not (black or white)}


def image_exposure(rgb):
    """Reject empty/exposure-clipped frames without requiring spatial texture."""
    return _exposure(_luminance(rgb))


def image_metrics(rgb):
    """Sobel energy and fixed absolute-threshold Shi-Tomasi peak density.

    Eight-connected plateaus of equal local-maximum response count once. The
    four-pixel border ensures the 3x3 tensor and 7x7 peak windows are supported.
    The detector has no image-relative threshold and no feature-count cap.
    """
    gray = _luminance(rgb)
    margin = METRIC_PARAMETERS['border_pixels']
    if min(gray.shape) <= 2*margin:
        raise ValueError('Image is too small for the predeclared texture support')
    gx = ndimage.sobel(gray, axis=1, mode='reflect')/8.
    gy = ndimage.sobel(gray, axis=0, mode='reflect')/8.
    xx = ndimage.uniform_filter(gx*gx, size=3, mode='reflect')
    yy = ndimage.uniform_filter(gy*gy, size=3, mode='reflect')
    xy = ndimage.uniform_filter(gx*gy, size=3, mode='reflect')
    response = .5*(xx+yy-np.sqrt(np.maximum((xx-yy)**2+4*xy*xy, 0.)))
    peaks = ((response > METRIC_PARAMETERS['corner_absolute_threshold']) &
             (response == ndimage.maximum_filter(response, size=7, mode='reflect')))
    peaks[:margin] = peaks[-margin:] = False
    peaks[:, :margin] = peaks[:, -margin:] = False
    _, corners = ndimage.label(peaks, structure=np.ones((3, 3), dtype=np.uint8))
    interior = np.s_[margin:-margin, margin:-margin]
    count = int((gray.shape[0]-2*margin)*(gray.shape[1]-2*margin))
    return {**_exposure(gray), 'gradient_energy': float((gx*gx+gy*gy)[interior].mean()),
            'corner_count': int(corners), 'corner_density_per_mpixel': float(corners*1.e6/count),
            'interior_pixel_count': count,
            'spatial_rgb_std': float(np.asarray(rgb, dtype=float).std(axis=(0, 1)).mean())}


def _distribution(values):
    values = np.asarray(values, dtype=float)
    if not values.size or not np.isfinite(values).all():
        raise ValueError('Texture distributions require nonempty finite observations')
    return {name: float(value) for name, value in zip(
        ('min', 'p10', 'median', 'p90', 'max', 'mean'),
        [*np.percentile(values, [0, 10, 50, 90, 100]), values.mean()])}


def _cached_metrics(rgb, encoded_sha256, decoded_sha256, signature):
    """Reuse pure calculations only after this call has reread and decoded bytes."""
    key = (encoded_sha256, decoded_sha256, tuple(rgb.shape), signature)
    with _METRIC_CACHE_LOCK:
        if key in _METRIC_CACHE:
            result = _METRIC_CACHE.pop(key)
            _METRIC_CACHE[key] = result
            return dict(result), True
    result = image_metrics(rgb)
    with _METRIC_CACHE_LOCK:
        _METRIC_CACHE[key] = dict(result)
        if len(_METRIC_CACHE) > _METRIC_CACHE_MAX:
            _METRIC_CACHE.popitem(last=False)
    return result, False


def measure_capture(path):
    """Read every native PNG and retain per-frame values, hashes and identities."""
    path = Path(path).resolve()
    config = load_yaml(path/'capture_config.yaml')
    output = {'protocol_id': PROTOCOL_ID, 'source': str(path), 'duration_s': config['duration_s'],
        'metric_parameters': METRIC_PARAMETERS, 'limits': LIMITS,
        'metric_source_sha256': _METRIC_SOURCE_SHA256,
        'software': {'python': sys.version, 'numpy': np.__version__,
                     'scipy': sys.modules['scipy'].__version__, 'pillow': Image.__version__},
        'capture_config_sha256': _sha256(path/'capture_config.yaml'), 'eyes': {},
        'scope': 'Texture/exposure measurements only; capture validity and VIO performance are separate'}
    file_identities, stereo_identities = set(), []
    signature = hashlib.sha256(json.dumps({'parameters': METRIC_PARAMETERS, 'limits': LIMITS,
        'module_sha256': _METRIC_SOURCE_SHA256}, sort_keys=True, allow_nan=False).encode()).hexdigest()
    hits = misses = 0
    for eye in ('cam0', 'cam1'):
        with (path/eye/'data.csv').open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        if not rows:
            raise ValueError(f'{eye}: empty image index')
        stamps = [int(row['timestamp_ns']) for row in rows]
        frames = [int(row['rendering_frame']) for row in rows]
        if not np.all(np.diff(stamps) > 0) or not np.all(np.diff(frames) > 0):
            raise ValueError(f'{eye}: repeated or reversed sample/render identity')
        stereo_identities.append([(r['timestamp_ns'], r['rendering_frame'], r['rendering_time_s']) for r in rows])
        paths, pixels_seen, per_frame = set(), set(), []
        for index, row in enumerate(rows):
            file = (path/eye/row['filename']).resolve()
            if not file.is_relative_to(path/eye/'data') or file in paths:
                raise ValueError(f'{eye}: escaped or repeated source path')
            stat = file.stat()
            identity = (stat.st_dev, stat.st_ino)
            if identity in file_identities:
                raise ValueError(f'{eye}: reused source image inode')
            file_identities.add(identity)
            paths.add(file)
            # Hash and decode the same freshly read bytes. Neither mtime nor a
            # previous capture/manifest verdict can substitute for this read.
            encoded = file.read_bytes()
            file_hash = hashlib.sha256(encoded).hexdigest()
            with Image.open(BytesIO(encoded)) as image:
                if image.format != 'PNG' or image.mode != 'RGB' or list(image.size) != config['sensors']['resolution']:
                    raise ValueError(f'{eye}: invalid native image format/resolution')
                rgb = np.asarray(image)
            pixel_hash = hashlib.sha256(rgb.tobytes()).hexdigest()
            pixels_seen.add(pixel_hash)
            metrics, hit = _cached_metrics(rgb, file_hash, pixel_hash, signature)
            hits += int(hit)
            misses += int(not hit)
            per_frame.append({'index': index, 'timestamp_ns': stamps[index], 'sdk_frame': frames[index],
                'filename': row['filename'], 'file_sha256': file_hash, 'rgb_sha256': pixel_hash,
                **metrics})
        actual_files = list((path/eye/'data').glob('*.png'))
        actual = {file.resolve() for file in actual_files}
        if paths != actual or len(actual_files) != len(rows):
            raise ValueError(f'{eye}: missing or unindexed native PNG')
        summary = {key: _distribution([frame[key] for frame in per_frame]) for key in (
            'gradient_energy', 'corner_count', 'corner_density_per_mpixel', 'luminance_mean',
            'luminance_std', 'dark_fraction', 'bright_fraction', 'spatial_rgb_std')}
        output['eyes'][eye] = {'count': len(rows), 'index_sha256': _sha256(path/eye/'data.csv'),
            'unique_decoded_pixel_hashes': len(pixels_seen),
            'repeated_content_diagnostic_only': len(rows)-len(pixels_seen),
            'invalid_exposure_frames': sum(not f['passed'] for f in per_frame),
            'summary': summary, 'frames': per_frame}
    if stereo_identities[0] != stereo_identities[1]:
        raise ValueError('Left/right acquisition identities differ')
    trace_path = path/'sampling/camera_trace.csv'
    if not trace_path.is_file():
        raise ValueError('Native texture measurement requires the render-call trace')
    with trace_path.open(newline='') as stream:
        traces = list(csv.DictReader(stream))
    calls = [int(row['render_call_id']) for row in traces]
    expected = {(eye, frame['timestamp_ns'], frame['sdk_frame'])
                for eye, values in output['eyes'].items() for frame in values['frames']}
    actual = {(r['camera'], int(r['timestamp_ns']), int(r['sdk_frame'])) for r in traces}
    if len(calls) != len(set(calls)) or len(traces) != len(expected) or actual != expected:
        raise ValueError('Native render identities are incomplete or duplicated')
    output['render_trace_sha256'] = _sha256(trace_path)
    output['acquisition_identity_check_passed'] = True
    output['computation_cache'] = {'scope': 'Process-local deterministic image metrics only',
        'hits': hits, 'misses': misses, 'capacity': _METRIC_CACHE_MAX, 'entries_after': len(_METRIC_CACHE),
        'key': 'encoded PNG SHA256 + decoded RGB SHA256 + image shape + metric/threshold/module signature',
        'cross_process_reuse': False, 'all_png_bytes_reread_and_decoded': True,
        'all_acquisition_identities_rechecked': True}
    return output


def compare_conditions(reference, candidate):
    """Compare actual adapted settings; contract labels are not physical factors."""
    from snake_vio.simulation.newton_scene import room_boxes
    reference, candidate = Path(reference), Path(candidate)
    a, b = [load_yaml(root/'capture_config.yaml') for root in (reference, candidate)]
    differences, checks = [], {}
    for key in ('robot', 'sensors'):
        checks[key] = a[key] == b[key]
    diagnostic = b.get('capture_stage') == 'gait_diagnostic' and b['motion'].get('diagnostic') is True
    motions = [{k: v for k, v in cfg['motion'].items() if not (diagnostic and k == 'diagnostic')} for cfg in (a, b)]
    checks['motion'] = motions[0] == motions[1]
    sim = [{k: v for k, v in cfg['simulation'].items() if k != 'max_wall_seconds'} for cfg in (a, b)]
    checks['simulation_except_wallclock_timeout'] = sim[0] == sim[1]
    rooms = [room_boxes(cfg['scene']) for cfg in (a, b)]
    checks['all_scene_geometry_and_collisions'] = (
        [{k: v for k, v in item.items() if k != 'color'} for item in rooms[0]] ==
        [{k: v for k, v in item.items() if k != 'color'} for item in rooms[1]])
    checks['non_wall_colors'] = (
        [item for item in rooms[0] if not item['name'].startswith('tile_')] ==
        [item for item in rooms[1] if not item['name'].startswith('tile_')])
    room_metadata = [{k: v for k, v in cfg['scene'].items() if k not in ('name', 'visual_condition', 'checker_colors')}
                     for cfg in (a, b)]
    checks['other_scene_settings'] = room_metadata[0] == room_metadata[1]
    checks['source_robot_bytes'] = _sha256(reference/'model/source_robot.usd') == _sha256(candidate/'model/source_robot.usd')
    for name in ('stereo', 'imu'):
        calibrations = [load_yaml(root/f'calibration/{name}.yaml') for root in (reference, candidate)]
        checks['actual_calibration_'+name] = (all(isinstance(item, dict) and item for item in calibrations)
                                             and calibrations[0] == calibrations[1])
    environments = [json.loads((root/'provenance/environment/manifest.json').read_text()) for root in (reference, candidate)]
    for key in ('versions', 'source_package_versions', 'isaaclab_commit', 'python', 'torch_cuda', 'gpu_name', 'configuration'):
        checks['environment_'+key] = (all(key in item and item[key] is not None for item in environments)
                                      and environments[0][key] == environments[1][key])
    models = [json.loads((root/'newton_model.json').read_text()) for root in (reference, candidate)]
    for key in ('public_dof_names', 'body_paths', 'body_mass_kg', 'body_inertia_kg_m2', 'body_com_m',
                'shape_count', 'shape_labels', 'shape_flags', 'shape_body_indices', 'collision_filter_pairs'):
        checks['actual_model_'+key] = (all(key in item and item[key] is not None for item in models)
                                       and models[0][key] == models[1][key])
    differences.extend(key for key, passed in checks.items() if not passed)
    return {'passed': not differences, 'checks': checks, 'differences': differences,
        'cuda_visible_devices': [env.get('cuda_visible_devices') for env in environments],
        'gpu_mapping_rows': [env.get('gpu_mapping_row') for env in environments],
        'diagnostic_motion_label_ignored': diagnostic,
        'duration_s': [cfg['duration_s'] for cfg in (a, b)],
        'note': 'CUDA selection and original GPU mapping rows are recorded separately; the mapping row supplies the UUID. Same GPU model/versions required. Independent dynamic agreement is checked separately.',
        'permitted_difference': 'Wall tile diffuse colors and descriptive contract/profile labels only'}


def reference_prefix(reference, count):
    """The declared short-screen prefix; never a replacement for formal 1800 frames.

    Smoke shutdown at 11--14 seconds differs from the 60-second reference's
    continuing wave. Prefix comparisons are texture diagnostics, not a claim of
    identical motion or formal acceptance.
    """
    result = deepcopy(reference)
    if count <= 0 or any(values['count'] < count for values in result['eyes'].values()):
        raise ValueError('Invalid reference prefix length')
    result['selection'] = {'policy': 'first indexed frames', 'count_per_eye': count,
        'formal_acceptance': False,
        'motion_note': '14-second smoke decelerates at 11s; the normal 60-second reference keeps moving'}
    for values in result['eyes'].values():
        values['frames'] = values['frames'][:count]
        values['count'] = count
        values['unique_decoded_pixel_hashes'] = len({f['rgb_sha256'] for f in values['frames']})
        values['repeated_content_diagnostic_only'] = count-values['unique_decoded_pixel_hashes']
        values['invalid_exposure_frames'] = sum(not frame['passed'] for frame in values['frames'])
        values['summary'] = {key: _distribution([frame[key] for frame in values['frames']])
                             for key in values['summary']}
    return result


def compare_measurements(reference, candidate, *, expected_frames=1800):
    """Apply the fixed protocol independently to both full-frame distributions."""
    errors, eyes = [], {}
    if any(report.get('protocol_id') != PROTOCOL_ID or report.get('metric_parameters') != METRIC_PARAMETERS
           or report.get('limits') != LIMITS for report in (reference, candidate)):
        raise ValueError('Texture metric definitions/thresholds differ from the declared protocol')
    for eye in ('cam0', 'cam1'):
        a, b = reference['eyes'][eye], candidate['eyes'][eye]
        checks, values = {}, {}
        checks['full_frame_count'] = a['count'] == b['count'] == expected_frames
        checks['exposure_valid_all_frames'] = a['invalid_exposure_frames'] == b['invalid_exposure_frames'] == 0
        aligned = [f['timestamp_ns'] for f in a['frames']] == [f['timestamp_ns'] for f in b['frames']]
        checks['same_source_timestamps'] = aligned
        for metric in ('gradient_energy', 'corner_density_per_mpixel'):
            for statistic in ('median', 'p90'):
                normal, low = a['summary'][metric][statistic], b['summary'][metric][statistic]
                ratio = low/normal if normal > 0 else None
                key = f'{metric}_{statistic}_ratio'
                values[key] = ratio
                checks[key] = ratio is not None and ratio <= LIMITS[f'texture_{statistic}_ratio_max']
            fraction = (float(np.mean([low[metric] <= normal[metric] for normal, low in zip(a['frames'], b['frames'])]))
                        if aligned else None)
            values[metric+'_fraction_frames_not_higher'] = fraction
            checks[metric+'_fraction_frames_not_higher'] = fraction is not None and fraction >= LIMITS['fraction_frames_not_higher_min']
        brightness_ratio = b['summary']['luminance_mean']['median']/a['summary']['luminance_mean']['median']
        values['luminance_mean_median_ratio'] = brightness_ratio
        checks['luminance_mean_median_ratio'] = LIMITS['brightness_median_ratio_range'][0] <= brightness_ratio <= LIMITS['brightness_median_ratio_range'][1]
        for metric in ('dark_fraction', 'bright_fraction'):
            difference = b['summary'][metric]['median']-a['summary'][metric]['median']
            values[metric+'_median_increase'] = difference
            checks[metric+'_median_increase'] = difference <= LIMITS['median_'+metric+'_increase_max']
        errors.extend(f'{eye}: {key}' for key, passed in checks.items() if not passed)
        eyes[eye] = {'checks': checks, 'values': values}
    return {'protocol_id': PROTOCOL_ID, 'passed': not errors, 'errors': errors, 'eyes': eyes,
        'limits': LIMITS, 'vio_performance_evaluated': False,
        'scope': 'Measured texture reduction/exposure only. WP4 VIO tracking and accuracy remain untested.'}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--candidate', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    output = inside(args.output)
    if not (output.is_relative_to(WORKSPACE/'outputs/reports') or output.is_relative_to(WORKSPACE/'scratch')):
        raise ValueError('Texture reports must be under outputs/reports or a task scratch directory')
    output.mkdir(parents=True, exist_ok=False)
    reference = measure_capture(args.reference)
    write_json(output/'reference.json', reference)
    result = {'measured_reference': str(args.reference), 'reference_exposure_valid':
              all(values['invalid_exposure_frames'] == 0 for values in reference['eyes'].values())}
    if args.candidate:
        candidate = measure_capture(args.candidate)
        write_json(output/'candidate.json', candidate)
        result = compare_measurements(reference, candidate)
        result['conditions'] = compare_conditions(args.reference, args.candidate)
        result['passed'] = result['passed'] and result['conditions']['passed']
    write_json(output/'summary.json', result)
    (output/'texture.py').write_bytes(_MODULE_SOURCE)
    print(json.dumps(result, indent=2))
    return 0 if result.get('passed', result.get('reference_exposure_valid')) else 1


if __name__ == '__main__':
    sys.exit(main())
