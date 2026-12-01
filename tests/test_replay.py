"""Measured-pose replay must interpolate rotations and reject corrupt clocks."""
import csv
import json
import shutil
import numpy as np
import pytest
from PIL import Image
from scipy.spatial.transform import Rotation

from snake_vio.recording.schedule import Schedule
from snake_vio.simulation.replay import (
    Encoder, native_frame_indices, read_native_rgb, read_native_stereo, read_poses, sample_poses, verify_video,
)


def test_replay_interpolates_translation_and_shortest_rotation_on_one_clock():
    stamps = np.array([1000000000, 2000000000], dtype=np.int64)
    poses = np.zeros((2, 2, 7))
    poses[:, :, 0] = [[0, 1], [2, 3]]
    poses[0, :, 3:] = Rotation.from_euler('z', 170, degrees=True).as_quat()
    poses[1, :, 3:] = Rotation.from_euler('z', -170, degrees=True).as_quat()
    requested = np.array([stamps[0], 1500000000, stamps[-1]])
    sampled, left, right, alpha = sample_poses(stamps, poses, requested)
    np.testing.assert_allclose(sampled[:, :, 0], [[0, 1], [1, 2], [2, 3]])
    rotation = Rotation.from_quat(sampled[1, :, 3:])
    np.testing.assert_allclose(rotation.apply([[1, 0, 0], [1, 0, 0]]), [[-1, 0, 0], [-1, 0, 0]], atol=1e-12)
    np.testing.assert_array_equal(stamps[left] + alpha * (stamps[right] - stamps[left]), requested)
    with pytest.raises(ValueError, match='outside'):
        sample_poses(stamps, poses, np.array([stamps[-1] + 1]))


@pytest.mark.parametrize('fault', ['incomplete', 'duplicate', 'reversed', 'nan', 'quaternion', 'single'])
def test_corrupt_recorded_frames_are_rejected(tmp_path, fault):
    rows = [[t, body, 0, 0, 0, 0, 0, 0, 1] for t in (1, 2) for body in ('head', 'tail')]
    if fault == 'incomplete':
        rows.pop()
    elif fault == 'duplicate':
        rows[-1][1] = 'head'
    elif fault == 'reversed':
        rows = rows[2:] + rows[:2]
    elif fault == 'nan':
        rows[-1][2] = float('nan')
    elif fault == 'quaternion':
        rows[-1][-1] = 2
    elif fault == 'single':
        rows = rows[:2]
    path = tmp_path / 'poses.csv'
    with path.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['timestamp_ns', 'body', 'px', 'py', 'pz', 'qx', 'qy', 'qz', 'qw'])
        writer.writerows(rows)
    with pytest.raises(ValueError):
        read_poses(path, ['head', 'tail'])


def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture
def native_capture(tmp_path):
    """Tiny pixels but a real effective float32 clock and distinct capture IDs."""
    config = {'duration_s': .1, 'record_sensors': True,
              'sensors': {'camera_hz': 30, 'resolution': [8, 6]},
              'simulation': {'physics_hz': 1200, 'gt_hz': 200}}
    dt = float(np.float32(1 / 1200))
    schedule = Schedule(1200, {'camera': 30, 'gt': 200}, .1, physics_dt_s=dt)
    origin_step = 2400
    metadata = {'actual_dt_s': dt, 'origin_step': origin_step, 'origin_s': origin_step * dt,
                'record_sensors': True}
    (tmp_path / 'gait_metadata.json').write_text(json.dumps(metadata))
    camera_rows, pose_rows, traces = [[], []], [], []
    image = np.arange(6 * 8 * 3, dtype=np.uint8).reshape(6, 8, 3)
    for i, step in enumerate(schedule.sample_steps('camera')):
        timestamp = schedule.timestamp_ns(step)
        for eye in range(2):
            # SDK frames start at 8: warmup frames never enter the formal video.
            row = {'timestamp_ns': timestamp, 'filename': f'data/{timestamp}.png',
                   'rendering_frame': i + 8, 'rendering_time_s': (origin_step + step) * dt}
            camera_rows[eye].append(row)
            path = tmp_path / f'cam{eye}' / row['filename']
            path.parent.mkdir(parents=True, exist_ok=True)
            # Intentionally identical content over time: stationary RGB is legal.
            Image.fromarray(image + eye).save(path)
            pose_rows.append({'timestamp_ns': timestamp, 'camera': f'cam{eye}', 'rendering_frame': i + 8,
                'px': step * .001, 'py': eye * .05, 'pz': 0., 'qx': 0., 'qy': 0., 'qz': 0., 'qw': 1.})
            traces.append({'timestamp_ns': timestamp, 'camera': f'cam{eye}', 'physics_step': origin_step + step,
                'sdk_frame': i + 8, 'render_call_id': 15 + 2 * i + eye, 'solver_time_s': (origin_step + step) * dt})
    for eye in range(2):
        write_csv(tmp_path / f'cam{eye}/data.csv', camera_rows[eye][0].keys(), camera_rows[eye])
    write_csv(tmp_path / 'groundtruth/image_poses.csv', pose_rows[0].keys(), pose_rows)
    write_csv(tmp_path / 'sampling/camera_trace.csv', traces[0].keys(), traces)
    body_stamps = np.asarray([schedule.timestamp_ns(step) for step in schedule.sample_steps('gt')])
    return tmp_path, config, body_stamps


def edit_rows(path, edit):
    with path.open(newline='') as stream:
        reader = csv.DictReader(stream)
        fields, rows = reader.fieldnames, list(reader)
    edit(rows)
    write_csv(path, fields, rows)


def test_native_rgb_preserves_clock_camera_gt_and_legal_static_content(native_capture):
    path, config, body_stamps = native_capture
    native = read_native_stereo(path, config, body_stamps)
    assert native['timestamps'].tolist() == [33333334, 66666668, 100000002]
    assert native['diagnostics']['renderer_trace_verified']
    assert native['diagnostics']['repeated_pixel_content_per_eye'] == {'cam0': 2, 'cam1': 2}
    assert native['cameras'][0][0]['rendering_frame'] == 8
    np.testing.assert_allclose(native['camera_poses'][:, 1, 1, 3], .05)
    assert native_frame_indices(native, 30, 30, end_s=.1).tolist() == [0, 1, 2]
    assert native_frame_indices(native, 30, 30, start_s=1 / 30, end_s=.1).tolist() == [1, 2]
    with pytest.raises(ValueError, match='resampling'):
        native_frame_indices(native, 60, 30)
    with pytest.raises(ValueError, match='outside'):
        native_frame_indices(native, 30, 30, end_s=.2)


def test_sixty_second_native_frame_mapping_has_1800_unique_samples():
    schedule = Schedule(1200, {'camera': 30}, 60, physics_dt_s=float(np.float32(1 / 1200)))
    steps = np.asarray(list(schedule.sample_steps('camera')))
    native = {'nominal_times_s': steps / schedule.hz,
              'timestamps': np.asarray([schedule.timestamp_ns(step) for step in steps])}
    selected = native_frame_indices(native, 30, 30, end_s=60.)
    assert len(selected) == len(set(native['timestamps'][selected])) == 1800
    assert native['timestamps'][selected[-1]] > 60_000_000_000
    assert len(selected) / 30 == 60.


@pytest.mark.parametrize('fault', [
    'missing_index', 'missing_image', 'missing_sample', 'duplicate_timestamp', 'duplicate_file', 'stereo_hardlink',
    'duplicate_sdk_frame', 'sdk_gap', 'left_right_frame', 'left_right_time',
    'wrong_resolution', 'wrong_mode', 'invalid_image', 'outside_image',
    'wrong_gt_identity', 'missing_image_gt', 'missing_body_gt', 'duplicate_trace',
    'wrong_trace_step', 'wrong_trace_eye', 'trace_solver_disagreement',
])
def test_native_missing_duplicate_and_mismatched_acquisitions_are_rejected(native_capture, fault):
    path, config, body_stamps = native_capture
    index = path / 'cam0/data.csv'
    image = path / 'cam0/data/33333334.png'
    if fault == 'missing_index':
        index.unlink()
    elif fault == 'missing_image':
        image.unlink()
    elif fault == 'missing_sample':
        edit_rows(index, lambda rows: rows.pop())
    elif fault == 'duplicate_timestamp':
        edit_rows(index, lambda rows: rows[1].update(timestamp_ns=rows[0]['timestamp_ns']))
    elif fault == 'duplicate_file':
        edit_rows(index, lambda rows: rows[1].update(filename=rows[0]['filename']))
    elif fault == 'stereo_hardlink':
        right = path / 'cam1/data/33333334.png'
        right.unlink()
        right.hardlink_to(image)
    elif fault == 'duplicate_sdk_frame':
        edit_rows(index, lambda rows: rows[1].update(rendering_frame=rows[0]['rendering_frame']))
    elif fault == 'sdk_gap':
        edit_rows(index, lambda rows: rows[-1].update(rendering_frame=99))
    elif fault == 'left_right_frame':
        edit_rows(path / 'cam1/data.csv', lambda rows: [row.update(rendering_frame=int(row['rendering_frame']) + 1) for row in rows])
    elif fault == 'left_right_time':
        edit_rows(path / 'cam1/data.csv', lambda rows: rows[0].update(rendering_time_s=2.5))
    elif fault == 'wrong_resolution':
        Image.new('RGB', (10, 6)).save(image)
    elif fault == 'wrong_mode':
        Image.new('L', (8, 6)).save(image)
    elif fault == 'invalid_image':
        image.write_text('not a PNG')
    elif fault == 'outside_image':
        edit_rows(index, lambda rows: rows[0].update(filename='../../cam1/data/33333334.png'))
    elif fault == 'wrong_gt_identity':
        edit_rows(path / 'groundtruth/image_poses.csv', lambda rows: rows[0].update(rendering_frame=1))
    elif fault == 'missing_image_gt':
        edit_rows(path / 'groundtruth/image_poses.csv', lambda rows: rows.pop())
    elif fault == 'missing_body_gt':
        body_stamps = body_stamps[:-1]
    elif fault == 'duplicate_trace':
        edit_rows(path / 'sampling/camera_trace.csv', lambda rows: rows[1].update(render_call_id=rows[0]['render_call_id']))
    elif fault == 'wrong_trace_step':
        edit_rows(path / 'sampling/camera_trace.csv', lambda rows: rows[0].update(physics_step=2441))
    elif fault == 'wrong_trace_eye':
        edit_rows(path / 'sampling/camera_trace.csv', lambda rows: rows[0].update(camera='cam1'))
    elif fault == 'trace_solver_disagreement':
        edit_rows(path / 'sampling/camera_trace.csv', lambda rows: rows[0].update(solver_time_s=2.5))
    with pytest.raises((ValueError, OSError)):
        read_native_stereo(path, config, body_stamps)


def test_legacy_capture_without_trace_is_explicitly_distinguished(native_capture):
    path, config, body_stamps = native_capture
    (path / 'sampling/camera_trace.csv').unlink()
    native = read_native_stereo(path, config, body_stamps)
    assert not native['diagnostics']['renderer_trace_verified']
    assert 'legacy gait archive' in native['diagnostics']['renderer_trace_note']


def test_native_source_mutation_is_rejected_before_encoding(native_capture):
    path, config, body_stamps = native_capture
    native = read_native_stereo(path, config, body_stamps)
    frame = native['cameras'][0][0]
    Image.new('RGB', (8, 6), (1, 2, 3)).save(frame['path'])
    with pytest.raises(ValueError, match='changed during replay'):
        read_native_rgb(frame, config['sensors']['resolution'])


def test_standard_metadata_requires_renderer_trace(native_capture):
    import yaml
    path, config, body_stamps = native_capture
    metadata = json.loads((path / 'gait_metadata.json').read_text())
    metadata['actual_physics_dt_s'] = metadata.pop('actual_dt_s')
    metadata['simulation_origin_s'] = metadata.pop('origin_s')
    metadata['simulation_origin_physics_step'] = metadata.pop('origin_step')
    metadata['capture_completed'] = True
    (path / 'metadata.yaml').write_text(yaml.safe_dump(metadata))
    assert read_native_stereo(path, config, body_stamps)['diagnostics']['renderer_trace_verified']
    (path / 'sampling/camera_trace.csv').unlink()
    with pytest.raises(ValueError, match='requires sampling/camera_trace'):
        read_native_stereo(path, config, body_stamps)


@pytest.mark.skipif(not shutil.which('ffmpeg') or not shutil.which('ffprobe'), reason='requires system ffmpeg/ffprobe')
def test_real_encoder_and_ffprobe_verify_exact_frame_count_duration_and_pts(tmp_path):
    path = tmp_path / 'clip.mp4'
    encoder = Encoder(path, (16, 12), 30)
    try:
        for i in range(6):
            encoder.write(np.full((12, 16, 3), i * 30, dtype=np.uint8))
    finally:
        encoder.close()
    result = verify_video(path, 16, 12, 30, 6)
    assert result['passed'] and result['presentation_timestamps_match_frame_clock']
    assert len(json.loads(path.with_suffix('.ffprobe.json').read_text())['frames']) == 6
    with pytest.raises(RuntimeError, match='Video verification failed'):
        verify_video(path, 16, 12, 30, 5)
