"""Offline unit tests only. Fixtures are never recorded as real rollouts."""
from fractions import Fraction
import numpy as np
import pytest
from snake_vio.common.geometry import R_USD_OPTICAL, matrix_pose, pose_matrix, static_specific_force
from snake_vio.common.io import CODE, load_sequence
from snake_vio.datasets.validation import csv_rows, validate_sequence
from snake_vio.recording.schedule import Schedule
from snake_vio.sensors.rig import StereoReader
from snake_vio.simulation.model_audit import audit_urdf


def test_schedule_counts_and_long_run_rounding():
    schedule = Schedule(600, {"camera": 30, "imu": 200, "joint": 100, "gt": 200}, 60)
    assert {name: schedule.count(name) for name in schedule.periods} == {"camera": 1800, "imu": 12000, "joint": 6000, "gt": 12000}
    for step in (1, 2, 3, 20, 6000, 36_000, 2_160_001, 123_456_789):
        assert abs(Fraction(schedule.timestamp_ns(step)) - Fraction(step*1_000_000_000, 600)) <= Fraction(1, 2)
    api_dt = 0.0016666667070239782
    actual = Schedule(600, {"camera": 30}, 60, physics_dt_s=api_dt)
    assert abs(Fraction(actual.timestamp_ns(36_000)) - Fraction(str(api_dt))*36_000*1_000_000_000) <= Fraction(1, 2)
    assert actual.timestamp_ns(36_000) > 60_000_000_000
    phased = Schedule(600, {"gt": 200}, 10, phases={"gt": -1})
    assert list(phased.sample_steps('gt'))[:3] == [2, 5, 8]
    assert phased.count('gt') == 2000
    with pytest.raises(ValueError):
        Schedule(500, {"camera": 30}, 10)
    with pytest.raises(ValueError):
        Schedule(600, {"camera": 30}, 0.031)


@pytest.mark.parametrize('sequence', ['S01_formal.yaml','S01_newton_formal.yaml'])
def test_optical_baseline_and_installed_gravity(sequence):
    config = load_sequence(CODE / 'configs/sequences' / sequence)['sensors']
    R = np.asarray(config["R_head_optical"])
    assert np.linalg.det(R) == pytest.approx(1.)
    assert np.allclose(R @ [0, 0, 1], [1, 0, 0])
    assert np.allclose(R @ R_USD_OPTICAL @ [0, 0, -1], [1, 0, 0])
    baseline_head = np.array(config["cam1_translation_head_m"]) - config["cam0_translation_head_m"]
    assert config['baseline_m'] == pytest.approx(.05)
    assert np.allclose(R.T @ baseline_head, [.05, 0, 0])
    assert np.allclose(static_specific_force([np.sqrt(.5), 0, 0, np.sqrt(.5)]), [0, 9.81, 0])
    pose = pose_matrix([1, 2, 3], [0, 0, 0, 1])
    p, q = matrix_pose(pose)
    assert np.allclose(p, [1, 2, 3]) and np.allclose(q, [0, 0, 0, 1])
    with pytest.raises(ValueError):
        pose_matrix([float('nan'), 0, 0], [0, 0, 0, 1])
    with pytest.raises(ValueError):
        matrix_pose(np.diag([2, 1, 1, 1]))


def test_real_asset_urdf_mapping_and_mesh_resolution():
    audit = audit_urdf(CODE / "assets/robots/snake_robot")
    assert audit["link_count"] == 36
    assert audit["joint_counts"] == {"fixed": 22, "revolute": 13}
    assert len(audit["meshes"]) == 36
    assert audit["roots"] == ["base_link"]
    assert 'joint_1_1' not in [j['name'] for j in audit['joints'] if j['type'] == 'revolute']


class OfflineWorld:
    current_time = 1.
    def render(self):
        pass


class OfflineCamera:
    def __init__(self):
        self.frame_id = 1
        self.time = 1.
    def get_current_frame(self, clone):
        pixels = np.array([[[0, 0, 0, 255], [255, 255, 255, 255]],
                           [[255, 255, 255, 255], [0, 0, 0, 255]]], dtype=np.uint8)
        return {"rgba": pixels, "rendering_frame": self.frame_id, "rendering_time": self.time}


def test_stale_buffers_rejected_even_with_identical_static_pixels():
    cameras = [OfflineCamera(), OfflineCamera()]
    reader = StereoReader(cameras, {"resolution": [2, 2]}, 1e-7)
    reader.read(OfflineWorld(), 1)
    with pytest.raises(RuntimeError, match="Fresh images"):
        reader.read(OfflineWorld(), 1)
    for camera in cameras:
        camera.frame_id += 1
    reader.read(OfflineWorld(), 1)  # Identical static pixel values are legitimate.
    cameras[0].frame_id += 1
    cameras[1].frame_id += 2
    with pytest.raises(RuntimeError, match="different scene frames"):
        reader.read(OfflineWorld(), 1)


def test_missing_capture_and_malformed_csv_fail_closed(tmp_path):
    assert validate_sequence(tmp_path)["passed"] is False
    file = tmp_path / 'invalid.csv'
    file.write_text('timestamp_ns,wx\n1,0,unexpected\n')
    with pytest.raises(ValueError, match="Malformed CSV"):
        csv_rows(file)


def test_export_refuses_failed_captures(tmp_path, monkeypatch):
    import snake_vio.datasets.export as exporter
    import snake_vio.common.io as io
    monkeypatch.setattr(exporter, "WORKSPACE", tmp_path)
    monkeypatch.setattr(io, "WORKSPACE", tmp_path)
    source = tmp_path / 'outputs/rollouts/offline_fixture_source'
    repeat = tmp_path / 'outputs/rollouts/offline_fixture_repeat'
    source.mkdir(parents=True)
    repeat.mkdir()
    with pytest.raises(ValueError, match="must validate"):
        exporter.export_dataset(source, repeat, 'offline_test', tmp_path / 'scratch/offline_test')
    assert not (tmp_path / 'data/datasets/offline_test').exists()


def test_collection_gate_checks_formal_default_duration():
    import subprocess
    import sys
    result = subprocess.run([sys.executable, '-B', str(CODE / 'scripts/run_capture.py'),
                             '--mode', 'collect', '--sequence', str(CODE / 'configs/sequences/S01_formal.yaml'),
                             '--accept-eula'], capture_output=True, text=True)
    assert result.returncode == 2
    assert 'successful --previous-render' in result.stderr
