"""Corruption checks on a copied real rollout; never produce simulation measurements."""
import csv
import os
from pathlib import Path
import shutil
import pytest
from snake_vio.common.io import WORKSPACE, load_yaml
from snake_vio.datasets.newton_validation import validate_newton_evidence

@pytest.fixture(scope='module')
def real_copy(tmp_path_factory):
    value = os.environ.get('SNAKE_REAL_NEWTON_TEST_ROLLOUT')
    if not value:
        pytest.skip('Set SNAKE_REAL_NEWTON_TEST_ROLLOUT to a real passing integration capture')
    source = Path(value).resolve()
    assert source.is_relative_to(WORKSPACE/'outputs/rollouts')
    destination = tmp_path_factory.mktemp('real_newton')/'sequence'
    shutil.copytree(source,destination)
    return destination

def check(path):
    return validate_newton_evidence(path,load_yaml(path/'metadata.yaml'),load_yaml(path/'capture_config.yaml'))[0]

def mutate(path,change):
    original = path.read_bytes()
    with path.open(newline='') as file:
        reader = csv.DictReader(file)
        fields,rows = reader.fieldnames,list(reader)
    change(rows)
    with path.open('w',newline='') as file:
        writer = csv.DictWriter(file,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return original

def test_real_native_evidence_baseline(real_copy):
    assert check(real_copy)==[]

def test_previous_state_cannot_be_relabelled_current(real_copy):
    file = real_copy/'imu0/raw.csv'
    original = mutate(file,lambda rows:rows[0].update(physics_step=str(int(rows[0]['physics_step'])-1)))
    try:
        assert 'IMU source-step/latency mismatch' in check(real_copy)
    finally:
        file.write_bytes(original)

def test_missing_stereo_render_calls_are_rejected(real_copy):
    file = real_copy/'sampling/camera_trace.csv'
    original = mutate(file,lambda rows:rows.__delitem__(slice(-2,None)))
    try:
        assert 'Incomplete render-call trace' in check(real_copy)
    finally:
        file.write_bytes(original)


def test_force_pose_gate_rejects_real_high_damping_diagnostic(tmp_path):
    import yaml
    value=os.environ.get('SNAKE_REAL_NEWTON_MOTION_ROLLOUT')
    if not value:
        pytest.skip('Set SNAKE_REAL_NEWTON_MOTION_ROLLOUT to the real high-damping diagnostic')
    source=Path(value).resolve()
    assert source.is_relative_to(WORKSPACE/'outputs/rollouts')
    copy=tmp_path/'motion'
    shutil.copytree(source,copy)
    config=load_yaml(copy/'capture_config.yaml')
    config['validation']['max_force_pose_fd_rmse_m_s2']=0.01
    (copy/'capture_config.yaml').write_text(yaml.safe_dump(config))
    assert 'Native accelerometer differs from actual IMU position finite differences' in check(copy)
