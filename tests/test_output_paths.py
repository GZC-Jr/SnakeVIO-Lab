"""Archived inputs remain readable without widening the output write boundary."""
from pathlib import Path

import pytest

from snake_vio.common import io


@pytest.mark.parametrize('relative', ['outputs/rollouts/run_1',
    'outputs/rollouts/historical_group/run_1',
    'outputs/delivery_20261201/rollouts/run_1'])
def test_live_and_archived_rollout_inputs(tmp_path, monkeypatch, relative):
    monkeypatch.setattr(io, 'WORKSPACE', tmp_path)
    assert io.rollout_path(tmp_path / relative) == tmp_path / relative


@pytest.mark.parametrize('relative', ['outputs/reports/report_1',
    'outputs/delivery_20261201/reports/report_1', 'outputs/rollouts',
    'data/datasets/frozen', 'scratch/temp'])
def test_unrelated_locations_are_not_rollout_inputs(tmp_path, monkeypatch, relative):
    monkeypatch.setattr(io, 'WORKSPACE', tmp_path)
    with pytest.raises(ValueError):
        io.rollout_path(tmp_path / relative)


def test_archive_symlink_cannot_escape_outputs(tmp_path, monkeypatch):
    monkeypatch.setattr(io, 'WORKSPACE', tmp_path)
    archive = tmp_path / 'outputs/delivery_test/rollouts'
    archive.mkdir(parents=True)
    outside = tmp_path / 'scratch'; outside.mkdir()
    (archive / 'alias').symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError):
        io.rollout_path(archive / 'alias/run')


def test_archive_is_not_a_new_capture_destination(tmp_path, monkeypatch):
    monkeypatch.setattr(io, 'WORKSPACE', tmp_path)
    with pytest.raises(ValueError):
        io.new_output('capture', tmp_path / 'outputs/delivery_test/rollouts')
    assert not (tmp_path / 'outputs').exists()
