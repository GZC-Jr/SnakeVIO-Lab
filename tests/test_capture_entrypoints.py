"""Consolidated supervisor tests use toy child processes, never simulation fixtures."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import pytest
from snake_vio.common.io import CODE
from snake_vio.common import io
from snake_vio.recording import capture_cli
from snake_vio.recording.capture_contract import contract_sha256
from snake_vio.recording.capture_cli import _supervise, main


@pytest.mark.parametrize('outcome', ['success','failure','timeout'])
def test_shared_supervisor_records_actual_child_outcome(tmp_path,outcome):
    status=tmp_path/'status.json';status.write_text(json.dumps({'state':'starting'}))
    if outcome=='success':
        code='import json,pathlib,sys; pathlib.Path(sys.argv[1]).write_text(json.dumps({"state":"captured"}))'
    elif outcome=='failure':code='raise SystemExit(7)'
    else:code='import time; time.sleep(60)'
    result=_supervise([sys.executable,'-B','-c',code,str(status)],tmp_path,.1 if outcome=='timeout' else 5,'captured',newton=False)
    process=json.loads((tmp_path/'process.json').read_text())
    assert process['child_pid']!=os.getpid() and process['wall_seconds']>=0
    if outcome=='success':
        assert result==process['exit_code']==process['returncode']==0
        assert json.loads(status.read_text())['state']=='captured'
    else:
        assert result==1 and json.loads(status.read_text())['state']=='failed'
        assert process['exit_code']==(124 if outcome=='timeout' else 7)
        assert process['timed_out']==(outcome=='timeout')
        if outcome=='failure':assert process['returncode']==7


def test_backend_conflict_is_rejected_before_launch():
    p=subprocess.run([sys.executable,'-B',str(CODE/'scripts/run_capture.py'),
        '--backend','newton','--sequence',str(CODE/'configs/sequences/S01_formal.yaml')],capture_output=True,text=True)
    assert p.returncode==2 and 'backend differs' in p.stderr


def test_newton_formal_still_requires_environment_before_allocating_output(tmp_path,monkeypatch,capsys):
    monkeypatch.setenv('SNAKE_NEWTON_TASK_ROOT',str(tmp_path))
    monkeypatch.setenv('SNAKE_NEWTON_PYTHON',sys.executable)
    monkeypatch.setenv('SNAKE_NEWTON_GPU','-1')
    pointer=tmp_path/'not_created.txt'
    with pytest.raises(SystemExit) as result:
        main(['--sequence',str(CODE/'configs/sequences/S03_newton_formal.yaml'),'--last-output-file',str(pointer)])
    assert result.value.code==2
    assert '--previous-environment is required' in capsys.readouterr().err
    assert not pointer.exists()


@pytest.fixture
def capture_harness(tmp_path, monkeypatch):
    """Exercise real config/predecessor resolution, replacing only execution and validation payloads."""
    root = tmp_path/'workspace'
    task = root/'scratch/task'
    task.mkdir(parents=True)
    output_root = root/'outputs/rollouts'
    output_root.mkdir(parents=True)
    archived = root/'outputs/delivery_test/rollouts'
    environment = archived/'environment'
    environment.mkdir(parents=True)
    (environment/'isaaclab_result.json').write_text(json.dumps({'status': 'PASS'}))
    (environment/'process.json').write_text(json.dumps({'exit_code': 0, 'returncode': 0}))
    (environment/'status.json').write_text(json.dumps({'state': 'render_verified'}))
    monkeypatch.setattr(io, 'WORKSPACE', root)
    monkeypatch.setattr(capture_cli, 'WORKSPACE', root)
    for key, value in {'SNAKE_NEWTON_TASK_ROOT': task, 'SNAKE_TASK_ROOT': task,
                       'SNAKE_NEWTON_PYTHON': sys.executable, 'SNAKE_NEWTON_GPU': '-1'}.items():
        monkeypatch.setenv(key, str(value))
    runtime = {'runtime.py': 'fixed-test-source'}
    monkeypatch.setattr(capture_cli, 'runtime_inputs', lambda code: runtime.copy())
    monkeypatch.setattr(capture_cli, 'validate_sequence',
                        lambda path: json.loads((Path(path)/'validation.json').read_text()))
    snapshots, launches, loaded = [], [], []
    def snapshot(output, config):
        snapshots.append(copy.deepcopy(config))
        return {'git_commit': 'test-only'}
    def supervise(command, output, timeout, expected, **kwargs):
        launches.append({'command': command, 'output': output, 'expected': expected, **kwargs})
        return 0
    original_load = capture_cli.load_sequence
    def load(path):
        loaded.append(Path(path))
        return original_load(path)
    monkeypatch.setattr(capture_cli, 'snapshot', snapshot)
    monkeypatch.setattr(capture_cli, '_supervise', supervise)
    monkeypatch.setattr(capture_cli, 'load_sequence', load)
    def previous(label, stage, duration, *, changed_motion=False):
        path = archived/label
        path.mkdir()
        config = original_load(CODE/'configs/sequences/S03_newton_formal.yaml')
        config.update(capture_stage=stage, duration_s=duration, runtime_inputs_sha256=runtime.copy())
        if changed_motion:
            config['motion']['target_rad'] = .001
        io.write_yaml(path/'capture_config.yaml', config)
        (path/'validation.json').write_text(json.dumps({'passed': True, 'duration_s': duration}))
        return path
    return {'task': task, 'pointer': task/'latest.txt', 'environment': environment,
            'output_root': output_root, 'previous': previous, 'snapshots': snapshots,
            'launches': launches, 'loaded': loaded}


def s03_arguments(harness, stage):
    return ['--sequence', str(CODE/'configs/sequences/S03_newton_formal.yaml'),
            '--capture-stage', stage, '--previous-environment', str(harness['environment']),
            '--last-output-file', str(harness['pointer'])]


@pytest.mark.parametrize('stage,duration', [('smoke', None), ('formal', None), ('repeat', None),
                                           ('smoke', 12), ('formal', 75), ('repeat', 12)])
def test_one_formal_recipe_resolves_s03_stages_and_preserves_predecessor_contract(capture_harness, stage, duration):
    h = capture_harness
    args = s03_arguments(h, stage)
    if stage in ('formal', 'repeat'):
        args += ['--previous-smoke', str(h['previous']('smoke', 'smoke', 10))]
    if stage == 'repeat':
        args += ['--previous-formal', str(h['previous']('formal', 'formal', 60))]
    if duration is not None:
        args += ['--duration-s', str(duration)]
    assert main(args) == 0
    resolved = io.load_yaml(Path(h['pointer'].read_text().strip())/'capture_config.yaml')
    assert resolved['capture_stage'] == stage
    assert resolved['duration_s'] == (duration if duration is not None else {'smoke': 10, 'formal': 60, 'repeat': 10}[stage])
    assert resolved == h['snapshots'][0]
    unchanged = io.load_sequence(CODE/'configs/sequences/S03_newton_formal.yaml')
    unchanged['runtime_inputs_sha256'] = resolved['runtime_inputs_sha256']
    assert contract_sha256(resolved) == contract_sha256(unchanged)
    assert h['launches'][0]['expected'] == 'captured'


@pytest.mark.parametrize('stage,missing', [('formal', 'smoke'), ('repeat', 'formal')])
def test_s03_stage_override_does_not_bypass_required_prior_runs(capture_harness, stage, missing):
    h = capture_harness
    args = s03_arguments(h, stage)
    if missing == 'formal':
        args += ['--previous-smoke', str(h['previous']('smoke', 'smoke', 10))]
    with pytest.raises(ValueError, match='previous passing rollout'):
        main(args)
    assert not h['pointer'].exists() and not list(h['output_root'].iterdir())
    assert not h['launches']


@pytest.mark.parametrize('fault,match', [('stage', 'wrong sequence or capture stage'),
                                       ('motion', 'model/sensors/motion/thresholds/runtime sources/assets differ')])
def test_archived_s03_predecessors_still_require_matching_stage_and_control(capture_harness, fault, match):
    h = capture_harness
    previous = h['previous']('wrong', 'formal' if fault == 'stage' else 'smoke', 10,
                             changed_motion=fault == 'motion')
    with pytest.raises(ValueError, match=match):
        main(s03_arguments(h, 'formal')+['--previous-smoke', str(previous)])
    assert not h['pointer'].exists() and not h['launches']


@pytest.mark.parametrize('stage,duration', [('smoke', '9'), ('formal', '59'), ('repeat', '60'),
                                           ('formal', 'nan'), ('repeat', 'inf')])
def test_stage_duration_overrides_fail_before_allocating_a_run(capture_harness, capsys, stage, duration):
    h = capture_harness
    with pytest.raises(SystemExit) as result:
        main(s03_arguments(h, stage)+['--duration-s', duration])
    assert result.value.code == 2
    error = capsys.readouterr().err
    assert any(text in error for text in ('Formal stage', 'Smoke/repeat stages', 'finite and positive'))
    assert not h['pointer'].exists() and not list(h['output_root'].iterdir())


@pytest.mark.parametrize('mode', ['gait-check', 'environment', 'render-smoke'])
def test_capture_stage_cannot_be_used_outside_collection(capture_harness, capsys, mode):
    h = capture_harness
    with pytest.raises(SystemExit) as result:
        main(['--mode', mode, '--capture-stage', 'smoke', '--last-output-file', str(h['pointer'])])
    assert result.value.code == 2 and '--capture-stage is only valid' in capsys.readouterr().err
    assert not h['launches']


def test_gait_timestep_override_is_saved_without_changing_motion_or_thresholds(capture_harness):
    h = capture_harness
    path = CODE/'configs/sequences/pitch_advance.yaml'
    assert main(['--mode', 'gait-check', '--sequence', str(path), '--physics-hz', '2400',
                 '--previous-environment', str(h['environment']), '--last-output-file', str(h['pointer'])]) == 0
    resolved = io.load_yaml(Path(h['pointer'].read_text().strip())/'capture_config.yaml')
    expected = io.load_sequence(path)
    expected['simulation']['physics_hz'] = 2400
    expected.update(gait_control='wave', preconditions={'environment_rollout': str(h['environment'])})
    assert resolved == expected == h['snapshots'][0]
    assert h['launches'][0]['expected'] == 'gait_checked'


@pytest.mark.parametrize('mode,hz', [('gait-check', '0'), ('gait-check', '-1'), ('gait-check', '1200.5'),
                                    ('collect', '2400'), ('environment', '2400'), ('render-smoke', '2400')])
def test_physics_override_requires_gait_check_and_a_positive_integer(capture_harness, mode, hz):
    h = capture_harness
    with pytest.raises(SystemExit) as result:
        main(['--mode', mode, '--physics-hz', hz, '--last-output-file', str(h['pointer'])])
    assert result.value.code == 2
    assert not h['pointer'].exists() and not list(h['output_root'].iterdir())


@pytest.mark.parametrize('backend,mode,filename', [('newton', 'environment', 'S01_newton_formal.yaml'),
    ('isaacsim45', 'render-smoke', 'S01_formal.yaml')])
def test_backend_defaults_reference_retained_formal_recipes(capture_harness, backend, mode, filename):
    h = capture_harness
    args = ['--backend', backend, '--mode', mode, '--last-output-file', str(h['pointer'])]
    if backend == 'isaacsim45': args.append('--accept-eula')
    assert main(args) == 0
    assert h['loaded'][0] == CODE/'configs/sequences'/filename


def test_isaac_supervisor_forwards_stage_to_worker_and_accepts_archived_render(capture_harness):
    h = capture_harness
    assert main(['--backend', 'isaacsim45', '--accept-eula', '--capture-stage', 'smoke',
                 '--previous-render', str(h['environment']), '--last-output-file', str(h['pointer'])]) == 0
    command = h['launches'][0]['command']
    assert command[command.index('--capture-stage')+1] == 'smoke'
    resolved = io.load_yaml(Path(h['pointer'].read_text().strip())/'capture_config.yaml')
    assert resolved['capture_stage'] == 'smoke' and resolved['duration_s'] == 10


def test_isaac_worker_resolves_default_recipe_and_stage_before_starting_sdk(tmp_path, monkeypatch):
    from snake_vio.recording import capture
    from snake_vio.simulation import app
    output = tmp_path/'worker'
    output.mkdir()
    def stop_before_sdk(*args):
        raise RuntimeError('test stop before SDK startup')
    monkeypatch.setattr(app, 'start_app', stop_before_sdk)
    with pytest.raises(RuntimeError, match='test stop before SDK startup'):
        capture.main(['--output', str(output), '--mode', 'collect', '--capture-stage', 'smoke'])
    resolved = io.load_yaml(output/'capture_config.yaml')
    assert resolved['sequence_id'] == 'S01'
    assert resolved['capture_stage'] == 'smoke' and resolved['duration_s'] == 10
