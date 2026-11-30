"""Consolidated supervisor tests use toy child processes, never simulation fixtures."""
import json
import os
from pathlib import Path
import subprocess
import sys
import pytest
from snake_vio.common.io import CODE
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
