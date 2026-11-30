#!/usr/bin/env python3
"""Supervise a separate Kitless process; failed attempts retain unique raw directories."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from snake_vio.common.io import CODE, WORKSPACE, inside, new_output, load_sequence, write_json, write_yaml
from snake_vio.recording.provenance import snapshot, seal_rollout
from snake_vio.datasets.validation import validate_sequence
from snake_vio.recording.capture_contract import contract_sha256
from snake_vio.common.io import load_yaml


def previous_valid(path, minimum, config=None):
    if path is None:
        raise ValueError('A previous passing rollout is required for this stage')
    result = validate_sequence(inside(path, WORKSPACE / 'outputs/rollouts'))
    if not result['passed'] or result['duration_s'] < minimum:
        raise ValueError(f'Previous rollout must pass and contain at least {minimum} seconds: {result["errors"][:5]}')
    if config is not None and contract_sha256(load_yaml(Path(path)/'capture_config.yaml')) != contract_sha256(config):
        raise ValueError('Previous S02 smoke model/sensors/motion/thresholds differ from this capture')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['environment','collect'], default='collect')
    parser.add_argument('--sequence', type=Path, default=CODE/'configs/sequences/S01_newton_smoke.yaml')
    parser.add_argument('--duration-s', type=int)
    parser.add_argument('--previous-environment', type=Path)
    parser.add_argument('--previous-smoke', type=Path)
    parser.add_argument('--previous-formal', type=Path)
    parser.add_argument('--last-output-file', type=Path, required=True)
    parser.add_argument('--timeout-s', type=int, default=2400)
    parser.add_argument('--output-root', type=Path, default=WORKSPACE/'outputs/rollouts')
    args = parser.parse_args()
    for variable in ('SNAKE_NEWTON_TASK_ROOT','SNAKE_NEWTON_PYTHON','SNAKE_NEWTON_GPU'):
        if not os.environ.get(variable):
            parser.error(f'Set {variable} explicitly')
    task = inside(os.environ['SNAKE_NEWTON_TASK_ROOT'], WORKSPACE/'scratch')
    pointer = inside(args.last_output_file, task)
    config = None
    if args.mode == 'collect':
        if args.previous_environment is None:
            parser.error('--previous-environment is required')
        previous = inside(args.previous_environment, WORKSPACE/'outputs/rollouts')
        result = json.loads((previous/'isaaclab_result.json').read_text())
        process = json.loads((previous/'process.json').read_text())
        if result.get('status') != 'PASS' or process.get('exit_code') != 0:
            parser.error('Environment smoke must complete successfully')
        config = load_sequence(args.sequence)
        if args.duration_s is not None:
            config['duration_s'] = args.duration_s
        if config['duration_s'] >= 60:
            previous_valid(args.previous_smoke, 10, config if config['sequence_id']=='S02' else None)
        if config['motion']['mode'] != 'position_drive' and config['sequence_id'] != 'S02':
            previous_valid(args.previous_formal, 60)
        config['preconditions'] = {'environment_rollout':str(previous),
            'smoke_rollout':str(args.previous_smoke.resolve()) if args.previous_smoke else None,
            'capture_contract_sha256':contract_sha256(config)}
    output = new_output('newton_environment' if args.mode == 'environment' else config['sequence_id']+'_newton', args.output_root)
    (output/'logs').mkdir()
    snapshot(output)
    pointer.parent.mkdir(parents=True, exist_ok=True)
    pointer.write_text(str(output)+'\n')
    if config is not None:
        write_yaml(output/'capture_config.yaml', config)
    script = 'check_newton_environment.py' if args.mode == 'environment' else 'capture_newton.py'
    command = ['bash',str(CODE/'environments/isaac_sim/run_newton.sh'),str(output),str(CODE/'scripts'/script),'--output',str(output)]
    write_json(output/'status.json', {'state':'starting'})
    print(output, flush=True)
    started = time.monotonic()
    process_info = {'command':command,'started_utc':datetime.now(timezone.utc).isoformat(),
                    'gpu_selection':os.environ['SNAKE_NEWTON_GPU'],'task_root':str(task)}
    try:
        with (output/'logs/stdout.log').open('xb') as log:
            child = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=args.timeout_s)
        process_info['exit_code'] = child.returncode
    except subprocess.TimeoutExpired:
        process_info.update(exit_code=124,error='Parent process timeout; bubblewrap die-with-parent terminates child')
    process_info['wall_seconds'] = time.monotonic()-started
    write_json(output/'process.json', process_info)
    if process_info['exit_code'] != 0:
        write_json(output/'status.json', {'state':'failed','exit_code':process_info['exit_code']})
    seal_rollout(output)
    print(json.dumps(process_info), flush=True)
    sys.exit(0 if process_info['exit_code'] == 0 else 1)
