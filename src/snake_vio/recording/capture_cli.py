"""One data-capture supervisor for Newton and the retained Isaac Sim backend."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from snake_vio.common.io import CODE, WORKSPACE, inside, load_sequence, load_yaml, new_output, rollout_path, write_json, write_yaml
from snake_vio.datasets.validation import validate_sequence
from snake_vio.recording.capture_contract import apply_capture_options, contract_sha256, runtime_inputs, validate_stage
from snake_vio.recording.provenance import snapshot, seal_rollout


def previous_valid(path, minimum, config=None, required_stage=None):
    if path is None:
        raise ValueError('A previous passing rollout is required for this stage')
    path=rollout_path(path)
    result=validate_sequence(path)
    if not result['passed'] or result['duration_s']<minimum:
        raise ValueError(f'Previous rollout must pass and contain at least {minimum} seconds: {result["errors"][:5]}')
    previous=load_yaml(path/'capture_config.yaml')
    if required_stage and (previous.get('capture_stage')!=required_stage or previous['sequence_id']!=config['sequence_id']):
        raise ValueError('Previous rollout has the wrong sequence or capture stage')
    if config is not None and contract_sha256(previous)!=contract_sha256(config):
        raise ValueError('Previous smoke model/sensors/motion/thresholds/runtime sources/assets differ from this capture')


def _newton_preconditions(args,config,parser):
    for name in ('SNAKE_NEWTON_TASK_ROOT','SNAKE_NEWTON_PYTHON','SNAKE_NEWTON_GPU'):
        if not os.environ.get(name):parser.error(f'Set {name} explicitly')
    if args.last_output_file is None:parser.error('--last-output-file is required for Newton capture')
    inside(args.last_output_file,inside(os.environ['SNAKE_NEWTON_TASK_ROOT'],WORKSPACE/'scratch'))
    if args.mode=='render-smoke':parser.error('Newton uses --mode environment for the renderer/physics check')
    if args.mode=='environment':return
    if args.previous_environment is None:parser.error('--previous-environment is required')
    previous=rollout_path(args.previous_environment)
    if json.loads((previous/'isaaclab_result.json').read_text()).get('status')!='PASS' or json.loads((previous/'process.json').read_text()).get('exit_code')!=0:
        parser.error('Environment smoke must complete successfully')
    if args.mode == 'gait-check':
        if (not config['robot'].get('free_root') or config['robot'].get('carrier')
                or config['motion']['mode'] != 'joint_traveling_wave'
                or config.get('capture_stage') != 'gait_diagnostic'):
            parser.error('gait-check requires a free-root travelling-wave diagnostic recipe')
        config['gait_control'] = args.gait_control
        config['preconditions'] = {'environment_rollout': str(previous)}
        return
    if config['motion']['mode'] == 'joint_traveling_wave':
        parser.error('Use --mode gait-check for ground-gait diagnostics; these are not frozen S03 captures')
    validate_stage(config)
    if config['sequence_id']=='S03':
        config['runtime_inputs_sha256']=runtime_inputs(CODE)
        if config['capture_stage'] in ('formal','repeat'):previous_valid(args.previous_smoke,10,config,'smoke')
        if config['capture_stage']=='repeat':previous_valid(args.previous_formal,60,config,'formal')
    elif config['duration_s']>=60:
        previous_valid(args.previous_smoke,10,config if config['sequence_id']=='S02' else None)
    if config['motion']['mode']!='position_drive' and config['sequence_id'] not in ('S02','S03'):
        previous_valid(args.previous_formal,60)
    config['preconditions']={'environment_rollout':str(previous),
        'smoke_rollout':str(args.previous_smoke.resolve()) if args.previous_smoke else None,
        'formal_rollout':str(args.previous_formal.resolve()) if args.previous_formal else None,
        'capture_contract_sha256':contract_sha256(config)}


def _isaac_preconditions(args,config,parser):
    if not args.accept_eula:parser.error('Pass --accept-eula only after accepting NVIDIA\'s EULA')
    if args.mode=='environment':parser.error('Isaac Sim uses --mode render-smoke')
    if args.mode=='collect':
        if args.previous_render is None:parser.error('Collection requires a successful --previous-render rollout')
        previous=rollout_path(args.previous_render)
        if json.loads((previous/'status.json').read_text()).get('state')!='render_verified' or json.loads((previous/'process.json').read_text()).get('returncode')!=0:
            parser.error('Previous single-camera rendering did not pass')
        if config['duration_s']>10:
            if args.previous_smoke is None:parser.error('Captures longer than 10s require --previous-smoke')
            previous_valid(args.previous_smoke,10)
        if config['purpose']=='joint_motion_validation':previous_valid(args.previous_formal,60)
    if not os.environ.get('SNAKE_TASK_ROOT'):parser.error('Set SNAKE_TASK_ROOT explicitly')
    if args.last_output_file:
        inside(args.last_output_file,inside(os.environ['SNAKE_TASK_ROOT'],WORKSPACE/'scratch'))


def _supervise(command,output,timeout_s,expected_state,*,newton,environment=None):
    """Keep actual child exit status separate from the supervisor's state verdict."""
    started=time.monotonic()
    info={'command':command,'started_utc':datetime.now(timezone.utc).isoformat(),'supervisor_pid':os.getpid(),'timed_out':False}
    if newton:info.update(gpu_selection=os.environ['SNAKE_NEWTON_GPU'],task_root=os.environ['SNAKE_NEWTON_TASK_ROOT'])
    with (output/'logs/stdout.log' if newton else output/'stdout.log').open('xb') as log:
        with subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=environment,start_new_session=True) as child:
            info['child_pid']=child.pid
            try:returncode=child.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                info['timed_out']=True
                os.killpg(child.pid,signal.SIGTERM)
                try:child.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid,signal.SIGKILL);child.wait()
                returncode=child.returncode
    elapsed=time.monotonic()-started
    info.update(exit_code=124 if info['timed_out'] else returncode,returncode=returncode,
        wall_seconds=elapsed,wall_duration_s=elapsed,finished_utc=datetime.now(timezone.utc).isoformat())
    write_json(output/'process.json',info)
    status=json.loads((output/'status.json').read_text())
    failed=info['exit_code']!=0 or status.get('state')!=expected_state
    if failed:
        status.update(state='failed',exit_code=info['exit_code'],timed_out=info['timed_out'])
        write_json(output/'status.json',status)
    if newton:seal_rollout(output)
    print(json.dumps(info),flush=True)
    return 1 if failed else 0


def main(argv=None):
    parser=argparse.ArgumentParser(description='Generate real stereo/IMU/encoder/GT rollouts; Newton is the default backend.')
    parser.add_argument('--backend',choices=['auto','newton','isaacsim45'],default='auto')
    parser.add_argument('--mode',choices=['environment','render-smoke','collect','gait-check'],default='collect')
    parser.add_argument('--gait-control',choices=['wave','hold'],default='wave',
        help='gait-check: compare the driven wave with a neutral-joint contact baseline')
    parser.add_argument('--sequence',type=Path)
    parser.add_argument('--capture-stage',choices=['smoke','formal','repeat'],
        help='collect: reuse the formal recipe with a default duration of 10/60/10 seconds')
    parser.add_argument('--duration-s',type=float)
    parser.add_argument('--physics-hz',type=int,
        help='gait-check only: positive integer physics rate for a timestep comparison')
    for name in ('environment','render','smoke','formal'):parser.add_argument('--previous-'+name,type=Path)
    parser.add_argument('--last-output-file',type=Path)
    parser.add_argument('--output-root',type=Path,default=WORKSPACE/'outputs/rollouts')
    parser.add_argument('--timeout-s',type=int)
    parser.add_argument('--gpu',type=int,help='Isaac Sim GPU index; Newton uses SNAKE_NEWTON_GPU')
    parser.add_argument('--accept-eula',action='store_true')
    args=parser.parse_args(argv)
    sequence=args.sequence or CODE/('configs/sequences/S01_formal.yaml' if args.backend=='isaacsim45' else 'configs/sequences/S01_newton_formal.yaml')
    config=load_sequence(sequence)
    backend='newton' if config['simulation'].get('physics')=='newton_mjwarp' else 'isaacsim45'
    if args.backend!='auto' and args.backend!=backend:parser.error('Requested backend differs from the sequence simulation configuration')
    try:
        apply_capture_options(config,mode=args.mode,capture_stage=args.capture_stage,
                              duration_s=args.duration_s,physics_hz=args.physics_hz)
    except ValueError as error:
        parser.error(str(error))
    newton=backend=='newton'
    if args.mode == 'gait-check' and not newton:
        parser.error('gait-check requires the Newton backend')
    if newton:
        if args.gpu is not None:parser.error('Select Newton GPU with SNAKE_NEWTON_GPU before activating the environment')
        _newton_preconditions(args,config,parser)
        if args.mode=='environment':config=None
    else:
        _isaac_preconditions(args,config,parser)
        if args.gpu is not None:config['simulation']['gpu_index']=args.gpu
    label='newton_environment' if args.mode=='environment' else 'render_smoke' if args.mode=='render-smoke' else config['sequence_id']+('_newton' if newton else '')
    output=new_output(label,args.output_root)
    if newton:(output/'logs').mkdir()
    source=snapshot(output,config if newton else None)
    if config is not None:write_yaml(output/'capture_config.yaml',config)
    if args.last_output_file:
        pointer=inside(args.last_output_file);pointer.parent.mkdir(parents=True,exist_ok=True);pointer.write_text(str(output)+'\n')
    write_json(output/'status.json',{'state':'starting','mode':args.mode})
    print(output,flush=True)
    if newton:
        module=('snake_vio.simulation.newton_environment' if args.mode=='environment' else
                'snake_vio.simulation.newton_gait' if args.mode=='gait-check' else 'snake_vio.recording.newton_capture')
        command=['bash',str(CODE/'environments/isaac_sim/run_newton.sh'),str(output),'-m',module,'--output',str(output)]
        expected='environment_passed' if args.mode=='environment' else 'gait_checked' if args.mode=='gait-check' else 'captured';environment=None
    else:
        write_json(output/'launch.json',{'argv':list(argv) if argv is not None else sys.argv[1:],'git_commit':source['git_commit'],'explicit_eula_flag':True,'wall_timeout_s':args.timeout_s or 900})
        command=['bash',str(CODE/'environments/isaac_sim/run.sh'),'-m','snake_vio.recording.capture','--mode',args.mode,
            '--output',str(output),'--sequence',str(inside(sequence,CODE)),'--gpu',str(args.gpu if args.gpu is not None else config['simulation'].get('gpu_index',7))]
        if args.duration_s is not None:command+=['--duration-s',str(args.duration_s)]
        if args.capture_stage is not None:command+=['--capture-stage',args.capture_stage]
        environment=dict(os.environ,OMNI_KIT_ACCEPT_EULA='YES',SNAKE_RUN_CWD=os.environ['SNAKE_TASK_ROOT'])
        expected='render_verified' if args.mode=='render-smoke' else 'captured'
    return _supervise(command,output,args.timeout_s or (2400 if newton else 900),expected,newton=newton,environment=environment)
