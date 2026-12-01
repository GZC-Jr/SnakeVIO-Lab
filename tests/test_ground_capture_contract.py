"""Contract regression fixtures are offline checks, never real acquisitions."""
from copy import deepcopy
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from snake_vio.common.io import CODE, load_sequence, load_yaml
from snake_vio.recording.capture_contract import (
    GROUND_CAPTURE_CONTRACT, apply_capture_options, contract_sha256,
    is_ground_capture, validate_ground_contract,
)
from snake_vio.recording.capture_cli import apply_runtime_override, main
from snake_vio.recording.schedule import Schedule
from snake_vio.datasets.ground_validation import validate_physics_acceleration
from test_capture_entrypoints import capture_harness


def recipe():
    return load_sequence(CODE/'configs/sequences/USDV2_ground_formal.yaml')


def adapted_recipe():
    pytest.importorskip('pxr')
    from snake_vio.simulation.usd_gait_adapter import adapt_ground_gait
    return adapt_ground_gait(recipe())[0]


@pytest.mark.parametrize('stage,duration', [('smoke', 14), ('formal', 60), ('repeat', 60)])
def test_v2_stages_preserve_model_motion_and_full_motion_gates(stage, duration):
    config = adapted_recipe()
    original = contract_sha256(config)
    apply_capture_options(config, mode='collect', capture_stage=stage)
    validate_ground_contract(config)
    assert config['duration_s'] == duration
    assert contract_sha256(config) == original
    schedule = Schedule(config['simulation']['physics_hz'], {'camera': 30, 'imu': 200, 'joint': 100, 'gt': 200}, duration)
    assert {key: schedule.count(key) for key in schedule.periods} == {
        'camera': duration*30, 'imu': duration*200, 'joint': duration*100, 'gt': duration*200}


@pytest.mark.parametrize('stage,duration', [('smoke', 10), ('formal', 59), ('formal', 61), ('repeat', 10), ('repeat', 59)])
def test_v2_cannot_shorten_full_formal_or_repeat(stage, duration):
    with pytest.raises(ValueError, match='exactly 14 s smoke or 60 s formal/repeat'):
        apply_capture_options(recipe(), mode='collect', capture_stage=stage, duration_s=duration)


def test_diagnostic_cannot_be_promoted_by_sequence_stage_or_freeze_flags():
    config = load_sequence(CODE/'configs/sequences/pitch_advance.yaml')
    config.update(sequence_id='USDV2_GROUND', capture_stage='formal', duration_s=60, freeze_eligible=True)
    assert not is_ground_capture(config)
    with pytest.raises(ValueError, match='explicit'):
        validate_ground_contract(config, require_adapted=False)
    config['capture_contract_id'] = GROUND_CAPTURE_CONTRACT
    with pytest.raises(ValueError, match='native RGB/IMU'):
        validate_ground_contract(config, require_adapted=False)


@pytest.mark.parametrize('change', ['sensor_mode', 'disabled_sensor', 'old_head', 'old_joints', 'carrier', 'rate'])
def test_model_and_sensor_contract_fails_closed(change):
    config = adapted_recipe()
    if change == 'sensor_mode': config['simulation']['deterministic_mode'] = 'run_to_run'
    elif change == 'disabled_sensor': config['simulation']['solver']['disable_sensors'] = True
    elif change == 'old_head': config['robot']['head_relative'] = 'head_1_2'
    elif change == 'old_joints': config['robot']['expected_usd_revolute_names'] = ['joint_4']
    elif change == 'carrier': config['robot']['carrier'] = {'mechanism': 'slide'}
    else: config['sensors']['imu_hz'] = 100
    with pytest.raises(ValueError): validate_ground_contract(config)


def test_contract_binds_motion_acceptance_sensor_mode_and_runtime_source():
    original = recipe()
    for key, changed in [('locomotion_validation', {'max_heading_drift_deg': 999}),
                         ('record_sensors', False), ('runtime_inputs_sha256', {'source': 'changed'}),
                         ('command_schedule_validation', {'stop': {'max_com_speed_m_s': 999}})]:
        copy = deepcopy(original)
        copy[key] = changed
        assert contract_sha256(copy) != contract_sha256(original)


def test_collect_dispatches_to_native_ground_runtime_after_existing_usd_adapter(capture_harness):
    pytest.importorskip('pxr')
    h = capture_harness
    assert main(['--sequence', str(CODE/'configs/sequences/USDV2_ground_formal.yaml'),
                 '--capture-stage', 'smoke', '--previous-environment', str(h['environment']),
                 '--last-output-file', str(h['pointer'])]) == 0
    output = Path(h['pointer'].read_text().strip())
    config = load_yaml(output/'capture_config.yaml')
    requested = load_yaml(output/'capture_config.requested.yaml')
    assert config['duration_s'] == 14 and config['robot']['head_relative'] == 'base_link'
    assert requested['robot']['head_relative'] == 'head_1_2'
    assert config['gait_control'] == 'wave' and config['record_sensors'] is True
    assert 'snake_vio.simulation.newton_gait' in h['launches'][0]['command']
    assert h['launches'][0]['expected'] == 'captured'
    assert json.loads((output/'model_adaptation.json').read_text())['source_sha256'] == config['robot']['gait_model_adapter']['source_sha256']


@pytest.mark.parametrize('override', ['validation: {max_penetration_m: 99}', 'robot: {free_root: false}',
                                     'capture_stage: formal', 'motion: invalid', 'record_sensors: 1'])
def test_override_cannot_edit_model_gates_or_contract(tmp_path, monkeypatch, override):
    from snake_vio.recording import capture_cli
    monkeypatch.setattr(capture_cli, 'WORKSPACE', tmp_path)
    task = tmp_path/'scratch/task'
    task.mkdir(parents=True)
    path = task/'candidate.yaml'
    path.write_text(override)
    with pytest.raises(ValueError): apply_runtime_override(recipe(), path, task_root=task)


def test_override_is_bounded_to_current_task_and_keeps_exact_source(tmp_path, monkeypatch):
    from snake_vio.recording import capture_cli
    monkeypatch.setattr(capture_cli, 'WORKSPACE', tmp_path)
    task = tmp_path/'scratch/task'
    task.mkdir(parents=True)
    candidate = task/'candidate.yaml'
    candidate.write_text('motion:\n  gait:\n    yaw_steering:\n      angle_rad: -0.02\n')
    config = recipe()
    content = apply_runtime_override(config, candidate, task_root=task)
    assert config['motion']['gait']['yaw_steering']['angle_rad'] == -.02
    assert config['configuration_override']['sha256'] == hashlib.sha256(content).hexdigest()
    assert config['locomotion_validation'] == recipe()['locomotion_validation']
    outside = tmp_path/'scratch/other.yaml'
    outside.write_text(candidate.read_text())
    candidate.unlink()
    candidate.symlink_to(outside)
    with pytest.raises(ValueError, match='current scratch task'):
        apply_runtime_override(recipe(), candidate, task_root=task)


@pytest.fixture
def physics_trace(tmp_path):
    schedule = Schedule(1200, {'imu': 200}, .01)
    dt = 1/1200
    path = tmp_path/'imu0'
    path.mkdir()
    fields = ['timestamp_ns', 'physics_step']+[f'{kind}_{axis}'
        for kind in ('v_com_w', 'omega_w', 'a_com_w', 'alpha_w') for axis in 'xyz']
    rows = [[schedule.timestamp_ns(step), 2400+step, step*dt, 0, 0, 0, step*dt*2, 0, 1, 0, 0, 0, 2, 0]
            for step in range(schedule.steps+1)]
    def save():
        with (path/'physics_state.csv').open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(fields)
            writer.writerows(rows)
        with (path/'state.csv').open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(fields)
            writer.writerows([row for row in rows if int(row[1])-2400 in schedule.sample_steps('imu')])
    save()
    return tmp_path, rows, save, schedule, {'simulation_origin_physics_step': 2400, 'actual_physics_dt_s': dt}


def test_full_rate_check_includes_origin_and_every_completed_step(physics_trace):
    path, rows, save, schedule, meta = physics_trace
    errors, statistics = validate_physics_acceleration(path, meta, recipe(), schedule)
    assert not errors
    assert statistics['physics_acceleration_crosscheck']['count'] == schedule.steps+1
    rows.pop(3)
    save()
    assert 'missing/off-grid' in validate_physics_acceleration(path, meta, recipe(), schedule)[0][0]


def test_full_rate_check_detects_stale_export_not_hidden_by_200hz_sampling(physics_trace):
    path, rows, save, schedule, meta = physics_trace
    rows[5][2] += 1
    save()
    assert 'linear acceleration/velocity' in validate_physics_acceleration(path, meta, recipe(), schedule)[0][0]


@pytest.mark.parametrize('shift_one_step', [False, True])
def test_physics_impulse_matches_completed_step_and_rejects_one_step_phase_shift(physics_trace, shift_one_step):
    path, rows, save, schedule, meta = physics_trace
    for row in rows[5:]:
        row[2] += .1
    rows[6 if shift_one_step else 5][8] += .1/meta['actual_physics_dt_s']
    save()
    errors,_ = validate_physics_acceleration(path, meta, recipe(), schedule)
    assert any('linear acceleration/velocity' in error for error in errors) is shift_one_step


@pytest.mark.parametrize('when', ['before', 'during'])
def test_source_changes_reject_capture_without_relabeling_actual_child_exit(tmp_path, monkeypatch, when):
    from snake_vio.common.io import write_yaml
    from snake_vio.recording import capture_cli
    output=tmp_path/'offline_child'
    (output/'logs').mkdir(parents=True)
    write_yaml(output/'capture_config.yaml', {'capture_contract_id': GROUND_CAPTURE_CONTRACT,
               'runtime_inputs_sha256': {'src/runtime.py': 'original'}})
    (output/'status.json').write_text(json.dumps({'state':'starting'}))
    monkeypatch.setenv('SNAKE_NEWTON_GPU', '-1')
    monkeypatch.setenv('SNAKE_NEWTON_TASK_ROOT', str(tmp_path))
    observed=iter([{'src/runtime.py':'changed'}] if when=='before' else
                  [{'src/runtime.py':'original'}, {'src/runtime.py':'changed'}])
    monkeypatch.setattr(capture_cli, 'runtime_inputs', lambda _: next(observed))
    code='import json,pathlib,sys; pathlib.Path(sys.argv[1]).write_text(json.dumps({"state":"captured"}))'
    assert capture_cli._supervise([sys.executable,'-B','-c',code,str(output/'status.json')],
                                  output,5,'captured',newton=True)==1
    process=json.loads((output/'process.json').read_text())
    assert process['exit_code'] == (None if when=='before' else 0)
    assert json.loads((output/'status.json').read_text())['state']=='failed'
    verification=json.loads((output/'runtime_inputs_validation.json').read_text())
    assert verification['passed'] is False
    assert (output/'payload_manifest.json').is_file()


@pytest.mark.parametrize('ground,schema,passed,duplicate', [(True,4,True,False), (True,2,False,False),
    (False,2,True,False), (False,4,False,False), (True,4,False,True)])
def test_full_validation_path_dispatches_explicit_schema_without_changing_legacy(tmp_path, monkeypatch, ground, schema, passed, duplicate):
    """Tiny in-memory fixture exercises generic validation, not simulated data."""
    from PIL import Image
    from snake_vio.datasets import validation, newton_validation
    pose_fields=['timestamp_ns','px','py','pz','qx','qy','qz','qw']
    pose=dict(zip(pose_fields, ['1000000000','0','0','0','0','0','0','1']))
    right=dict(pose,px='.05')
    frame={'timestamp_ns':'1000000000','filename':'data/offline.png','rendering_frame':'1','rendering_time_s':'3'}
    channels={}
    for eye in ('cam0','cam1'):
        (tmp_path/eye/'data').mkdir(parents=True)
        Image.fromarray(np.array([[[0,0,0],[255,255,255]],[[255,255,255],[0,0,0]]],dtype=np.uint8)).save(tmp_path/eye/'data/offline.png')
        channels[f'{eye}/data.csv']=list(frame),[frame.copy()]
    imu={'timestamp_ns':'1000000000',**{key:'0' for key in ('wx','wy','wz','fx','fy','fz')}}
    raw={'timestamp_ns':'1000000000','sensor_time_s':'3','physics_step':'3','native_refresh_id':'1','solver_time_s':'3',
         **{key:'0' for key in ('wx','wy','wz','ax','ay','az')}}
    channels['imu0/data.csv']=list(imu),[imu]
    channels['imu0/raw.csv']=list(raw),[raw]
    joint={'timestamp_ns':'1000000000','j:position_rad':'0','j:velocity_rad_s':'0'}
    target={'timestamp_ns':'1000000000','j:target_rad':'0'}
    channels['encoder/data.csv']=list(joint),[joint]
    channels['encoder/target.csv']=list(target),[target]
    for name,row in (('camera',pose),('camera1',right),('imu',pose)):
        channels[f'groundtruth/{name}_pose.csv']=pose_fields,[row]
    channels['groundtruth/body_poses.csv']=['timestamp_ns','body',*pose_fields[1:]],[dict(pose,body='/Head')]
    channels['groundtruth/image_poses.csv']=['timestamp_ns','camera','rendering_frame',*pose_fields[1:]], [
        dict(pose,camera='cam0',rendering_frame='1'),dict(right,camera='cam1',rendering_frame='1')]
    monkeypatch.setattr(validation,'csv_rows',lambda path: channels[str(Path(path).relative_to(tmp_path))])
    identity=np.eye(4).tolist()
    shift=np.eye(4);shift[0,3]=.05
    config={'sequence_id':'offline_dispatch_fixture','duration_s':1,'robot':{'expected_usd_revolute_names':['j'],'prim_path':'','head_relative':'Head'},
        'simulation':{'physics_hz':1,'joint_hz':1,'gt_hz':1},'sensors':{'camera_hz':1,'imu_hz':1,'resolution':[2,2],'baseline_m':.05},
        'motion':{'mode':'offline_fixture'}, 'validation':{'timestamp_tolerance_ns':1,'min_image_std':1,'sensor_time_tolerance_s':1e-6,
            'quaternion_norm_tolerance':1e-5,'extrinsic_tolerance_m':1e-5,'extrinsic_rotation_tolerance_rad':1e-5}}
    if ground: config['capture_contract_id']=GROUND_CAPTURE_CONTRACT
    meta={'schema_version':schema,'backend':'isaaclab3_newton','sequence_id':config['sequence_id'],'duration_s':1,'real_simulation':True,
        'capture_completed':True,'timestamp_unit':'ns','quaternion_order':'xyzw','synthetic_calibration':True,'physics_hz':1,
        'requested_hz':{'camera':1,'imu':1,'joint':1,'gt':1},'actual_physics_dt_s':1,'sample_phase_steps':{},
        'actual_simulation_duration_s':1,'dof_names':['j'],'body_paths':['/Head'],'authored_body_paths':['/Head'],'simulation_origin_s':2}
    calibration={'synthetic':True,'mounts':{'T_head_cam0_optical':identity,'T_head_cam1_optical':shift.tolist()},
        'T_cam0_cam1':shift.tolist(),'baseline_m':.05,'K_cam0':np.eye(3).tolist(),'K_cam1':np.eye(3).tolist()}
    values={'metadata.yaml':meta,'capture_config.yaml':config,'stereo.yaml':calibration,
            'imu.yaml':{'synthetic':True,'read_gravity':True,'output':'specific_force','T_head_imu0':identity}}
    monkeypatch.setattr(validation,'load_yaml',lambda path: values[Path(path).name])
    (tmp_path/'provenance').mkdir()
    (tmp_path/'provenance/source_manifest.json').write_text(json.dumps({'git_commit':'0'*40,'source_sha256':{}}))
    if duplicate:
        config['duration_s']=meta['duration_s']=meta['actual_simulation_duration_s']=2
        for _,rows in channels.values():
            additional=[]
            for row in rows:
                copy=dict(row,timestamp_ns='2000000000')
                for key,value in (('rendering_frame','2'),('rendering_time_s','4'),('sensor_time_s','4'),('physics_step','4')):
                    if key in copy:copy[key]=value
                additional.append(copy)
            rows.extend(additional)
        for eye in ('cam0','cam1'):
            (tmp_path/eye/'data/unindexed.png').write_bytes((tmp_path/eye/'data/offline.png').read_bytes())
        meta['payload_checksums_required']=True
        # Re-seal the internally inconsistent fixture: hashes alone cannot detect stale RGB indexing.
        hashes={str(file.relative_to(tmp_path)):hashlib.sha256(file.read_bytes()).hexdigest()
                for file in tmp_path.rglob('*') if file.is_file()}
        (tmp_path/'payload_manifest.json').write_text(json.dumps({'sha256':hashes}))
    calls=[]
    monkeypatch.setattr(newton_validation,'validate_newton_evidence',lambda path,meta,config: (calls.append(meta['schema_version']) or [],{}))
    result=validation.validate_sequence(tmp_path)
    assert calls==[schema]
    assert result['passed'] is passed, result['errors']
    assert any('format version' in error for error in result['errors']) is (schema != (4 if ground else 2))
    if duplicate:
        assert any('duplicate image filename/reference' in error for error in result['errors'])
        assert any('indexed/actual PNG file sets differ' in error for error in result['errors'])
        assert not any('count' in error or 'stale render' in error or 'SHA-256' in error for error in result['errors'])
