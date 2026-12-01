"""S03 acceptance must distinguish measured waves, branch ancestry and sealed evidence."""
import copy
import csv
import json
import os
from pathlib import Path
import shutil
import numpy as np
import pytest
from snake_vio.common.io import CODE, WORKSPACE, load_sequence, load_yaml, rollout_path
from snake_vio.motion.targets import target_state, envelope_state
from snake_vio.motion.topology import audit_wave_topology, check_wave_mapping
from snake_vio.datasets.s03_validation import analyze_waves, validate_s03
from snake_vio.recording.capture_contract import capture_contract, contract_sha256, runtime_inputs, validate_stage
from snake_vio.recording.schedule import Schedule


def recipe():
    config = load_sequence(CODE/'configs/sequences/S03_newton_formal.yaml')
    config.update(capture_stage='smoke', duration_s=10)
    return config


def waveform():
    c=recipe();m=c['motion'];t=np.linspace(3,7,401)
    actual={}
    for g in m['wave_groups'].values():
        for e in g['joints']:
            actual[e['joint']]=e['direction_sign']*g['amplitude_rad']*np.sin(2*np.pi*g['frequency_hz']*(t-1)+
                g['phase_offset_rad']-e['topology_position']*g['phase_step_rad_per_segment'])
    return c,t,actual


def test_analytic_envelope_and_wave_derivatives():
    c=recipe();m=c['motion'];names=[m['slide']['joint']]+[e['joint'] for e in m['excitation']]+[e['joint'] for g in m['wave_groups'].values() for e in g['joints']]
    limits={n:(-.5,.7) for n in names}
    for duration in (10,60):
        for t in np.linspace(.1,duration-.1,151):
            h=1e-5;q,v,a=target_state(m,names,t,limits,duration)
            qm,vm,_=target_state(m,names,t-h,limits,duration);qp,vp,_=target_state(m,names,t+h,limits,duration)
            assert np.max(np.abs((qp-qm)/(2*h)-v))<1e-8
            assert np.max(np.abs((vp-vm)/(2*h)-a))<1e-8
        for t in (0.,1.,duration-1.,duration):
            e,ed,edd=envelope_state(t,duration,1.,2.)
            assert (e,ed,edd)==(0.,0.,0.)


def test_wave_amplitude_and_spatial_propagation_estimator():
    c,t,q=waveform();errors,stats=analyze_waves(t,q,c['motion'],c['validation'])
    assert not errors
    assert [g['active_count'] for g in stats.values()]==[7,6]
    for g in stats.values():
        assert g['adjacent_measured_phase_step_rad']==pytest.approx([-np.pi/3]*(g['active_count']-1))


@pytest.mark.parametrize('failure',['in_phase','missing_drive','small_amplitude','targets_only'])
def test_targets_cannot_hide_failed_actual_waves(failure):
    c,t,q=waveform()
    for g in c['motion']['wave_groups'].values():
        if failure=='in_phase':
            for e in g['joints']:
                q[e['joint']]=e['direction_sign']*g['amplitude_rad']*np.sin(2*np.pi*.25*(t-1))
        elif failure=='missing_drive':q[g['joints'][1]['joint']]*=0
        elif failure=='small_amplitude':
            for e in g['joints']:q[e['joint']]*=.5
        else:
            for e in g['joints']:q[e['joint']]*=0
    errors,_=analyze_waves(t,q,c['motion'],c['validation'])
    assert errors
    assert any('actual' in e or 'propagation' in e for e in errors)


def test_omitted_group_cannot_hide_missing_actuation():
    c,t,q=waveform();del c['motion']['wave_groups']['yaw']
    errors,_=analyze_waves(t,q,c['motion'],c['validation'])
    assert 'S03 missing an audited Pitch/Yaw trunk group' in errors


def test_diagnostic_cannot_be_promoted_by_stage_and_duration():
    c=recipe()
    c.update(capture_stage='integration', duration_s=3)
    c['motion'].update(diagnostic=True, recipe_id='test_diagnostic')
    validate_stage(c)
    for stage,duration in [('smoke',10),('formal',60),('repeat',10)]:
        d=copy.deepcopy(c);d.update(capture_stage=stage,duration_s=duration)
        with pytest.raises(ValueError,match='diagnostic'):validate_stage(d)


def test_content_contract_binds_models_motion_calibration_thresholds_and_dirty_sources(tmp_path):
    c=recipe();f=load_sequence(CODE/'configs/sequences/S03_newton_formal.yaml')
    assert contract_sha256(c)==contract_sha256(f)
    for category in ('robot','motion','sensors','validation'):
        changed=copy.deepcopy(c);changed[category]['test_change']=True
        assert contract_sha256(c)!=contract_sha256(changed)
    for name in ('src/drive.py','assets/robot.usd','scripts/run_capture.py','scripts/export_dataset.py'):
        p=tmp_path/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('initial')
    c['runtime_inputs_sha256']=runtime_inputs(tmp_path);before=contract_sha256(c)
    for name in ('src/drive.py','assets/robot.usd'):
        p=tmp_path/name;p.write_text('modified')
        c['runtime_inputs_sha256']=runtime_inputs(tmp_path)
        assert before!=contract_sha256(c)


@pytest.fixture(scope='module')
def real_s03(tmp_path_factory):
    value=os.environ.get('SNAKE_REAL_S03_TEST_ROLLOUT')
    if not value:pytest.skip('Requires a real passing S03 smoke')
    p=rollout_path(value)
    dest=tmp_path_factory.mktemp('real_s03')/'sequence';shutil.copytree(p,dest)
    return dest


def real_check(p):
    m=load_yaml(p/'metadata.yaml');c=load_yaml(p/'capture_config.yaml');model=json.loads((p/'newton_model.json').read_text())
    schedule=Schedule(c['simulation']['physics_hz'],m['requested_hz'],c['duration_s'],physics_dt_s=m['actual_physics_dt_s'])
    return validate_s03(p,m,c,model,schedule)


def test_real_topology_signs_and_head_sibling_branch(real_s03):
    c=load_yaml(real_s03/'capture_config.yaml');model=json.loads((real_s03/'newton_model.json').read_text())
    a=audit_wave_topology(model,c['robot']);check_wave_mapping(c['motion'],a)
    assert [e['direction_sign'] for e in a['groups']['pitch']]==[-1]*6+[1]
    assert 'joint_1_2' not in [e['joint'] for e in a['groups']['yaw']]
    assert a['sensor_affecting_dofs']==['synthetic_slide_y','synthetic_pitch_y','joint_1_2']
    wrong=copy.deepcopy(c['robot']);wrong['head_relative']='head_1_1'
    with pytest.raises(ValueError,match='ancestry'):
        check_wave_mapping(c['motion'],audit_wave_topology(model,wrong))
    bad=copy.deepcopy(c['motion']);bad['wave_groups']['pitch']['joints'][0]['direction_sign']=1
    with pytest.raises(ValueError,match='mapping'):check_wave_mapping(bad,a)


def test_real_measured_wave_and_head_evidence_passes(real_s03):
    errors,stats=real_check(real_s03)
    assert not errors
    assert stats['s03_wave_groups']['pitch']['active_count']>=3
    assert stats['s03_wave_groups']['yaw']['active_count']>=3
    assert min(stats['s03_head_pitch_span_rad'],stats['s03_head_yaw_span_rad'])>=.04


def test_real_actual_amplitude_failure_is_not_hidden_by_targets(real_s03):
    p=real_s03/'encoder/data.csv';original=p.read_bytes()
    with p.open(newline='') as f:r=csv.DictReader(f);fields=r.fieldnames;data=list(r)
    for row in data:row['joint_14:position_rad']='0'
    try:
        with p.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(data)
        errors,_=real_check(real_s03)
        assert 'S03 actual wave amplitude ratio failed: joint_14' in errors
    finally:p.write_bytes(original)


def test_real_stale_image_and_wrong_source_step_are_rejected(real_s03):
    from snake_vio.datasets.newton_validation import validate_newton_evidence
    p=real_s03/'sampling/camera_trace.csv';original=p.read_bytes()
    with p.open(newline='') as f:r=csv.DictReader(f);fields=r.fieldnames;data=list(r)
    data[0]['physics_step']=str(int(data[0]['physics_step'])-1);data[0]['sdk_frame']='0'
    try:
        with p.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(data)
        errors,_=validate_newton_evidence(real_s03,load_yaml(real_s03/'metadata.yaml'),load_yaml(real_s03/'capture_config.yaml'))
        assert 'cam0: render state steps differ' in errors
        assert 'cam0: render trace/frame association differs' in errors
    finally:p.write_bytes(original)


def test_real_s02_relabel_cannot_become_s03(tmp_path):
    from snake_vio.datasets.newton_validation import validate_newton_evidence
    value=os.environ.get('SNAKE_REAL_S02_TEST_ROLLOUT')
    if not value:pytest.skip('Requires real S02')
    p=tmp_path/'s02_relabel';shutil.copytree(value,p)
    c=load_yaml(p/'capture_config.yaml');m=load_yaml(p/'metadata.yaml')
    c.update(sequence_id='S03',capture_stage='smoke');m.update(sequence_id='S03',capture_stage='smoke')
    with pytest.raises(ValueError,match='diagnostic'):validate_newton_evidence(p,m,c)


def test_real_sealed_payload_detects_extra_content_and_missing_file(real_s03):
    from snake_vio.datasets.validation import validate_sequence
    extra=real_s03/'unexpected.txt';extra.write_text('corrupt extra payload')
    p=real_s03/'calibration/stereo.yaml';original=p.read_bytes();p.unlink()
    try:
        result=validate_sequence(real_s03)
        assert not result['passed']
        assert 'Raw payload file list differs from sealed manifest' in result['errors']
        assert any('FileNotFoundError' in e for e in result['errors'])
    finally:p.write_bytes(original);extra.unlink()


@pytest.fixture(scope='module')
def frozen_s03():
    value=os.environ.get('SNAKE_REAL_S03_DATASET')
    if not value:pytest.skip('Requires an exported real S03 dataset')
    p=Path(value).resolve();assert p.is_relative_to(WORKSPACE/'data/datasets')
    return p


def test_real_s03_export_and_full_repeat_independent_read(frozen_s03,tmp_path):
    import subprocess,sys,time
    from datetime import datetime,timezone
    manifest=load_yaml(frozen_s03/'dataset_manifest.yaml')
    assert manifest['sequences']==['S03'] and set(manifest['repeat_sequences'])=={'S03'}
    repeat=frozen_s03/manifest['repeat_sequences']['S03']
    assert (repeat/'groundtruth/body_poses.csv').is_file()
    assert (repeat/'imu0/native_coordinates.csv').is_file()
    assert load_yaml(repeat/'metadata.yaml')['sequence_id']=='S03'
    target=os.environ.get('SNAKE_S03_INDEPENDENT_REPORT')
    report=Path(target) if target else tmp_path/'independent_read.json'
    command=[sys.executable,'-B',str(CODE/'src/snake_vio/datasets/archive_reader.py'),str(frozen_s03),'--report',str(report)]
    start=time.monotonic();started=datetime.now(timezone.utc).isoformat()
    child=subprocess.run(command,env=dict(os.environ,PYTHONPATH='',CUDA_VISIBLE_DEVICES='-1'),capture_output=True,text=True,timeout=900)
    process={'command':command,'started_utc':started,'finished_utc':datetime.now(timezone.utc).isoformat(),
        'exit_code':child.returncode,'wall_seconds':time.monotonic()-start,'stdout':child.stdout,'stderr':child.stderr}
    process_report=report.with_name(report.stem+'_process.json')
    with process_report.open('x') as f:json.dump(process,f,indent=2)
    assert child.returncode==0,process
    result=json.loads(report.read_text())
    assert result['passed'] and result['sdk_modules_loaded']==[] and result['all_project_modules_from_frozen_archive']
    assert set(result['dataset_validation']['repeat_sequences'])=={'S03'}


def test_real_s03_archive_corruption_metadata_and_missing_repeat_fail(frozen_s03,tmp_path):
    from snake_vio.datasets.validation import validate_dataset
    import yaml
    p=tmp_path/'corrupt_archive';shutil.copytree(frozen_s03,p)
    manifest=load_yaml(p/'dataset_manifest.yaml');formal=p/'sequences/S03'
    image=next((formal/'cam0/data').glob('*.png'));image.write_bytes(b'corrupted image')
    metadata=formal/'metadata.yaml';m=load_yaml(metadata);m['sequence_id']='S02';metadata.write_text(yaml.safe_dump(m))
    repeat=p/manifest['repeat_sequences']['S03'];(repeat/'imu0/raw.csv').unlink()
    result=validate_dataset(p)
    assert not result['passed']
    assert any('SHA-256 mismatch:' in e for e in result['errors'])
    assert any('Missing/escaping manifest file:' in e for e in result['errors'])
    assert 'Sequence directory/metadata mismatch: S03' in result['errors']
    assert 'Independent repeat S03 failed validation' in result['errors']
