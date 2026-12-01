"""Trajectory calculus, mixed units, restart identity and real corruption gates."""
import copy
import json
import os
from pathlib import Path
import shutil
import numpy as np
import pytest
from snake_vio.common.io import CODE, load_sequence
from snake_vio.motion.targets import slide_target, targets
from snake_vio.recording.capture_contract import contract_sha256
from snake_vio.simulation.newton_coordinates import scalar_mapping
from snake_vio.common.io import load_yaml
from snake_vio.datasets.newton_validation import validate_newton_evidence


def test_slide_position_velocity_acceleration_are_consistent():
    spec={'rest_s':1.,'ramp_s':2.,'speed_m_s':.01}
    for duration,displacement in [(10,.06),(60,.56)]:
        assert slide_target(spec,0,duration)==(0.,0.,0.)
        assert slide_target(spec,duration,duration)==pytest.approx((displacement,0.,0.))
        for t in np.linspace(.1,duration-.1,301):
            h=1e-4
            q,v,a=slide_target(spec,t,duration)
            qm,vm,_=slide_target(spec,t-h,duration)
            qp,vp,_=slide_target(spec,t+h,duration)
            assert (qp-qm)/(2*h)==pytest.approx(v,abs=1e-9)
            assert (vp-vm)/(2*h)==pytest.approx(a,abs=1e-9)
    with pytest.raises(ValueError): slide_target(spec,1,3)


def test_multiple_joint_phases_and_zero_boundary_excitation():
    cfg=load_sequence(CODE/'configs/sequences/S02_newton_formal.yaml')['motion']
    names=['synthetic_slide_y','synthetic_pitch_y','joint_1_2']
    limits={n:(-.1,.7) for n in names}
    assert targets(cfg,names,0,limits,10)==pytest.approx([0,0,0])
    assert targets(cfg,names,10,limits,10)==pytest.approx([.06,0,0])
    middle=targets(cfg,names,4,limits,10)
    assert middle[1]!=middle[2] and np.all(np.abs(middle[1:])>0)
    with pytest.raises(ValueError): targets(cfg,names,4,{n:(0,0) for n in names},10)


def test_mixed_scalar_mapping_preserves_meters_and_actual_order():
    info={'public_dof_names':['slide','yaw'],'dof_specifications':[
        {'name':'slide','native_joint_index':1,'kind':'prismatic','position_unit':'m'},
        {'name':'yaw','native_joint_index':2,'kind':'revolute','position_unit':'rad'}],
        'joint_dof_start':[0,0,1]}
    m=scalar_mapping(info,[[1,0]],[-1,1,0],(1,2),(1,2))
    assert m['public_to_mjc_dof']==[1,0] and m['public_to_mjc_qpos']==[1,0]
    assert [s['position_unit'] for s in m['dof_specifications']]==['m','rad']
    with pytest.raises(ValueError): scalar_mapping(info,[[1,1]],[-1,1,0],(1,2),(1,2))
    with pytest.raises(ValueError): scalar_mapping(info,[[1,0]],[-1,1,0],(1,3),(1,2))


def test_restart_contract_allows_duration_but_rejects_changed_motion_and_thresholds():
    a=load_sequence(CODE/'configs/sequences/S02_newton_formal.yaml')
    a['duration_s']=10
    b=load_sequence(CODE/'configs/sequences/S02_newton_formal.yaml')
    assert contract_sha256(a)==contract_sha256(b)
    for path in [('motion','slide','speed_m_s'),('validation','max_force_pose_fd_rmse_m_s2')]:
        changed=copy.deepcopy(b)
        d=changed
        for key in path[:-1]: d=d[key]
        d[path[-1]]*=2
        assert contract_sha256(changed)!=contract_sha256(a)


@pytest.fixture(scope='module')
def s02_copy(tmp_path_factory):
    value=os.environ.get('SNAKE_REAL_S02_TEST_ROLLOUT')
    if not value:
        pytest.skip('Requires a real S02 passing rollout')
    from snake_vio.common.io import rollout_path
    source=rollout_path(value)
    dest=tmp_path_factory.mktemp('s02_corruption')/'sequence'
    shutil.copytree(source,dest)
    return dest


def test_real_s02_translational_qpos_mapping_cannot_be_permuted(s02_copy):
    meta=load_yaml(s02_copy/'metadata.yaml')
    mapping=meta.get('native_coordinate_mapping') or meta['acceleration_export']['dof_mapping']
    mapping['public_to_mjc_qpos'][0],mapping['public_to_mjc_qpos'][1]=mapping['public_to_mjc_qpos'][1],mapping['public_to_mjc_qpos'][0]
    errors,_=validate_newton_evidence(s02_copy,meta,load_yaml(s02_copy/'capture_config.yaml'))
    assert 'S02 public/native coordinate mapping disagrees' in errors


def test_real_s02_prismatic_coordinate_cannot_be_labeled_radians(s02_copy):
    file=s02_copy/'newton_model.json'
    original=file.read_bytes()
    meta=load_yaml(s02_copy/'metadata.yaml')
    model=json.loads(original)
    for specs in [meta['dof_specifications'],model['dof_specifications'],meta['acceleration_export']['dof_mapping']['dof_specifications']]:
        specs[0]['position_unit']='rad'
    file.write_text(json.dumps(model))
    try:
        errors,_=validate_newton_evidence(s02_copy,meta,load_yaml(s02_copy/'capture_config.yaml'))
        assert 'Prismatic coordinates were mislabeled as rotation' in errors
    finally:
        file.write_bytes(original)


def test_real_s02_cannot_reuse_s01_label(s02_copy):
    meta=load_yaml(s02_copy/'metadata.yaml')
    meta['sequence_id']='S01'
    errors,_=validate_newton_evidence(s02_copy,meta,load_yaml(s02_copy/'capture_config.yaml'))
    assert 'S02 physical carrier constraint differs' in errors
