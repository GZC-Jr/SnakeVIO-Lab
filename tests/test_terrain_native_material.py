"""Opt-in material readback retains native values and rejects incomplete identity."""
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from snake_vio.simulation.newton_gait import native_contact_material_audit
from snake_vio.simulation.terrain_contacts import CONTACT_PARAMETER_WIDTHS


class Buffer:
    def __init__(self, value, dtype=np.float32):
        self.value = np.asarray(value,dtype=dtype)
        self.device = 'cuda:0'  # Synthetic evidence fixture, never a GPU run.
        self.shape, self.dtype = self.value.shape, self.value.dtype
    def numpy(self): return self.value.copy()


def material_fixture(tmp_path):
    order = [7,0,13,3,9,1,11,5,2,10,4,12,6,8]
    params = {'geom_condim':[3]*15,'geom_priority':[0]+[1]*14,
        'geom_solmix':[[1.]*15], 'geom_solref':[[[.02,1.]]+[[.008,1.]]*14],
        'geom_solimp':[[[.9,.95,.001,.5,2.]]+[[0.,.95,.001,.5,2.]]*14],
        'geom_friction':[[[.8,.005,.0001]]*15], 'geom_margin':[[0.]*15], 'geom_gap':[[.01]*15],
        'geom_bodyid':[0]+[i+1 for i in order], 'geom_type':[0]+[7]*14,
        'geom_contype':[1]*15,'geom_conaffinity':[1]*15}
    integers={'geom_condim','geom_priority','geom_bodyid','geom_type','geom_contype','geom_conaffinity'}
    geometry=SimpleNamespace(**{k:Buffer(v,np.int32 if k in integers else np.float32) for k,v in params.items()},
        pair_dim=Buffer([],np.int32),sensor_type=Buffer([],np.int32),
        opt=SimpleNamespace(run_collision_detection=True,disableflags=0,enableflags=0,cone=0))
    shape_bodies=list(range(14))*2+[-1]
    shape_flags=[1]*14+[6]*14+[2]
    model={'body_indices':list(range(14)), 'shape_body_indices':shape_bodies,'shape_flags':shape_flags,
           'shape_labels':['visual_'+str(i) for i in range(14)]+['collider_'+str(i) for i in range(14)]+['floor']}
    data=SimpleNamespace(qpos=Buffer([[0.]*19]),time=Buffer([0.]),nacon=Buffer([2],np.int32),naconmax=20,
        contact=SimpleNamespace(**{k:Buffer(np.zeros((20,*width)),np.int32 if k in ('type','dim','worldid') else np.float32)
                                   for k,width in CONTACT_PARAMETER_WIDTHS.items()}))
    for key,value in {'type':1,'dim':3,'worldid':0,'includemargin':0.,'friction':[.8,.8,.005,.0001,.0001],
                      'solref':[.008,1.],'solreffriction':[0.,0.],'solimp':[0.,.95,.001,.5,2.]}.items():
        getattr(data.contact,key).value[:2]=value
    solver=SimpleNamespace(mjw_model=geometry,mjw_data=data,_use_mujoco_contacts=True,use_mujoco_cpu=False,
        mj_model=SimpleNamespace(npair=0),mjc_geom_to_newton_shape=Buffer([[28]+[14+i for i in order]],np.int32),
        mjc_body_to_newton=Buffer([[-1]+list(range(14))],np.int32),
        model=SimpleNamespace(shape_body=Buffer(shape_bodies,np.int32),shape_flags=Buffer(shape_flags,np.int32),
                              shape_margin=Buffer([0.]*29),mujoco=SimpleNamespace(solref_mode=Buffer([0]*14+[1]*14+[0],np.int32))))
    config={'robot':{'contact':{'mujoco':{'solimp':[0.,.95,.001,.5,2.],'solref':[.008,1.],'priority':1}}},
            'simulation':{'solver':{'use_mujoco_contacts':True},'warmup_s':2.,'physics_hz':1200,'joint_hz':100},
            'duration_s':14.}
    return solver,model,config


def test_opt_in_captures_actual_noncontiguous_identity_and_raw_zero(tmp_path):
    solver,model,config=material_fixture(tmp_path)
    audit=native_contact_material_audit(tmp_path,solver,model,config,initial_physics_step=0)
    for phase,step in [('initial',0),('recording_origin',2400),('final',19200)]:
        solver.mjw_data.time.value[0]=step/1200
        audit.snapshot(phase,step)
    sample={'physics_step':2412,'geom_pairs':[[0,1],[1,2]],'distance_m':[1e-6,-1e-5]}
    audit.record(sample,np.asarray(sample['geom_pairs']))
    raw=model['native_contact_material_audit']['snapshots']
    assert len(raw)==3 and sample['native_contact_count']==2
    assert raw[0]['geom_fields']['geom_solimp']['value'][0][1][0]==0
    value=solver.mjw_model.geom_solimp.numpy()
    assert raw[0]['geom_fields']['geom_solimp']['sha256']==hashlib.sha256(value.tobytes()).hexdigest()
    assert raw[0]['native_time']['source']=='solver.mjw_data.time'
    assert sample['native_contact_parameters']['solimp'][0][0]==0
    assert set(audit.robot_geoms)==set(range(1,15))


@pytest.mark.parametrize('mutation',['priority','averaged_d0','effective_clamp_as_raw','missing_collider','shape_identity',
                                    'sensor_disabled','pair_override','cone','contact_disabled','shape_margin','geom_gap'])
def test_bad_native_material_is_saved_before_failure(tmp_path,mutation):
    import mujoco
    solver,model,config=material_fixture(tmp_path)
    if mutation=='priority':solver.mjw_model.geom_priority.value[1]=0
    elif mutation=='averaged_d0':solver.mjw_model.geom_solimp.value[0,1,0]=.45
    elif mutation=='effective_clamp_as_raw':solver.mjw_model.geom_solimp.value[0,1,0]=.0001
    elif mutation=='missing_collider':solver.mjw_model.geom_bodyid.value[1]=0
    elif mutation=='shape_identity':solver.mjc_geom_to_newton_shape.value[0,1]=solver.mjc_geom_to_newton_shape.value[0,2]
    elif mutation=='sensor_disabled':solver.mjw_model.opt.disableflags=int(mujoco.mjtDisableBit.mjDSBL_SENSOR)
    elif mutation=='contact_disabled':solver.mjw_model.opt.disableflags=int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    elif mutation=='pair_override':solver.mjw_model.pair_dim=Buffer([3],np.int32)
    elif mutation=='cone':solver.mjw_model.opt.cone=1
    elif mutation=='shape_margin':solver.model.shape_margin.value[14]=.001
    elif mutation=='geom_gap':solver.mjw_model.geom_gap.value[0,1]=0.
    audit=native_contact_material_audit(tmp_path,solver,model,config,initial_physics_step=0)
    with pytest.raises(ValueError):audit.snapshot('initial',0)
    evidence=json.loads((tmp_path/'contact/native_material_failure.json').read_text())
    assert 'raw_snapshot' in evidence
    assert json.loads((tmp_path/'newton_model.json').read_text())['native_contact_material_audit']['snapshots']


def test_material_difference_at_later_snapshot_is_rejected(tmp_path):
    solver,model,config=material_fixture(tmp_path)
    audit=native_contact_material_audit(tmp_path,solver,model,config,initial_physics_step=0)
    audit.snapshot('initial',0)
    solver.mjw_model.geom_friction.value[0,3,0]=.7
    with pytest.raises(ValueError):audit.snapshot('final',19200)
    assert len(model['native_contact_material_audit']['snapshots'])==2


@pytest.mark.parametrize('kind',['solimp','wrong_pair','count_truncation'])
def test_raw_contact_failure_preserves_original_sample(tmp_path,kind):
    solver,model,config=material_fixture(tmp_path)
    audit=native_contact_material_audit(tmp_path,solver,model,config,initial_physics_step=0)
    audit.snapshot('initial',0)
    pairs=np.asarray([[0,1],[1,2]])
    if kind=='solimp':solver.mjw_data.contact.solimp.value[0,0]=.45
    elif kind=='wrong_pair':pairs[0]=[0,0]
    else:solver.mjw_data.nacon.value[0]=21
    sample={'physics_step':2412,'geom_pairs':pairs.tolist()}
    with pytest.raises(ValueError):audit.record(sample,pairs)
    evidence=json.loads((tmp_path/'contact/native_material_failure.json').read_text())
    assert evidence['raw_contact_sample']==sample


def test_old_no_opt_in_does_not_touch_solver_or_add_metadata(tmp_path):
    model={}
    for provider in [True,False]:
        assert native_contact_material_audit(tmp_path,None,model,
            {'simulation':{'solver':{'use_mujoco_contacts':provider}}},initial_physics_step=0) is None
    assert model=={} and list(tmp_path.iterdir())==[]


def test_explicit_opt_in_on_wrong_provider_fails(tmp_path):
    solver,model,config=material_fixture(tmp_path)
    config['simulation']['solver']['use_mujoco_contacts']=False
    audit=native_contact_material_audit(tmp_path,solver,model,config,initial_physics_step=0)
    with pytest.raises(ValueError,match='provider'):audit.snapshot('initial',0)
