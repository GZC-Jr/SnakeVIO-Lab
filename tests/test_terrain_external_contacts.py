"""External provider evidence: truncation, stale counters and material changes."""
from copy import deepcopy
import json
from types import SimpleNamespace

import numpy as np
import pytest

from snake_vio.simulation.newton_gait import ExternalContactAudit
from snake_vio.simulation.terrain_contacts import (
    EXTERNAL_NARROW_BUFFERS, CONTACT_PARAMETER_WIDTHS,
    expected_external_contact_parameters, validate_external_contact_parameters)
from snake_vio.evaluation.terrain import validate_external_contact_evidence


class Buffer:
    def __init__(self, values, dtype=np.float32, native_shape=None):
        self.values = np.asarray(values,dtype=dtype)
        self.device = 'cuda:0'  # Explicit synthetic fixture, not a GPU result.
        self.shape = native_shape or self.values.shape
        self.dtype = self.values.dtype
    def numpy(self):
        return self.values.copy()
    def __getitem__(self,key):
        result = Buffer(self.values[key],self.values.dtype)
        result.values = self.values[key]
        return result


def fixture(tmp_path):
    (tmp_path/'model').mkdir(exist_ok=True)
    contacts = SimpleNamespace(rigid_contact_count=Buffer([2],np.int32),contact_generation=Buffer([0],np.int32),
        rigid_contact_max=32,rigid_contact_stiffness=None,rigid_contact_damping=None,rigid_contact_friction=None)
    narrow = SimpleNamespace(split_gjk_mpr=True,sparse_gjk_pairs=False,split_query_results=Buffer(np.zeros(32)),
        global_contact_reducer=SimpleNamespace(hashtable=SimpleNamespace(capacity=32,active_slots=Buffer(np.zeros(33),np.int32)),
                                               ht_insert_failures=Buffer([0],np.int32)))
    for count,storage in EXTERNAL_NARROW_BUFFERS:
        setattr(narrow,count,Buffer([0],np.int32))
        setattr(narrow,storage,Buffer(np.zeros(32)))
    pipeline = SimpleNamespace(narrow_phase=narrow,deterministic=False,broad_phase_pair_count=Buffer([2],np.int32),
                               broad_phase_shape_pairs=Buffer(np.zeros((32,2)),np.int32))
    params = {'geom_condim':[3,3,3],'geom_priority':[0,1,1], 'geom_solmix':[[1.,1.,1.]],
        'geom_solref':[[[.02,1.],[.008,1.],[.008,1.]]],
        'geom_solimp':[[[.9,.95,.001,.5,2.]]*3], 'geom_friction':[[[.8,.005,.0001]]*3],
        'geom_margin':[[0.,0.,0.]],'geom_gap':[[.01,.01,.01]]}
    geometry = SimpleNamespace(**{key:Buffer(value,np.int32 if key in ('geom_condim','geom_priority') else np.float32)
                                  for key,value in params.items()},opt=SimpleNamespace(cone=0,run_collision_detection=False))
    data = SimpleNamespace(qpos=Buffer([[0.]]),nacon=Buffer([2],np.int32),naconmax=16,overflow=Buffer(np.zeros(4),np.int32),
        contact=SimpleNamespace(**{key:Buffer(np.zeros((16,*width)),np.int32 if key in ('type','dim','worldid') else np.float32,(16,))
                                   for key,width in CONTACT_PARAMETER_WIDTHS.items()}))
    solver = SimpleNamespace(mjw_model=geometry,mjw_data=data,_use_mujoco_contacts=False,
        mj_model=SimpleNamespace(npair=0),mjc_geom_to_newton_shape=Buffer([[0,1,2]],np.int32),
        model=SimpleNamespace(shape_margin=Buffer([0,0,0]),mujoco=SimpleNamespace(solref_mode=Buffer([0,1,1],np.int32))))
    manager = SimpleNamespace(get_contacts=lambda:contacts,_collision_pipeline=pipeline,_num_substeps=1,
        _needs_collision_pipeline=True,_report_contacts=False,_deterministic_mode=SimpleNamespace(name='NOT_GUARANTEED'))
    config = {'duration_s':1.,'simulation':{'solver':{'use_mujoco_contacts':False},'physics_hz':4,'warmup_s':.5,'joint_hz':1}}
    audit = ExternalContactAudit(tmp_path,manager,solver,config,initial_physics_step=0)
    model = {'external_contact_audit':audit.definition,'terrain_mujoco_geom_to_newton_shape':[0,1,2],
             'shape_labels':['terrain','head','tail']}
    compiled = {key:np.asarray(value)[0].tolist() if key not in ('geom_condim','geom_priority') else value
                for key,value in params.items()}
    compiled['geom_bodyid']=[0,1,2]
    compiled['mujoco_geom_to_newton_shape']=[0,1,2]
    (tmp_path/'model/compiled_mapping.json').write_text(json.dumps(compiled))
    (tmp_path/'gait_metadata.json').write_text(json.dumps({'origin_step':2}))
    return audit,manager,solver,config,model


def complete(tmp_path):
    audit,manager,solver,config,model = fixture(tmp_path)
    for step in range(7):
        manager.get_contacts().contact_generation.values[0]=step
        audit.observe(step)
    audit.save()
    pairs=[[0,1],[1,2]]
    sample={'physics_step':6,'geom_pairs':pairs,'native_contact_parameters':
        {key:value.tolist() for key,value in expected_external_contact_parameters(audit.definition,pairs).items()}}
    return audit,manager,solver,config,model,[sample]


def test_complete_external_evidence_reconstructs_raw_counts_and_materials(tmp_path):
    _,_,_,config,model,samples = complete(tmp_path)
    result=validate_external_contact_evidence(tmp_path,config,model,samples)
    assert result['passed'],result
    assert result['physics_states_checked']==7 and result['native_material_contacts_checked']==2


def test_external_flat_evidence_uses_common_mapping_without_terrain_fields(tmp_path):
    _,_,_,config,model,samples=complete(tmp_path)
    del model['terrain_mujoco_geom_to_newton_shape']
    config['scene']={'terrain':False}
    result=validate_external_contact_evidence(tmp_path,config,model,samples)
    assert result['passed'],result


@pytest.mark.parametrize('name',[name for name,_ in EXTERNAL_NARROW_BUFFERS])
def test_every_narrow_phase_overflow_preserves_raw_failed_step(tmp_path,name):
    audit,manager,_,_,_=fixture(tmp_path)
    getattr(manager._collision_pipeline.narrow_phase,name).values[0]=33
    with pytest.raises(ValueError,match=name):audit.observe(0)
    with np.load(tmp_path/'external_contact_capacity.npz') as raw:assert raw[name][0]==33
    assert json.loads((tmp_path/'external_contact_capacity.json').read_text())['first_violation']['physics_step']==0


def test_bridge_clipping_is_detected_even_without_mjwarp_overflow(tmp_path):
    audit,manager,solver,_,_=fixture(tmp_path)
    manager.get_contacts().rigid_contact_count.values[0]=17  # Fits Newton 32, exceeds MJWarp 16.
    assert np.all(solver.mjw_data.overflow.numpy()==0)
    with pytest.raises(ValueError,match='conversion capacity'):audit.observe(0)


def test_hash_insertion_failure_and_last_slot_occupancy_are_raw(tmp_path):
    audit,manager,_,_,_=fixture(tmp_path)
    reducer=manager._collision_pipeline.narrow_phase.global_contact_reducer
    reducer.hashtable.active_slots.values[-1]=3
    reducer.ht_insert_failures.values[0]=1
    with pytest.raises(ValueError,match='insert_failures'):audit.observe(0)
    with np.load(tmp_path/'external_contact_capacity.npz') as raw:assert raw['reduction_ht_occupied'][0]==3


def test_contact_reporting_cannot_overwrite_raw_count(tmp_path):
    audit,manager,_,_,_=fixture(tmp_path)
    manager._report_contacts=True
    with pytest.raises(ValueError,match='ownership'):audit.observe(0)


def test_stale_collision_generation_fails(tmp_path):
    audit,_,_,_,_=fixture(tmp_path)
    audit.observe(0)
    with pytest.raises(ValueError,match='generation'):audit.observe(1)


@pytest.mark.parametrize('mutation',['counter_replaced','storage_replaced','capacity_changed','storage_removed'])
def test_every_step_resolves_actual_allocation_and_preserves_rebinding_diagnostic(tmp_path,mutation):
    audit,manager,_,_,_=fixture(tmp_path)
    narrow=manager._collision_pipeline.narrow_phase
    if mutation=='counter_replaced':narrow.triangle_pairs_count=Buffer([0],np.int32)
    elif mutation=='storage_replaced':narrow.triangle_pairs=Buffer(np.zeros(32))
    elif mutation=='capacity_changed':narrow.triangle_pairs.shape=(33,)
    else:narrow.triangle_pairs=None
    with pytest.raises(ValueError,match='binding changed'):audit.observe(0)
    failure=json.loads((tmp_path/'external_contact_binding_failure.json').read_text())
    assert failure['physics_step']==0 and failure['counter']=='triangle_pairs_count'
    if mutation=='capacity_changed':assert failure['actual_capacity']==33


@pytest.mark.parametrize('mutation',['skip_step','hidden_overflow','hash_failure','generation','capacity','material','pair_count','sort'])
def test_offline_rejects_counter_or_material_tampering(tmp_path,mutation):
    _,_,_,config,model,samples=complete(tmp_path)
    with np.load(tmp_path/'external_contact_capacity.npz') as source:raw={key:source[key] for key in source.files}
    if mutation=='skip_step':raw['physics_step'][3]+=1
    elif mutation=='hidden_overflow':raw['rigid_contact_count'][3]=17
    elif mutation=='hash_failure':raw['reduction_ht_insert_failures'][3]=1
    elif mutation=='generation':raw['contact_generation'][3]=2
    elif mutation=='capacity':raw['capacity__rigid_contact_count'][3]=999
    elif mutation=='material':samples[0]['native_contact_parameters']['friction'][0][0]+=.0001
    elif mutation=='pair_count':raw['mjw_nacon'][-1]=1
    elif mutation=='sort':model['external_contact_audit']['actual_pipeline_deterministic']=True
    np.savez(tmp_path/'external_contact_capacity.npz',**raw)
    assert not validate_external_contact_evidence(tmp_path,config,model,samples)['passed']


def test_priority_and_force_space_override_are_not_silently_reinterpreted(tmp_path):
    audit,_,_,_,_=fixture(tmp_path)
    expected=expected_external_contact_parameters(audit.definition,[[0,1]])
    assert expected['dim'][0]==3
    np.testing.assert_array_equal(expected['solref'][0],np.array([.008,1.],np.float32))
    assert validate_external_contact_parameters(audit.definition,[],{key:[] for key in CONTACT_PARAMETER_WIDTHS})==0
    changed=deepcopy(audit.definition)
    changed['materials']['solref_mode']['value'][1]=0
    with pytest.raises(ValueError,match='force-space'):expected_external_contact_parameters(changed,[[0,1]])


def test_old_internal_provider_does_not_require_new_evidence(tmp_path):
    result=validate_external_contact_evidence(tmp_path,{'simulation':{'solver':{'use_mujoco_contacts':True}}},{},[])
    assert result['passed'] and not result['enabled']


def test_external_surface_correspondence_uses_active_newton_not_shadow(tmp_path):
    from test_terrain_evidence import evidence
    from snake_vio.evaluation.terrain import _surface_correspondence
    evidence(tmp_path)
    manifest=json.loads((tmp_path/'terrain_contact_manifest.json').read_text())
    with np.load(tmp_path/'terrain_compiled_heightfield.npz') as source:arrays={key:source[key] for key in source.files}
    np.savez(tmp_path/'terrain_newton_heightfield.npz',**arrays)
    arrays['heights_m']=arrays['heights_m']+.01
    np.savez(tmp_path/'terrain_compiled_heightfield.npz',**arrays)
    physics={'schema':'native_terrain_physics_v4','collision_provider':'NewtonCollisionPipeline',
             'mjwarp_collision_active':False,'active_surface_arrays_file':'terrain_newton_heightfield.npz'}
    (tmp_path/'terrain_physics.json').write_text(json.dumps(physics))
    points=np.array([[0,0,0],[.1,0,.02],[.2,.1,.04]])
    normals=np.tile(np.array([-.2,0,1])/np.linalg.norm([-.2,0,1]),(3,1))
    result=_surface_correspondence(tmp_path,manifest,points,normals,.0005,external_contacts=True)
    assert result['passed'] and result['active_surface_arrays_file']=='terrain_newton_heightfield.npz'
    physics['active_surface_arrays_file']='terrain_compiled_heightfield.npz'
    (tmp_path/'terrain_physics.json').write_text(json.dumps(physics))
    with pytest.raises(ValueError,match='actual Newton'):
        _surface_correspondence(tmp_path,manifest,points,normals,.0005,external_contacts=True)
