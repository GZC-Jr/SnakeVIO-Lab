"""Full-rate seam evidence, including excursions missed by sparse GT samples."""
import csv
import json
from types import SimpleNamespace

import numpy as np
import pytest

from snake_vio.simulation.newton_gait import partition_seam_guard
from snake_vio.evaluation.terrain import validate_terrain_seam_guard, _partition_contact_pairs
from snake_vio.recording.schedule import Schedule


class Buffer:
    def __init__(self, value, dtype=np.float32):
        self.value = np.asarray(value,dtype=dtype)
        self.device = 'cuda:0'  # Explicit test fixture, not evidence of a GPU run.
    def numpy(self):
        return self.value.copy()


def make_guard(tmp_path):
    for subdir in ('scene','model','groundtruth','imu0'):
        (tmp_path/subdir).mkdir(exist_ok=True)
    x=np.arange(-2.,4.)
    np.savez(tmp_path/'scene/collision.npz',x_m=x,y_m=x,heights_m=np.zeros((6,6)))
    capability='source_aligned_heightfield_partition_v1'
    tile_bounds=[('central',[1,4],[1,4]),('left',[0,5],[0,1]),('right',[0,5],[4,5]),
                 ('bottom',[0,1],[1,4]),('top',[4,5],[1,4])]
    collision={'type':'heightfield','geometry':'collision.npz','representation':'source_aligned_partitioned_heightfield',
        'required_capabilities':[capability], 'partition':{'schema_version':capability,'geometry':'collision.npz',
        'index_convention':'inclusive_vertex_indices','central_tile_id':'central',
        'height_encoding':'per_tile_min_zero_plus_static_shape_world_z_min','shape_scale':[1.,1.,1.],
        'coverage':{'cell_interiors':'exactly_once','shared_boundary_vertices':'allowed','source_cells':25,'source_top_triangles':50},
        'seam_guard':{'central_tile_id':'central','minimum_robot_collision_aabb_clearance_m':.25,'violation':'fail'},
        'surface_equivalence_budget':{'max_height_m':1e-6,'max_normal_deg':.001},
        'tiles':[{'id':name,'label':'/World/Terrain/Collision/'+name,'rows':rows,'cols':cols} for name,rows,cols in tile_bounds]}}
    (tmp_path/'scene/terrain_manifest.json').write_text(json.dumps({'collision':collision}))
    # Multiple collision geoms on body 0 test the max(offset + bound) envelope.
    solver=SimpleNamespace(mjw_model=SimpleNamespace(
        geom_rbound=Buffer([[4.,.10,.05,.10]]),
        geom_pos=Buffer([[[0,0,0],[.02,0,0],[.15,0,0],[0,.05,0]]]),
        geom_bodyid=Buffer([0,1,1,2],np.int32),geom_type=Buffer([1,7,7,7],np.int32)),
        mjc_body_to_newton=Buffer([[-1,0,1]],np.int32))
    model={'body_indices':[0,1],'body_paths':['/Robot/head','/Robot/tail'],
           'terrain_mujoco_geom_to_native_body':[-1,0,0,1]}
    config={'scene':{'terrain':True},'simulation':{'physics_hz':4,'joint_hz':1,'gt_hz':2,'warmup_s':.5},
            'duration_s':1.,'robot':{'prim_path':'/Robot','head_relative':'head'}}
    guard=partition_seam_guard(tmp_path,solver,model,config,initial_physics_step=0)
    model['terrain_seam_guard']=guard.definition
    compiled={'geom_bodyid':[0,1,1,2],'geom_type':[1,7,7,7],
              'mujoco_body_to_newton':[-1,0,1],'actual_dt_s':.25}
    (tmp_path/'model/compiled_mapping.json').write_text(json.dumps(compiled))
    (tmp_path/'gait_metadata.json').write_text(json.dumps({'origin_step':2}))
    return guard,model,config


def complete_fixture(tmp_path):
    guard,model,config=make_guard(tmp_path)
    poses=np.zeros((2,7),dtype=np.float32);poses[:,6]=1.;poses[1,0]=.4
    for step in range(7):
        poses[:,1]=np.float32(step*.001)
        guard.observe(step,poses)
    guard.save()
    schedule=Schedule(4,{'gt':2,'joint':1},1.,physics_dt_s=.25)
    with (tmp_path/'groundtruth/body_poses.csv').open('w') as stream:
        writer=csv.writer(stream);writer.writerow(['timestamp_ns','body','px','py','pz','qx','qy','qz','qw'])
        for step in schedule.sample_steps('gt'):
            for i,path in enumerate(model['body_paths']):
                writer.writerow([schedule.timestamp_ns(step),path,*guard.origins[2+step,i],0,0,0,1])
    with (tmp_path/'imu0/physics_state.csv').open('w') as stream:
        writer=csv.writer(stream);writer.writerow(['timestamp_ns','physics_step','pose_px','pose_py','pose_pz'])
        for step in range(5):
            writer.writerow([schedule.timestamp_ns(step),2+step,*guard.origins[2+step,0]])
    state=np.zeros((1,2,7),dtype=np.float32);state[0,:,:3]=guard.origins[6];state[:,:,6]=1.
    states={'terrain_body_pose_xyzw':state}
    return guard,model,config,states


def test_full_rate_guard_binds_all_physics_states_and_native_outputs(tmp_path):
    guard,model,config,states=complete_fixture(tmp_path)
    result=validate_terrain_seam_guard(tmp_path,config,model,states)
    assert result['passed'],result
    assert result['sample_count']==7 and result['warmup_steps']==2
    assert result['body_gt_rows_checked']==4 and result['full_rate_head_rows_checked']==5
    assert result['robot_collision_geometries']==3
    # The distant second geom, not the first geom or body COM, determines body 0's bound.
    assert model['terrain_seam_guard']['body_radius_m'][0]>.20


def test_intermediate_excursion_fails_before_next_gt_sample_and_saves_raw(tmp_path):
    guard,model,config=make_guard(tmp_path)
    poses=np.zeros((2,7),dtype=np.float32);poses[:,6]=1.
    for step in range(3):guard.observe(step,poses)
    # Recording step 1 is between the 2 Hz GT instants, but is still guarded.
    poses[0,0]=-.6
    with pytest.raises(ValueError,match='clearance'):
        guard.observe(3,poses)
    saved=json.loads((tmp_path/'terrain_seam_guard.json').read_text())
    assert saved['first_violation']['physics_step']==3 and not saved['passed']
    with np.load(tmp_path/'terrain_seam_guard.npz') as evidence:
        assert evidence['physics_step'].tolist()==[0,1,2,3]
        assert evidence['body_origins_world_m'][-1,0,0]==np.float32(-.6)
        assert evidence['clearance_sides_m'][-1,0]<.25


@pytest.mark.parametrize('fault',['missing_step','fabricated_bounds','raw_excursion','omitted_geom','wrong_body_radius',
                                 'wrong_mapping','cpu_claim','gt_mismatch','head_mismatch','contact_state_mismatch'])
def test_offline_guard_rejects_incomplete_or_inconsistent_evidence(tmp_path,fault):
    guard,model,config,states=complete_fixture(tmp_path)
    if fault in ('missing_step','fabricated_bounds','raw_excursion'):
        with np.load(tmp_path/'terrain_seam_guard.npz') as data:arrays={k:data[k] for k in data.files}
        if fault=='missing_step':arrays={k:np.delete(v,3,axis=0) for k,v in arrays.items()}
        elif fault=='fabricated_bounds':arrays['clearance_sides_m']+=.01
        else:arrays['body_origins_world_m'][3,0,0]=-.6
        np.savez(tmp_path/'terrain_seam_guard.npz',**arrays)
    elif fault in ('omitted_geom','wrong_body_radius','wrong_mapping','cpu_claim'):
        definition=model['terrain_seam_guard']
        if fault=='omitted_geom':definition['included_robot_geom_ids'].remove(2)
        elif fault=='wrong_body_radius':definition['body_radius_m'][0]=.01
        elif fault=='wrong_mapping':definition['actual_geometry']['geom_bodyid'][2]=2
        else:definition['actual_geometry_fields']['geom_rbound']['device']='cpu'
        saved=json.loads((tmp_path/'terrain_seam_guard.json').read_text());saved['definition']=definition
        (tmp_path/'terrain_seam_guard.json').write_text(json.dumps(saved))
    elif fault in ('gt_mismatch','head_mismatch'):
        path=tmp_path/('groundtruth/body_poses.csv' if fault=='gt_mismatch' else 'imu0/physics_state.csv')
        lines=path.read_text().splitlines();parts=lines[1].split(',');parts[2]='.1';lines[1]=','.join(parts)
        path.write_text('\n'.join(lines)+'\n')
    else:states['terrain_body_pose_xyzw'][0,0,0]=.1
    assert not validate_terrain_seam_guard(tmp_path,config,model,states)['passed']


def test_legacy_single_heightfield_and_flat_do_not_require_guard(tmp_path):
    assert validate_terrain_seam_guard(tmp_path,{'scene':{}},{},{})['passed']
    (tmp_path/'scene').mkdir()
    (tmp_path/'scene/terrain_manifest.json').write_text(json.dumps({'collision':{'type':'heightfield'}}))
    assert validate_terrain_seam_guard(tmp_path,{'scene':{'terrain':True}},{},{})=={'passed':True,'errors':[],'enabled':False}


def test_partition_contacts_bind_actual_central_geom_even_for_unloaded_candidates():
    geometries=[{'geom_id':0,'role':'terrain_support','shape_label':'/World/Terrain/Collision/central'},
                {'geom_id':1,'role':'terrain_support','shape_label':'/World/Terrain/Collision/left'},
                {'geom_id':2,'role':'self','shape_label':'/Robot/head/collision'}]
    assert _partition_contact_pairs(geometries,[[0,2]],'/World/Terrain/Collision/central')==0
    # Classification or zero load cannot exempt an outer-tile candidate.
    with pytest.raises(ValueError,match='outer terrain tile'):
        _partition_contact_pairs(geometries,[[1,2]],'/World/Terrain/Collision/central')
    with pytest.raises(ValueError,match='exactly one'):
        _partition_contact_pairs(geometries,[], '/World/Terrain/Collision/missing')
