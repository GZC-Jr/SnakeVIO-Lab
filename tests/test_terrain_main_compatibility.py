"""Main keeps all declared rock identities while support belongs to the field."""
from copy import deepcopy
import json
import numpy as np
import pytest

from snake_vio.evaluation.terrain import _partition_contact_pairs, validate_terrain_evidence
from snake_vio.simulation.terrain_contacts import (
    MANIFEST_SCHEMA, ContactPairPersistence, compile_contact_manifest, terrain_contact_observations)
from test_terrain_contacts import frame
from test_terrain_evidence import evidence


def main_mapping():
    labels=['/World/Terrain/Collision/central','/World/Terrain/Collision/left']
    labels += ['/World/Terrain/Obstacles/rock_'+str(i) for i in range(20)]
    labels += ['/Robot/head']
    model={'body_indices':[0],'shape_labels':labels,'shape_body_indices':[-1]*22+[0]}
    entries=[{'prim_path_prefix':'/World/Terrain/Collision','role':'terrain_support','surface_id':'main',
              'source_prim_path':'/Original/Ground','source_asset_sha256':'a'*64}]
    entries += [{'prim_path_prefix':label,'role':'obstacle','surface_id':'rock_'+str(i),
                 'source_prim_path':'/Original/rock_'+str(i),'source_asset_sha256':'b'*64}
                for i,label in enumerate(labels[2:22])]
    declared={'schema':MANIFEST_SCHEMA,'entries':entries}
    return compile_contact_manifest(declared,model,list(range(23)),[-1]*22+[0]),declared,model


def test_main_twenty_rocks_have_unique_source_roles_and_shifted_robot_geom():
    compiled,_,_=main_mapping()
    assert [c['role'] for c in compiled['compiled_geometries']]==['terrain_support']*2+['obstacle']*20+['self']
    assert compiled['compiled_geometries'][22]['robot_body_index']==0
    assert len({c['source_prim_path'] for c in compiled['compiled_geometries'][2:22]})==20


def test_main_broad_support_prefix_cannot_overlap_a_rock_source_role():
    _,declared,model=main_mapping()
    declared['entries'][0]['prim_path_prefix']='/World/Terrain'
    with pytest.raises(ValueError,match='exactly one declared role'):
        compile_contact_manifest(declared,model,list(range(23)),[-1]*22+[0])


def test_main_central_guard_accepts_rocks_but_still_rejects_outer_field_candidates():
    compiled,_,_=main_mapping()
    geoms=compiled['compiled_geometries']
    assert _partition_contact_pairs(geoms,[[0,22],*[ [i,22] for i in range(2,22)]],
                                     '/World/Terrain/Collision/central')==0
    with pytest.raises(ValueError,match='outer terrain tile'):
        _partition_contact_pairs(geoms,[[1,22],[2,22]],'/World/Terrain/Collision/central')


@pytest.mark.parametrize('reversed_pair',[False,True])
@pytest.mark.parametrize('normal',[[0.,0.,1.],[1.,0.,0.]])
def test_main_rock_load_never_contributes_support_or_weighted_slip(normal,reversed_pair):
    compiled,_,_=main_mapping()
    pair=[22,2] if reversed_pair else [2,22]
    n=-np.asarray(normal) if reversed_pair else np.asarray(normal)
    result=terrain_contact_observations(compiled,[[0,22],pair],[-.0001,-.001],
        [[1.,0,0,0,0,0],[9.,0,0,0,0,0]],[[0,0,0],[0,0,.2]],
        [frame([0,0,1]),frame(n)],[[0,0,.05]],[[.1,0,.2,0,0,0]],
        min_support_normal_world_z=.5,com_world_m=[0,0,.05])
    assert result['counts']['support']==1 and result['counts']['obstacle']==1
    assert result['body_support_normal_force_n'].tolist()==[1.]
    assert result['body_support_slip_m_s'].tolist()==pytest.approx([.1])
    assert result['max_penetration_m']==.001
    rock=result['contacts'][1]
    assert rock['category']=='obstacle' and rock['active']
    assert rock['normal_force_n']==9. and rock['penetration_m']==.001


def add_archived_rock(path,*,penetration=.001,force=3.):
    config,model,states,payload=evidence(path)
    model['shape_labels']=['/World/Terrain/Collision/central','/robot/a','/World/Terrain/Obstacles/rock_0']
    model['shape_body_indices']=[-1,0,-1]
    model['terrain_mujoco_geom_to_newton_shape']=[0,1,2]
    model['terrain_mujoco_geom_to_native_body']=[-1,0,-1]
    manifest=json.loads((path/'terrain_contact_manifest.json').read_text())
    manifest['entries'][0]['prim_path_prefix']='/World/Terrain/Collision'
    manifest['entries'].append({'prim_path_prefix':'/World/Terrain/Obstacles/rock_0','role':'obstacle',
        'surface_id':'rock_0','source_prim_path':'/Original/RockPrototype','source_asset_sha256':'b'*64})
    manifest=compile_contact_manifest(manifest,model,[0,1,2],[-1,0,-1])
    (path/'terrain_contact_manifest.json').write_text(json.dumps(manifest))
    tracker=ContactPairPersistence()
    for i,sample in enumerate(payload['samples']):
        for key,value in {'geom_pairs':[2,1],'distance_m':-penetration,
            'force_torque_contact_frame':[force,0,0,0,0,0],'position_world_m':[0,0,.2],
            'frame_world':frame([0,0,1]).tolist()}.items():sample[key].append(value)
        observed=terrain_contact_observations(manifest,sample['geom_pairs'],sample['distance_m'],
            sample['force_torque_contact_frame'],sample['position_world_m'],sample['frame_world'],
            states['terrain_body_pose_xyzw'][i,:,:3],states['terrain_body_velocity_world'][i],
            min_support_normal_world_z=.5,com_world_m=states['com_world_m'][i])
        sample['terrain_contacts']=observed['contacts']
        sample['terrain_pair_persistence']=tracker.observe(sample['time_s'],observed['contacts'])
        states['terrain_obstacle_contact_count'][i]=observed['counts']['obstacle']
        states['max_penetration_m'][i]=observed['max_penetration_m']
    (path/'contact/forces.json').write_text(json.dumps(payload))
    return config,model,states,payload


def test_archived_rock_is_not_tested_against_ground_height_or_added_to_support(tmp_path):
    config,model,states,_=add_archived_rock(tmp_path)
    result=validate_terrain_evidence(tmp_path,config,model,states)
    assert result['passed'],result['errors']
    assert result['surface_correspondence']['contact_count']==len(states['time_s'])
    assert result['surface_correspondence']['contact_height_correspondence_max_abs_m']<1e-15
    assert np.all(states['terrain_obstacle_contact_count']==1)
    assert np.all(states['body_support_normal_force_n']==1.)


@pytest.mark.parametrize('force',[0.,3.])
def test_archived_rock_penetration_fails_original_gate_even_without_loading(tmp_path,force):
    config,model,states,_=add_archived_rock(tmp_path,penetration=.003,force=force)
    result=validate_terrain_evidence(tmp_path,config,model,states)
    assert not result['passed'] and any('penetration' in message.lower() for message in result['errors'])
    assert np.all(states['max_penetration_m']==.003)


def test_archived_rock_cannot_be_relabelled_as_support_in_observations(tmp_path):
    config,model,states,payload=add_archived_rock(tmp_path)
    payload['samples'][10]['terrain_contacts'][1]['category']='support'
    (tmp_path/'contact/forces.json').write_text(json.dumps(payload))
    result=validate_terrain_evidence(tmp_path,config,model,states)
    assert not result['passed'] and any('category' in message for message in result['errors'])
