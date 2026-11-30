"""Audit the imported tree, joint frames and sensor ancestry without SDK imports."""
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation


def audit_wave_topology(model, robot):
    labels = model['native_body_labels']
    joints = model['native_joint_labels']
    parents, children = model['joint_parent_body_indices'], model['joint_child_body_indices']
    incoming = {}
    for i, child in enumerate(children):
        if child in incoming:
            raise ValueError('Imported topology is not a tree')
        incoming[child] = i
    def body(name):
        return labels.index(robot['prim_path']+'/'+name)
    def ancestry(index, stop=-1):
        result, seen = [], set()
        while index != stop:
            if index in seen or index not in incoming:
                raise ValueError('Missing or cyclic imported ancestor chain')
            seen.add(index)
            j = incoming[index]
            result.append(j)
            index = parents[j]
        return result[::-1]
    base = body(robot['base_relative'])
    trunk_root = body(robot['wave_root_relative'])
    chain = ancestry(body(robot['wave_tip_relative']), trunk_root)
    initial = np.asarray(model['initial_native_body_q_xyzw'])
    frames = np.asarray(model['joint_parent_frame_xyz_xyzw'])
    groups = {'pitch': [], 'yaw': []}
    serial = []
    for chain_position, j in enumerate(chain):
        serial.append(labels[children[j]])
        if model['joint_types'][j] != 1:
            continue
        axis = np.asarray(model['joint_axis'][model['joint_dof_start'][j]])
        world_axis = Rotation.from_quat(initial[parents[j],3:]).apply(
            Rotation.from_quat(frames[j,3:]).apply(axis))
        if abs(world_axis[1]) > .999:
            group, reference = 'pitch', np.array([0.,1.,0.])
        elif abs(world_axis[2]) > .999:
            group, reference = 'yaw', np.array([0.,0.,1.])
        else:
            raise ValueError('Trunk axis is neither audited Pitch nor Yaw')
        groups[group].append({'joint':Path(joints[j]).name,'native_joint_index':j,
            'topology_position':len(groups[group]),'chain_position':chain_position,
            'parent':labels[parents[j]],'child':labels[children[j]],
            'local_axis':axis.tolist(),'initial_world_axis':world_axis.tolist(),
            'direction_sign':int(np.sign(world_axis@reference)),
            'parent_frame_xyz_xyzw':frames[j].tolist(),
            'child_frame_xyz_xyzw':model['joint_child_frame_xyz_xyzw'][j]})
    sensor_chain = ancestry(body(robot['head_relative']))
    affected = [Path(joints[j]).name for j in sensor_chain if model['joint_types'][j] in (0,1)]
    if any(e['joint'] in affected for entries in groups.values() for e in entries):
        raise ValueError('Head branch unexpectedly descends from a trunk wave joint')
    return {'source':'Actual imported Newton topology, local frames and initial rigid-body state',
        'groups':groups,'serial_body_paths':[labels[trunk_root]]+serial,
        'trunk_root_body_path':labels[trunk_root],
        'head_body_path':labels[body(robot['head_relative'])],
        'sensor_affecting_dofs':affected,
        'head_sibling_branch':robot['prim_path']+'/head_1_1',
        'contributions':{'translation':'synthetic_slide_y physical world +Y rail',
            'head_pitch':'synthetic_pitch_y carrier joint within ±0.05 rad',
            'head_yaw':'original joint_1_2 on head_1_2 branch',
            'body_deformation':'original serial trunk Pitch/Yaw joints; no direct head kinematic effect'},
        'hardware_independent_actuator_count':None,'ground_gait_verified':False}


def check_wave_mapping(motion, audit):
    if set(motion['wave_groups']) != {'pitch','yaw'}:
        raise ValueError('Both audited Pitch and Yaw trunk groups must be declared')
    for name, group in motion['wave_groups'].items():
        actual = [{k:e[k] for k in ('joint','topology_position','direction_sign')} for e in audit['groups'][name]]
        if group['joints'] != actual:
            raise ValueError(f'{name}: wave mapping differs from actual serial topology/axis signs')
    if audit['sensor_affecting_dofs'] != ['synthetic_slide_y','synthetic_pitch_y','joint_1_2']:
        raise ValueError('Sensor branch/drive ancestry differs from declared synthetic fixture')
