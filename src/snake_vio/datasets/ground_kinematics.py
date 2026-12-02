"""SDK-free dynamic USD-chain checks using measured joints and a measured tail.

The source USD chain is archived by the audited adapter. No target angles or
head pose are used to predict the camera poses, and no free-base translation is
predicted by kinematics.
"""
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from snake_vio.motion.kinematics import JointTransform, UrdfKinematics, compare_urdf_to_newton


POSE_FIELDS = ('px', 'py', 'pz', 'qx', 'qy', 'qz', 'qw')


def _transforms(poses):
    poses = np.asarray(poses, dtype=float)
    result = np.broadcast_to(np.eye(4), (*poses.shape[:-1], 4, 4)).copy()
    result[..., :3, 3] = poses[..., :3]
    result[..., :3, :3] = Rotation.from_quat(poses[..., 3:].reshape(-1, 4)).as_matrix().reshape(
        *poses.shape[:-1], 3, 3)
    return result


def _errors(expected, actual):
    translation = np.linalg.norm(expected[..., :3, 3]-actual[..., :3, 3], axis=-1)
    relative = np.swapaxes(expected[..., :3, :3], -1, -2)@actual[..., :3, :3]
    angles = Rotation.from_matrix(relative.reshape(-1, 3, 3)).magnitude()
    return {'count': int(translation.size), 'position_max_m': float(translation.max()),
            'position_rmse_m': float(np.sqrt(np.mean(translation**2))),
            'rotation_max_rad': float(angles.max()),
            'rotation_rmse_rad': float(np.sqrt(np.mean(angles**2)))}


def dynamic_camera_fk(config, model, source_chain, joint_positions, body_poses, camera_poses):
    """Check every supplied joint state, with body order from the imported model."""
    source = UrdfKinematics(source_chain['serial_body_names'], [
        JointTransform(entry['joint'], entry['parent'], entry['child'], 'revolute',
                       np.asarray(entry['local_axis']), np.asarray(entry['T_parent_joint']),
                       np.asarray(entry['T_child_joint'])) for entry in source_chain['entries']])
    imported = UrdfKinematics.from_newton_model(model, config['robot']['prim_path']+'/base_link')
    comparison = compare_urdf_to_newton(source, imported, 'base_link', 'tail_1')
    errors = []
    if not comparison['trunk_matches']:
        errors.append('USD v2 archived source joint frames/axes differ from the actual imported chain')
    names = model['public_dof_names']
    joints = np.asarray(joint_positions, dtype=float)
    measured = _transforms(body_poses)
    if (joints.ndim != 2 or joints.shape[1] != len(names) or len(joints) == 0
            or measured.shape != (len(joints), 14, 4, 4)
            or set(names) != set(source.joints) or len(source.links) != 14):
        raise ValueError('USD v2 dynamic FK requires every measured joint and all 14 bodies')
    relative = {'base_link': np.broadcast_to(np.eye(4), (len(joints), 4, 4)).copy()}
    for name in source.joint_order:
        joint = source.joints[name]
        rotation = np.broadcast_to(np.eye(4), (len(joints), 4, 4)).copy()
        rotation[:, :3, :3] = Rotation.from_rotvec(joints[:, names.index(name), None]*joint.axis).as_matrix()
        relative[joint.child] = relative[joint.parent]@joint.parent_frame@rotation@np.linalg.inv(joint.child_frame)
    body_names = [Path(name).name for name in model['body_paths']]
    world_head = measured[:, body_names.index('tail_1')]@np.linalg.inv(relative['tail_1'])
    predicted = np.stack([world_head@relative[name] for name in body_names], axis=1)
    statistics = {'source': 'Archived audited source USD joint frames and axes',
        'joint_source': 'All measured encoder positions; no target coordinates',
        'world_anchor': 'Actual tail_1 world pose; head pose is a checked output',
        'predicts_free_base_motion': False, 'joint_sample_count': len(joints),
        'source_import_comparison': comparison, 'body_poses': _errors(predicted, measured)}
    sensors = config['sensors']
    for eye in ('cam0', 'cam1'):
        mount = np.eye(4)
        mount[:3, :3] = sensors['R_head_optical']
        mount[:3, 3] = sensors[eye+'_translation_head_m']
        camera = _transforms(camera_poses[eye])
        if camera.shape != (len(joints), 4, 4):
            raise ValueError('USD v2 dynamic FK camera GT is missing joint timestamps')
        statistics[eye] = _errors(world_head@mount, camera)
    for name in ('body_poses', 'cam0', 'cam1'):
        stats = statistics[name]
        if (stats['position_max_m'] > config['validation']['extrinsic_tolerance_m']
                or stats['rotation_max_rad'] > config['validation']['extrinsic_rotation_tolerance_rad']):
            errors.append('USD v2 source-chain dynamic FK differs from actual '+name)
    statistics['passed'] = not errors
    return errors, statistics


def read_camera_poses(path, timestamps):
    from snake_vio.datasets.validation import csv_rows
    result = {}
    for eye, filename in (('cam0', 'camera_pose.csv'), ('cam1', 'camera1_pose.csv')):
        rows = csv_rows(Path(path)/'groundtruth'/filename)[1]
        indexed = {int(row['timestamp_ns']): [float(row[key]) for key in POSE_FIELDS] for row in rows}
        result[eye] = np.asarray([indexed[stamp] for stamp in timestamps])
    return result
