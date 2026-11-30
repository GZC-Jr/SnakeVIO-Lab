"""Audited scalar coordinate maps, kept independent of simulation SDK imports."""
import numpy as np


def scalar_mapping(info, mjc_to_newton, mj_q_start, qpos_shape, qvel_shape):
    names = info['public_dof_names']
    specs = info['dof_specifications']
    indices = [entry['native_joint_index'] for entry in specs]
    public_to_newton = [info['joint_dof_start'][i] for i in indices]
    mapping = np.asarray(mjc_to_newton)
    # This scene uses only explicit scalar rail/gimbal/robot coordinates.
    # Free roots (7 qpos / 6 qvel) must be handled by a separate explicit map.
    if mapping.shape != (1, len(names)) or sorted(mapping[0]) != sorted(public_to_newton):
        raise ValueError('Unsupported non-scalar or incomplete MJWarp coordinate mapping')
    if tuple(qpos_shape) != tuple(qvel_shape) or tuple(qvel_shape) != mapping.shape:
        raise ValueError('Scalar scene requires distinct audited qpos/qvel layouts with equal dimensions')
    public_to_mjc = [mapping[0].tolist().index(i) for i in public_to_newton]
    public_to_mjc_qpos = [int(mj_q_start[i]) for i in indices]
    if sorted(public_to_mjc_qpos) != list(range(len(names))):
        raise ValueError('MJWarp scalar qpos mapping is incomplete')
    return {'public_dof_names':names,'public_to_newton_dof':public_to_newton,
        'mjc_to_newton_dof':mapping.tolist(),'public_to_mjc_dof':public_to_mjc,
        'public_to_mjc_qpos':public_to_mjc_qpos,'dof_specifications':specs,
        'mjc_qpos_shape':list(qpos_shape),'mjc_qvel_shape':list(qvel_shape),
        'mjc_qacc_shape':list(qvel_shape),'quaternion_coordinates':[],
        'coordinate_contract':'All imported coordinates scalar; prismatic SI meters separately typed from rotation radians. No free-root quaternion coordinates.'}
