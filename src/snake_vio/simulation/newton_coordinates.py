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


def free_root_mapping(info, mjc_to_newton, mj_q_start, qpos_shape, qvel_shape):
    """Map scalar actuators without confusing free-joint qpos with tangent DOFs."""
    names, specs = info['public_dof_names'], info['dof_specifications']
    roots = [i for i, kind in enumerate(info['joint_types']) if kind == 4]
    if info['fixed_base'] or len(roots) != 1 or any(s['kind'] != 'revolute' for s in specs):
        raise ValueError('Expected one free root and scalar revolute actuators')
    mapping = np.asarray(mjc_to_newton)
    count = len(names)
    if (mapping.shape != (1, count+6) or tuple(qvel_shape) != mapping.shape
            or tuple(qpos_shape) != (1, count+7)
            or sorted(mapping[0]) != list(range(count+6))):
        raise ValueError('Incomplete free-root tangent coordinate mapping')
    native = [info['joint_dof_start'][s['native_joint_index']] for s in specs]
    tangent = [mapping[0].tolist().index(i) for i in native]
    scalar_qpos = [int(mj_q_start[s['native_joint_index']]) for s in specs]
    root_qpos = int(mj_q_start[roots[0]])
    free_qpos = list(range(root_qpos, root_qpos+7))
    if sorted(free_qpos+scalar_qpos) != list(range(count+7)):
        raise ValueError('Free/scalar position coordinates overlap or are incomplete')
    root_dof = info['joint_dof_start'][roots[0]]
    root_native = list(range(root_dof, root_dof+6))
    if sorted(root_native+native) != list(range(count+6)):
        raise ValueError('Free/scalar tangent coordinates overlap or are incomplete')
    return {'public_dof_names': names, 'public_to_newton_dof': native,
        'mjc_to_newton_dof': mapping.tolist(), 'public_to_mjc_dof': tangent,
        'public_to_mjc_qpos': scalar_qpos, 'dof_specifications': specs,
        'mjc_qpos_shape': list(qpos_shape), 'mjc_qvel_shape': list(qvel_shape),
        'mjc_qacc_shape': list(qvel_shape), 'free_root_native_joint_index': roots[0],
        'free_root_newton_dof': root_native,
        'free_root_mjc_dof': [mapping[0].tolist().index(i) for i in root_native],
        'quaternion_coordinates': list(range(root_qpos+3, root_qpos+7)),
        'quaternion_order': 'MuJoCo qpos wxyz; Newton body poses xyzw',
        'coordinate_contract': 'One free root: 7 position / 6 tangent coordinates; scalar joint accelerations use tangent mapping, never quaternion indices.'}
