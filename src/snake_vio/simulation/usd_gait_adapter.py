"""Adapt legacy ground-gait recipes to the supplied snake_robot_v2 USD.

The source assets and recipes stay immutable. Resolve the new body's names,
physical axes and metric coordinates from USD, then independently verify the
actual Newton import against that source. Unknown models are not guessed.
"""
from copy import deepcopy
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from snake_vio.common.io import CODE
from snake_vio.motion.kinematics import (
    JointTransform, UrdfKinematics, audit_gait_kinematics, compare_urdf_to_newton,
)
from snake_vio.recording.capture_contract import is_terrain_native_route_capture, validate_smooth_contact_config
from snake_vio.simulation.model_audit import compare_models, sha256


PROFILE = 'snake_robot_v2_ground_v1'
OLD_PITCH = ('joint_4', 'joint_9', 'joint_14', 'joint_19', 'joint_24', 'joint_29', 'joint_34')
OLD_YAW = ('joint_5', 'joint_10', 'joint_15', 'joint_20', 'joint_25', 'joint_30')
OLD_HEAD = ('joint_1_1', 'joint_1_2')


def usd_tree(stage):
    """Read both joint frames in metres, retaining authored axis directions."""
    from pxr import UsdGeom, UsdPhysics

    if UsdGeom.GetStageUpAxis(stage) != 'Z' or not np.isclose(UsdGeom.GetStageMetersPerUnit(stage), 1.):
        raise ValueError('Ground-gait adapter requires a Z-up, metre-authored USD')
    root = stage.GetDefaultPrim()
    bodies = {str(p.GetPath()): p.GetName() for p in stage.Traverse()
              if p.HasAPI(UsdPhysics.RigidBodyAPI) and p.GetPath().HasPrefix(root.GetPath())}
    if len(set(bodies.values())) != len(bodies):
        raise ValueError('USD body names are ambiguous')

    def frame(position, quaternion):
        result = np.eye(4)
        result[:3, 3] = np.asarray(position, dtype=float)
        result[:3, :3] = Rotation.from_quat([*quaternion.GetImaginary(), quaternion.GetReal()]).as_matrix()
        return result

    joints = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdPhysics.Joint) or not prim.GetPath().HasPrefix(root.GetPath()):
            continue
        joint = UsdPhysics.Joint(prim)
        parents, children = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
        if (joint.GetJointEnabledAttr().Get() is False or len(parents) != 1 or len(children) != 1
                or str(parents[0]) not in bodies or str(children[0]) not in bodies):
            raise ValueError(f'Unsupported disabled/world joint in USD: {prim.GetPath()}')
        if prim.IsA(UsdPhysics.RevoluteJoint):
            kind = 'revolute'
            axis_name = UsdPhysics.RevoluteJoint(prim).GetAxisAttr().Get()
            if axis_name not in ('X', 'Y', 'Z'):
                raise ValueError(f'Unsupported joint axis: {axis_name}')
            axis = np.eye(3)['XYZ'.index(axis_name)]
        elif prim.IsA(UsdPhysics.FixedJoint):
            kind, axis = 'fixed', np.zeros(3)
        else:
            raise ValueError(f'Unsupported gait joint: {prim.GetPath()}')
        joints.append(JointTransform(prim.GetName(), bodies[str(parents[0])], bodies[str(children[0])], kind,
            axis, frame(joint.GetLocalPos0Attr().Get(), joint.GetLocalRot0Attr().Get()),
            frame(joint.GetLocalPos1Attr().Get(), joint.GetLocalRot1Attr().Get())))
    return UrdfKinematics(list(bodies.values()), joints)


def adapt_ground_gait(config, *, asset_path=None):
    """Return (effective config, adaptation evidence), preserving legacy inputs."""
    from pxr import Usd, UsdGeom, UsdPhysics

    smooth_contact = validate_smooth_contact_config(
        config, require_adapted=bool(config['robot'].get('gait_model_adapter')))
    path = Path(asset_path) if asset_path is not None else CODE / config['robot']['asset']
    stage = Usd.Stage.Open(str(path))
    if stage is None:
        raise ValueError(f'Cannot open ground-gait USD: {path}')
    default = stage.GetDefaultPrim()
    if default.GetName() != 'snake_robot_v2':
        if config['robot'].get('gait_model_adapter') or smooth_contact:
            raise ValueError('Adapted configuration does not match the loaded USD model')
        return config, None
    if (config['motion']['mode'] != 'joint_traveling_wave' or not config['robot'].get('free_root')
            or config['robot'].get('carrier')):
        raise ValueError('snake_robot_v2 adapter is limited to free-root ground-gait recipes')
    tree = usd_tree(stage)
    chain = tree.audit_chain('base_link', 'tail_1')
    pitches, yaws = chain['groups']['pitch'], chain['groups']['yaw']
    if (tree.root_link != 'base_link' or len(tree.links) != 14 or len(tree.joints) != 13
            or [e['joint'] for e in pitches] != [f'joint_{i}' for i in range(1, 14, 2)]
            or [e['joint'] for e in yaws] != [f'joint_{i}' for i in range(2, 13, 2)]):
        raise ValueError('Unrecognized snake_robot_v2 body/joint topology')
    source_hash = sha256(path)
    if config['robot'].get('gait_model_adapter'):
        marker = config['robot']['gait_model_adapter']
        if marker['id'] != PROFILE or marker['source_sha256'] != source_hash:
            raise ValueError('Source USD changed after this gait configuration was resolved')
        return config, None
    motion = config['motion']
    gait = motion['gait']
    if set(motion['selected_joint_names']) != set(OLD_PITCH + OLD_YAW + OLD_HEAD):
        raise ValueError('Expected the audited legacy pitch/yaw recipe before v2 adaptation')
    if any(gait['amplitude_rad'][name] != 0 or gait['neutral_position_rad'][name] != 0 for name in OLD_HEAD):
        raise ValueError('The new USD has no independent head joints; nonzero head commands cannot be transferred')
    if (gait.get('yaw_steering') is None or gait['yaw_steering']['joint_direction_sign'].get('joint_1_2') != 1
            or set(gait['yaw_steering']['joint_direction_sign']) != set(OLD_YAW + ('joint_1_2',))):
        raise ValueError('Expected the complete legacy uniform-yaw group')
    overrides = config['robot'].get('mass_override', {})
    if overrides and (set(overrides) != {'base_link'} or overrides['base_link']['mass_kg'] != .001):
        raise ValueError('Nonlegacy mass overrides require an explicit v2 physical configuration')
    result = deepcopy(config)
    robot, resolved = result['robot'], result['motion']
    actual = resolved['gait']
    mapping = dict(zip(OLD_PITCH, [e['joint'] for e in pitches]))
    mapping.update(zip(OLD_YAW, [e['joint'] for e in yaws]))
    source_signs = gait['direction_sign']
    signs = chain['direction_sign']
    for field in ('amplitude_rad', 'neutral_position_rad', 'soft_limits_rad', 'phase_rad',
                  'phase_offset_rad', 'enabled'):
        if field not in gait:
            continue
        values = gait[field] or {}
        remapped = {}
        for old, new in mapping.items():
            if old not in values:
                continue
            value = deepcopy(values[old])
            factor = signs[new] * source_signs.get(old, 1)
            if field == 'neutral_position_rad':
                value *= factor
            elif field == 'soft_limits_rad':
                value = sorted(bound * factor for bound in value)
            remapped[new] = value
        actual[field] = remapped
    actual['direction_sign'] = signs
    actual['body_coordinate_m'] = chain['body_coordinate_m']
    actual['yaw_steering']['joint_direction_sign'] = {e['joint']: e['direction_sign'] for e in yaws}
    resolved['selected_joint_names'] = chain['serial_joint_names']
    resolved['recipe_id'] += '_usd_v2'
    resolved['coordinate_definition'] = chain['coordinate_definition']
    if 'steering_goal' in resolved:
        resolved['steering_goal']['yaw_joint_names'] = [e['joint'] for e in yaws]
        resolved['steering_goal']['pitch_joint_names'] = [e['joint'] for e in pitches]
    if 'locomotion_goal' in resolved:
        resolved['locomotion_goal']['pitch_policy'] = 'Audited v2 trunk Pitch travelling sine and common physical Yaw angle'
    robot.update(head_relative='base_link', wave_root_relative='base_link',
                 expected_usd_revolute_names=chain['serial_joint_names'], mass_override={})
    # The heavier, merged head needs firmer numerical contact than the old
    # default 20 ms model. Priority selects these parameters against the floor.
    # Author only on the runtime derivative, never on the supplied asset.
    robot['contact']['mujoco'] = {'solref': [.008, 1.], 'priority': 1,
        'note': 'Synthetic numerical contact response; original 2 mm penetration gate retained'}
    if is_terrain_native_route_capture(config):
        robot['contact']['mujoco']['note'] = (
            'Synthetic numerical contact response retained; physical metrics are descriptive '
            'under the explicit single-run native-route sensor contract')
    if smooth_contact:
        robot['contact']['mujoco']['solimp'] = deepcopy(config['robot']['contact']['mujoco']['solimp'])
        robot['contact']['mujoco']['note'] = (
            'Synthetic contact-onset impedance candidate; only raw d0 changes from .9 to 0; '
            'installed solver clamps effective impedance to at least .0001; '
            'original 2 mm penetration and all repeatability gates retained')
    robot['gait_model_adapter'] = {'id': PROFILE, 'source_sha256': source_hash,
                                 'kinematics_reference': 'source_usd'}
    result['sensors']['mount_note'] = (
        'Synthetic configured offsets in v2 base_link/head axes; baseline and intrinsic calibration retained; '
        'not a hardware calibration')
    # Import once here for schema/limit checks before starting the simulator.
    from snake_vio.motion.gait import gait_from_config
    gait_from_config(resolved)
    fk = tree.forward_kinematics()
    cache = UsdGeom.XformCache()
    head_inverse = np.linalg.inv(np.asarray(cache.GetLocalToWorldTransform(
        stage.GetPrimAtPath(default.GetPath().AppendChild('base_link')))).T)
    for name in tree.links:
        observed = head_inverse @ np.asarray(cache.GetLocalToWorldTransform(
            stage.GetPrimAtPath(default.GetPath().AppendChild(name)))).T
        if not np.allclose(fk[name], observed, atol=1e-6, rtol=0):
            raise ValueError(f'Authored v2 body pose differs from zero-coordinate joint FK: {name}')
    root_body = stage.GetPrimAtPath(default.GetPath().AppendChild('base_link'))
    evidence = {'id': PROFILE, 'source_sha256': source_hash, 'default_prim': str(default.GetPath()),
        'legacy_to_actual_joint_names': mapping, 'removed_held_head_joints': list(OLD_HEAD),
        'source_mass_overrides_removed': overrides,
        'authored_base_mass_kg': UsdPhysics.MassAPI(root_body).GetMassAttr().Get(),
        'runtime_contact': robot['contact']['mujoco'],
        'head_link': 'base_link', 'source_chain': chain,
        'preserved_parameters': {key: actual[key] for key in ('frequency_hz', 'wave_number_rad_per_m', 'initial_phase_rad')},
        'requested_recipe_id': motion['recipe_id'], 'effective_recipe_id': resolved['recipe_id']}
    return result, evidence


def apply_gait_model_contact(stage, robot):
    """Set documented mjc:* attributes on the unsaved simulation derivative."""
    if robot.get('gait_model_adapter') is None:
        return
    from pxr import Sdf, UsdPhysics, Vt
    settings = robot['contact']['mujoco']
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            prim.CreateAttribute('mjc:solref', Sdf.ValueTypeNames.DoubleArray).Set(Vt.DoubleArray(settings['solref']))
            prim.CreateAttribute('mjc:priority', Sdf.ValueTypeNames.Int).Set(settings['priority'])
            if 'solimp' in settings:
                prim.CreateAttribute('mjc:solimp', Sdf.ValueTypeNames.DoubleArray).Set(Vt.DoubleArray(settings['solimp']))


def gait_model_contact_readback(stage, robot):
    """Read the opt-in materials from the serialized derivative, not the recipe."""
    if 'solimp' not in robot.get('contact', {}).get('mujoco', {}):
        return None
    from pxr import UsdPhysics
    colliders = []
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            solref = prim.GetAttribute('mjc:solref').Get()
            solimp = prim.GetAttribute('mjc:solimp').Get()
            priority = prim.GetAttribute('mjc:priority').Get()
            if solref is None or solimp is None or priority is None:
                raise ValueError(f'Runtime robot material was not authored: {prim.GetPath()}')
            colliders.append({'prim_path': str(prim.GetPath()), 'solref': list(solref),
                              'solimp': list(solimp), 'priority': priority})
    settings = robot['contact']['mujoco']
    if (len(colliders) != 14 or any(item['solref'] != settings['solref']
            or item['solimp'] != settings['solimp'] or item['priority'] != settings['priority']
            for item in colliders)):
        raise ValueError('Serialized runtime robot contact materials differ from the declared recipe')
    return {'schema': 'usd_runtime_contact_material_v1', 'source': 'serialized_robot_newton.usda',
            'colliders': colliders}


def compare_model_sources(urdf, usd, controller_names, adapter=None):
    """Record incompatible legacy URDF names explicitly instead of indexing them."""
    if adapter is None:
        return compare_models(urdf, usd, controller_names)
    urdf_joints = {j['name'] for j in urdf['joints']}
    usd_joints = {j['name'] for j in usd['joints']}
    urdf_bodies = set(urdf['links'])
    usd_bodies = {Path(b['path']).name for b in usd['bodies']}
    comparable = dict(usd,
        joints=[j for j in usd['joints'] if j['name'] in urdf_joints],
        bodies=[b for b in usd['bodies'] if Path(b['path']).name in urdf_bodies])
    result = compare_models(urdf, comparable, controller_names)
    result['differences'].extend({'joint': name, 'field': 'presence', 'urdf': name in urdf_joints,
                                  'usd': name in usd_joints} for name in sorted(urdf_joints ^ usd_joints))
    result['differences'].extend({'body': name, 'field': 'presence', 'urdf': name in urdf_bodies,
                                  'usd': name in usd_bodies} for name in sorted(urdf_bodies ^ usd_bodies))
    result['policy'] = 'Legacy URDF archived as provenance; source USD is the v2 kinematic and physical reference'
    result['gait_model_adapter'] = adapter
    return result


def audit_gait_reference(model, robot):
    """Retain the original URDF gate for legacy models and a strict USD gate for v2."""
    marker = robot.get('gait_model_adapter')
    if marker is None:
        return audit_gait_kinematics(model, robot, CODE / robot['source_urdf'])
    from pxr import Usd
    path = CODE / robot['asset']
    if marker['id'] != PROFILE or sha256(path) != marker['source_sha256']:
        raise ValueError('USD reference changed during the gait run')
    source = usd_tree(Usd.Stage.Open(str(path)))
    imported = UrdfKinematics.from_newton_model(model, robot['prim_path'] + '/' + robot['base_relative'])
    comparison = compare_urdf_to_newton(source, imported, robot['wave_root_relative'], robot['wave_tip_relative'])
    # The existing comparator accepts named trees; label its reference correctly.
    def relabel(value):
        if isinstance(value, dict):
            return {('usd' if key == 'urdf' else key): relabel(item) for key, item in value.items()}
        if isinstance(value, list):
            return [relabel(item) for item in value]
        return value
    result = audit_gait_kinematics(model, robot)
    result['source_usd_comparison'] = relabel(comparison)
    result['reference_sha256'] = marker['source_sha256']
    return result
